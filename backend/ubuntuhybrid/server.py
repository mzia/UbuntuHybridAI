"""Local Loopback HTTP Daemon & OpenAI-Compatible Privacy Proxy for UbuntuHybridAI (`127.0.0.1:8765`).

Binds strictly to loopback (`127.0.0.1`/`localhost`) so no external host can invoke the engine.
Endpoints:
- `GET /health`, `GET/POST /v1/config`, `GET/POST /v1/history`
- `GET /v1/providers`, `GET /v1/models`, `GET /v1/security/models`
- `GET /v1/hardware/profile`, `POST /v1/hardware/benchmark`, `POST /v1/hardware/models/pull`
- `GET /v1/ollama/status`, `GET /v1/m365/status`, `POST /v1/m365/control`
- `POST /v1/guardian/inspect`, `POST /v1/rag/query`, `POST /v1/router/classify`
- `POST /v1/tasks/run`, `POST /v1/tasks/stream` (SSE), `POST /v1/chat/completions` (OpenAI proxy)
- `POST /v1/shutdown`
"""

from __future__ import annotations

import argparse
import atexit
import json
import signal
import socket
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from . import __version__
from .guardian import GuardianPolicy
from .history import HistoryRetentionPolicy, HistoryStorageLocation
from .m365_proxy import M365ToolEmulator
from .model_security import load_model_lockfile
from .orchestrator import ComputeMode, HybridOrchestrator
from .profiler import LinuxHardwareProfiler
from .providers import DEFAULT_LOCAL_OLLAMA_MODEL, OllamaProvider

MAX_REQUEST_BYTES = 1_048_576  # 1 MiB limit against payload DoS


class HybridRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler backed by a shared `HybridOrchestrator`."""

    orchestrator: HybridOrchestrator

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        length_header = self.headers.get("Content-Length", "0")
        try:
            length = int(length_header)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return None

        if length < 0 or length > MAX_REQUEST_BYTES:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": f"Payload exceeds {MAX_REQUEST_BYTES} bytes"},
            )
            return None

        if length == 0:
            return {}

        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON root must be an object")
            return parsed
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return None

    def do_GET(self) -> None:
        status, payload = dispatch_request(self.orchestrator, "GET", self.path)
        self._send_json(status, payload)

    def do_POST(self) -> None:
        if self.path == "/v1/tasks/stream":
            self._handle_stream()
            return
        body = self._read_json_body()
        if body is None:
            return
        if self.path == "/v1/chat/completions" and bool(body.get("stream", False)):
            self._handle_openai_stream(body)
            return
        status, payload = dispatch_request(self.orchestrator, "POST", self.path, body)
        self._send_json(status, payload)
        if self.path == "/v1/shutdown" and status == HTTPStatus.OK:
            threading.Thread(target=self.server.shutdown, daemon=True).start()

    def _handle_openai_stream(self, body: Dict[str, Any]) -> None:
        status, payload = dispatch_request(
            self.orchestrator,
            "POST",
            "/v1/chat/completions",
            {**body, "stream": False},
        )
        if status != HTTPStatus.OK:
            self._send_json(status, payload)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        choices = payload.get("choices", [])
        text = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message", {})
            if isinstance(msg, dict):
                text = str(msg.get("content", ""))

        chunk_id = str(payload.get("id", f"chatcmpl_{int(time.time())}"))
        model_name = str(payload.get("model", "ubuntuhybrid-hybrid"))
        created_ts = int(payload.get("created", int(time.time())))

        try:
            words = text.split(" ")
            for i, word in enumerate(words):
                piece = word if i == 0 else " " + word
                chunk_obj = {
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk_obj)}\n\n".encode("utf-8"))
                self.wfile.flush()

            final_chunk = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "x_ubuntuhybrid_receipt": payload.get("x_ubuntuhybrid_receipt"),
            }
            self.wfile.write(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_stream(self) -> None:
        """Server-Sent Events streaming for token-by-token local Ollama or hybrid output."""
        body = self._read_json_body()
        if body is None:
            return

        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "prompt is required"})
            return

        mode_override: Optional[ComputeMode] = None
        if body.get("mode"):
            try:
                mode_override = ComputeMode(str(body["mode"]))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid mode: {body.get('mode')}"})
                return

        redaction = self.orchestrator.guardian.redact(prompt)
        use_local_only = (
            redaction.forced_local
            or (mode_override == ComputeMode.LOCAL)
            or (self.orchestrator.config.compute_mode == ComputeMode.LOCAL and mode_override is None)
        )

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def sse(data: str) -> None:
            try:
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        file_paths = body.get("file_paths") if isinstance(body.get("file_paths"), list) else []
        inline_context = str(body.get("inline_file_context", ""))

        if use_local_only and self.orchestrator.config.local_backend == "ollama" and OllamaProvider.is_available():
            t0 = time.monotonic()
            ollama_model = body.get("local_model") or self.orchestrator.config.local_model or None
            provider = OllamaProvider(model=ollama_model)
            full_prompt = (
                f"{prompt}\n\n[Local Private Files on This Ubuntu PC]:\n{inline_context}"
                if inline_context
                else prompt
            )
            token_count = 0
            try:
                for token in provider.generate_stream(full_prompt):
                    sse(json.dumps({"type": "token", "text": token}))
                    token_count += 1
            except Exception:
                token_count = 0

            if token_count > 0:
                elapsed_ms = max(1, int((time.monotonic() - t0) * 1000))
                sse("[DONE]")
                sse(
                    json.dumps(
                        {
                            "type": "receipt",
                            "mode": "local_ollama_stream",
                            "model": provider.model_id,
                            "tokens": token_count,
                            "pii_masked": redaction.pii_count,
                            "on_device": True,
                            "cloud_prompt_sent": None,
                            "generation_stats": provider.last_generation_stats,
                            "duration_ms": elapsed_ms,
                            "telemetry": self.orchestrator.collect_telemetry(tokens=token_count).__dict__,
                        }
                    )
                )
                return

        result_holder: Dict[str, Any] = {}
        done_event = threading.Event()
        approved_sanitized = (
            str(body["approved_sanitized_prompt"]) if body.get("approved_sanitized_prompt") else None
        )
        consensus_provs = (
            [str(x) for x in body["consensus_providers"]]
            if isinstance(body.get("consensus_providers"), list)
            else None
        )

        def _run_task() -> None:
            try:
                result = self.orchestrator.run_task(
                    prompt=prompt,
                    mode=mode_override,
                    cloud_provider=body.get("cloud_provider") or None,
                    file_paths=[str(p) for p in file_paths],
                    inline_file_context=inline_context,
                    session_id=body.get("session_id") or None,
                    save_to_history=bool(body.get("save_to_history", True)),
                    approved_sanitized_prompt=approved_sanitized,
                    consensus_providers=consensus_provs,
                )
                result_holder["result"] = result.to_dict()
            except Exception as exc:
                result_holder["error"] = str(exc)
            finally:
                done_event.set()

        threading.Thread(target=_run_task, daemon=True).start()
        while not done_event.wait(timeout=2.0):
            sse(json.dumps({"type": "heartbeat"}))

        if "error" in result_holder:
            sse(json.dumps({"type": "error", "message": result_holder["error"]}))
            sse("[DONE]")
            return

        task_dict = result_holder["result"]
        final_text: str = task_dict.get("final_output", "")
        words = final_text.split(" ")
        for i, word in enumerate(words):
            sse(json.dumps({"type": "token", "text": word if i == 0 else " " + word}))

        sse("[DONE]")
        sse(
            json.dumps(
                {
                    "type": "receipt",
                    **{
                        k: task_dict.get(k)
                        for k in (
                            "receipt",
                            "stations",
                            "cloud_prompt_sent",
                            "telemetry",
                            "guardian_audit",
                            "session_id",
                        )
                    },
                }
            )
        )


def dispatch_request(
    orchestrator: HybridOrchestrator,
    method: str,
    path: str,
    body: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    upper_method = method.upper()
    payload_in = body or {}

    if upper_method == "GET":
        if path == "/health":
            telemetry = orchestrator.collect_telemetry()
            return HTTPStatus.OK, {
                "status": "ok",
                "version": __version__,
                "platform": "ubuntu",
                "compute_mode": orchestrator.config.compute_mode.value,
                "cloud_provider": orchestrator.config.cloud_provider,
                "local_backend": orchestrator.config.local_backend,
                "guardian_policy": orchestrator.config.guardian_policy.value,
                "history_storage": orchestrator.config.history_storage.value,
                "history_retention": orchestrator.config.history_retention.value,
                "cloud_zero_retention": True,
                "m365_proxy_running": orchestrator.m365_manager.is_running(),
                "telemetry": {
                    "architecture": telemetry.architecture,
                    "cpu_brand": telemetry.cpu_brand,
                    "gpu_name": telemetry.gpu_name,
                    "gpu_backend": telemetry.gpu_backend,
                    "npu_available": telemetry.npu_available,
                    "total_memory_gb": telemetry.total_memory_gb,
                },
            }
        if path == "/v1/config":
            return HTTPStatus.OK, orchestrator.config.to_dict()
        if path == "/v1/history":
            return HTTPStatus.OK, orchestrator.history_manager.status_dict()
        if path == "/v1/m365/status":
            return HTTPStatus.OK, orchestrator.m365_manager.status_dict()
        if path == "/v1/ollama/status":
            up, models = LinuxHardwareProfiler.list_ollama_models()
            return HTTPStatus.OK, {
                "ollama_running": up,
                "model_count": len(models),
                "models": [str(m.get("name", "")) for m in models],
                "default_model": DEFAULT_LOCAL_OLLAMA_MODEL,
                "base_url": "http://127.0.0.1:11434/v1",
            }
        if path == "/v1/hardware/profile":
            return HTTPStatus.OK, LinuxHardwareProfiler.profile(
                security_settings=orchestrator.get_model_security_settings()
            ).to_dict()
        if path == "/v1/providers":
            return HTTPStatus.OK, {
                "active_provider": orchestrator.config.cloud_provider,
                "providers": orchestrator.list_cloud_providers(),
            }
        if path == "/v1/models":
            return HTTPStatus.OK, {
                "object": "list",
                "data": [
                    {"id": "ubuntuhybrid-auto", "object": "model", "owned_by": "ubuntuhybridai", "description": "Adaptive Smart Auto Router (Local Ubuntu PC or 4-Station Hybrid with PII Gate)"},
                    {"id": "ubuntuhybrid-local", "object": "model", "owned_by": "ubuntuhybridai", "description": "100% On-Device Ubuntu execution (Ollama / llama.cpp / LiteRT)"},
                    {"id": "ubuntuhybrid-hybrid", "object": "model", "owned_by": "ubuntuhybridai", "description": "4-Station Hybrid Compute with On-Device PII Guardian & Zero Cloud History"},
                    {"id": "ubuntuhybrid-openai", "object": "model", "owned_by": "ubuntuhybridai", "description": "4-Station Hybrid routed to OpenAI with On-Device PII Guardian"},
                    {"id": "ubuntuhybrid-claude", "object": "model", "owned_by": "ubuntuhybridai", "description": "4-Station Hybrid routed to Anthropic Claude with On-Device PII Guardian"},
                    {"id": "ubuntuhybrid-openrouter", "object": "model", "owned_by": "ubuntuhybridai", "description": "4-Station Hybrid routed to OpenRouter with On-Device PII Guardian"},
                    {"id": "ubuntuhybrid-consensus", "object": "model", "owned_by": "ubuntuhybridai", "description": "Multi-Cloud Consensus Arena (Gemini + Claude + OpenAI) with On-Device PII Guardian"},
                ],
            }
        if path == "/v1/security/models":
            policy_cfg = orchestrator.get_model_security_settings()
            locked = load_model_lockfile()
            return HTTPStatus.OK, {
                "security": policy_cfg.to_dict(),
                "pinned_models": sorted(locked.keys()),
            }
        return HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"}

    if upper_method == "POST":
        if path == "/v1/config":
            try:
                updated = orchestrator.update_config(payload_in)
                return HTTPStatus.OK, updated.to_dict()
            except ValueError as exc:
                return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

        if path == "/v1/history":
            action = str(payload_in.get("action", "configure"))
            if action == "configure":
                try:
                    loc = HistoryStorageLocation(str(payload_in["storage_location"])) if payload_in.get("storage_location") else None
                    ret = HistoryRetentionPolicy(str(payload_in["retention_policy"])) if payload_in.get("retention_policy") else None
                    if loc is not None:
                        orchestrator.config.history_storage = loc
                    if ret is not None:
                        orchestrator.config.history_retention = ret
                    status_out = orchestrator.history_manager.configure(storage_location=loc, retention_policy=ret)
                    return HTTPStatus.OK, status_out
                except ValueError as exc:
                    return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
            if action == "delete_session":
                sid = str(payload_in.get("session_id", ""))
                deleted = orchestrator.history_manager.delete_session(sid)
                return HTTPStatus.OK, {"deleted": deleted, "history": orchestrator.history_manager.status_dict()}
            if action == "clear_all":
                cleared = orchestrator.history_manager.clear_all()
                return HTTPStatus.OK, {"cleared_count": cleared, "history": orchestrator.history_manager.status_dict()}
            if action == "prune_expired":
                pruned = orchestrator.history_manager.prune_expired()
                return HTTPStatus.OK, {"pruned_count": pruned, "history": orchestrator.history_manager.status_dict()}
            return HTTPStatus.BAD_REQUEST, {"error": f"Unknown history action: {action}"}

        if path == "/v1/guardian/inspect":
            text = str(payload_in.get("text", ""))
            policy_raw = payload_in.get("policy")
            policy_override: Optional[GuardianPolicy] = None
            if policy_raw:
                try:
                    policy_override = GuardianPolicy(str(policy_raw))
                except ValueError:
                    return HTTPStatus.BAD_REQUEST, {"error": f"Invalid guardian policy: {policy_raw}"}
            redaction = orchestrator.guardian.redact(text, policy_override=policy_override)
            simulated_cloud = f"Cloud processed request for {redaction.sanitized_text}" if redaction.sanitized_text else ""
            restored_preview, restored_count = orchestrator.guardian.restore(simulated_cloud)
            out = redaction.to_dict()
            out["restored_preview"] = restored_preview
            out["restored_count"] = restored_count
            return HTTPStatus.OK, out

        if path == "/v1/tasks/run":
            prompt = str(payload_in.get("prompt", "")).strip()
            if not prompt:
                return HTTPStatus.BAD_REQUEST, {"error": "prompt is required"}
            mode_override: Optional[ComputeMode] = None
            if payload_in.get("mode"):
                try:
                    mode_override = ComputeMode(str(payload_in["mode"]))
                except ValueError:
                    return HTTPStatus.BAD_REQUEST, {"error": f"Invalid mode: {payload_in.get('mode')}"}
            result = orchestrator.run_task(
                prompt=prompt,
                mode=mode_override,
                cloud_provider=str(payload_in["cloud_provider"]) if payload_in.get("cloud_provider") else None,
                file_paths=[str(p) for p in payload_in.get("file_paths", [])] if isinstance(payload_in.get("file_paths"), list) else [],
                inline_file_context=str(payload_in.get("inline_file_context", "")),
                tools=payload_in.get("tools") if isinstance(payload_in.get("tools"), list) else None,
                session_id=str(payload_in["session_id"]) if payload_in.get("session_id") else None,
                save_to_history=bool(payload_in.get("save_to_history", True)),
                approved_sanitized_prompt=str(payload_in["approved_sanitized_prompt"]) if payload_in.get("approved_sanitized_prompt") else None,
                consensus_providers=[str(x) for x in payload_in["consensus_providers"]] if isinstance(payload_in.get("consensus_providers"), list) else None,
            )
            return HTTPStatus.OK, result.to_dict()

        if path == "/v1/chat/completions":
            messages = payload_in.get("messages")
            if not isinstance(messages, list) or not messages:
                return HTTPStatus.BAD_REQUEST, {"error": "messages list is required"}
            turns = []
            for m in messages:
                if isinstance(m, dict):
                    role = str(m.get("role", "user"))
                    content = str(m.get("content", "")).strip()
                    if content:
                        turns.append(f"{role.upper()}: {content}" if len(messages) > 1 else content)
            combined_prompt = "\n\n".join(turns).strip()
            if not combined_prompt:
                return HTTPStatus.BAD_REQUEST, {"error": "messages content is empty"}

            req_model = str(payload_in.get("model", "ubuntuhybrid-hybrid")).lower().strip()
            oa_mode = ComputeMode.HYBRID
            oa_cloud: Optional[str] = None
            if "local" in req_model:
                oa_mode = ComputeMode.LOCAL
            elif "auto" in req_model:
                oa_mode = ComputeMode.AUTO
            elif "consensus" in req_model:
                oa_cloud = "consensus"
            elif "claude" in req_model or "anthropic" in req_model:
                oa_cloud = "anthropic"
            elif "openai" in req_model or req_model.startswith(("gpt-", "o3", "o4")):
                oa_cloud = "openai"
            elif "openrouter" in req_model:
                oa_cloud = "openrouter"
            elif "grok" in req_model or "xai" in req_model:
                oa_cloud = "xai"
            elif "groq" in req_model:
                oa_cloud = "groq"
            elif "deepseek" in req_model:
                oa_cloud = "deepseek"
            elif "mistral" in req_model:
                oa_cloud = "mistral"
            elif "perplexity" in req_model or "sonar" in req_model:
                oa_cloud = "perplexity"
            elif "together" in req_model:
                oa_cloud = "together"
            elif "gemini" in req_model:
                oa_cloud = "gemini"

            task_res = orchestrator.run_task(
                prompt=combined_prompt,
                mode=oa_mode,
                cloud_provider=oa_cloud,
                save_to_history=bool(payload_in.get("save_to_history", False)),
            )
            res_dict = task_res.to_dict()
            created_ts = int(time.time())
            tok_used = int(res_dict.get("telemetry", {}).get("tokens_processed", 32))
            return HTTPStatus.OK, {
                "id": f"chatcmpl_{task_res.task_id}",
                "object": "chat.completion",
                "created": created_ts,
                "model": req_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": task_res.final_output}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": max(1, len(combined_prompt.split())),
                    "completion_tokens": max(1, tok_used),
                    "total_tokens": max(2, len(combined_prompt.split()) + tok_used),
                },
                "x_ubuntuhybrid_receipt": res_dict.get("receipt"),
                "x_ubuntuhybrid_stations": res_dict.get("stations"),
            }

        if path == "/v1/rag/query":
            query = str(payload_in.get("query", "")).strip()
            inline_context = str(payload_in.get("inline_file_context", ""))
            top_k = int(payload_in.get("top_k", 4))
            chunks = orchestrator.rag.retrieve(query=query, top_k=max(1, min(top_k, 12)), inline_context=inline_context)
            return HTTPStatus.OK, {
                "query": query,
                "chunk_count": len(chunks),
                "chunks": [c.to_dict() for c in chunks],
                "formatted_context": orchestrator.rag.format_retrieved_context(chunks),
            }

        if path == "/v1/router/classify":
            return HTTPStatus.OK, orchestrator.classify_prompt_complexity(str(payload_in.get("prompt", "")).strip())

        if path == "/v1/m365/control":
            action = str(payload_in.get("action", "status"))
            if action == "start":
                ok, msg = orchestrator.m365_manager.start()
                return HTTPStatus.OK, {"ok": ok, "message": msg, "status": orchestrator.m365_manager.status_dict()}
            if action == "stop":
                ok, msg = orchestrator.m365_manager.stop()
                return HTTPStatus.OK, {"ok": ok, "message": msg, "status": orchestrator.m365_manager.status_dict()}
            if action == "emulate_tools":
                tools = payload_in.get("tools") if isinstance(payload_in.get("tools"), list) else []
                sample_output = str(payload_in.get("model_output", ""))
                return HTTPStatus.OK, {
                    "tools_prompt": M365ToolEmulator.format_tools_prompt(tools),
                    "parsed_tool_calls": M365ToolEmulator.parse_fenced_tool_calls(sample_output, declared_tools=tools),
                }
            return HTTPStatus.BAD_REQUEST, {"error": f"Unknown action: {action}"}

        if path == "/v1/hardware/benchmark":
            req_model = str(payload_in["model_id"]) if payload_in.get("model_id") else None
            max_tok = int(payload_in.get("max_tokens", 24))
            bench = LinuxHardwareProfiler.run_benchmark(model_id=req_model, max_tokens=max(8, min(max_tok, 64)))
            return HTTPStatus.OK, bench.to_dict()

        if path == "/v1/hardware/models/pull":
            req_model = str(payload_in.get("model_id", "")).strip()
            if not req_model:
                return HTTPStatus.BAD_REQUEST, {"error": "model_id is required"}
            pull_res = LinuxHardwareProfiler.pull_or_verify_model(
                model_id=req_model,
                allow_network_download=bool(payload_in.get("allow_download", False)),
                security_settings=orchestrator.get_model_security_settings(),
                auto_pin=bool(payload_in.get("auto_pin", True)),
            )
            return HTTPStatus.OK, pull_res

        if path == "/v1/shutdown":
            return HTTPStatus.OK, orchestrator.shutdown_all_local_resources()

        return HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"}

    return HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Unsupported method: {upper_method}"}


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    orchestrator: Optional[HybridOrchestrator] = None,
) -> ThreadingHTTPServer:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("Security policy: UbuntuHybridAI daemon must bind only to 127.0.0.1/localhost.")

    class BoundHandler(HybridRequestHandler):
        pass

    BoundHandler.orchestrator = orchestrator or HybridOrchestrator()
    return ThreadingHTTPServer((host, port), BoundHandler)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="UbuntuHybridAI Local Hybrid Compute Daemon")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind address (127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to listen on (0 = ephemeral)")
    parser.add_argument("--cli-json", default=None, help="Execute a single JSON request and print response")
    args = parser.parse_args()

    orchestrator = HybridOrchestrator()
    if args.cli_json:
        req_obj = json.loads(args.cli_json)
        _, resp_obj = dispatch_request(
            orchestrator=orchestrator,
            method=str(req_obj.get("method", "GET")),
            path=str(req_obj.get("path", "/health")),
            body=req_obj.get("body"),
        )
        print(json.dumps(resp_obj))
        return

    port = args.port if args.port != 0 else _find_free_port()
    server = create_server(host=args.host, port=port, orchestrator=orchestrator)
    atexit.register(orchestrator.shutdown_all_local_resources)

    def _handle_sig(signum: int, frame: Any) -> None:
        orchestrator.shutdown_all_local_resources()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    print(f"UbuntuHybridAI daemon listening on http://{args.host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        orchestrator.shutdown_all_local_resources()
        server.server_close()


if __name__ == "__main__":
    main()
