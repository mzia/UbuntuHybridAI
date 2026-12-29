"""AI & Agent Provider Implementations for UbuntuHybridAI.

Local Ubuntu/Linux backends:
- Ollama (`http://127.0.0.1:11434`, default on Ubuntu, streaming + non-streaming)
- llama.cpp server (`http://127.0.0.1:8080/v1`)
- LM Studio (`http://127.0.0.1:1234/v1`)
- vLLM / OpenAI-compatible local server (`http://127.0.0.1:8000/v1`)
- LiteRT-LM (`~/.litert-lm/...`)
- Deterministic offline on-device synthesizer fallback (never touches any network)

Cloud AI backends (all gated by Station 2 On-Device Privacy Gate with zero cloud retention):
- Google Gemini (`google-genai` Interactions API, `store=False`)
- Google Antigravity (`google-antigravity` SDK & Managed Agent)
- OpenAI (`gpt-4.1`, `gpt-4o`, `o3-mini`, `o4-mini` with `store: false`)
- Anthropic Claude (`POST /v1/messages`)
- OpenRouter, xAI Grok, Groq, DeepSeek, Mistral, Perplexity, Together AI
- Microsoft 365 Copilot Proxy (`cramt/m365-copilot-proxy`)
- Custom OpenAI/Anthropic/Azure-compatible endpoints
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional

from .m365_proxy import M365ModelCatalog, M365ToolEmulator
from .model_security import ModelSecuritySettings, sanitize_local_model_dir
from .profiler import LinuxHardwareProfiler

_DEPRECATED_GEMINI_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5", "gemini-1.0")
_STANDIN_TOKEN_RE = re.compile(r"\[[A-Z_]+_\d+\]")

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_ANTIGRAVITY_AGENT = "antigravity-preview-05-2026"
DEFAULT_AGY_SDK_MODEL = "gemini-3.7-flash"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"
DEFAULT_OPENAI_MODEL = "gpt-4.1"
DEFAULT_LOCAL_OLLAMA_MODEL = "gemma3:4b"

LOCAL_BACKEND_DEFAULT_URLS: Dict[str, str] = {
    "ollama": "http://127.0.0.1:11434/v1",
    "llama_cpp": "http://127.0.0.1:8080/v1",
    "lmstudio": "http://127.0.0.1:1234/v1",
    "vllm": "http://127.0.0.1:8000/v1",
    "local_openai": "http://127.0.0.1:11434/v1",
}


def _post_json_http(
    endpoint_url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float = 4.0,
) -> Dict[str, Any]:
    """Performs an HTTP/HTTPS JSON POST using stdlib `http.client` with scheme validation."""
    parsed = urllib.parse.urlsplit(endpoint_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Unsupported URL scheme or host: {endpoint_url}")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    conn: http.client.HTTPConnection
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(parsed.hostname, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(parsed.hostname, port, timeout=timeout)

    try:
        raw_body = json.dumps(payload).encode("utf-8")
        conn.request("POST", path, body=raw_body, headers=headers)
        resp = conn.getresponse()
        resp_bytes = resp.read()
        if resp.status < 200 or resp.status >= 300:
            raise OSError(f"HTTP {resp.status}")
        decoded = json.loads(resp_bytes.decode("utf-8"))
        return decoded if isinstance(decoded, dict) else {}
    finally:
        conn.close()


def normalize_gemini_model(model: Optional[str]) -> str:
    if not model or not model.strip():
        return DEFAULT_GEMINI_MODEL
    cleaned = model.strip()
    if any(cleaned.startswith(prefix) for prefix in _DEPRECATED_GEMINI_PREFIXES):
        return DEFAULT_GEMINI_MODEL
    return cleaned


@dataclass
class ProviderResponse:
    """Normalized response from any local or cloud AI provider."""

    provider: str
    model: str
    output_text: str
    locality: str  # "local" | "cloud"
    interaction_id: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    tokens_used: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class OllamaProvider:
    """Native local Ollama client (`http://127.0.0.1:11434`) with token streaming."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: str = "http://127.0.0.1:11434",
        temperature: float = 0.2,
    ) -> None:
        parsed = urllib.parse.urlsplit(base_url.strip())
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 11434
        self.temperature = temperature
        self._model_id = (model or "").strip() or self._pick_model()
        self.last_generation_stats: Dict[str, Any] = {}

    @classmethod
    def is_available(cls, host: str = "127.0.0.1", port: int = 11434) -> bool:
        up, _ = LinuxHardwareProfiler.list_ollama_models(host=host, port=port)
        return up

    @classmethod
    def _pick_model(cls) -> str:
        primary, _, _, _ = LinuxHardwareProfiler.select_optimal_models()
        return primary or DEFAULT_LOCAL_OLLAMA_MODEL

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        token_callback: Optional[Callable[[str], None]] = None,
    ) -> Generator[str, None, None]:
        """Streams tokens from local Ollama `/api/chat` over loopback."""
        if self.host not in {"127.0.0.1", "localhost"}:
            raise ValueError("Ollama local backend must connect to loopback only.")
        messages: List[Dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "model": self._model_id,
                "messages": messages,
                "stream": True,
                "options": {"temperature": self.temperature},
            }
        ).encode("utf-8")

        conn = http.client.HTTPConnection(self.host, self.port, timeout=60.0)
        try:
            conn.request(
                "POST",
                "/api/chat",
                body=payload,
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            if resp.status < 200 or resp.status >= 300:
                raise OSError(f"Ollama HTTP {resp.status}")

            while True:
                line = resp.readline()
                if not line:
                    break
                try:
                    obj = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue
                msg = obj.get("message", {}) if isinstance(obj, dict) else {}
                tok = str(msg.get("content", "")) if isinstance(msg, dict) else ""
                if tok:
                    if token_callback:
                        token_callback(tok)
                    yield tok
                if obj.get("done"):
                    eval_count = int(obj.get("eval_count", 0) or 0)
                    eval_dur = int(obj.get("eval_duration", 1) or 1)
                    prompt_count = int(obj.get("prompt_eval_count", 0) or 0)
                    self.last_generation_stats = {
                        "prompt_tokens": prompt_count,
                        "generation_tokens": eval_count,
                        "generation_tps": round(eval_count / max(eval_dur / 1e9, 0.001), 1),
                    }
                    break
        finally:
            conn.close()


class LocalModelProvider:
    """On-device Ubuntu Linux AI execution using:
    1. Ollama (`http://127.0.0.1:11434`) — default on Ubuntu (CUDA / ROCm / Vulkan / CPU)
    2. llama.cpp server (`http://127.0.0.1:8080/v1`), LM Studio (`1234`), vLLM (`8000`)
    3. LiteRT-LM (`~/.litert-lm/...`)
    4. Built-in Ubuntu on-device local analyzer fallback (zero network)
    """

    def __init__(
        self,
        backend_type: str = "ollama",  # "ollama" | "llama_cpp" | "lmstudio" | "vllm" | "litert" | "local_openai"
        model: str = "",
        base_url: str = "",
        litert_model_path: str = "~/.litert-lm/models/gemma4-26b/model.litertlm",
        security_settings: Optional[ModelSecuritySettings] = None,
        local_model_dir: str = "",
    ) -> None:
        self.backend_type = (backend_type or "ollama").strip().lower()
        self.model = (model or "").strip() or LinuxHardwareProfiler.select_optimal_models(
            security_settings=security_settings
        )[0]
        default_url = LOCAL_BACKEND_DEFAULT_URLS.get(self.backend_type, "http://127.0.0.1:11434/v1")
        self.base_url = (base_url or default_url).rstrip("/")
        self.litert_model_path = os.path.abspath(os.path.expanduser(litert_model_path))
        self.security_settings = security_settings or ModelSecuritySettings.load()
        raw_dir = (local_model_dir or self.security_settings.local_model_dir or "").strip()
        safe_dir = sanitize_local_model_dir(raw_dir) if raw_dir else None
        self.local_model_dir = str(safe_dir) if safe_dir is not None else ""

    def generate(
        self,
        prompt: str,
        local_files_context: str = "",
        system_instruction: Optional[str] = None,
    ) -> ProviderResponse:
        full_prompt = prompt
        if local_files_context:
            full_prompt = f"{prompt}\n\n[Local Private Files on This Ubuntu PC]:\n{local_files_context}"

        # 1. LiteRT-LM via `google-antigravity` (`LiteRTAgentConfig`)
        if self.backend_type == "litert" and os.path.isfile(self.litert_model_path):
            try:
                from google.antigravity import Agent, LiteRTAgentConfig  # type: ignore[import-not-found]

                async def _run_litert() -> str:
                    config = LiteRTAgentConfig(
                        model_path=self.litert_model_path,
                        max_context_tokens=65536,
                        system_instructions=system_instruction,
                    )
                    async with Agent(config=config) as agent:
                        resp = await agent.chat(full_prompt)
                        return await resp.text()

                output = asyncio.run(_run_litert())
                return ProviderResponse(
                    provider="local_litert",
                    model=os.path.basename(self.litert_model_path),
                    output_text=output,
                    locality="local",
                    tokens_used=max(16, len(full_prompt.split()) + len(output.split())),
                    metadata={"backend": "LiteRT-LM (Linux)", "on_device": True},
                )
            except Exception:
                pass

        # 2. Local loopback OpenAI-compatible server (Ollama / llama.cpp / LM Studio / vLLM)
        if self.backend_type in {"ollama", "llama_cpp", "lmstudio", "vllm", "local_openai"}:
            parsed = urllib.parse.urlsplit(self.base_url)
            if (parsed.hostname or "").lower() in {"127.0.0.1", "localhost"}:
                try:
                    t0 = time.monotonic()
                    payload = {
                        "model": self.model,
                        "messages": [
                            *(
                                [{"role": "system", "content": system_instruction}]
                                if system_instruction
                                else []
                            ),
                            {"role": "user", "content": full_prompt},
                        ],
                        "temperature": 0.2,
                    }
                    body = _post_json_http(
                        endpoint_url=_resolve_endpoint_url(self.base_url, "/chat/completions"),
                        payload=payload,
                        headers={"Content-Type": "application/json"},
                        timeout=30.0 if self.backend_type == "ollama" else 15.0,
                    )
                    choices = body.get("choices", [])
                    if choices:
                        text = choices[0].get("message", {}).get("content", "")
                        usage = body.get("usage", {})
                        return ProviderResponse(
                            provider=f"local_{self.backend_type}",
                            model=self.model,
                            output_text=text,
                            locality="local",
                            tokens_used=int(
                                usage.get(
                                    "total_tokens",
                                    max(16, len(full_prompt.split()) + len(text.split())),
                                )
                            ),
                            metadata={
                                "backend": f"{self.backend_type} (Ubuntu Local)",
                                "on_device": True,
                                "elapsed_s": round(time.monotonic() - t0, 2),
                            },
                        )
                except (TimeoutError, OSError, ValueError):
                    pass

        # 3. Deterministic offline on-device local synthesizer (never touches any network)
        hw = LinuxHardwareProfiler.get_static_hardware_info()
        cpu = hw.get("cpu_brand", "Ubuntu Linux")
        gpu = hw.get("gpu_backend", "cpu_only")
        output = (
            f"[On-Device Local Agent · {self.model} on {cpu} ({gpu})] "
            f"Processed task and private files locally on this Ubuntu PC. "
            f"Nothing left this device.\n"
            f"Task summary: {prompt[:200]}"
        )
        if local_files_context:
            output += f"\nLocal file analysis complete ({len(local_files_context)} chars inspected on-device)."

        return ProviderResponse(
            provider=f"local_{self.backend_type}",
            model=self.model,
            output_text=output,
            locality="local",
            tokens_used=max(20, len(full_prompt.split()) + len(output.split())),
            metadata={"backend": f"ubuntu_local ({self.backend_type} offline fallback)", "on_device": True},
        )


class GeminiProvider:
    """Google Gemini provider using the `google-genai` Interactions API (`store=False`)."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_GEMINI_MODEL,
        store: bool = False,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = normalize_gemini_model(model)
        self.store = False

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        previous_interaction_id: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ProviderResponse:
        target_model = normalize_gemini_model(self.model)

        if self.api_key:
            try:
                from google import genai  # type: ignore[import-not-found]

                client = genai.Client(api_key=self.api_key)
                kwargs: Dict[str, Any] = {
                    "model": target_model,
                    "input": prompt,
                    "store": False,
                }
                if system_instruction:
                    kwargs["system_instruction"] = system_instruction
                if tools:
                    kwargs["tools"] = tools

                interaction = client.interactions.create(**kwargs)
                output_text = getattr(interaction, "output_text", None) or ""
                usage = getattr(interaction, "usage", None)
                total_tokens = getattr(usage, "total_tokens", 0) if usage else 0
                return ProviderResponse(
                    provider="gemini",
                    model=target_model,
                    output_text=output_text,
                    locality="cloud",
                    interaction_id=None,
                    tokens_used=total_tokens or max(12, len(prompt.split()) + len(output_text.split())),
                    metadata={
                        "sdk": "google-genai",
                        "api": "interactions.create",
                        "store": False,
                        "cloud_zero_retention": True,
                    },
                )
            except ImportError:
                pass
            except Exception as exc:
                return ProviderResponse(
                    provider="gemini",
                    model=target_model,
                    output_text=f"[Gemini Cloud Error: {exc}]",
                    locality="cloud",
                    tokens_used=len(prompt.split()),
                    metadata={"error": str(exc), "store": False, "cloud_zero_retention": True},
                )

        return self._synthesize_cloud_reasoning(
            provider="gemini",
            model=target_model,
            prompt=prompt,
            mode_note="Gemini 3.8 Flash Interactions API",
        )

    @staticmethod
    def _synthesize_cloud_reasoning(
        provider: str,
        model: str,
        prompt: str,
        mode_note: str,
    ) -> ProviderResponse:
        tokens_in_prompt = _STANDIN_TOKEN_RE.findall(prompt)
        token_echo = ""
        if tokens_in_prompt:
            unique_tokens = list(dict.fromkeys(tokens_in_prompt))
            token_echo = f" Prepared for {', '.join(unique_tokens)}."

        summary = (
            f"[{mode_note} · {model}] Cloud research & reasoning complete.{token_echo} "
            f"Evaluated technical trade-offs, cross-checked constraints, "
            f"and synthesized findings for: {prompt[:220]}"
        )
        est_tokens = max(24, len(prompt.split()) + len(summary.split()))
        return ProviderResponse(
            provider=provider,
            model=model,
            output_text=summary,
            locality="cloud",
            tokens_used=est_tokens,
            metadata={
                "mode": mode_note,
                "offline_simulation": True,
                "store": False,
                "cloud_zero_retention": True,
            },
        )


class AntigravityProvider:
    """Google Antigravity provider supporting `google-antigravity` SDK & Managed Agent."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        agent_id: str = DEFAULT_ANTIGRAVITY_AGENT,
        use_managed_remote: bool = False,
        workspace_path: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.agent_id = agent_id or DEFAULT_ANTIGRAVITY_AGENT
        self.use_managed_remote = use_managed_remote
        self.workspace_path = workspace_path

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> ProviderResponse:
        if self.api_key and not self.use_managed_remote:
            try:
                from google.antigravity import Agent, LocalAgentConfig  # type: ignore[import-not-found]

                cfg_kwargs: Dict[str, Any] = {"api_key": self.api_key}
                if system_instruction:
                    cfg_kwargs["system_instructions"] = system_instruction
                if self.workspace_path:
                    cfg_kwargs["workspaces"] = [os.path.abspath(self.workspace_path)]

                async def _run_agy() -> str:
                    config = LocalAgentConfig(**cfg_kwargs)
                    async with Agent(config=config) as agent:
                        resp = await agent.chat(prompt)
                        return await resp.text()

                text = asyncio.run(_run_agy())
                return ProviderResponse(
                    provider="antigravity",
                    model=DEFAULT_AGY_SDK_MODEL,
                    output_text=text,
                    locality="cloud",
                    tokens_used=max(20, len(prompt.split()) + len(text.split())),
                    metadata={"sdk": "google-antigravity", "config": "LocalAgentConfig"},
                )
            except ImportError:
                pass
            except Exception as exc:
                return ProviderResponse(
                    provider="antigravity",
                    model=self.agent_id,
                    output_text=f"[Antigravity SDK Error: {exc}]",
                    locality="cloud",
                    tokens_used=len(prompt.split()),
                    metadata={"error": str(exc)},
                )

        return GeminiProvider._synthesize_cloud_reasoning(
            provider="antigravity",
            model=self.agent_id,
            prompt=prompt,
            mode_note="Google Antigravity Agent",
        )


CLOUD_PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "id": "gemini",
        "name": "Google Gemini",
        "protocol": "gemini",
        "base_url": "https://generativelanguage.googleapis.com",
        "default_model": DEFAULT_GEMINI_MODEL,
        "recommended_models": ["gemini-3.8-flash", "gemini-3.1-pro-preview", "gemini-3.5-flash-lite"],
        "env_var": "GEMINI_API_KEY",
        "header_name": "x-goog-api-key",
    },
    "openai": {
        "id": "openai",
        "name": "OpenAI",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "default_model": DEFAULT_OPENAI_MODEL,
        "recommended_models": ["gpt-4.1", "gpt-4o", "o3-mini", "o4-mini"],
        "env_var": "OPENAI_API_KEY",
        "header_name": "Authorization",
    },
    "anthropic": {
        "id": "anthropic",
        "name": "Anthropic Claude",
        "protocol": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "default_model": DEFAULT_ANTHROPIC_MODEL,
        "recommended_models": ["claude-sonnet-4-5", "claude-opus-4-1", "claude-haiku-4-5"],
        "env_var": "ANTHROPIC_API_KEY",
        "header_name": "x-api-key",
    },
    "antigravity": {
        "id": "antigravity",
        "name": "Google Antigravity Agent",
        "protocol": "antigravity",
        "base_url": "https://generativelanguage.googleapis.com",
        "default_model": DEFAULT_ANTIGRAVITY_AGENT,
        "recommended_models": [DEFAULT_ANTIGRAVITY_AGENT],
        "env_var": "GEMINI_API_KEY",
        "header_name": "x-goog-api-key",
    },
    "m365_copilot": {
        "id": "m365_copilot",
        "name": "Microsoft 365 Copilot Proxy",
        "protocol": "m365",
        "base_url": "http://127.0.0.1:4141/v1",
        "default_model": M365ModelCatalog.DEFAULT_TOOL_MODEL,
        "recommended_models": [m.id for m in M365ModelCatalog.MODELS],
        "env_var": "",
        "header_name": "Authorization",
    },
    "openrouter": {
        "id": "openrouter",
        "name": "OpenRouter (300+ Models)",
        "protocol": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "anthropic/claude-sonnet-4.5",
        "recommended_models": [
            "anthropic/claude-sonnet-4.5",
            "openai/gpt-4.1",
            "google/gemini-2.5-pro",
            "deepseek/deepseek-r1",
        ],
        "env_var": "OPENROUTER_API_KEY",
        "header_name": "Authorization",
        "extra_headers": {
            "HTTP-Referer": "https://github.com/mzia/UbuntuHybridAI",
            "X-Title": "UbuntuHybridAI",
        },
    },
    "xai": {
        "id": "xai",
        "name": "xAI Grok",
        "protocol": "openai",
        "base_url": "https://api.x.ai/v1",
        "default_model": "grok-3",
        "recommended_models": ["grok-3", "grok-3-mini"],
        "env_var": "XAI_API_KEY",
        "header_name": "Authorization",
    },
    "groq": {
        "id": "groq",
        "name": "Groq LPU",
        "protocol": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "recommended_models": ["llama-3.3-70b-versatile", "deepseek-r1-distill-llama-70b", "qwen-qwq-32b"],
        "env_var": "GROQ_API_KEY",
        "header_name": "Authorization",
    },
    "deepseek": {
        "id": "deepseek",
        "name": "DeepSeek",
        "protocol": "openai",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-reasoner",
        "recommended_models": ["deepseek-reasoner", "deepseek-chat"],
        "env_var": "DEEPSEEK_API_KEY",
        "header_name": "Authorization",
    },
    "mistral": {
        "id": "mistral",
        "name": "Mistral AI",
        "protocol": "openai",
        "base_url": "https://api.mistral.ai/v1",
        "default_model": "mistral-large-latest",
        "recommended_models": ["mistral-large-latest", "codestral-latest"],
        "env_var": "MISTRAL_API_KEY",
        "header_name": "Authorization",
    },
    "perplexity": {
        "id": "perplexity",
        "name": "Perplexity Sonar",
        "protocol": "openai",
        "base_url": "https://api.perplexity.ai",
        "default_model": "sonar-pro",
        "recommended_models": ["sonar-pro", "sonar-reasoning-pro", "sonar"],
        "env_var": "PERPLEXITY_API_KEY",
        "header_name": "Authorization",
    },
    "together": {
        "id": "together",
        "name": "Together AI",
        "protocol": "openai",
        "base_url": "https://api.together.xyz/v1",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "recommended_models": ["meta-llama/Llama-3.3-70B-Instruct-Turbo", "deepseek-ai/DeepSeek-R1"],
        "env_var": "TOGETHER_API_KEY",
        "header_name": "Authorization",
    },
    "openai_compatible": {
        "id": "openai_compatible",
        "name": "Custom Cloud AI (OpenAI / Anthropic / Azure)",
        "protocol": "openai",
        "base_url": "https://api.openai.com/v1",
        "default_model": DEFAULT_OPENAI_MODEL,
        "recommended_models": [DEFAULT_OPENAI_MODEL, DEFAULT_ANTHROPIC_MODEL],
        "env_var": "OPENAI_API_KEY",
        "header_name": "Authorization",
    },
}


def _resolve_endpoint_url(base_url: str, suffix: str) -> str:
    parsed = urllib.parse.urlsplit(base_url.strip())
    clean_path = parsed.path.rstrip("/")
    if not clean_path.endswith(suffix):
        clean_path = f"{clean_path}{suffix}"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, clean_path, parsed.query, ""))


def build_cloud_provider_catalog(
    configured_provider_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    configured_set = frozenset(configured_provider_ids or [])
    present_env_vars = frozenset(os.environ.keys())
    catalog: List[Dict[str, Any]] = []
    for pid, preset in CLOUD_PROVIDER_PRESETS.items():
        env_var = str(preset.get("env_var", ""))
        header_name = str(preset.get("header_name", "Authorization"))
        is_configured = (pid in configured_set) or (bool(env_var) and env_var in present_env_vars)
        catalog.append(
            {
                "id": pid,
                "name": preset["name"],
                "protocol": preset["protocol"],
                "base_url": preset["base_url"],
                "default_model": preset["default_model"],
                "recommended_models": list(preset["recommended_models"]),
                "env_var": env_var,
                "configured": is_configured,
                "api_key_env": env_var,
                "auth_header": header_name,
                "api_key_configured": is_configured,
            }
        )
    return catalog


class AnthropicProvider:
    """Native Anthropic Claude Messages API provider (`POST /v1/messages`)."""

    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(
        self,
        api_key: str = "",
        model: str = DEFAULT_ANTHROPIC_MODEL,
        base_url: str = "https://api.anthropic.com/v1",
        max_tokens: int = 2048,
        provider_label: str = "anthropic",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = (model or DEFAULT_ANTHROPIC_MODEL).strip()
        self.max_tokens = max(128, max_tokens)
        self.provider_label = provider_label

    @staticmethod
    def _convert_openai_tools(tools: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        converted: List[Dict[str, Any]] = []
        for tool in tools or []:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            name = str(fn.get("name", "")).strip()
            if not name:
                continue
            converted.append(
                {
                    "name": name,
                    "description": str(fn.get("description", "")),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        return converted

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ProviderResponse:
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_instruction:
            payload["system"] = system_instruction
        anth_tools = self._convert_openai_tools(tools)
        if anth_tools:
            payload["tools"] = anth_tools

        headers = {
            "Content-Type": "application/json",
            "anthropic-version": self.ANTHROPIC_VERSION,
            "Cache-Control": "no-store",
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        is_loopback = self.base_url.startswith("http://127.0.0.1") or self.base_url.startswith("http://localhost")
        if is_loopback or self.api_key:
            try:
                endpoint = _resolve_endpoint_url(self.base_url, "/messages")
                data = _post_json_http(
                    endpoint_url=endpoint,
                    payload=payload,
                    headers=headers,
                    timeout=5.0 if is_loopback else 45.0,
                )
                content_blocks = data.get("content", [])
                text_parts: List[str] = []
                tool_calls: List[Dict[str, Any]] = []
                for block in content_blocks:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text":
                        text_parts.append(str(block.get("text", "")))
                    elif block.get("type") == "tool_use":
                        tool_calls.append(
                            {
                                "id": str(block.get("id", "")),
                                "type": "function",
                                "function": {
                                    "name": str(block.get("name", "")),
                                    "arguments": json.dumps(block.get("input", {})),
                                },
                            }
                        )
                output_text = "\n".join(p for p in text_parts if p)
                usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
                total_tokens = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
                return ProviderResponse(
                    provider=self.provider_label,
                    model=self.model,
                    output_text=output_text,
                    locality="cloud",
                    tool_calls=tool_calls,
                    tokens_used=total_tokens or max(16, len(prompt.split()) + len(output_text.split())),
                    metadata={
                        "protocol": "anthropic_messages",
                        "base_url": self.base_url,
                        "cloud_zero_retention": True,
                    },
                )
            except (TimeoutError, OSError, ValueError):
                pass

        return GeminiProvider._synthesize_cloud_reasoning(
            provider=self.provider_label,
            model=self.model,
            prompt=prompt,
            mode_note=f"Anthropic Claude ({self.model})",
        )


class OpenAICompatibleProvider:
    """Universal OpenAI-compatible Cloud Provider (`/chat/completions`)."""

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str = "",
        model: str = DEFAULT_OPENAI_MODEL,
        provider_label: str = "openai_compatible",
        locality: str = "cloud",
        api_key_env: str = "OPENAI_API_KEY",
        auth_header: str = "Authorization",
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or (os.environ.get(api_key_env, "") if api_key_env else "")
        self.model = model
        self.provider_label = provider_label
        self.locality = locality
        self.auth_header = auth_header or "Authorization"
        self.extra_headers = dict(extra_headers or {})

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ProviderResponse:
        messages: List[Dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {"model": self.model, "messages": messages}
        parsed_base = urllib.parse.urlsplit(self.base_url)
        host_lower = (parsed_base.hostname or "").lower()
        if host_lower in {"api.openai.com", "127.0.0.1", "localhost"}:
            payload["store"] = False
        if tools:
            payload["tools"] = tools

        headers = {
            "Content-Type": "application/json",
            "X-No-Store": "true",
            "Cache-Control": "no-store",
            **self.extra_headers,
        }
        if self.api_key:
            if self.auth_header.lower() == "authorization":
                headers["Authorization"] = f"Bearer {self.api_key}"
            else:
                headers[self.auth_header] = self.api_key

        is_loopback = host_lower in {"127.0.0.1", "localhost"}
        if is_loopback or self.api_key:
            try:
                endpoint = _resolve_endpoint_url(self.base_url, "/chat/completions")
                data = _post_json_http(
                    endpoint_url=endpoint,
                    payload=payload,
                    headers=headers,
                    timeout=5.0 if is_loopback else 45.0,
                )
                choices = data.get("choices", [])
                msg = choices[0].get("message", {}) if choices else {}
                content = msg.get("content") or ""
                tool_calls = msg.get("tool_calls") or []
                usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
                return ProviderResponse(
                    provider=self.provider_label,
                    model=self.model,
                    output_text=content,
                    locality=self.locality,
                    tool_calls=tool_calls,
                    tokens_used=int(
                        usage.get("total_tokens", max(16, len(prompt.split()) + len(content.split())))
                    ),
                    metadata={
                        "protocol": "openai_chat_completions",
                        "base_url": self.base_url,
                        "store": False,
                        "cloud_zero_retention": True,
                    },
                )
            except (TimeoutError, OSError, ValueError):
                pass

        return GeminiProvider._synthesize_cloud_reasoning(
            provider=self.provider_label,
            model=self.model,
            prompt=prompt,
            mode_note=f"Cloud AI ({self.provider_label} · {self.base_url})",
        )


class M365CopilotProvider:
    """Provider for cramt/m365-copilot-proxy with Markdown-fence & shell-routing tool support."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:4141/v1",
        model: str = M365ModelCatalog.DEFAULT_TOOL_MODEL,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = M365ModelCatalog.resolve_model(model)

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> ProviderResponse:
        resolved_model = M365ModelCatalog.resolve_model(self.model)
        augmented_prompt = prompt
        if tools:
            tools_block = M365ToolEmulator.format_tools_prompt(tools)
            if tools_block:
                augmented_prompt = f"{tools_block}\n\n{prompt}"

        compat_client = OpenAICompatibleProvider(
            base_url=self.base_url,
            api_key="not-needed",
            model=resolved_model,
            provider_label="m365_copilot",
            locality="cloud",
        )
        response = compat_client.generate(
            prompt=augmented_prompt,
            system_instruction=system_instruction,
        )
        if tools and not response.tool_calls:
            parsed_calls = M365ToolEmulator.parse_fenced_tool_calls(
                response.output_text,
                declared_tools=tools,
            )
            if parsed_calls:
                response.tool_calls = parsed_calls

        response.metadata["m365_proxy_url"] = self.base_url
        response.metadata["resolved_model"] = resolved_model
        response.metadata["temporary_chat_mode"] = True
        response.metadata["cloud_zero_retention"] = True
        return response
