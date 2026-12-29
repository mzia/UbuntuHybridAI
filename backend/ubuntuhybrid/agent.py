"""Hybrid Split-Compute Agentic Engine for the UbuntuHybridAI CLI (`ubuntuhybrid` / `uh`).

Autonomous terminal coding & computer agent loop powered by the 4-Station Privacy Gate:
  1. Station 1 (This Ubuntu PC): Workspace-jailed local tools (`list_files`, `read_file`,
     `search_code`, `edit_file`, `write_file`, `run_command`).
  2. Station 2 (Privacy Gate): Every prompt, file excerpt, and tool output is scrubbed
     on-device by `PIIGuardian` before leaving this Ubuntu PC.
  3. Station 3 (Cloud or Local Reasoning): Local Ollama / llama.cpp / LM Studio / vLLM,
     Smart Auto routing, Multi-Cloud Consensus, or ANY cloud provider.
  4. Station 4 (Local Restoration & Audit): Restores `PIIVault` tokens locally and
     emits a SHA-256 Privacy Receipt.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shlex
import subprocess  # nosec B404
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .m365_proxy import M365ToolEmulator
from .model_security import load_model_lockfile
from .orchestrator import ComputeMode, ExecutionReceipt, HybridOrchestrator
from .profiler import LinuxHardwareProfiler
from .providers import LocalModelProvider, ProviderResponse

_IGNORED_DIRS = frozenset(
    {
        ".git", ".build", ".venv", "venv", "__pycache__",
        "node_modules", ".ruff_cache", ".pytest_cache", "dist", "build",
    }
)


def _is_ignored_dir(name: str) -> bool:
    return name in _IGNORED_DIRS or name.endswith(".egg-info") or name.startswith(".aider.")


def _is_ignored_file(name: str) -> bool:
    return name == ".DS_Store" or name.startswith(".aider.")


def _default_sessions_dir() -> str:
    env_dir = os.environ.get("UBUNTUHYBRID_SESSIONS_DIR", "").strip()
    if env_dir:
        return env_dir
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return os.path.join(os.path.expanduser(xdg_data), "ubuntuhybridai", "cli_sessions")
    return os.path.expanduser("~/.local/share/ubuntuhybridai/cli_sessions")


def diagnose_cli_permissions(
    workspace_root: str,
    orchestrator: Optional[HybridOrchestrator] = None,
) -> List[Dict[str, Any]]:
    """Checks Ubuntu filesystem, GPU/NPU device access, Ollama, GTK4 GUI, XDG paths, and security posture."""
    root = os.path.realpath(os.path.abspath(os.path.expanduser(workspace_root)))
    checks: List[Dict[str, Any]] = []

    # 1. Workspace readability
    try:
        with os.scandir(root) as it:
            entry_count = sum(1 for _ in it)
        checks.append(
            {
                "name": "workspace_read",
                "ok": True,
                "detail": f"Readable ({entry_count} top-level entries in {root})",
                "remediation": "",
            }
        )
    except OSError as exc:
        checks.append(
            {
                "name": "workspace_read",
                "ok": False,
                "detail": f"Cannot read workspace {root}: {exc}",
                "remediation": "Verify the --workspace path exists and permissions allow reading.",
            }
        )

    # 2. Workspace writability
    can_write = os.access(root, os.W_OK)
    checks.append(
        {
            "name": "workspace_write",
            "ok": can_write,
            "detail": f"{'Writable' if can_write else 'Read-only'} ({root})",
            "remediation": "" if can_write else "Use --plan for read-only mode or adjust directory permissions.",
        }
    )

    # 3. Linux GPU & NPU hardware acceleration access
    hw = LinuxHardwareProfiler.get_static_hardware_info()
    render_nodes = sorted(Path("/dev/dri").glob("renderD*")) if Path("/dev/dri").is_dir() else []
    render_rw = any(os.access(p, os.R_OK | os.W_OK) for p in render_nodes)
    checks.append(
        {
            "name": "gpu_acceleration",
            "ok": hw["gpu_backend"] != "cpu_only" or render_rw,
            "detail": (
                f"{hw['gpu_name']} (backend={hw['gpu_backend']}, "
                f"vram={hw['gpu_vram_gb']} GB, render_access={render_rw})"
            ),
            "remediation": "" if (render_rw or hw["gpu_backend"] == "cuda") else "Add user to `render` and `video` groups (`sudo usermod -aG render,video $USER`).",
        }
    )

    # 4. NPU accelerator check
    accel_nodes = sorted(Path("/dev/accel").glob("accel*")) if Path("/dev/accel").is_dir() else []
    accel_rw = any(os.access(p, os.R_OK | os.W_OK) for p in accel_nodes)
    checks.append(
        {
            "name": "npu_accelerator",
            "ok": bool(hw["npu_available"]),
            "detail": (
                f"{hw['npu_name']} (access={'rw' if accel_rw else 'restricted'})"
                if hw["npu_available"]
                else "No Linux NPU (/dev/accel) detected"
            ),
            "remediation": (
                ""
                if (not hw["npu_available"] or accel_rw)
                else "Add user to `render` group to access /dev/accel/accel0."
            ),
        }
    )

    # 5. Ollama local inference runtime
    ollama_running, ollama_models = LinuxHardwareProfiler.list_ollama_models()
    checks.append(
        {
            "name": "ollama_runtime",
            "ok": ollama_running and len(ollama_models) > 0,
            "detail": (
                f"Ollama running with {len(ollama_models)} model(s) on 127.0.0.1:11434"
                if ollama_running
                else (
                    "Ollama installed but daemon not running"
                    if hw["ollama_available"]
                    else "Ollama not installed (offline local analyzer fallback & Cloud Hybrid modes still work)"
                )
            ),
            "remediation": (
                ""
                if (ollama_running and ollama_models)
                else (
                    "Pull a local model: `ollama pull gemma3:4b`"
                    if ollama_running
                    else "Install Ollama for fast local LLMs: `curl -fsSL https://ollama.com/install.sh | sh && ollama pull gemma3:4b`"
                )
            ),
        }
    )

    # 6. Native Ubuntu GTK4 / Libadwaita Desktop App runtime
    gtk_ok = False
    gtk_detail = ""
    try:
        import gi  # type: ignore[import-not-found]

        gi.require_version("Gtk", "4.0")
        gi.require_version("Adw", "1")
        from gi.repository import Adw, Gtk  # type: ignore[import-not-found]

        _ = (Gtk, Adw)
        gtk_ok = True
        gtk_detail = "GTK 4 + Libadwaita (PyGObject) available for UbuntuHybridAI Desktop App"
    except Exception as exc:
        gtk_detail = f"GTK4/Libadwaita unavailable: {exc}"
    checks.append(
        {
            "name": "ubuntu_gtk4_gui",
            "ok": gtk_ok,
            "detail": gtk_detail,
            "remediation": "" if gtk_ok else "Install: `sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1`",
        }
    )

    # 7. XDG history storage writability
    orch = orchestrator or HybridOrchestrator()
    hist_dir = orch.history_manager.active_directory
    try:
        probe = hist_dir
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        hist_writable = probe.is_dir() and os.access(probe, os.W_OK)
        checks.append(
            {
                "name": "xdg_history_storage",
                "ok": hist_writable,
                "detail": f"{'Writable' if hist_writable else 'Not writable'} ({hist_dir})",
                "remediation": "" if hist_writable else f"Ensure {hist_dir} is writable.",
            }
        )
    except OSError:
        checks.append(
            {
                "name": "xdg_history_storage",
                "ok": False,
                "detail": f"Cannot access {hist_dir}",
                "remediation": "Check XDG_DATA_HOME permissions.",
            }
        )

    # 8. CLI installation & PATH check
    local_bin = os.path.expanduser("~/.local/bin")
    cli_bin = os.path.join(local_bin, "ubuntuhybrid")
    on_path = local_bin in os.environ.get("PATH", "").split(os.pathsep)
    installed = os.path.isfile(cli_bin) and os.access(cli_bin, os.X_OK)
    checks.append(
        {
            "name": "cli_path_install",
            "ok": installed and on_path,
            "detail": f"installed={installed}, ~/.local/bin in PATH={on_path}",
            "remediation": "" if (installed and on_path) else "Run `./scripts/install_cli.sh` and ensure `~/.local/bin` is in PATH.",
        }
    )

    # 9. Local model supply-chain protection posture
    sec = orch.get_model_security_settings()
    lock_entries = load_model_lockfile(Path(sec.lockfile_path) if sec.lockfile_path else None)
    checks.append(
        {
            "name": "model_supply_chain",
            "ok": not sec.allow_unverified_huggingface,
            "detail": (
                f"BYPASS ENABLED (policy={sec.policy.value}, {len(lock_entries)} pinned)"
                if sec.allow_unverified_huggingface
                else f"Strict protection ACTIVE (policy={sec.policy.value}, trust_remote_code=False, {len(lock_entries)} SHA-256 pinned)"
            ),
            "remediation": "" if not sec.allow_unverified_huggingface else "Run `ubuntuhybrid security revoke-hf` to restore strict protection.",
        }
    )

    # 10. Cloud AI provider readiness
    ready_providers = [p["id"] for p in orch.list_cloud_providers() if p.get("configured")]
    checks.append(
        {
            "name": "cloud_providers_ready",
            "ok": len(ready_providers) > 0,
            "detail": (
                f"{len(ready_providers)} cloud provider(s) ready: {', '.join(ready_providers)}"
                if ready_providers
                else "0 cloud API keys set in environment (Local & offline modes still work)"
            ),
            "remediation": "" if ready_providers else "Export GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY — or use `/key <provider> <value>`.",
        }
    )
    return checks


@dataclass
class AgentToolCall:
    tool_name: str
    arguments: Dict[str, Any]
    output: str
    approved: bool = True
    duration_ms: int = 0
    pii_scrubbed_before_cloud: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentTurnRecord:
    step: int
    mode_used: str
    provider_used: str
    model_used: str
    assistant_text: str
    tool_calls: List[AgentToolCall] = field(default_factory=list)
    outbound_sanitized_sha256: str = ""
    pii_flagged_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "mode_used": self.mode_used,
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "assistant_text": self.assistant_text,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "outbound_sanitized_sha256": self.outbound_sanitized_sha256,
            "pii_flagged_count": self.pii_flagged_count,
        }


@dataclass
class AgentRunResult:
    goal: str
    workspace: str
    final_output: str
    steps: List[AgentTurnRecord]
    receipt: ExecutionReceipt
    plan_mode: bool = False
    total_tool_calls: int = 0
    total_duration_ms: int = 0
    conversation_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "goal": self.goal,
            "workspace": self.workspace,
            "final_output": self.final_output,
            "plan_mode": self.plan_mode,
            "total_tool_calls": self.total_tool_calls,
            "total_duration_ms": self.total_duration_ms,
            "steps": [s.to_dict() for s in self.steps],
            "receipt": asdict(self.receipt),
        }


class CLISessionStore:
    """Local-only XDG CLI conversation store (`~/.local/share/ubuntuhybridai/cli_sessions`)."""

    def __init__(self, sessions_dir: Optional[Path] = None) -> None:
        raw_dir = str(sessions_dir) if sessions_dir is not None else _default_sessions_dir()
        self.sessions_dir = Path(os.path.realpath(os.path.abspath(os.path.expanduser(raw_dir))))

    @staticmethod
    def new_conversation_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def validate_conversation_id(raw_id: str) -> str:
        cleaned = (raw_id or "").strip()
        if not cleaned:
            raise ValueError("Conversation ID must not be empty.")
        try:
            parsed = uuid.UUID(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid conversation ID '{cleaned}' (expected UUID format).") from exc
        return str(parsed)

    def _find_session_file(self, conversation_id: str) -> Optional[Path]:
        canonical = self.validate_conversation_id(conversation_id)
        try:
            if not self.sessions_dir.is_dir():
                return None
            for entry in self.sessions_dir.iterdir():
                if entry.is_file() and entry.suffix == ".json" and entry.stem == canonical:
                    return entry
        except OSError:
            return None
        return None

    def load_session(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        session_file = self._find_session_file(conversation_id)
        if session_file is None:
            return None
        try:
            data = json.loads(session_file.read_text(encoding="utf-8"))
            return data if (isinstance(data, dict) and data.get("conversation_id")) else None
        except Exception:
            return None

    def save_session(
        self,
        conversation_id: str,
        workspace: str,
        mode: str,
        cloud_provider: str,
        local_backend: str,
        turns: List[Dict[str, str]],
        created_at: Optional[str] = None,
    ) -> bool:
        canonical = self.validate_conversation_id(conversation_id)
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "conversation_id": canonical,
            "workspace": workspace,
            "mode": mode,
            "cloud_provider": cloud_provider,
            "local_backend": local_backend,
            "created_at": created_at or now_iso,
            "updated_at": now_iso,
            "turns": turns[-50:],
        }
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            target_path = self.sessions_dir / f"{canonical}.json"
            target_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            try:
                os.chmod(target_path, 0o600)
            except OSError:
                pass
            return True
        except OSError:
            return False

    def list_sessions(self, limit: int = 20) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        try:
            if not self.sessions_dir.is_dir():
                return rows
            for entry in self.sessions_dir.iterdir():
                if not entry.is_file() or entry.suffix != ".json":
                    continue
                try:
                    data = json.loads(entry.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(data, dict) or not data.get("conversation_id"):
                    continue
                turns = data.get("turns") if isinstance(data.get("turns"), list) else []
                first_goal = str(turns[0].get("goal", "")) if turns and isinstance(turns[0], dict) else ""
                rows.append(
                    {
                        "conversation_id": str(data["conversation_id"]),
                        "workspace": str(data.get("workspace", "")),
                        "mode": str(data.get("mode", "auto")),
                        "cloud_provider": str(data.get("cloud_provider", "")),
                        "local_backend": str(data.get("local_backend", "")),
                        "created_at": str(data.get("created_at", "")),
                        "updated_at": str(data.get("updated_at", "")),
                        "turn_count": len(turns),
                        "preview": first_goal[:90],
                    }
                )
        except OSError:
            return []
        rows.sort(key=lambda r: r.get("updated_at", ""), reverse=True)
        return rows[: max(1, limit)]

    def find_latest_session(self, workspace: Optional[str] = None) -> Optional[Dict[str, Any]]:
        sessions = self.list_sessions(limit=50)
        if not sessions:
            return None
        if workspace:
            norm_ws = os.path.realpath(os.path.abspath(os.path.expanduser(workspace)))
            for row in sessions:
                if row.get("workspace") == norm_ws:
                    loaded = self.load_session(row["conversation_id"])
                    if loaded is not None:
                        return loaded
        return self.load_session(sessions[0]["conversation_id"])


class WorkspaceToolbox:
    """Workspace-jailed local tool runner enforcing canonical path containment (prevents CWE-22)."""

    MUTATING_TOOLS = frozenset({"write_file", "edit_file", "run_command"})

    def __init__(
        self,
        workspace_root: str,
        plan_mode: bool = False,
        auto_approve: bool = False,
        approval_callback: Optional[Callable[[str, Dict[str, Any], str], Any]] = None,
    ) -> None:
        self.workspace_root = os.path.realpath(os.path.abspath(os.path.expanduser(workspace_root)))
        self.plan_mode = plan_mode
        self.auto_approve = auto_approve
        self.allow_all_edits = False
        self.allow_all_commands = False
        self.approval_callback = approval_callback

    @staticmethod
    def tool_schemas() -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and directories inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative directory path (default '.')"},
                            "max_depth": {"type": "integer", "description": "Maximum depth (1-4, default 2)"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read lines from a UTF-8 text file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative path to the file"},
                            "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                            "end_line": {"type": "integer", "description": "1-based end line (default 200)"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_code",
                    "description": "Search workspace source files for a text or regex pattern.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query or regex"},
                            "path": {"type": "string", "description": "Optional relative subdirectory"},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path"},
                            "content": {"type": "string", "description": "Full UTF-8 file content"},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace an exact text block in a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative file path"},
                            "old": {"type": "string", "description": "Exact existing text to replace"},
                            "new": {"type": "string", "description": "Replacement text"},
                        },
                        "required": ["path", "old", "new"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Execute a non-shell command inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string", "description": "Command and arguments"}},
                        "required": ["command"],
                    },
                },
            },
        ]

    def resolve_safe_path(self, rel_path: str) -> Path:
        cleaned = (rel_path or ".").strip()
        if "\x00" in cleaned:
            raise ValueError("Invalid null byte in path")
        if os.path.isabs(cleaned):
            candidate = os.path.realpath(cleaned)
        else:
            candidate = os.path.realpath(os.path.join(self.workspace_root, cleaned))
        if os.path.commonpath([self.workspace_root, candidate]) != self.workspace_root:
            raise ValueError(f"Security policy: path '{rel_path}' escapes workspace root.")
        return Path(candidate)

    def _request_approval(self, tool_name: str, args: Dict[str, Any], preview: str) -> bool:
        if self.plan_mode:
            return False
        if self.auto_approve:
            return True
        if tool_name in {"write_file", "edit_file"} and self.allow_all_edits:
            return True
        if tool_name == "run_command" and self.allow_all_commands:
            return True
        if self.approval_callback is not None:
            decision = self.approval_callback(tool_name, args, preview)
            if decision == "always":
                if tool_name in {"write_file", "edit_file"}:
                    self.allow_all_edits = True
                elif tool_name == "run_command":
                    self.allow_all_commands = True
                return True
            return bool(decision)
        return False

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[str, bool]:
        name = tool_name.strip().lower()
        if name in {"bash", "shell", "run", "sh", "zsh"}:
            name = "run_command"
        if name == "list_files":
            return self._tool_list_files(arguments), True
        if name == "read_file":
            return self._tool_read_file(arguments), True
        if name == "search_code":
            return self._tool_search_code(arguments), True
        if name == "write_file":
            return self._tool_write_file(arguments)
        if name == "edit_file":
            return self._tool_edit_file(arguments)
        if name == "run_command":
            return self._tool_run_command(arguments)
        return f"[Unknown tool: {tool_name}]", False

    def _tool_list_files(self, args: Dict[str, Any]) -> str:
        rel = str(args.get("path", ".")).strip() or "."
        max_depth = max(1, min(4, int(args.get("max_depth", 1))))
        try:
            target = self.resolve_safe_path(rel)
            if not target.exists():
                return f"Path not found: {rel}"
            if target.is_file():
                return str(target.relative_to(self.workspace_root))
            entries: List[str] = []
            base_depth = len(target.parts)
            for root, dirs, files in os.walk(target):
                visible_dirs = sorted(d for d in dirs if not _is_ignored_dir(d))
                cur_depth = len(Path(root).parts) - base_depth
                rel_root = os.path.relpath(root, self.workspace_root)
                for dname in visible_dirs:
                    rel_dir = dname if rel_root == "." else os.path.join(rel_root, dname)
                    entries.append(f"{rel_dir}/")
                for fname in sorted(files):
                    if _is_ignored_file(fname):
                        continue
                    rel_file = fname if rel_root == "." else os.path.join(rel_root, fname)
                    entries.append(rel_file)
                    if len(entries) >= 250:
                        entries.append("... (truncated at 250 entries)")
                        break
                if len(entries) >= 250:
                    break
                if cur_depth + 1 >= max_depth:
                    dirs.clear()
                else:
                    dirs[:] = visible_dirs
            return "\n".join(entries) if entries else "(empty directory)"
        except Exception as exc:
            return f"list_files error: {exc}"

    def _tool_read_file(self, args: Dict[str, Any]) -> str:
        rel = str(args.get("path", "")).strip()
        if not rel:
            return "read_file error: 'path' is required"
        start_line = max(1, int(args.get("start_line", 1)))
        end_line = max(start_line, min(start_line + 250, int(args.get("end_line", start_line + 199))))
        try:
            target = self.resolve_safe_path(rel)
            if not target.is_file():
                return f"File not found: {rel}"
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            selected = lines[start_line - 1 : end_line]
            numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start_line)]
            return f"[{rel} lines {start_line}-{min(end_line, len(lines))} of {len(lines)}]\n" + "\n".join(numbered)
        except Exception as exc:
            return f"read_file error: {exc}"

    def _tool_search_code(self, args: Dict[str, Any]) -> str:
        query = str(args.get("query", "")).strip()
        if not query:
            return "search_code error: 'query' is required"
        rel = str(args.get("path", "."))
        try:
            target = self.resolve_safe_path(rel)
            try:
                pattern = re.compile(query, re.IGNORECASE)
            except re.error:
                pattern = re.compile(re.escape(query), re.IGNORECASE)
            hits: List[str] = []
            for root, dirs, files in os.walk(target):
                dirs[:] = sorted(d for d in dirs if not _is_ignored_dir(d))
                for fname in sorted(files):
                    if _is_ignored_file(fname):
                        continue
                    fpath = Path(root) / fname
                    try:
                        if fpath.stat().st_size > 512_000:
                            continue
                        text = fpath.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    rel_file = os.path.relpath(fpath, self.workspace_root)
                    for lineno, line in enumerate(text.splitlines(), start=1):
                        if pattern.search(line):
                            hits.append(f"{rel_file}:{lineno}: {line.strip()[:160]}")
                            if len(hits) >= 40:
                                hits.append("... (truncated at 40 matches)")
                                return "\n".join(hits)
            return "\n".join(hits) if hits else f"No matches found for '{query}'."
        except Exception as exc:
            return f"search_code error: {exc}"

    def _tool_write_file(self, args: Dict[str, Any]) -> Tuple[str, bool]:
        rel = str(args.get("path", "")).strip()
        content = str(args.get("content", ""))
        if not rel:
            return "write_file error: 'path' is required", False
        try:
            target = self.resolve_safe_path(rel)
        except ValueError as exc:
            return str(exc), False
        if not self._request_approval("write_file", args, f"Write {len(content)} bytes to {rel}"):
            reason = "Plan Mode (read-only)" if self.plan_mode else "denied by user"
            return f"[Blocked write_file on {rel}: {reason}]", False
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} characters to {rel}.", True
        except OSError as exc:
            return f"write_file error: {exc}", False

    def _tool_edit_file(self, args: Dict[str, Any]) -> Tuple[str, bool]:
        rel = str(args.get("path", "")).strip()
        old_text = str(args.get("old", ""))
        new_text = str(args.get("new", ""))
        if not rel or not old_text:
            return "edit_file error: 'path' and 'old' are required", False
        try:
            target = self.resolve_safe_path(rel)
            if not target.is_file():
                return f"File not found: {rel}", False
            original = target.read_text(encoding="utf-8")
            if old_text not in original:
                return f"edit_file error: target snippet not found in {rel}", False
            updated = original.replace(old_text, new_text, 1)
            diff_preview = "".join(
                difflib.unified_diff(
                    original.splitlines(keepends=True),
                    updated.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            if not self._request_approval("edit_file", args, diff_preview[:1200]):
                reason = "Plan Mode (read-only)" if self.plan_mode else "denied by user"
                return f"[Blocked edit_file on {rel}: {reason}]", False
            target.write_text(updated, encoding="utf-8")
            return f"Applied edit to {rel}:\n{diff_preview[:800]}", True
        except Exception as exc:
            return f"edit_file error: {exc}", False

    def _tool_run_command(self, args: Dict[str, Any]) -> Tuple[str, bool]:
        command = str(args.get("command", "")).strip()
        if not command:
            return "run_command error: 'command' is required", False
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            return f"run_command parse error: {exc}", False
        if not argv:
            return "run_command error: empty command", False
        if not self._request_approval("run_command", args, f"Execute in {self.workspace_root}: {' '.join(argv)}"):
            reason = "Plan Mode (read-only)" if self.plan_mode else "denied by user"
            return f"[Blocked run_command '{command}': {reason}]", False
        try:
            completed = subprocess.run(  # nosec B603
                argv,
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=30.0,
                check=False,
            )
            stdout = (completed.stdout or "").strip()
            stderr = (completed.stderr or "").strip()
            combined = f"exit_code={completed.returncode}"
            if stdout:
                combined += f"\nSTDOUT:\n{stdout[:4000]}"
            if stderr:
                combined += f"\nSTDERR:\n{stderr[:2000]}"
            return combined, True
        except Exception as exc:
            return f"run_command error: {exc}", False


class HybridCLIAgent:
    """Autonomous Hybrid CLI Agent with 4-Station Privacy Gate for Ubuntu Linux."""

    AGENT_SYSTEM_PROMPT = (
        "You are UbuntuHybridAI CLI Agent — a privacy-first hybrid coding and computer agent on Ubuntu Linux. "
        "You operate inside the user's local workspace using tools (`list_files`, `read_file`, "
        "`search_code`, `edit_file`, `write_file`, `run_command`). "
        "All sensitive data in prompts and tool outputs has been masked into stand-in tokens "
        "like `[PERSON_1]`, `[EMAIL_1]`, `[SECRET_1]` by the on-device Privacy Gate. "
        "Preserve those stand-in tokens verbatim so this Ubuntu PC can restore real values locally."
    )

    _DIRECT_LIST_FILES_RE = re.compile(
        r"^(?:ls(?:\s+-[a-zA-Z]+)*|dir|"
        r"(?:please\s+)?(?:can\s+you\s+)?(?:list|show)\s+(?:all\s+)?(?:the\s+)?(?:files|folders|directories|contents)"
        r"(?:\s+(?:in|of|under|inside)\s+(?:this|the\s+current|current|my|workspace)?\s*(?:dir|directory|folder|workspace))?)"
        r"(?:\s+(?:in|of|under|inside)\s+(?P<target>[./~A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)*))?"
        r"[\s?.!]*$",
        re.IGNORECASE,
    )
    _DIRECT_LS_TARGET_RE = re.compile(
        r"^ls(?:\s+-[a-zA-Z]+)*\s+(?P<target>[./~A-Za-z0-9_-]+(?:/[A-Za-z0-9_.-]+)*)\s*$",
        re.IGNORECASE,
    )

    def __init__(
        self,
        orchestrator: HybridOrchestrator,
        workspace_root: str = ".",
        max_steps: int = 6,
        plan_mode: bool = False,
        auto_approve: bool = False,
        approve_cloud_dispatch: bool = False,
        approval_callback: Optional[Callable[[str, Dict[str, Any], str], Any]] = None,
        cloud_approval_callback: Optional[Callable[[str, int, List[str]], Optional[str]]] = None,
        event_callback: Optional[Callable[[str, str], None]] = None,
        conversation_id: Optional[str] = None,
        session_store: Optional[CLISessionStore] = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.workspace_root = os.path.realpath(os.path.abspath(os.path.expanduser(workspace_root)))
        self.max_steps = max(1, min(12, max_steps))
        self.approve_cloud_dispatch = approve_cloud_dispatch
        self.cloud_approval_callback = cloud_approval_callback
        self.event_callback = event_callback
        self.toolbox = WorkspaceToolbox(
            workspace_root=self.workspace_root,
            plan_mode=plan_mode,
            auto_approve=auto_approve,
            approval_callback=approval_callback,
        )
        self.session_store = session_store or CLISessionStore()
        self._created_at: Optional[str] = None
        self._turn_history: List[Dict[str, str]] = []
        self._conversation_turns: List[str] = []
        self.resumed_turn_count: int = 0

        if conversation_id:
            self.conversation_id = CLISessionStore.validate_conversation_id(conversation_id)
            existing = self.session_store.load_session(self.conversation_id)
            if existing is not None:
                self._created_at = str(existing.get("created_at") or "") or None
                saved_turns = existing.get("turns") if isinstance(existing.get("turns"), list) else []
                for item in saved_turns:
                    if isinstance(item, dict) and item.get("goal"):
                        g = str(item.get("goal", ""))
                        a = str(item.get("final_output", ""))
                        ts = str(item.get("timestamp", ""))
                        self._turn_history.append({"goal": g, "final_output": a, "timestamp": ts})
                        self._conversation_turns.append(f"USER: {g}\nASSISTANT: {a[:600]}")
                self.resumed_turn_count = len(self._turn_history)
        else:
            self.conversation_id = CLISessionStore.new_conversation_id()

    def _emit(self, stage: str, message: str) -> None:
        if self.event_callback is not None:
            self.event_callback(stage, message)

    def _record_and_persist_turn(self, goal: str, final_answer: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        if not self._created_at:
            self._created_at = now_iso
        self._turn_history.append({"goal": goal, "final_output": final_answer[:4000], "timestamp": now_iso})
        self._conversation_turns.append(f"USER: {goal}\nASSISTANT: {final_answer[:600]}")
        self.session_store.save_session(
            conversation_id=self.conversation_id,
            workspace=self.workspace_root,
            mode=self.orchestrator.config.compute_mode.value,
            cloud_provider=self.orchestrator.config.cloud_provider,
            local_backend=self.orchestrator.config.local_backend,
            turns=self._turn_history,
            created_at=self._created_at,
        )

    def reset_memory(self) -> None:
        self._turn_history.clear()
        self._conversation_turns.clear()
        self.resumed_turn_count = 0
        self._created_at = None
        self.conversation_id = CLISessionStore.new_conversation_id()
        self.orchestrator.guardian.vault.clear()

    def _gather_workspace_overview(self) -> str:
        files_listing, _ = self.toolbox.execute("list_files", {"path": ".", "max_depth": 2})
        return f"Workspace root: {os.path.basename(self.workspace_root)}\nFiles:\n{files_listing[:2000]}"

    def _build_local_system_instruction(self, tools: List[Dict[str, Any]]) -> str:
        tools_prompt = M365ToolEmulator.format_tools_prompt(tools)
        return f"{self.AGENT_SYSTEM_PROMPT}\n\n{tools_prompt}" if tools_prompt else self.AGENT_SYSTEM_PROMPT

    @classmethod
    def _try_direct_workspace_tool(cls, goal: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        stripped = goal.strip()
        if not stripped or len(stripped) > 160:
            return None
        ls_match = cls._DIRECT_LS_TARGET_RE.match(stripped)
        if ls_match:
            target = ls_match.group("target").strip().rstrip("/") or "."
            return "list_files", {"path": target, "max_depth": 1}
        m = cls._DIRECT_LIST_FILES_RE.match(stripped)
        if not m:
            return None
        target = (m.group("target") or ".").strip().rstrip("/") or "."
        recursive = bool(re.search(r"\b(?:all|recursiv\w*|tree)\b", stripped, re.IGNORECASE))
        return "list_files", {"path": target, "max_depth": 2 if recursive else 1}

    def _call_reasoning_model(
        self,
        active_mode: ComputeMode,
        cloud_provider: str,
        prompt_text: str,
        tools: List[Dict[str, Any]],
        effective_local_model: str,
    ) -> Tuple[ProviderResponse, str, int, List[str], bool]:
        local_system_instruction = self._build_local_system_instruction(tools)
        sec_settings = self.orchestrator.get_model_security_settings()

        if active_mode == ComputeMode.LOCAL:
            self._emit("station1", f"Running 100% locally on this Ubuntu PC ({effective_local_model or 'auto'})")
            local_provider = LocalModelProvider(
                backend_type=self.orchestrator.config.local_backend,
                model=effective_local_model,
                base_url=self.orchestrator.config.local_base_url,
                litert_model_path=self.orchestrator.config.litert_model_path,
                security_settings=sec_settings,
                local_model_dir=self.orchestrator.config.local_model_dir,
            )
            resp = local_provider.generate(prompt=prompt_text, system_instruction=local_system_instruction)
            return resp, "local_only_no_outbound_payload", 0, [], True

        redaction = self.orchestrator.guardian.redact(prompt_text)
        outbound = redaction.sanitized_text

        if redaction.forced_local:
            self._emit("station2", f"Privacy Gate blocked cloud ({redaction.pii_count} item(s)) — forcing local execution")
            local_provider = LocalModelProvider(
                backend_type=self.orchestrator.config.local_backend,
                model=effective_local_model,
                base_url=self.orchestrator.config.local_base_url,
                litert_model_path=self.orchestrator.config.litert_model_path,
                security_settings=sec_settings,
                local_model_dir=self.orchestrator.config.local_model_dir,
            )
            resp = local_provider.generate(prompt=prompt_text, system_instruction=local_system_instruction)
            return resp, "local_only_no_outbound_payload", redaction.pii_count, redaction.categories, True

        if self.approve_cloud_dispatch and self.cloud_approval_callback is not None:
            approved = self.cloud_approval_callback(outbound, redaction.pii_count, redaction.categories)
            if approved is None:
                self._emit("station2", "Cloud dispatch declined — executing step 100% locally")
                local_provider = LocalModelProvider(
                    backend_type=self.orchestrator.config.local_backend,
                    model=effective_local_model,
                    base_url=self.orchestrator.config.local_base_url,
                    litert_model_path=self.orchestrator.config.litert_model_path,
                    security_settings=sec_settings,
                    local_model_dir=self.orchestrator.config.local_model_dir,
                )
                resp = local_provider.generate(prompt=prompt_text, system_instruction=local_system_instruction)
                return resp, "local_only_no_outbound_payload", redaction.pii_count, redaction.categories, True
            outbound = approved

        self._emit("station2", f"Privacy Gate scrubbed {redaction.pii_count} sensitive item(s) before calling {cloud_provider}")
        outbound_sha = hashlib.sha256(outbound.encode("utf-8")).hexdigest()

        if cloud_provider.lower().strip() == "consensus":
            res = self.orchestrator.run_task(
                prompt=prompt_text,
                mode=ComputeMode.HYBRID,
                cloud_provider="consensus",
                approved_sanitized_prompt=outbound,
                save_to_history=False,
            )
            resp = ProviderResponse(
                provider="Multi-Cloud Consensus Arena",
                model=res.receipt.cloud_models_used,
                output_text=res.final_output,
                locality="cloud",
                tokens_used=res.telemetry.tokens_processed,
            )
            return resp, outbound_sha, redaction.pii_count, redaction.categories, False

        self._emit("station3", f"Dispatching sanitized reasoning to {cloud_provider} (store=false)")
        resp = self.orchestrator._invoke_cloud_provider(
            provider_name=cloud_provider,
            sanitized_prompt=outbound,
            tools=tools,
        )
        return resp, outbound_sha, redaction.pii_count, redaction.categories, False

    @staticmethod
    def _extract_tool_calls(
        resp: ProviderResponse,
        declared_tools: List[Dict[str, Any]],
    ) -> List[Tuple[str, Dict[str, Any]]]:
        parsed: List[Tuple[str, Dict[str, Any]]] = []
        raw_calls = list(resp.tool_calls or [])
        if not raw_calls and resp.output_text:
            raw_calls = M365ToolEmulator.parse_fenced_tool_calls(resp.output_text, declared_tools=declared_tools)
        for tc in raw_calls:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = str(fn.get("name", "")).strip()
            if not name:
                continue
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args_dict = json.loads(raw_args)
                    if not isinstance(args_dict, dict):
                        args_dict = {}
                except ValueError:
                    args_dict = {}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
            parsed.append((name, args_dict))
        return parsed

    def run(
        self,
        goal: str,
        mode: Optional[ComputeMode] = None,
        cloud_provider: Optional[str] = None,
        attached_files: Optional[List[str]] = None,
    ) -> AgentRunResult:
        t0 = time.monotonic()

        direct_call = None if attached_files else self._try_direct_workspace_tool(goal)
        if direct_call is not None:
            tool_name, tool_args = direct_call
            self._emit("station1", "Executing grounded local workspace tool directly on this Ubuntu PC")
            t_tool = time.monotonic()
            tool_out, was_approved = self.toolbox.execute(tool_name, tool_args)
            tool_ms = max(1, int((time.monotonic() - t_tool) * 1000))
            target_label = str(tool_args.get("path", "."))
            final_answer = (
                tool_out
                if tool_out.startswith(("list_files error:", "Path not found:"))
                else f"**Workspace directory (`{target_label}`):**\n\n```\n{tool_out}\n```"
            )
            step_record = AgentTurnRecord(
                step=1,
                mode_used=ComputeMode.LOCAL.value,
                provider_used="Local Workspace Toolbox",
                model_used="station1-grounded-tool",
                assistant_text=final_answer,
                tool_calls=[
                    AgentToolCall(
                        tool_name=tool_name,
                        arguments=tool_args,
                        output=tool_out[:4000],
                        approved=was_approved,
                        duration_ms=tool_ms,
                    )
                ],
                outbound_sanitized_sha256="local_only_no_outbound_payload",
                pii_flagged_count=0,
            )
            self._record_and_persist_turn(goal, final_answer)
            receipt = ExecutionReceipt(
                mode_executed=ComputeMode.LOCAL.value,
                local_model_used="station1-grounded-tool (on this Ubuntu PC)",
                local_agent_location="on this Ubuntu PC",
                cloud_models_used="not used",
                pii_flagged_count=0,
                pii_restored_count=0,
                pii_categories=[],
                nothing_left_device=True,
                cloud_zero_retention=True,
                outbound_payload_sha256="local_only_no_outbound_payload",
            )
            return AgentRunResult(
                goal=goal,
                workspace=self.workspace_root,
                final_output=final_answer,
                steps=[step_record],
                receipt=receipt,
                plan_mode=self.toolbox.plan_mode,
                total_tool_calls=1,
                total_duration_ms=max(1, int((time.monotonic() - t0) * 1000)),
                conversation_id=self.conversation_id,
            )

        requested_mode = mode or self.orchestrator.config.compute_mode
        active_mode = (
            self.orchestrator._resolve_smart_auto_mode(goal)
            if requested_mode == ComputeMode.AUTO
            else requested_mode
        )
        active_provider = cloud_provider or self.orchestrator.config.cloud_provider
        effective_local_model, guardrail_active, guardrail_reason = (
            self.orchestrator._apply_thermal_memory_guard(self.orchestrator.config.local_model)
        )
        if guardrail_active:
            self._emit("guardrail", guardrail_reason)

        tools = WorkspaceToolbox.tool_schemas()
        scratchpad: List[str] = [self._gather_workspace_overview()]
        if self._conversation_turns:
            scratchpad.append("Prior conversation:\n" + "\n".join(self._conversation_turns[-4:]))
        attached_snippets = [
            self.toolbox.execute("read_file", {"path": p, "start_line": 1, "end_line": 200})[0]
            for p in (attached_files or [])
        ]
        if attached_snippets:
            combined_attached = "\n\n".join(attached_snippets)
            if len(combined_attached) > 1200:
                chunks = self.orchestrator.rag.retrieve(query=goal, top_k=4, inline_context=combined_attached)
                scratchpad.append(
                    "Relevant local file excerpts (On-Device BM25 RAG):\n"
                    + self.orchestrator.rag.format_retrieved_context(chunks)
                )
            else:
                scratchpad.append("Attached local files:\n" + combined_attached)
        scratchpad.append(f"User Goal:\n{goal}")

        steps: List[AgentTurnRecord] = []
        total_pii_flagged = 0
        total_pii_restored = 0
        all_categories: List[str] = []
        total_tool_calls = 0
        last_outbound_sha = "local_only_no_outbound_payload"
        nothing_left_device = True
        last_cloud_used = "not used"
        last_local_model = effective_local_model or "ubuntu-local"
        final_answer = ""

        for step_idx in range(1, self.max_steps + 1):
            turn_prompt = "\n\n".join(scratchpad)
            resp, outbound_sha, pii_count, pii_cats, stayed_local = self._call_reasoning_model(
                active_mode=active_mode,
                cloud_provider=active_provider,
                prompt_text=turn_prompt,
                tools=tools,
                effective_local_model=effective_local_model,
            )

            total_pii_flagged += pii_count
            for c in pii_cats:
                if c not in all_categories:
                    all_categories.append(c)
            if not stayed_local:
                nothing_left_device = False
                last_outbound_sha = outbound_sha
                last_cloud_used = f"{resp.provider} ({resp.model})"
            else:
                last_local_model = resp.model

            restored_text, restored_n = self.orchestrator.guardian.restore(resp.output_text)
            total_pii_restored += restored_n

            extracted_calls = self._extract_tool_calls(resp, tools)
            step_tool_records: List[AgentToolCall] = []

            if extracted_calls:
                for tool_name, raw_args in extracted_calls:
                    restored_args: Dict[str, Any] = {}
                    for k, v in raw_args.items():
                        if isinstance(v, str):
                            rv, rn = self.orchestrator.guardian.restore(v)
                            total_pii_restored += rn
                            restored_args[k] = rv
                        else:
                            restored_args[k] = v

                    self._emit("tool", f"Executing local tool `{tool_name}`")
                    t_tool = time.monotonic()
                    tool_out, was_approved = self.toolbox.execute(tool_name, restored_args)
                    tool_ms = max(1, int((time.monotonic() - t_tool) * 1000))
                    total_tool_calls += 1

                    scrubbed_count = 0
                    if active_mode != ComputeMode.LOCAL:
                        tool_redaction = self.orchestrator.guardian.redact(tool_out)
                        scrubbed_count = tool_redaction.pii_count
                        total_pii_flagged += scrubbed_count
                        for c in tool_redaction.categories:
                            if c not in all_categories:
                                all_categories.append(c)
                        scratchpad_out = tool_redaction.sanitized_text
                    else:
                        scratchpad_out = tool_out

                    step_tool_records.append(
                        AgentToolCall(
                            tool_name=tool_name,
                            arguments=restored_args,
                            output=tool_out[:1200],
                            approved=was_approved,
                            duration_ms=tool_ms,
                            pii_scrubbed_before_cloud=scrubbed_count,
                        )
                    )
                    scratchpad.append(f"Tool `{tool_name}` result:\n{scratchpad_out[:3000]}")

                steps.append(
                    AgentTurnRecord(
                        step=step_idx,
                        mode_used=active_mode.value,
                        provider_used=resp.provider,
                        model_used=resp.model,
                        assistant_text=restored_text,
                        tool_calls=step_tool_records,
                        outbound_sanitized_sha256=outbound_sha,
                        pii_flagged_count=pii_count,
                    )
                )
                continue

            final_answer = restored_text
            steps.append(
                AgentTurnRecord(
                    step=step_idx,
                    mode_used=active_mode.value,
                    provider_used=resp.provider,
                    model_used=resp.model,
                    assistant_text=restored_text,
                    tool_calls=[],
                    outbound_sanitized_sha256=outbound_sha,
                    pii_flagged_count=pii_count,
                )
            )
            break

        if not final_answer and steps:
            final_answer = steps[-1].assistant_text

        self._record_and_persist_turn(goal, final_answer)
        receipt = ExecutionReceipt(
            mode_executed=active_mode.value,
            local_model_used=f"{last_local_model} (on this Ubuntu PC)",
            local_agent_location="on this Ubuntu PC",
            cloud_models_used=last_cloud_used,
            pii_flagged_count=total_pii_flagged,
            pii_restored_count=total_pii_restored,
            pii_categories=all_categories,
            nothing_left_device=nothing_left_device,
            cloud_zero_retention=True,
            outbound_payload_sha256=last_outbound_sha,
        )
        return AgentRunResult(
            goal=goal,
            workspace=self.workspace_root,
            final_output=final_answer,
            steps=steps,
            receipt=receipt,
            plan_mode=self.toolbox.plan_mode,
            total_tool_calls=total_tool_calls,
            total_duration_ms=max(1, int((time.monotonic() - t0) * 1000)),
            conversation_id=self.conversation_id,
        )
