"""UbuntuHybridAI Hybrid Agentic CLI (`ubuntuhybrid` / `uh`).

Autonomous terminal coding & computer agent powered by the 4-Station Privacy Gate:
- Runs 100% locally on Ubuntu Linux (Ollama / llama.cpp / LM Studio / vLLM / LiteRT),
  in Smart Auto mode, or in Hybrid Mode with ANY Cloud AI service.
- Includes `ubuntuhybrid gui` to launch the native GTK4/Libadwaita desktop app,
  and `ubuntuhybrid proxy` to run a drop-in OpenAI-compatible privacy proxy for IDEs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .agent import AgentRunResult, CLISessionStore, HybridCLIAgent, diagnose_cli_permissions
from .guardian import GuardianPolicy
from .model_security import (
    HUGGINGFACE_OVERRIDE_WARNING,
    audit_model_directory,
    load_model_lockfile,
    pin_model_to_lockfile,
)
from .orchestrator import ComputeMode, HybridOrchestrator
from .profiler import LinuxHardwareProfiler
from .server import create_server


class _ANSI:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)


def _make_ansi(no_color: bool = False) -> _ANSI:
    if no_color or os.environ.get("NO_COLOR"):
        return _ANSI(False)
    return _ANSI(sys.stdout.isatty())


def _print_banner(
    ansi: _ANSI,
    orchestrator: HybridOrchestrator,
    workspace: str,
    plan_mode: bool,
    approve_cloud: bool,
) -> None:
    hw = LinuxHardwareProfiler.get_static_hardware_info()
    cpu = hw.get("cpu_brand", "Ubuntu Linux")
    ram_gb = hw.get("total_memory_gb", 8)
    gpu_tag = f"{hw.get('gpu_backend', 'cpu_only')}" + (" + NPU" if hw.get("npu_available") else "")
    print(
        ansi.bold(ansi.cyan(f"\n  UbuntuHybridAI CLI v{__version__}"))
        + ansi.dim(" — Hybrid Split-Compute Agentic Studio (U⇄AI)")
    )
    print(ansi.dim(f"  Hardware : {cpu} ({ram_gb} GB RAM · {gpu_tag}) · Workspace: {workspace}"))
    mode_str = orchestrator.config.compute_mode.value.upper()
    prov_str = orchestrator.config.cloud_provider
    sec = orchestrator.get_model_security_settings()
    flags: List[str] = ["Zero Cloud History (store=false)"]
    if plan_mode:
        flags.append("PLAN MODE (Read-Only)")
    if approve_cloud:
        flags.append("CLOUD DIFF GATE ON")
    print(
        f"  Mode     : {ansi.cyan(mode_str)}  ·  Local: {ansi.cyan(orchestrator.config.local_backend)}  ·  "
        f"Cloud: {ansi.magenta(prov_str)}  ·  " + ansi.green(" · ".join(flags))
    )
    if sec.allow_unverified_huggingface:
        print(ansi.yellow("  Security : WARNING — Unverified Hugging Face Bypass ACTIVE (/security revoke-hf to disable)"))
    else:
        print(ansi.green(f"  Security : Strict Model Supply-Chain Protection ACTIVE ({sec.policy.value})"))
    print(
        ansi.dim(
            "  Type a goal or /help for slash commands "
            "(/ls, /read, /search, /doctor, /security, /mode, /provider, /plan, /hardware, /quit).\n"
        )
    )


def _print_receipt(ansi: _ANSI, result: AgentRunResult, verbose: bool = False) -> None:
    r = result.receipt
    badge = (
        ansi.green("100% LOCAL · Nothing left this Ubuntu PC")
        if r.nothing_left_device
        else ansi.magenta(f"HYBRID · {r.cloud_models_used} · Zero Cloud History")
    )
    print(
        ansi.dim("  ─── Receipt ")
        + badge
        + ansi.dim(
            f" · PII masked: {r.pii_flagged_count} · restored: {r.pii_restored_count}"
            f" · tools: {result.total_tool_calls} · {result.total_duration_ms}ms"
        )
    )
    if verbose:
        print(ansi.dim(f"      Local Model  : {r.local_model_used}"))
        print(ansi.dim(f"      Cloud Models : {r.cloud_models_used}"))
        print(ansi.dim(f"      Categories   : {', '.join(r.pii_categories) or 'none'}"))
        print(ansi.dim(f"      Payload SHA  : {r.outbound_payload_sha256}"))
        print(ansi.dim(f"      Receipt Sig  : {r.receipt_signature_sha256}"))


def _public_provider_rows(orchestrator: HybridOrchestrator) -> List[Dict[str, Any]]:
    return [
        {
            "id": str(p["id"]),
            "name": str(p["name"]),
            "protocol": str(p["protocol"]),
            "base_url": str(p["base_url"]),
            "default_model": str(p["default_model"]),
            "recommended_models": list(p["recommended_models"]),
            "env_var": str(p.get("env_var", "")),
            "configured": bool(p.get("configured", False)),
        }
        for p in orchestrator.list_cloud_providers()
    ]


def _print_providers_table(ansi: _ANSI, orchestrator: HybridOrchestrator) -> None:
    providers = _public_provider_rows(orchestrator)
    print(ansi.bold("\nSupported Cloud AI Providers (All Behind On-Device Privacy Gate):"))
    for p in providers:
        env_var_name = str(p["env_var"])
        status_badge = (
            ansi.green("READY")
            if p["configured"]
            else ansi.dim(f"set {env_var_name}" if env_var_name else "local proxy")
        )
        active_mark = ansi.cyan("◀ active") if p["id"] == orchestrator.config.cloud_provider else ""
        print(
            f"  {ansi.bold(str(p['id']).ljust(18))} "
            f"{str(p['protocol']).ljust(11)} "
            f"{str(p['default_model']).ljust(36)} "
            f"{status_badge} {active_mark}"
        )
    print(ansi.dim("\n  Tip: `/provider anthropic` or `/provider consensus`, `/key <provider> <value>` (RAM-only).\n"))


def _print_hardware_summary(ansi: _ANSI) -> None:
    prof = LinuxHardwareProfiler.profile()
    print(ansi.bold(f"\nUbuntu Hardware Profile — {prof.cpu_brand}"))
    print(f"  OS/Kernel: {prof.os_name} (Linux {prof.kernel_version} · {prof.architecture})")
    print(f"  CPU      : {prof.cpu_cores_total} threads ({prof.cpu_cores_physical} physical cores) · Load {prof.cpu_busy_percent}%")
    print(f"  GPU      : {prof.gpu_name} ({prof.gpu_backend}, VRAM {prof.gpu_vram_gb:.1f} GB)")
    if prof.npu_available:
        print(f"  NPU      : {ansi.green('AVAILABLE')} — {prof.npu_name}")
    print(
        f"  Memory   : {prof.total_memory_gb} GB RAM · Inference Budget {prof.inference_budget_gb:.1f} GB "
        f"· Used {prof.memory_used_percent}% ({prof.available_memory_gb:.1f} GB free)"
    )
    temp_str = f"{prof.cpu_temp_celsius:.1f}°C" if prof.cpu_temp_celsius is not None else "n/a"
    print(
        f"  Status   : Thermal={prof.thermal_state} ({temp_str}) · Pressure={prof.memory_pressure_level} "
        f"· Ollama={'running' if prof.ollama_running else 'stopped'} · Model={ansi.cyan(prof.selected_local_model)}"
    )
    if prof.guardrail_triggered:
        print(ansi.yellow(f"  Guardrail: {prof.guardrail_reason}"))
    print()


def _print_resume_hint(ansi: _ANSI, conversation_id: str) -> None:
    if conversation_id:
        print(ansi.dim("\nResume with -c (or command below):"))
        print(ansi.cyan(f"ubuntuhybrid --conversation={conversation_id}"))


def _print_sessions_table(ansi: _ANSI, store: CLISessionStore) -> List[Dict[str, Any]]:
    rows = store.list_sessions(limit=20)
    if not rows:
        print(ansi.dim("\n  No saved CLI conversations yet.\n"))
        return rows
    print(ansi.bold("\nRecent Local CLI Conversations (100% On-Device):"))
    for row in rows:
        cid = row["conversation_id"]
        turns = row["turn_count"]
        ws_name = os.path.basename(row["workspace"]) or row["workspace"]
        updated = row["updated_at"][:19].replace("T", " ")
        preview = row["preview"] or "(no turns)"
        print(f"  {ansi.cyan(cid)}  {ansi.dim(updated)}  {ansi.bold(ws_name)} ({turns} turn{'s' if turns != 1 else ''})")
        print(ansi.dim(f"      {preview}"))
    print(ansi.dim("\n  Resume latest with `ubuntuhybrid -c` or `ubuntuhybrid --conversation=<id>`.\n"))
    return rows


def _print_security_status(ansi: _ANSI, orchestrator: HybridOrchestrator) -> Dict[str, Any]:
    policy_cfg = orchestrator.get_model_security_settings()
    lock_path = Path(policy_cfg.lockfile_path) if policy_cfg.lockfile_path else None
    locked = load_model_lockfile(lock_path)
    summary = {
        "security": policy_cfg.to_dict(),
        "local_backend": orchestrator.config.local_backend,
        "pinned_models": sorted(locked.keys()),
    }
    print(ansi.bold("\nUbuntuHybridAI Model Supply-Chain Security Status:"))
    policy_badge = (
        ansi.yellow("OVERRIDE ENABLED (UNVERIFIED HUGGING FACE ALLOWED)")
        if policy_cfg.allow_unverified_huggingface
        else ansi.green(f"STRICT PROTECTION ACTIVE ({policy_cfg.policy.value})")
    )
    print(f"  Policy         : {policy_badge}")
    print(f"  Local Backend  : {ansi.cyan(orchestrator.config.local_backend)}")
    print(f"  Local Dir      : {policy_cfg.local_model_dir or '(not set — use --local-model-dir for local GGUF/safetensors)'}")
    print("  Hard Locks     : trust_remote_code=False · .py/.bin/.pt/.pkl/.so BLOCKED · auto_map & SSTI BLOCKED")
    print(f"  First-Party    : {', '.join(summary['security']['first_party_orgs'])}")
    print(f"  SHA-256 Pins   : {len(locked)} model(s) ({', '.join(sorted(locked.keys())) or 'none'})")
    if policy_cfg.allow_unverified_huggingface:
        print(ansi.yellow(f"\n  {HUGGINGFACE_OVERRIDE_WARNING}"))
    print()
    return summary


def _confirm_huggingface_override_interactive(ansi: _ANSI) -> bool:
    print(ansi.yellow(f"\n  [SECURITY WARNING]\n  {HUGGINGFACE_OVERRIDE_WARNING}\n"))
    try:
        answer = input(
            ansi.bold("  Type 'I ACCEPT THE RISK' to enable unverified Hugging Face override (anything else cancels): ")
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer == "I ACCEPT THE RISK"


def _print_doctor_report(ansi: _ANSI, workspace_root: str, orchestrator: HybridOrchestrator) -> List[Dict[str, Any]]:
    checks = diagnose_cli_permissions(workspace_root=workspace_root, orchestrator=orchestrator)
    print(ansi.bold("\nUbuntuHybridAI Environment & Hardware Doctor:"))
    for item in checks:
        badge = ansi.green("PASS") if item["ok"] else ansi.yellow("WARN")
        print(f"  [{badge}] {ansi.bold(str(item['name']).ljust(22))} {item['detail']}")
        if item.get("remediation"):
            print(ansi.dim(f"         Fix: {item['remediation']}"))
    print()
    return checks


def _interactive_tool_approval(ansi: _ANSI, tool_name: str, args: Dict[str, Any], preview: str) -> Any:
    print(ansi.yellow(f"\n  [Approval Required] Tool `{tool_name}`"))
    print(ansi.dim(f"  {preview}"))
    try:
        answer = input(ansi.bold("  Approve this local workspace action? [y]es / [a]lways (session) / [n]o [y/a/N]: ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    if answer in {"a", "always"}:
        return "always"
    return answer in {"y", "yes"}


def _interactive_cloud_approval(ansi: _ANSI, sanitized_payload: str, pii_count: int, categories: List[str]) -> Optional[str]:
    print(ansi.yellow(f"\n  [Station 2 Cloud Diff Gate] {pii_count} PII item(s) masked ({', '.join(categories) or 'clean'})"))
    print(ansi.dim("  Sanitized payload preview (first 600 chars):"))
    print(ansi.dim("  " + sanitized_payload[:600].replace("\n", "\n  ")))
    try:
        answer = input(ansi.bold("  Dispatch sanitized payload to Cloud? [Y/n (n=run locally)]: ")).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return None
    return None if answer in {"n", "no"} else sanitized_payload


def handle_slash_command(
    raw_line: str,
    agent: HybridCLIAgent,
    orchestrator: HybridOrchestrator,
    ansi: _ANSI,
    last_result_box: List[Optional[AgentRunResult]],
) -> bool:
    parts = raw_line.strip().split(maxsplit=2)
    cmd = parts[0].lower()

    if cmd in {"/quit", "/exit", "/q"}:
        return False
    if cmd == "/help":
        print(
            ansi.bold("\nUbuntuHybridAI Agentic CLI Slash Commands:\n")
            + "  /ls [path] [depth]         List files & folders in the workspace\n"
            + "  /read <path> [start] [end] Read a workspace file with line numbers\n"
            + "  /search <query>            Search code across workspace files\n"
            + "  /run <command>             Run a command in workspace (respects Plan Mode & approvals)\n"
            + "  /doctor                    Run Ubuntu GPU/NPU, Ollama, GTK4 & security diagnostics\n"
            + "  /security [allow-hf|revoke-hf] Manage Model Supply-Chain policy\n"
            + "  /sessions                  List saved local CLI conversations\n"
            + "  /mode local|auto|hybrid    Switch Split-Compute execution mode\n"
            + "  /provider <id>             Switch Cloud AI provider\n"
            + "  /providers                 List all supported Cloud AI providers\n"
            + "  /key <provider> <secret>   Load a RAM-only API key (never written to disk)\n"
            + "  /plan                      Toggle read-only Plan Mode\n"
            + "  /approve                   Toggle Interactive Cloud Diff Gate\n"
            + "  /yolo                      Toggle auto-approval of workspace edits & commands\n"
            + "  /inspect <text>            Test Privacy Gate PII masking & local restoration\n"
            + "  /hardware                  Inspect Ubuntu CPU, GPU, NPU, RAM & thermal state\n"
            + "  /benchmark                 Run 1-click Ubuntu local inference benchmark\n"
            + "  /receipt                   Show full SHA-256 cryptographic receipt of last turn\n"
            + "  /clear                     Clear agent memory & local PIIVault\n"
            + "  /quit                      Unload local models, wipe RAM keys & exit\n"
        )
        return True
    if cmd == "/doctor":
        _print_doctor_report(ansi, agent.workspace_root, orchestrator)
        return True
    if cmd == "/security":
        action = parts[1].lower() if len(parts) >= 2 else "status"
        if action in {"allow-hf", "bypass-on"}:
            if _confirm_huggingface_override_interactive(ansi):
                orchestrator.update_config(
                    {"allow_unverified_huggingface": True, "huggingface_override_acknowledged": True, "persist_security_settings": True}
                )
                print(ansi.yellow("  WARNING: Unverified Hugging Face override ENABLED and saved."))
            else:
                print(ansi.green("  Cancelled — Strict Protection remains ACTIVE."))
            return True
        if action in {"revoke-hf", "bypass-off", "strict"}:
            orchestrator.update_config(
                {"allow_unverified_huggingface": False, "huggingface_override_acknowledged": False, "persist_security_settings": True}
            )
            print(ansi.green("  Revoked Hugging Face override — Strict Protection is now ACTIVE."))
            return True
        _print_security_status(ansi, orchestrator)
        return True
    if cmd == "/ls":
        toks = raw_line.strip().split()
        out, _ = agent.toolbox.execute("list_files", {"path": toks[1] if len(toks) >= 2 else ".", "max_depth": int(toks[2]) if len(toks) >= 3 and toks[2].isdigit() else 1})
        print(f"\n{out}\n")
        return True
    if cmd == "/read":
        toks = raw_line.strip().split()
        if len(toks) < 2:
            print(ansi.yellow("  Usage: /read <relative_path> [start_line] [end_line]"))
            return True
        rargs: Dict[str, Any] = {"path": toks[1]}
        if len(toks) >= 3 and toks[2].isdigit():
            rargs["start_line"] = int(toks[2])
        if len(toks) >= 4 and toks[3].isdigit():
            rargs["end_line"] = int(toks[3])
        out, _ = agent.toolbox.execute("read_file", rargs)
        print(f"\n{out}\n")
        return True
    if cmd == "/search":
        q = raw_line[len("/search") :].strip()
        if not q:
            print(ansi.yellow("  Usage: /search <pattern>"))
            return True
        out, _ = agent.toolbox.execute("search_code", {"query": q})
        print(f"\n{out}\n")
        return True
    if cmd == "/run":
        sc = raw_line[len("/run") :].strip()
        if not sc:
            print(ansi.yellow("  Usage: /run <command>"))
            return True
        out, _ = agent.toolbox.execute("run_command", {"command": sc})
        print(f"\n{out}\n")
        return True
    if cmd == "/mode":
        if len(parts) < 2:
            print(f"  Current mode: {ansi.cyan(orchestrator.config.compute_mode.value)}")
            return True
        try:
            orchestrator.update_config({"compute_mode": parts[1].lower()})
            print(f"  Switched compute mode to {ansi.cyan(orchestrator.config.compute_mode.value.upper())}")
        except ValueError:
            print(ansi.red("  Invalid mode. Choose: local, auto, or hybrid."))
        return True
    if cmd == "/provider":
        if len(parts) < 2:
            print(f"  Current cloud provider: {ansi.magenta(orchestrator.config.cloud_provider)}")
            return True
        orchestrator.update_config({"cloud_provider": parts[1].lower()})
        print(f"  Switched cloud provider to {ansi.magenta(orchestrator.config.cloud_provider)}")
        return True
    if cmd == "/providers":
        _print_providers_table(ansi, orchestrator)
        return True
    if cmd == "/key":
        if len(parts) < 3:
            print(ansi.yellow("  Usage: /key <provider_id> <api_key>  (stored strictly in RAM)"))
            return True
        orchestrator.update_config({"api_keys": {parts[1].lower(): parts[2].strip()}})
        print(ansi.green(f"  Loaded in-memory API key for `{parts[1].lower()}` (never persisted to disk)."))
        return True
    if cmd == "/plan":
        agent.toolbox.plan_mode = not agent.toolbox.plan_mode
        print(f"  Plan Mode is now {ansi.yellow('ON (Read-Only)') if agent.toolbox.plan_mode else ansi.green('OFF')}")
        return True
    if cmd == "/approve":
        agent.approve_cloud_dispatch = not agent.approve_cloud_dispatch
        print(f"  Cloud Diff Gate is now {ansi.yellow('ON') if agent.approve_cloud_dispatch else ansi.dim('OFF')}")
        return True
    if cmd == "/yolo":
        agent.toolbox.auto_approve = not agent.toolbox.auto_approve
        print(f"  Auto-Approve is now {ansi.yellow('ON') if agent.toolbox.auto_approve else ansi.green('OFF')}")
        return True
    if cmd == "/inspect":
        sample = raw_line[len("/inspect") :].strip()
        if not sample:
            print(ansi.yellow("  Usage: /inspect <text>"))
            return True
        red = orchestrator.guardian.redact(sample)
        restored, _ = orchestrator.guardian.restore(red.sanitized_text)
        print(f"  {ansi.yellow('Sanitized:')} {red.sanitized_text}")
        print(f"  {ansi.green('Restored :')} {restored}")
        print(ansi.dim(f"  Flagged  : {red.pii_count} item(s) ({', '.join(red.categories) or 'none'})"))
        return True
    if cmd == "/hardware":
        _print_hardware_summary(ansi)
        return True
    if cmd == "/benchmark":
        bench = LinuxHardwareProfiler.run_benchmark()
        print(
            f"  {ansi.bold(bench.model_id)} ({bench.backend}) · "
            f"TTFT {bench.ttft_ms}ms · Prefill {bench.prefill_tps} tok/s · "
            f"Decode {ansi.green(str(bench.decode_tps) + ' tok/s')} · Peak {bench.peak_memory_gb} GB"
        )
        return True
    if cmd == "/receipt":
        if last_result_box and last_result_box[0] is not None:
            _print_receipt(ansi, last_result_box[0], verbose=True)
        else:
            print(ansi.dim("  No completed turn yet."))
        return True
    if cmd == "/sessions":
        _print_sessions_table(ansi, agent.session_store)
        return True
    if cmd == "/clear":
        agent.reset_memory()
        print(ansi.green(f"  Cleared conversation context & PIIVault. New conversation: {agent.conversation_id}"))
        return True

    print(ansi.red(f"  Unknown command `{cmd}`. Type /help for available commands."))
    return True


def _run_interactive_repl(agent: HybridCLIAgent, orchestrator: HybridOrchestrator, ansi: _ANSI) -> int:
    _print_banner(ansi, orchestrator, agent.workspace_root, agent.toolbox.plan_mode, agent.approve_cloud_dispatch)
    if agent.resumed_turn_count > 0:
        print(ansi.green(f"  Resumed conversation {agent.conversation_id} ({agent.resumed_turn_count} prior turn(s)).\n"))
    last_result_box: List[Optional[AgentRunResult]] = [None]
    try:
        while True:
            mode_tag = orchestrator.config.compute_mode.value
            prov_tag = "local" if orchestrator.config.compute_mode == ComputeMode.LOCAL else orchestrator.config.cloud_provider
            try:
                user_line = input(ansi.bold(ansi.cyan(f"U⇄AI [{mode_tag}:{prov_tag}]> "))).strip()
            except EOFError:
                print()
                break
            except KeyboardInterrupt:
                print()
                continue
            if not user_line:
                continue
            if user_line.startswith("/"):
                if not handle_slash_command(user_line, agent, orchestrator, ansi, last_result_box):
                    break
                continue
            res = agent.run(goal=user_line)
            last_result_box[0] = res
            print(f"\n{res.final_output}\n")
            _print_receipt(ansi, res, verbose=False)
            print()
    finally:
        orchestrator.shutdown_all_local_resources()
        print(ansi.dim("  Cleaned up local models, RAM API keys, and PIIVault. Goodbye."))
        if agent._turn_history:
            _print_resume_hint(ansi, agent.conversation_id)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ubuntuhybrid",
        description=(
            "UbuntuHybridAI — Hybrid Split-Compute Agentic CLI & GTK4 Desktop Studio "
            "(Local Ubuntu AI + On-Device Privacy Gate + Any Cloud AI)"
        ),
    )
    parser.add_argument("--version", action="version", version=f"ubuntuhybrid {__version__}")
    parser.add_argument("--mode", choices=["local", "auto", "hybrid"], default="auto")
    parser.add_argument("--provider", default="gemini")
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--protocol", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--approve-cloud", action="store_true")
    parser.add_argument("--yolo", action="store_true")
    parser.add_argument(
        "--local-backend",
        choices=["ollama", "llama_cpp", "lmstudio", "vllm", "litert", "local_openai"],
        default=None,
    )
    parser.add_argument("--local-model", default="")
    parser.add_argument("--local-model-dir", default="")
    parser.add_argument("--allow-huggingface-bypass", action="store_true")
    parser.add_argument("-c", "--continue", dest="continue_last", action="store_true")
    parser.add_argument("--conversation", default="")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--no-color", action="store_true")

    subparsers = parser.add_subparsers(dest="subcommand")
    p_run = subparsers.add_parser("run", help="Run a one-shot autonomous hybrid agent task")
    p_run.add_argument("goal", nargs="+")

    p_inspect = subparsers.add_parser("inspect", help="Scan text with the on-device Privacy Gate")
    p_inspect.add_argument("text", nargs="+")
    p_inspect.add_argument("--policy", choices=[p.value for p in GuardianPolicy], default=GuardianPolicy.REVERSIBLE_MASK.value)

    subparsers.add_parser("providers", help="List supported Cloud AI providers")
    subparsers.add_parser("hardware", help="Inspect Ubuntu CPU, GPU, NPU, RAM & local models")
    subparsers.add_parser("sessions", help="List saved local CLI conversations")
    subparsers.add_parser("doctor", help="Diagnose Ubuntu GPU/NPU, Ollama, GTK4 & security posture")
    subparsers.add_parser("gui", help="Launch the native Ubuntu GTK4/Libadwaita Desktop Studio")

    p_sec = subparsers.add_parser("security", help="Manage model supply-chain security & lockfile pins")
    p_sec.add_argument("security_action", nargs="?", choices=["status", "allow-hf", "revoke-hf", "audit", "pin"], default="status")
    p_sec.add_argument("target", nargs="?", default="")
    p_sec.add_argument("--confirm-warning", action="store_true")

    p_pull = subparsers.add_parser("pull", help="Pull an Ollama model or verify/audit a local model")
    p_pull.add_argument("model_id")
    p_pull.add_argument("--no-pin", action="store_true")

    p_bench = subparsers.add_parser("benchmark", help="Run Ubuntu local inference benchmark")
    p_bench.add_argument("--local-model", dest="bench_model", default=None)

    p_proxy = subparsers.add_parser("proxy", help="Start OpenAI-compatible privacy proxy (/v1/chat/completions)")
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8765)

    return parser


def _normalize_shorthand_args(raw_args: List[str]) -> List[str]:
    known_subcommands = {
        "run", "inspect", "providers", "hardware", "sessions",
        "doctor", "gui", "security", "pull", "benchmark", "proxy",
    }
    value_flags = {
        "--mode", "--provider", "--model", "--base-url", "--protocol",
        "--workspace", "--file", "--local-backend", "--local-model",
        "--local-model-dir", "--conversation", "--max-steps",
    }
    idx = 0
    n = len(raw_args)
    while idx < n:
        tok = raw_args[idx]
        if tok in {"-h", "--help", "--version"}:
            return raw_args
        if tok in value_flags:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if tok not in known_subcommands:
            return [*raw_args[:idx], "run", *raw_args[idx:]]
        return raw_args
    return raw_args


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = _normalize_shorthand_args(list(argv) if argv is not None else sys.argv[1:])
    parser = build_parser()
    args = parser.parse_args(raw_args)
    ansi = _make_ansi(no_color=args.no_color or args.json)

    if args.subcommand == "gui":
        from .gui import main as gui_main

        return int(gui_main())

    orchestrator = HybridOrchestrator()
    cfg_updates: Dict[str, Any] = {
        "compute_mode": args.mode,
        "cloud_provider": args.provider,
        "custom_provider_protocol": args.protocol,
    }
    if args.base_url:
        cfg_updates["openai_base_url"] = args.base_url
        if args.provider in {"anthropic", "claude"}:
            cfg_updates["anthropic_base_url"] = args.base_url
    if args.model:
        cfg_updates["provider_models"] = {args.provider.lower(): args.model}
        if args.provider == "gemini":
            cfg_updates["gemini_model"] = args.model
        elif args.provider in {"anthropic", "claude"}:
            cfg_updates["anthropic_model"] = args.model
        else:
            cfg_updates["openai_model"] = args.model
    if args.local_backend:
        cfg_updates["local_backend"] = args.local_backend
    if args.local_model:
        cfg_updates["local_model"] = args.local_model
    if args.local_model_dir:
        cfg_updates["local_model_dir"] = args.local_model_dir
    if args.allow_huggingface_bypass:
        cfg_updates["allow_unverified_huggingface"] = True
        cfg_updates["huggingface_override_acknowledged"] = True
    orchestrator.update_config(cfg_updates)

    if args.subcommand == "providers":
        catalog = _public_provider_rows(orchestrator)
        if args.json:
            print(json.dumps({"active_provider": orchestrator.config.cloud_provider, "providers": catalog}, indent=2))
        else:
            _print_providers_table(ansi, orchestrator)
        return 0

    if args.subcommand == "hardware":
        prof = LinuxHardwareProfiler.profile()
        if args.json:
            print(json.dumps(prof.to_dict(), indent=2))
        else:
            _print_hardware_summary(ansi)
        return 0

    if args.subcommand == "sessions":
        store = CLISessionStore()
        rows = store.list_sessions(limit=20)
        if args.json:
            print(json.dumps({"sessions": rows}, indent=2))
        else:
            _print_sessions_table(ansi, store)
        return 0

    if args.subcommand == "doctor":
        checks = diagnose_cli_permissions(workspace_root=args.workspace, orchestrator=orchestrator)
        if args.json:
            print(json.dumps({"workspace": os.path.realpath(os.path.abspath(args.workspace)), "checks": checks}, indent=2))
        else:
            _print_doctor_report(ansi, args.workspace, orchestrator)
        return 0

    if args.subcommand == "security":
        action = args.security_action
        if action == "status":
            if args.json:
                policy_cfg = orchestrator.get_model_security_settings()
                locked = load_model_lockfile(Path(policy_cfg.lockfile_path) if policy_cfg.lockfile_path else None)
                print(json.dumps({"security": policy_cfg.to_dict(), "local_backend": orchestrator.config.local_backend, "pinned_models": sorted(locked.keys())}, indent=2))
            else:
                _print_security_status(ansi, orchestrator)
            return 0
        if action == "allow-hf":
            confirmed = bool(args.confirm_warning) or (not args.json and _confirm_huggingface_override_interactive(ansi))
            if not confirmed:
                if args.json:
                    print(json.dumps({"enabled": False, "error": "Explicit warning acknowledgement required (--confirm-warning)."}, indent=2))
                else:
                    print(ansi.green("Cancelled — Strict Protection remains ACTIVE."))
                return 1
            orchestrator.update_config({"allow_unverified_huggingface": True, "huggingface_override_acknowledged": True, "persist_security_settings": True})
            if args.json:
                print(json.dumps({"enabled": True, "warning": HUGGINGFACE_OVERRIDE_WARNING}, indent=2))
            else:
                print(ansi.yellow("WARNING: Unverified Hugging Face override ENABLED and saved."))
            return 0
        if action == "revoke-hf":
            orchestrator.update_config({"allow_unverified_huggingface": False, "huggingface_override_acknowledged": False, "persist_security_settings": True})
            if args.json:
                print(json.dumps({"enabled": False, "policy": orchestrator.get_model_security_settings().policy.value}, indent=2))
            else:
                print(ansi.green("Revoked Hugging Face override — Strict Protection is now ACTIVE."))
            return 0

        target = str(args.target or "").strip()
        if not target:
            print(ansi.red(f"Error: `ubuntuhybrid security {action}` requires a model ID or local directory path."))
            return 2
        resolved_dir: Optional[Path] = None
        is_local_dir = False
        expanded_candidate = Path(os.path.realpath(os.path.expanduser(target)))
        if expanded_candidate.is_dir():
            resolved_dir = expanded_candidate
            is_local_dir = True
        else:
            _, is_complete, _, cached_path, _ = LinuxHardwareProfiler.inspect_hf_model_cache(target)
            if is_complete and cached_path:
                resolved_dir = Path(cached_path)
        if action == "audit":
            res = audit_model_directory(model_id=target, model_dir=resolved_dir, settings=orchestrator.get_model_security_settings(), is_local_dir=is_local_dir)
            if args.json:
                print(json.dumps(res.to_dict(), indent=2))
            else:
                status = ansi.green("ALLOWED") if res.allowed else ansi.red("BLOCKED")
                print(f"\nModel Audit [{status}] `{res.model_id}` (trust={res.publisher_trust}, policy={res.policy_applied})")
                for err in res.errors:
                    print(ansi.red(f"  BLOCKED REASON: {err}"))
                print()
            return 0 if res.allowed else 1
        if action == "pin":
            if resolved_dir is None:
                print(ansi.red(f"Cannot pin `{target}`: model directory not found locally."))
                return 1
            try:
                sec = orchestrator.get_model_security_settings()
                entry = pin_model_to_lockfile(model_id=target, model_dir=resolved_dir, lockfile_path=Path(sec.lockfile_path) if sec.lockfile_path else None)
            except ValueError as exc:
                print(ansi.red(f"Pin rejected: {exc}"))
                return 1
            if args.json:
                print(json.dumps(entry, indent=2))
            else:
                print(ansi.green(f"Pinned `{target}` ({entry['file_count']} files, digest {entry['manifest_sha256'][:16]}...)."))
            return 0

    if args.subcommand == "pull":
        res = LinuxHardwareProfiler.pull_or_verify_model(
            model_id=args.model_id,
            allow_network_download=True,
            security_settings=orchestrator.get_model_security_settings(),
            auto_pin=(not args.no_pin),
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            badge = ansi.green("READY") if res.get("ok") else ansi.red("BLOCKED / FAILED")
            print(f"\n[{badge}] {res.get('message', '')}\n")
        return 0 if res.get("ok") else 1

    if args.subcommand == "benchmark":
        bench = LinuxHardwareProfiler.run_benchmark(model_id=args.bench_model)
        if args.json:
            print(json.dumps(bench.to_dict(), indent=2))
        else:
            print(
                f"{ansi.bold(bench.model_id)} ({bench.backend}) · "
                f"TTFT {bench.ttft_ms}ms · Prefill {bench.prefill_tps} tok/s · "
                f"Decode {ansi.green(str(bench.decode_tps) + ' tok/s')} · Peak {bench.peak_memory_gb} GB"
            )
        return 0

    if args.subcommand == "inspect":
        text = " ".join(args.text)
        red = orchestrator.guardian.redact(text, policy_override=GuardianPolicy(args.policy))
        restored, restored_n = orchestrator.guardian.restore(red.sanitized_text)
        out = red.to_dict()
        out["restored_preview"] = restored
        out["restored_count"] = restored_n
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(f"{ansi.yellow('Sanitized:')} {red.sanitized_text}")
            print(f"{ansi.green('Restored :')} {restored}")
            print(ansi.dim(f"Flagged  : {red.pii_count} ({', '.join(red.categories) or 'none'})"))
        return 0

    if args.subcommand == "proxy":
        server = create_server(host=args.host, port=args.port, orchestrator=orchestrator)
        print(ansi.bold(ansi.cyan(f"UbuntuHybridAI OpenAI-Compatible Privacy Proxy listening on http://{args.host}:{args.port}/v1")))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            orchestrator.shutdown_all_local_resources()
            server.server_close()
        return 0

    def _on_event(stage: str, msg: str) -> None:
        if args.json:
            return
        tag_map = {
            "station1": ansi.cyan("  [Station 1 · This Ubuntu PC]"),
            "station2": ansi.yellow("  [Station 2 · Privacy Gate]"),
            "station3": ansi.magenta("  [Station 3 · Cloud]"),
            "tool": ansi.cyan("  [Tool]"),
            "guardrail": ansi.yellow("  [Guardrail]"),
        }
        print(f"{tag_map.get(stage, ansi.dim('  [Agent]'))} {msg}")

    session_store = CLISessionStore()
    resolved_conversation_id: Optional[str] = None
    if args.conversation:
        try:
            canonical_id = CLISessionStore.validate_conversation_id(args.conversation)
        except ValueError as exc:
            print(json.dumps({"error": str(exc)}, indent=2) if args.json else ansi.red(f"Error: {exc}"))
            return 1
        if session_store.load_session(canonical_id) is None:
            msg = f"Conversation `{canonical_id}` not found in local CLI sessions."
            print(json.dumps({"error": msg}, indent=2) if args.json else ansi.red(f"Error: {msg}"))
            return 1
        resolved_conversation_id = canonical_id
    elif args.continue_last:
        latest = session_store.find_latest_session(workspace=args.workspace)
        if latest is not None:
            resolved_conversation_id = str(latest["conversation_id"])

    agent = HybridCLIAgent(
        orchestrator=orchestrator,
        workspace_root=args.workspace,
        max_steps=args.max_steps,
        plan_mode=args.plan,
        auto_approve=args.yolo,
        approve_cloud_dispatch=args.approve_cloud,
        approval_callback=None if args.json else (lambda name, ta, prev: _interactive_tool_approval(ansi, name, ta, prev)),
        cloud_approval_callback=None if args.json else (lambda p, c, cats: _interactive_cloud_approval(ansi, p, c, cats)),
        event_callback=_on_event,
        conversation_id=resolved_conversation_id,
        session_store=session_store,
    )

    if args.subcommand == "run":
        goal_text = " ".join(args.goal)
        try:
            result = agent.run(goal=goal_text, attached_files=args.file)
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print(f"\n{result.final_output}\n")
                _print_receipt(ansi, result, verbose=True)
                _print_resume_hint(ansi, result.conversation_id)
        finally:
            orchestrator.shutdown_all_local_resources()
        return 0

    return _run_interactive_repl(agent, orchestrator, ansi)


if __name__ == "__main__":
    raise SystemExit(main())
