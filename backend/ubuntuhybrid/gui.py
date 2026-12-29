"""Native Ubuntu GNOME Desktop App for UbuntuHybridAI (GTK 4 + Libadwaita).

Requires only Ubuntu's built-in PyGObject + GTK4 + Libadwaita packages:
    sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, List, Optional

from . import __version__
from .guardian import GuardianPolicy
from .history import HistoryRetentionPolicy, HistoryStorageLocation
from .orchestrator import HybridOrchestrator, TaskExecutionResult
from .profiler import LinuxHardwareProfiler


def _load_gtk() -> tuple[Any, Any, Any, Any]:
    import gi  # type: ignore[import-not-found]

    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, Gdk, GLib, Gtk  # type: ignore[import-not-found]

    return Gtk, Adw, Gdk, GLib


_APP_CSS = """
.station-card {
    border-radius: 12px;
    padding: 10px 12px;
    border: 1px solid alpha(@window_fg_color, 0.14);
    background-color: alpha(@card_bg_color, 0.92);
}
.station-local {
    border-left: 4px solid #38bdf8;
}
.station-shield {
    border-left: 4px solid #22c55e;
}
.station-cloud {
    border-left: 4px solid #a855f7;
}
.pill-badge {
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 700;
    background-color: alpha(@accent_bg_color, 0.16);
    color: @accent_color;
}
.receipt-box {
    border-radius: 10px;
    padding: 10px;
    background-color: alpha(@window_fg_color, 0.05);
    font-family: monospace;
    font-size: 12px;
}
.chat-transcript {
    font-size: 14px;
    padding: 10px;
}
"""


def build_application() -> Any:
    """Constructs the `Adw.Application` for UbuntuHybridAI Desktop Studio."""
    Gtk, Adw, Gdk, GLib = _load_gtk()

    class UbuntuHybridWindow(Adw.ApplicationWindow):
        def __init__(self, app: Any, orchestrator: HybridOrchestrator) -> None:
            super().__init__(application=app, title=f"UbuntuHybridAI Studio v{__version__}")
            self.set_default_size(1160, 760)
            self.orchestrator = orchestrator
            self.active_session_id: Optional[str] = None
            self.attached_files: List[tuple[str, str]] = []  # (label, content)
            self._running_task = False

            self.toast_overlay = Adw.ToastOverlay()
            toolbar_view = Adw.ToolbarView()

            header = Adw.HeaderBar()
            self.view_stack = Adw.ViewStack()
            switcher = Adw.ViewSwitcher()
            switcher.set_stack(self.view_stack)
            switcher.set_policy(Adw.ViewSwitcherPolicy.WIDE)
            header.set_title_widget(switcher)

            # Live hardware pill in header
            hw = LinuxHardwareProfiler.get_static_hardware_info()
            gpu_label = f"{hw['gpu_backend']}" + (" + NPU" if hw.get("npu_available") else "")
            hw_pill = Gtk.Label(label=f"U⇄AI · {hw['total_memory_gb']} GB · {gpu_label}")
            hw_pill.add_css_class("pill-badge")
            header.pack_start(hw_pill)

            toolbar_view.add_top_bar(header)

            # Build the 4 native Adwaita views
            self.view_stack.add_titled_with_icon(
                self._build_studio_page(), "studio", "Hybrid Studio", "computer-symbolic"
            )
            self.view_stack.add_titled_with_icon(
                self._build_privacy_page(), "privacy", "Privacy Gate", "security-high-symbolic"
            )
            self.view_stack.add_titled_with_icon(
                self._build_hardware_page(), "hardware", "Hardware & Local AI", "utilities-system-monitor-symbolic"
            )
            self.view_stack.add_titled_with_icon(
                self._build_settings_page(), "settings", "Providers & History", "preferences-system-symbolic"
            )

            toolbar_view.set_content(self.view_stack)
            self.toast_overlay.set_child(toolbar_view)
            self.set_content(self.toast_overlay)

            self._refresh_sessions_list()
            self._refresh_hardware_view()

        def _toast(self, message: str) -> None:
            self.toast_overlay.add_toast(Adw.Toast.new(message))

        # ------------------------------------------------------------------
        # Page 1: Hybrid Studio (Chat + 4-Station Relay + Receipt)
        # ------------------------------------------------------------------
        def _build_studio_page(self) -> Any:
            paned = Gtk.Paned(orientation=Gtk.Orientation.HORIZONTAL)
            paned.set_position(250)
            paned.set_shrink_start_child(False)
            paned.set_shrink_end_child(False)

            # Left Sidebar: Saved local sessions
            sidebar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            sidebar.set_margin_top(12)
            sidebar.set_margin_bottom(12)
            sidebar.set_margin_start(12)
            sidebar.set_margin_end(8)

            top_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            new_btn = Gtk.Button(label="New Chat")
            new_btn.add_css_class("suggested-action")
            new_btn.set_hexpand(True)
            new_btn.connect("clicked", self._on_new_chat)
            top_row.append(new_btn)

            export_btn = Gtk.Button(icon_name="document-save-symbolic", tooltip_text="Export active chat to Shared Markdown")
            export_btn.connect("clicked", self._on_export_chat)
            top_row.append(export_btn)
            sidebar.append(top_row)

            self.session_listbox = Gtk.ListBox()
            self.session_listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
            self.session_listbox.add_css_class("boxed-list")
            self.session_listbox.connect("row-selected", self._on_session_selected)

            sess_scroll = Gtk.ScrolledWindow()
            sess_scroll.set_vexpand(True)
            sess_scroll.set_child(self.session_listbox)
            sidebar.append(sess_scroll)

            paned.set_start_child(sidebar)

            # Main workspace column
            main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            main_box.set_margin_top(12)
            main_box.set_margin_bottom(12)
            main_box.set_margin_start(8)
            main_box.set_margin_end(12)

            # Mode / Provider / Local controls bar
            controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            controls.append(Gtk.Label(label="Mode:"))
            self._mode_values = ["hybrid", "local", "auto", "cloud"]
            self.mode_dropdown = Gtk.DropDown.new_from_strings(["Hybrid (Privacy Gate)", "Fully Local", "Smart Auto", "Cloud (Sanitized)"])
            self.mode_dropdown.connect("notify::selected", self._on_mode_changed)
            controls.append(self.mode_dropdown)

            controls.append(Gtk.Label(label="Cloud:"))
            self._provider_values = [p["id"] for p in self.orchestrator.list_cloud_providers()] + ["consensus"]
            self.provider_dropdown = Gtk.DropDown.new_from_strings(self._provider_values)
            self.provider_dropdown.connect("notify::selected", self._on_provider_changed)
            controls.append(self.provider_dropdown)

            controls.append(Gtk.Label(label="Local:"))
            self._local_values = ["ollama", "llama_cpp", "lmstudio", "vllm", "litert"]
            self.local_dropdown = Gtk.DropDown.new_from_strings(self._local_values)
            self.local_dropdown.connect("notify::selected", self._on_local_backend_changed)
            controls.append(self.local_dropdown)

            attach_btn = Gtk.Button(label="Attach File", icon_name="mail-attachment-symbolic")
            attach_btn.connect("clicked", self._on_attach_file)
            controls.append(attach_btn)

            main_box.append(controls)

            # Attached files indicator
            self.attach_label = Gtk.Label(label="No local files attached (Station 1 RAG ready)")
            self.attach_label.set_xalign(0)
            self.attach_label.add_css_class("dim-label")
            main_box.append(self.attach_label)

            # 4-Station Hybrid Pipeline Ribbon
            self.stations_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.stations_box.set_homogeneous(True)
            self._render_station_placeholders()
            main_box.append(self.stations_box)

            # Chat transcript area
            self.transcript_view = Gtk.TextView()
            self.transcript_view.set_editable(False)
            self.transcript_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
            self.transcript_view.add_css_class("chat-transcript")
            self.transcript_buf = self.transcript_view.get_buffer()
            self.transcript_buf.set_text(
                "Welcome to UbuntuHybridAI Studio.\n"
                "• Fully Local: Runs 100% on your Ubuntu PC (Ollama / llama.cpp / LiteRT).\n"
                "• Hybrid Mode: Station 1 analyzes private files locally → Station 2 Privacy Gate masks PII/secrets → "
                "Station 3 calls stateless Cloud AI (store=false) → Station 4 restores real values locally.\n"
            )

            chat_scroll = Gtk.ScrolledWindow()
            chat_scroll.set_vexpand(True)
            chat_scroll.set_child(self.transcript_view)
            main_box.append(chat_scroll)

            # Collapsible Execution Receipt & Sanitized Cloud Payload Inspector
            receipt_expander = Gtk.Expander(label="Execution Receipt & Sanitized Cloud Payload (Zero Cloud History)")
            self.receipt_label = Gtk.Label(label="Run a task to view its SHA-256 Privacy Receipt and outbound cloud payload.")
            self.receipt_label.set_xalign(0)
            self.receipt_label.set_wrap(True)
            self.receipt_label.set_selectable(True)
            self.receipt_label.add_css_class("receipt-box")
            receipt_expander.set_child(self.receipt_label)
            main_box.append(receipt_expander)

            # Prompt composer
            composer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.prompt_entry = Gtk.Entry(placeholder_text="Ask anything (PII & secrets are scrubbed on-device before any cloud call)...")
            self.prompt_entry.set_hexpand(True)
            self.prompt_entry.connect("activate", self._on_run_clicked)
            composer.append(self.prompt_entry)

            self.run_spinner = Gtk.Spinner()
            composer.append(self.run_spinner)

            self.run_btn = Gtk.Button(label="Run")
            self.run_btn.add_css_class("suggested-action")
            self.run_btn.connect("clicked", self._on_run_clicked)
            composer.append(self.run_btn)
            main_box.append(composer)

            paned.set_end_child(main_box)
            return paned

        def _clear_box(self, box: Any) -> None:
            child = box.get_first_child()
            while child is not None:
                nxt = child.get_next_sibling()
                box.remove(child)
                child = nxt

        def _render_station_placeholders(self) -> None:
            self._clear_box(self.stations_box)
            for idx, title, css in [
                (1, "1. This Ubuntu PC\nLocal analysis & RAG", "station-local"),
                (2, "2. Privacy Gate\nPII & secret masking", "station-shield"),
                (3, "3. Cloud Models\nStateless reasoning", "station-cloud"),
                (4, "4. Result\nLocal PIIVault restore", "station-local"),
            ]:
                card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
                card.add_css_class("station-card")
                card.add_css_class(css)
                lbl = Gtk.Label(label=title)
                lbl.set_xalign(0)
                lbl.set_wrap(True)
                card.append(lbl)
                self.stations_box.append(card)

        def _render_stations(self, result: TaskExecutionResult) -> None:
            self._clear_box(self.stations_box)
            for st in result.stations:
                card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
                card.add_css_class("station-card")
                css = "station-shield" if st.locality == "shield" else ("station-cloud" if st.locality == "cloud" else "station-local")
                card.add_css_class(css)
                hdr = Gtk.Label(label=f"{st.station_index}. {st.label} ({st.duration_ms} ms)")
                hdr.set_xalign(0)
                hdr.add_css_class("heading")
                card.append(hdr)
                body = Gtk.Label(label=st.title)
                body.set_xalign(0)
                body.set_wrap(True)
                card.append(body)
                if st.badges:
                    badge_lbl = Gtk.Label(label=" · ".join(st.badges[:3]))
                    badge_lbl.set_xalign(0)
                    badge_lbl.set_wrap(True)
                    badge_lbl.add_css_class("dim-label")
                    card.append(badge_lbl)
                self.stations_box.append(card)

        def _on_mode_changed(self, dropdown: Any, _param: Any) -> None:
            idx = dropdown.get_selected()
            if 0 <= idx < len(self._mode_values):
                self.orchestrator.update_config({"compute_mode": self._mode_values[idx]})

        def _on_provider_changed(self, dropdown: Any, _param: Any) -> None:
            idx = dropdown.get_selected()
            if 0 <= idx < len(self._provider_values):
                self.orchestrator.update_config({"cloud_provider": self._provider_values[idx]})

        def _on_local_backend_changed(self, dropdown: Any, _param: Any) -> None:
            idx = dropdown.get_selected()
            if 0 <= idx < len(self._local_values):
                self.orchestrator.update_config({"local_backend": self._local_values[idx]})

        def _on_new_chat(self, _btn: Any) -> None:
            self.active_session_id = None
            self.attached_files.clear()
            self.attach_label.set_text("No local files attached (Station 1 RAG ready)")
            self.transcript_buf.set_text("Started a new local/hybrid session.\n")
            self._render_station_placeholders()
            self.receipt_label.set_text("Run a task to inspect its Privacy Receipt.")

        def _on_export_chat(self, _btn: Any) -> None:
            if not self.active_session_id:
                self._toast("No active saved chat to export yet.")
                return
            out_path = self.orchestrator.history_manager.export_session_to_shared_folder(
                self.active_session_id, use_sanitized=True
            )
            if out_path:
                self._toast(f"Exported sanitized Markdown to {out_path}")
            else:
                self._toast("Unable to export chat session.")

        def _on_attach_file(self, _btn: Any) -> None:
            dialog = Gtk.FileDialog(title="Attach Local File for On-Device Analysis")

            def _done(dlg: Any, res: Any) -> None:
                try:
                    gfile = dlg.open_finish(res)
                    path = gfile.get_path() if gfile else None
                    if path and os.path.isfile(path):
                        raw = Path(path).read_text(encoding="utf-8", errors="replace")[:32_000]
                        self.attached_files.append((os.path.basename(path), raw))
                        names = ", ".join(lbl for lbl, _ in self.attached_files)
                        self.attach_label.set_text(f"Attached ({len(self.attached_files)}): {names}")
                        self._toast(f"Attached {os.path.basename(path)} locally")
                except Exception:
                    pass

            dialog.open(self, None, _done)

        def _on_run_clicked(self, _widget: Any) -> None:
            if self._running_task:
                return
            prompt = self.prompt_entry.get_text().strip()
            if not prompt:
                return
            self._running_task = True
            self.run_btn.set_sensitive(False)
            self.run_spinner.start()
            self.prompt_entry.set_text("")

            inline_ctx = "\n\n".join(
                f"--- {name} ---\n{content}" for name, content in self.attached_files
            )
            file_labels = [name for name, _ in self.attached_files]

            def _worker() -> None:
                try:
                    res = self.orchestrator.run_task(
                        prompt=prompt,
                        file_paths=file_labels,
                        inline_file_context=inline_ctx,
                        session_id=self.active_session_id,
                        save_to_history=True,
                    )
                    GLib.idle_add(self._on_task_complete, res, None)
                except Exception as exc:
                    GLib.idle_add(self._on_task_complete, None, str(exc))

            threading.Thread(target=_worker, daemon=True).start()

        def _on_task_complete(self, result: Optional[TaskExecutionResult], error: Optional[str]) -> bool:
            self._running_task = False
            self.run_btn.set_sensitive(True)
            self.run_spinner.stop()
            if error or result is None:
                self._toast(f"Error: {error or 'Unknown error'}")
                return False

            self.active_session_id = result.session_id
            self._render_stations(result)

            existing = self.transcript_buf.get_text(
                self.transcript_buf.get_start_iter(),
                self.transcript_buf.get_end_iter(),
                True,
            )
            block = (
                f"\n────────────────────────────────────────\n"
                f"YOU: {result.prompt}\n\n"
                f"{result.final_output}\n"
            )
            self.transcript_buf.set_text(existing + block)

            r = result.receipt
            cloud_preview = result.cloud_prompt_sent or "(none — stayed 100% on this Ubuntu PC)"
            self.receipt_label.set_text(
                f"Mode: {r.mode_executed} | Local: {r.local_model_used} | Cloud: {r.cloud_models_used}\n"
                f"PII Flagged: {r.pii_flagged_count} ({', '.join(r.pii_categories) or 'none'}) | "
                f"Restored Locally: {r.pii_restored_count} | Zero Cloud History: {r.cloud_zero_retention}\n"
                f"Outbound SHA-256: {r.outbound_payload_sha256}\n"
                f"Receipt Sig     : {r.receipt_signature_sha256}\n"
                f"Cloud Payload   : {cloud_preview[:400]}"
            )
            self._refresh_sessions_list()
            return False

        def _refresh_sessions_list(self) -> None:
            child = self.session_listbox.get_first_child()
            while child is not None:
                nxt = child.get_next_sibling()
                self.session_listbox.remove(child)
                child = nxt
            sessions = self.orchestrator.history_manager.load_sessions()
            for s in sessions:
                row = Adw.ActionRow(title=s.title, subtitle=f"{len(s.messages)} msgs · {s.retention_policy}")
                row._session_id = s.session_id
                self.session_listbox.append(row)

        def _on_session_selected(self, _listbox: Any, row: Any) -> None:
            if row is None or not hasattr(row, "_session_id"):
                return
            sid = row._session_id
            for s in self.orchestrator.history_manager.load_sessions():
                if s.session_id == sid:
                    self.active_session_id = sid
                    lines = [f"# {s.title}\n"]
                    for m in s.messages:
                        who = "YOU" if m.role == "user" else "ASSISTANT"
                        lines.append(f"\n{who} ({m.compute_mode}):\n{m.content}\n")
                    self.transcript_buf.set_text("".join(lines))
                    break

        # ------------------------------------------------------------------
        # Page 2: Privacy Gate Inspector
        # ------------------------------------------------------------------
        def _build_privacy_page(self) -> Any:
            page = Adw.PreferencesPage()

            policy_group = Adw.PreferencesGroup(
                title="On-Device Privacy Gate Policy",
                description="Scans prompts and attached files locally on this Ubuntu PC before any cloud call.",
            )
            self._policy_values = [p.value for p in GuardianPolicy]
            policy_row = Adw.ComboRow(title="PII Handling Policy")
            policy_row.set_model(Gtk.StringList.new(["Reversible Mask ([PERSON_1])", "Strict Redact (No Restore)", "Force Local When PII Detected"]))
            policy_row.connect("notify::selected", self._on_policy_changed)
            policy_group.add(policy_row)

            self.custom_terms_row = Adw.EntryRow(title="Custom Sensitive Terms (comma-separated)")
            self.custom_terms_row.connect("apply", self._on_terms_apply)
            self.custom_terms_row.set_show_apply_button(True)
            policy_group.add(self.custom_terms_row)

            self.allowlist_row = Adw.EntryRow(title="Allowlist Terms (comma-separated)")
            self.allowlist_row.connect("apply", self._on_terms_apply)
            self.allowlist_row.set_show_apply_button(True)
            policy_group.add(self.allowlist_row)
            page.add(policy_group)

            sandbox_group = Adw.PreferencesGroup(
                title="Live Privacy Gate Sandbox",
                description="Test how personal data, SSNs, credit cards, and API secrets are scrubbed before leaving Ubuntu.",
            )
            sandbox_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            self.sandbox_input = Gtk.Entry(
                text="Prepared for Jane Doe (jane@acme.org, 415-555-0199) with key sk-demo1234567890abcdef1234"
            )
            sandbox_box.append(self.sandbox_input)

            scan_btn = Gtk.Button(label="Scan & Preview Redaction")
            scan_btn.add_css_class("suggested-action")
            scan_btn.connect("clicked", self._on_sandbox_scan)
            sandbox_box.append(scan_btn)

            self.sandbox_output = Gtk.Label(label="Click 'Scan & Preview Redaction' to inspect output.")
            self.sandbox_output.set_xalign(0)
            self.sandbox_output.set_wrap(True)
            self.sandbox_output.set_selectable(True)
            self.sandbox_output.add_css_class("receipt-box")
            sandbox_box.append(self.sandbox_output)

            sandbox_group.add(sandbox_box)
            page.add(sandbox_group)
            return page

        def _on_policy_changed(self, row: Any, _param: Any) -> None:
            idx = row.get_selected()
            if 0 <= idx < len(self._policy_values):
                self.orchestrator.update_config({"guardian_policy": self._policy_values[idx]})
                self._toast(f"Privacy Gate policy set to {self._policy_values[idx]}")

        def _on_terms_apply(self, _row: Any) -> None:
            custom = [t.strip() for t in self.custom_terms_row.get_text().split(",") if t.strip()]
            allow = [t.strip() for t in self.allowlist_row.get_text().split(",") if t.strip()]
            self.orchestrator.update_config({"custom_sensitive_terms": custom, "allowlist_terms": allow})
            self._toast("Updated Privacy Gate custom terms & allowlist")

        def _on_sandbox_scan(self, _btn: Any) -> None:
            sample = self.sandbox_input.get_text()
            red = self.orchestrator.guardian.redact(sample)
            restored, rest_n = self.orchestrator.guardian.restore(red.sanitized_text)
            self.sandbox_output.set_text(
                f"Flagged Entities : {red.pii_count} ({', '.join(red.categories) or 'none'})\n"
                f"Forced Local     : {red.forced_local}\n"
                f"Sent to Cloud    : {red.sanitized_text}\n"
                f"Restored Locally : {restored} ({rest_n} restored)"
            )

        # ------------------------------------------------------------------
        # Page 3: Ubuntu Hardware Profiler & Local AI Models
        # ------------------------------------------------------------------
        def _build_hardware_page(self) -> Any:
            page = Adw.PreferencesPage()

            self.hw_group = Adw.PreferencesGroup(
                title="Ubuntu Linux Hardware Profiler",
                description="Zero-root CPU, RAM, GPU, NPU, thermal, and local model budget inspection.",
            )
            btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            ref_btn = Gtk.Button(label="Refresh Hardware")
            ref_btn.connect("clicked", lambda _b: self._refresh_hardware_view())
            btn_box.append(ref_btn)

            self.bench_btn = Gtk.Button(label="Run Local Benchmark")
            self.bench_btn.add_css_class("suggested-action")
            self.bench_btn.connect("clicked", self._on_run_benchmark)
            btn_box.append(self.bench_btn)
            self.hw_group.set_header_suffix(btn_box)

            self.hw_summary_label = Gtk.Label(label="Loading hardware profile...")
            self.hw_summary_label.set_xalign(0)
            self.hw_summary_label.set_wrap(True)
            self.hw_summary_label.set_selectable(True)
            self.hw_summary_label.add_css_class("receipt-box")
            self.hw_group.add(self.hw_summary_label)

            self.bench_result_label = Gtk.Label(label="Benchmark: Click 'Run Local Benchmark' to measure local inference throughput.")
            self.bench_result_label.set_xalign(0)
            self.bench_result_label.set_wrap(True)
            self.bench_result_label.add_css_class("dim-label")
            self.hw_group.add(self.bench_result_label)
            page.add(self.hw_group)

            self.models_group = Adw.PreferencesGroup(
                title="Recommended & Cached Local Models",
                description="Matched automatically to your Ubuntu PC's RAM/VRAM budget.",
            )
            self.models_label = Gtk.Label(label="")
            self.models_label.set_xalign(0)
            self.models_label.set_wrap(True)
            self.models_label.set_selectable(True)
            self.models_label.add_css_class("receipt-box")
            self.models_group.add(self.models_label)
            page.add(self.models_group)
            return page

        def _refresh_hardware_view(self) -> None:
            prof = LinuxHardwareProfiler.profile(
                security_settings=self.orchestrator.get_model_security_settings()
            )
            temp_s = f"{prof.cpu_temp_celsius:.1f}°C" if prof.cpu_temp_celsius is not None else "n/a"
            npu_s = f"Available ({prof.npu_name})" if prof.npu_available else "Not detected"
            self.hw_summary_label.set_text(
                f"OS / Kernel      : {prof.os_name} (Linux {prof.kernel_version} · {prof.architecture})\n"
                f"CPU              : {prof.cpu_brand} ({prof.cpu_cores_physical}P / {prof.cpu_cores_total}T · Load {prof.cpu_busy_percent}%)\n"
                f"GPU              : {prof.gpu_name} [{prof.gpu_backend}, VRAM {prof.gpu_vram_gb:.1f} GB]\n"
                f"NPU Accelerator  : {npu_s}\n"
                f"Memory           : {prof.total_memory_gb} GB RAM ({prof.memory_used_percent}% used, {prof.available_memory_gb:.1f} GB free, Budget {prof.inference_budget_gb:.1f} GB)\n"
                f"Thermal/Pressure : Thermal={prof.thermal_state} ({temp_s}) · Pressure={prof.memory_pressure_level}\n"
                f"Local Runtime    : Ollama={'running' if prof.ollama_running else 'stopped'} · llama.cpp={'yes' if prof.llama_cpp_available else 'no'} · Selected={prof.selected_local_model}"
                + (f"\nGuardrail        : {prof.guardrail_reason}" if prof.guardrail_triggered else "")
            )
            lines: List[str] = ["--- Recommended Models for This Ubuntu PC ---"]
            for rec in prof.recommendations:
                fit = "FITS" if rec.fits_in_memory_budget else "LARGE"
                ready = "CACHED" if rec.is_ready_locally else "pull via ollama"
                lines.append(
                    f"[{fit}] {rec.model_id.ljust(20)} {rec.parameter_count} ({rec.quantization}, ~{rec.estimated_memory_gb} GB) · {ready}"
                )
            if prof.cached_models:
                lines.append("\n--- Discovered Local Models ---")
                for cm in prof.cached_models:
                    lines.append(f"• {cm.model_id} [{cm.backend}] — {cm.usability_note}")
            self.models_label.set_text("\n".join(lines))

        def _on_run_benchmark(self, _btn: Any) -> None:
            self.bench_btn.set_sensitive(False)
            self.bench_result_label.set_text("Running Ubuntu local inference benchmark...")

            def _worker() -> None:
                res = LinuxHardwareProfiler.run_benchmark()
                GLib.idle_add(self._on_benchmark_done, res)

            threading.Thread(target=_worker, daemon=True).start()

        def _on_benchmark_done(self, res: Any) -> bool:
            self.bench_btn.set_sensitive(True)
            self.bench_result_label.set_text(
                f"Benchmark ({res.model_id} · {res.backend}): "
                f"TTFT {res.ttft_ms} ms · Prefill {res.prefill_tps} tok/s · "
                f"Decode {res.decode_tps} tok/s · Peak {res.peak_memory_gb} GB · Thermal={res.thermal_state}"
            )
            return False

        # ------------------------------------------------------------------
        # Page 4: Providers, Security & XDG History Settings
        # ------------------------------------------------------------------
        def _build_settings_page(self) -> Any:
            page = Adw.PreferencesPage()

            # RAM-only API keys
            key_group = Adw.PreferencesGroup(
                title="Cloud AI Credentials (RAM-Only)",
                description="API keys entered here stay strictly in RAM and are wiped on exit (never written to disk).",
            )
            self._key_providers = [p["id"] for p in self.orchestrator.list_cloud_providers()]
            self.key_provider_row = Adw.ComboRow(title="Cloud Provider")
            self.key_provider_row.set_model(Gtk.StringList.new(self._key_providers))
            key_group.add(self.key_provider_row)

            self.api_key_row = Adw.PasswordEntryRow(title="Session API Key")
            self.api_key_row.set_show_apply_button(True)
            self.api_key_row.connect("apply", self._on_save_ram_key)
            key_group.add(self.api_key_row)
            page.add(key_group)

            # History & XDG storage
            hist_group = Adw.PreferencesGroup(
                title="Zero-Cloud Prompt History & XDG Storage",
                description=f"Active file: {self.orchestrator.history_manager.active_file_path}",
            )
            self._storage_vals = [loc.value for loc in HistoryStorageLocation]
            storage_row = Adw.ComboRow(title="Storage Location")
            storage_row.set_model(Gtk.StringList.new(["Local XDG (~/.local/share/ubuntuhybridai)", "Synced Folder (Nextcloud/Syncthing)", "Google Drive (GVFS)"]))
            storage_row.connect("notify::selected", self._on_storage_changed)
            hist_group.add(storage_row)

            self._retention_vals = [r.value for r in HistoryRetentionPolicy]
            ret_row = Adw.ComboRow(title="Auto-Delete Retention")
            ret_row.set_model(Gtk.StringList.new([r.display_label for r in HistoryRetentionPolicy]))
            ret_row.set_selected(2)  # 30d default
            ret_row.connect("notify::selected", self._on_retention_changed)
            hist_group.add(ret_row)

            enc_row = Adw.SwitchRow(title="Encrypt History at Rest (SHA256-CTR-HMAC)")
            enc_row.connect("notify::active", self._on_encrypt_toggled)
            hist_group.add(enc_row)

            red_row = Adw.SwitchRow(title="Store Redacted Prompts Only")
            red_row.connect("notify::active", self._on_redacted_toggled)
            hist_group.add(red_row)

            clear_row = Adw.ActionRow(title="Clear All Local Chat History")
            clear_btn = Gtk.Button(label="Clear History")
            clear_btn.add_css_class("destructive-action")
            clear_btn.set_valign(Gtk.Align.CENTER)
            clear_btn.connect("clicked", self._on_clear_history)
            clear_row.add_suffix(clear_btn)
            hist_group.add(clear_row)
            page.add(hist_group)

            return page

        def _on_save_ram_key(self, _row: Any) -> None:
            idx = self.key_provider_row.get_selected()
            if 0 <= idx < len(self._key_providers):
                pid = self._key_providers[idx]
                secret = self.api_key_row.get_text().strip()
                self.orchestrator.update_config({"api_keys": {pid: secret}})
                self.api_key_row.set_text("")
                self._toast(f"Loaded RAM-only API key for {pid}")

        def _on_storage_changed(self, row: Any, _param: Any) -> None:
            idx = row.get_selected()
            if 0 <= idx < len(self._storage_vals):
                self.orchestrator.update_config({"history_storage": self._storage_vals[idx]})
                self._refresh_sessions_list()

        def _on_retention_changed(self, row: Any, _param: Any) -> None:
            idx = row.get_selected()
            if 0 <= idx < len(self._retention_vals):
                self.orchestrator.update_config({"history_retention": self._retention_vals[idx]})

        def _on_encrypt_toggled(self, row: Any, _param: Any) -> None:
            self.orchestrator.update_config({"history_encrypt_at_rest": row.get_active()})
            self._toast("History encryption setting updated")

        def _on_redacted_toggled(self, row: Any, _param: Any) -> None:
            self.orchestrator.update_config({"history_redacted_only": row.get_active()})

        def _on_clear_history(self, _btn: Any) -> None:
            cleared = self.orchestrator.history_manager.clear_all()
            self.active_session_id = None
            self._refresh_sessions_list()
            self._toast(f"Cleared {cleared} local chat session(s)")

    class UbuntuHybridApplication(Adw.Application):
        def __init__(self) -> None:
            super().__init__(application_id="org.ubuntuhybridai.Studio")
            self.orchestrator = HybridOrchestrator()

        def do_startup(self) -> None:
            Adw.Application.do_startup(self)
            provider = Gtk.CssProvider()
            provider.load_from_string(_APP_CSS)
            display = Gdk.Display.get_default()
            if display is not None:
                Gtk.StyleContext.add_provider_for_display(
                    display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
                )

        def do_activate(self) -> None:
            win = self.props.active_window
            if not win:
                win = UbuntuHybridWindow(self, self.orchestrator)
            win.present()

        def do_shutdown(self) -> None:
            self.orchestrator.shutdown_all_local_resources()
            Adw.Application.do_shutdown(self)

    return UbuntuHybridApplication()


def main() -> int:
    try:
        app = build_application()
    except Exception as exc:
        print(
            f"UbuntuHybridAI GUI requires PyGObject + GTK 4 + Libadwaita ({exc}).\n"
            "Install on Ubuntu with: sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1"
        )
        return 1
    return int(app.run(None))


if __name__ == "__main__":
    raise SystemExit(main())
