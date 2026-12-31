"""Native Ubuntu Desktop App for UbuntuHybridAI (GTK 4 + Libadwaita · Ubuntu Yaru HIG).

Follows Ubuntu Desktop (Yaru Light/Dark + system accent color) and GNOME HIG:
- `Adw.ApplicationWindow` + `Adw.HeaderBar` + `Adw.ViewSwitcher` + GNOME Primary Menu
- `Adw.NavigationSplitView` for Hybrid Studio (native `.navigation-sidebar` + session search)
- Native Libadwaita `.card` chat message bubbles, 4-Station Pipeline Ribbon, and `Adw.ExpanderRow` receipts
- Native `Adw.PreferencesPage` / `Adw.ActionRow` / `Adw.ComboRow` / `Adw.SwitchRow` for
  Privacy Gate, Ubuntu Hardware Profiler & Local AI, and Providers/XDG History
- Respects Ubuntu system color scheme (`Yaru` / `Yaru-dark` / `accent-color`) automatically

Requires only Ubuntu's built-in PyGObject + GTK 4 + Libadwaita packages:
    sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1
"""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
import threading
from pathlib import Path
from typing import Any, List, Optional

from . import __version__
from .guardian import GuardianPolicy
from .history import HistoryRetentionPolicy, HistoryStorageLocation
from .orchestrator import HybridOrchestrator, TaskExecutionResult
from .profiler import LinuxHardwareProfiler


def _load_gtk() -> tuple[Any, Any, Any, Any, Any]:
    import gi  # type: ignore[import-not-found]

    gi.require_version("Gtk", "4.0")
    gi.require_version("Adw", "1")
    from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # type: ignore[import-not-found]

    return Gtk, Adw, Gdk, Gio, GLib


# Ubuntu Yaru & Libadwaita HIG-compliant semantic CSS:
# Uses exclusively Libadwaita semantic color variables (@accent_bg_color, @accent_color,
# @card_bg_color, @window_fg_color, @success_color, @warning_color) so it adapts
# seamlessly to Ubuntu Yaru Light, Yaru Dark, and the user's chosen Ubuntu accent color.
_UBUNTU_YARU_CSS = """
.yaru-header-pill {
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 11px;
    font-weight: 700;
    background-color: alpha(@accent_bg_color, 0.16);
    color: @accent_color;
}
.station-tile {
    border-radius: 12px;
    padding: 10px 12px;
    background-color: @card_bg_color;
    border: 1px solid alpha(@window_fg_color, 0.10);
}
.station-local {
    border-left: 4px solid @accent_bg_color;
}
.station-shield {
    border-left: 4px solid @success_color;
}
.station-cloud {
    border-left: 4px solid #77216f;
}
.station-title {
    font-size: 12px;
    font-weight: 700;
}
.station-detail {
    font-size: 11px;
    opacity: 0.78;
}
.msg-user {
    border-radius: 16px 16px 4px 16px;
    padding: 10px 14px;
    background-color: alpha(@accent_bg_color, 0.18);
    border: 1px solid alpha(@accent_bg_color, 0.35);
}
.msg-assistant {
    border-radius: 16px 16px 16px 4px;
    padding: 12px 16px;
    background-color: @card_bg_color;
    border: 1px solid alpha(@window_fg_color, 0.10);
}
.msg-meta {
    font-size: 11px;
    font-weight: 600;
    opacity: 0.72;
}
.composer-bar {
    border-radius: 14px;
    padding: 6px 8px;
    background-color: @card_bg_color;
    border: 1px solid alpha(@window_fg_color, 0.14);
}
.status-pill {
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 700;
}
.pill-ok {
    background-color: alpha(@success_color, 0.18);
    color: @success_color;
}
.pill-accent {
    background-color: alpha(@accent_bg_color, 0.18);
    color: @accent_color;
}
.pill-warn {
    background-color: alpha(@warning_color, 0.18);
    color: @warning_color;
}
.pill-muted {
    background-color: alpha(@window_fg_color, 0.08);
    color: alpha(@window_fg_color, 0.72);
}
.mono-detail {
    font-family: monospace;
    font-size: 12px;
}
"""


def _make_pill(Gtk: Any, text: str, style_class: str = "pill-muted") -> Any:
    lbl = Gtk.Label(label=text)
    lbl.add_css_class("status-pill")
    lbl.add_css_class(style_class)
    lbl.set_valign(Gtk.Align.CENTER)
    return lbl


def build_application() -> Any:
    """Constructs the native Ubuntu GTK 4 + Libadwaita `Adw.Application`."""
    Gtk, Adw, Gdk, Gio, GLib = _load_gtk()

    def _esc(text: str) -> str:
        return str(GLib.markup_escape_text(text or ""))

    class UbuntuHybridWindow(Adw.ApplicationWindow):
        def __init__(self, app: Any, orchestrator: HybridOrchestrator) -> None:
            super().__init__(application=app, title="UbuntuHybridAI Studio")
            self.set_default_size(1200, 780)
            self.set_size_request(860, 580)
            self.orchestrator = orchestrator
            self.active_session_id: Optional[str] = None
            self.attached_files: List[tuple[str, str]] = []
            self._running_task = False
            self._session_filter = ""
            self._hw_dynamic_rows: List[Any] = []
            self._model_dynamic_rows: List[Any] = []
            self._provider_dynamic_rows: List[Any] = []

            self.toast_overlay = Adw.ToastOverlay()
            toolbar_view = Adw.ToolbarView()

            # Top Adwaita HeaderBar (matches Ubuntu Settings / App Center)
            header = Adw.HeaderBar()
            self.view_stack = Adw.ViewStack()
            switcher = Adw.ViewSwitcher()
            switcher.set_stack(self.view_stack)
            switcher.set_policy(Adw.ViewSwitcherPolicy.WIDE)
            header.set_title_widget(switcher)

            # Left: Compact Ubuntu hardware pill
            hw = LinuxHardwareProfiler.get_static_hardware_info()
            gpu_tag = str(hw["gpu_backend"]).replace("vulkan_", "Vulkan ")
            if hw.get("npu_available"):
                gpu_tag += " · NPU"
            hw_pill = Gtk.Label(label=f"U⇄AI · {hw['total_memory_gb']} GB · {gpu_tag}")
            hw_pill.add_css_class("yaru-header-pill")
            header.pack_start(hw_pill)

            # Right: Native GNOME Primary Menu (open-menu-symbolic)
            menu_btn = Gtk.MenuButton(
                icon_name="open-menu-symbolic",
                tooltip_text="Main Menu",
            )
            menu = Gio.Menu()
            theme_section = Gio.Menu()
            theme_section.append("Follow Ubuntu Theme", "app.theme::system")
            theme_section.append("Ubuntu Light", "app.theme::light")
            theme_section.append("Ubuntu Dark", "app.theme::dark")
            menu.append_section("Appearance", theme_section)

            util_section = Gio.Menu()
            util_section.append("Open Local History Folder", "app.open-history")
            util_section.append("About UbuntuHybridAI", "app.about")
            menu.append_section(None, util_section)
            menu_btn.set_menu_model(menu)
            header.pack_end(menu_btn)

            toolbar_view.add_top_bar(header)

            # 4 native Adwaita views
            self.view_stack.add_titled_with_icon(
                self._build_studio_page(),
                "studio",
                "Hybrid Studio",
                "computer-symbolic",
            )
            self.view_stack.add_titled_with_icon(
                self._build_privacy_page(),
                "privacy",
                "Privacy Gate",
                "security-high-symbolic",
            )
            self.view_stack.add_titled_with_icon(
                self._build_hardware_page(),
                "hardware",
                "Hardware & Local AI",
                "utilities-system-monitor-symbolic",
            )
            self.view_stack.add_titled_with_icon(
                self._build_settings_page(),
                "settings",
                "Providers & History",
                "preferences-system-symbolic",
            )

            toolbar_view.set_content(self.view_stack)
            self.toast_overlay.set_child(toolbar_view)
            self.set_content(self.toast_overlay)

            self._refresh_sessions_list()
            self._refresh_hardware_view()
            self._refresh_provider_rows()

        def _toast(self, message: str) -> None:
            self.toast_overlay.add_toast(Adw.Toast.new(message))

        def _clear_box(self, box: Any) -> None:
            child = box.get_first_child()
            while child is not None:
                nxt = child.get_next_sibling()
                box.remove(child)
                child = nxt

        # ------------------------------------------------------------------
        # View 1: Hybrid Studio (Adw.NavigationSplitView + Yaru Chat Cards)
        # ------------------------------------------------------------------
        def _build_studio_page(self) -> Any:
            split = Adw.NavigationSplitView()
            split.set_min_sidebar_width(250)
            split.set_max_sidebar_width(310)
            split.set_sidebar_width_fraction(0.24)

            # Sidebar NavigationPage (native GNOME .navigation-sidebar)
            sb_toolbar = Adw.ToolbarView()
            sb_header = Adw.HeaderBar()
            sb_header.set_show_end_title_buttons(False)
            sb_header.set_show_start_title_buttons(False)
            sb_header.set_title_widget(Gtk.Label(label="Conversations", css_classes=["heading"]))

            new_btn = Gtk.Button(icon_name="list-add-symbolic", tooltip_text="New Chat")
            new_btn.add_css_class("suggested-action")
            new_btn.connect("clicked", self._on_new_chat)
            sb_header.pack_start(new_btn)

            export_btn = Gtk.Button(
                icon_name="document-save-symbolic",
                tooltip_text="Export active chat to Shared Markdown",
            )
            export_btn.connect("clicked", self._on_export_chat)
            sb_header.pack_end(export_btn)
            sb_toolbar.add_top_bar(sb_header)

            sb_body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
            sb_body.set_margin_top(8)
            sb_body.set_margin_bottom(10)
            sb_body.set_margin_start(8)
            sb_body.set_margin_end(8)

            search_entry = Gtk.SearchEntry(placeholder_text="Filter local chats…")
            search_entry.connect("search-changed", self._on_session_search_changed)
            sb_body.append(search_entry)

            self.session_listbox = Gtk.ListBox()
            self.session_listbox.set_selection_mode(Gtk.SelectionMode.SINGLE)
            self.session_listbox.add_css_class("navigation-sidebar")
            self.session_listbox.connect("row-selected", self._on_session_selected)

            sess_scroll = Gtk.ScrolledWindow()
            sess_scroll.set_vexpand(True)
            sess_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            sess_scroll.set_child(self.session_listbox)
            sb_body.append(sess_scroll)

            sb_toolbar.set_content(sb_body)
            split.set_sidebar(Adw.NavigationPage.new(sb_toolbar, "Conversations"))

            # Content NavigationPage
            content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            content_box.set_margin_top(12)
            content_box.set_margin_bottom(12)
            content_box.set_margin_start(14)
            content_box.set_margin_end(14)

            # Top Compute Controls Bar (wrapped in clean box)
            controls = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self._mode_values = ["hybrid", "local", "auto", "cloud"]
            self.mode_dropdown = Gtk.DropDown.new_from_strings(
                ["Hybrid · Privacy Gate", "Fully Local", "Smart Auto", "Cloud · Sanitized"]
            )
            self.mode_dropdown.set_tooltip_text("Compute Mode")
            self.mode_dropdown.connect("notify::selected", self._on_mode_changed)
            controls.append(self.mode_dropdown)

            self._provider_values = [p["id"] for p in self.orchestrator.list_cloud_providers()] + ["consensus"]
            self.provider_dropdown = Gtk.DropDown.new_from_strings(self._provider_values)
            self.provider_dropdown.set_tooltip_text("Cloud AI Provider (Stateless store=false)")
            self.provider_dropdown.connect("notify::selected", self._on_provider_changed)
            controls.append(self.provider_dropdown)

            self._local_values = ["ollama", "llama_cpp", "lmstudio", "vllm", "litert"]
            self.local_dropdown = Gtk.DropDown.new_from_strings(self._local_values)
            self.local_dropdown.set_tooltip_text("On-Device Ubuntu Local Backend")
            self.local_dropdown.connect("notify::selected", self._on_local_backend_changed)
            controls.append(self.local_dropdown)

            spacer = Gtk.Box()
            spacer.set_hexpand(True)
            controls.append(spacer)

            self.attach_label = Gtk.Label(label="0 files")
            self.attach_label.add_css_class("dim-label")
            controls.append(self.attach_label)

            attach_btn = Gtk.Button(label="Attach File", icon_name="mail-attachment-symbolic")
            attach_btn.connect("clicked", self._on_attach_file)
            controls.append(attach_btn)
            content_box.append(controls)

            # 4-Station Pipeline Ribbon
            self.stations_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            self.stations_box.set_homogeneous(True)
            self._render_station_placeholders()
            content_box.append(self.stations_box)

            # Chat message feed inside Adw.Clamp + Gtk.ScrolledWindow
            self.messages_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
            self.messages_box.set_margin_top(6)
            self.messages_box.set_margin_bottom(6)
            self._show_welcome_state()

            clamp = Adw.Clamp()
            clamp.set_maximum_size(860)
            clamp.set_child(self.messages_box)

            self.chat_scroll = Gtk.ScrolledWindow()
            self.chat_scroll.set_vexpand(True)
            self.chat_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            self.chat_scroll.set_child(clamp)
            content_box.append(self.chat_scroll)

            # Native Adw.ExpanderRow for Execution Receipt & Sanitized Cloud Payload
            receipt_list = Gtk.ListBox()
            receipt_list.set_selection_mode(Gtk.SelectionMode.NONE)
            receipt_list.add_css_class("boxed-list")

            self.receipt_expander = Adw.ExpanderRow(
                title=_esc("Execution Receipt & Sanitized Cloud Payload"),
                subtitle=_esc("Zero Cloud History (store=false) · SHA-256 verified"),
            )
            self.receipt_expander.add_prefix(Gtk.Image.new_from_icon_name("security-high-symbolic"))

            self.receipt_meta_row = Adw.ActionRow(
                title=_esc("Waiting for first task"),
                subtitle=_esc("Run a prompt to inspect PII counts, SHA-256 signatures, and outbound cloud text."),
            )
            self.receipt_payload_row = Adw.ActionRow(
                title=_esc("Sanitized Outbound Cloud Payload"),
                subtitle=_esc("(none yet)"),
            )
            self.receipt_expander.add_row(self.receipt_meta_row)
            self.receipt_expander.add_row(self.receipt_payload_row)
            receipt_list.append(self.receipt_expander)
            content_box.append(receipt_list)

            # Yaru-styled Bottom Composer Bar
            composer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            composer.add_css_class("composer-bar")

            self.prompt_entry = Gtk.Entry(
                placeholder_text="Ask anything… PII & secrets are masked on this Ubuntu PC before any cloud call",
            )
            self.prompt_entry.set_hexpand(True)
            self.prompt_entry.set_has_frame(False)
            self.prompt_entry.connect("activate", self._on_run_clicked)
            composer.append(self.prompt_entry)

            self.run_spinner = Gtk.Spinner()
            composer.append(self.run_spinner)

            self.run_btn = Gtk.Button(label="Run")
            self.run_btn.add_css_class("suggested-action")
            self.run_btn.add_css_class("pill")
            self.run_btn.connect("clicked", self._on_run_clicked)
            composer.append(self.run_btn)
            content_box.append(composer)

            split.set_content(Adw.NavigationPage.new(content_box, "Hybrid Studio"))
            return split

        def _show_welcome_state(self) -> None:
            self._clear_box(self.messages_box)
            status = Adw.StatusPage(
                icon_name="ubuntuhybridai",
                title="UbuntuHybridAI Studio",
                description=(
                    "Run tasks 100% locally on your Ubuntu PC, or combine local private file "
                    "analysis with stateless Cloud AI protected by an on-device Privacy Gate."
                ),
            )
            self.messages_box.append(status)
            self._showing_welcome = True

        def _append_message_card(
            self,
            role: str,
            text: str,
            meta: str = "",
            badge_text: str = "",
            badge_style: str = "pill-accent",
        ) -> None:
            if getattr(self, "_showing_welcome", False):
                self._clear_box(self.messages_box)
                self._showing_welcome = False

            outer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
            card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            card.add_css_class("msg-user" if role == "user" else "msg-assistant")

            hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            who = Gtk.Label(label="You" if role == "user" else "UbuntuHybridAI")
            who.add_css_class("msg-meta")
            who.set_xalign(0)
            hdr.append(who)
            if meta:
                m_lbl = Gtk.Label(label=f"· {meta}")
                m_lbl.add_css_class("dim-label")
                m_lbl.add_css_class("caption")
                hdr.append(m_lbl)
            if badge_text:
                hdr.append(_make_pill(Gtk, badge_text, badge_style))
            card.append(hdr)

            body = Gtk.Label(label=text)
            body.set_xalign(0)
            body.set_wrap(True)
            body.set_selectable(True)
            card.append(body)

            if role == "user":
                spacer = Gtk.Box()
                spacer.set_hexpand(True)
                outer.append(spacer)
                card.set_size_request(260, -1)
                outer.append(card)
            else:
                card.set_hexpand(True)
                outer.append(card)

            self.messages_box.append(outer)
            GLib.idle_add(self._scroll_chat_bottom)

        def _scroll_chat_bottom(self) -> bool:
            adj = self.chat_scroll.get_vadjustment()
            if adj is not None:
                adj.set_value(adj.get_upper())
            return False

        def _render_station_placeholders(self) -> None:
            self._clear_box(self.stations_box)
            specs = [
                ("1. This Ubuntu PC", "Local analysis & BM25 RAG", "computer-symbolic", "station-local"),
                ("2. Privacy Gate", "On-device PII & secret mask", "security-high-symbolic", "station-shield"),
                ("3. Cloud Models", "Stateless (store=false)", "weather-overcast-symbolic", "station-cloud"),
                ("4. Result", "Local PIIVault restore", "emblem-ok-symbolic", "station-local"),
            ]
            for title, detail, icon_name, css in specs:
                card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
                card.add_css_class("station-tile")
                card.add_css_class(css)
                top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
                top.append(Gtk.Image.new_from_icon_name(icon_name))
                t_lbl = Gtk.Label(label=title)
                t_lbl.set_xalign(0)
                t_lbl.add_css_class("station-title")
                top.append(t_lbl)
                card.append(top)
                d_lbl = Gtk.Label(label=detail)
                d_lbl.set_xalign(0)
                d_lbl.set_wrap(True)
                d_lbl.add_css_class("station-detail")
                card.append(d_lbl)
                self.stations_box.append(card)

        def _render_stations(self, result: TaskExecutionResult) -> None:
            self._clear_box(self.stations_box)
            icon_map = {
                "this_pc": "computer-symbolic",
                "privacy_gate": "security-high-symbolic",
                "cloud": "weather-overcast-symbolic",
                "result": "emblem-ok-symbolic",
            }
            for st in result.stations:
                card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
                card.add_css_class("station-tile")
                css = (
                    "station-shield"
                    if st.locality == "shield"
                    else ("station-cloud" if st.locality == "cloud" else "station-local")
                )
                card.add_css_class(css)
                top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
                top.append(Gtk.Image.new_from_icon_name(icon_map.get(st.station_id, "emblem-ok-symbolic")))
                t_lbl = Gtk.Label(label=f"{st.station_index}. {st.label} · {st.duration_ms}ms")
                t_lbl.set_xalign(0)
                t_lbl.add_css_class("station-title")
                top.append(t_lbl)
                card.append(top)
                d_lbl = Gtk.Label(label=st.title)
                d_lbl.set_xalign(0)
                d_lbl.set_wrap(True)
                d_lbl.add_css_class("station-detail")
                card.append(d_lbl)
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
            self.attach_label.set_text("0 files")
            self._show_welcome_state()
            self._render_station_placeholders()
            self.receipt_meta_row.set_title("Waiting for first task")
            self.receipt_meta_row.set_subtitle("Run a prompt to inspect PII counts and SHA-256 receipt.")
            self.receipt_payload_row.set_subtitle("(none yet)")

        def _on_export_chat(self, _btn: Any) -> None:
            if not self.active_session_id:
                self._toast("No active saved chat to export yet.")
                return
            out_path = self.orchestrator.history_manager.export_session_to_shared_folder(
                self.active_session_id, use_sanitized=True
            )
            self._toast(f"Exported sanitized Markdown to {out_path}" if out_path else "Unable to export session.")

        def _on_attach_file(self, _btn: Any) -> None:
            dialog = Gtk.FileDialog(title="Attach Local File for On-Device Analysis")

            def _done(dlg: Any, res: Any) -> None:
                try:
                    gfile = dlg.open_finish(res)
                    path = gfile.get_path() if gfile else None
                    if path and os.path.isfile(path):
                        raw = Path(path).read_text(encoding="utf-8", errors="replace")[:32_000]
                        self.attached_files.append((os.path.basename(path), raw))
                        self.attach_label.set_text(f"{len(self.attached_files)} file(s)")
                        self._toast(f"Attached {os.path.basename(path)} for Station 1 analysis")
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
            self._append_message_card("user", prompt, meta=self.orchestrator.config.compute_mode.value.upper())

            inline_ctx = "\n\n".join(f"--- {name} ---\n{content}" for name, content in self.attached_files)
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
            r = result.receipt
            badge = "100% Local" if r.nothing_left_device else f"Hybrid · {r.pii_flagged_count} PII Masked"
            b_style = "pill-ok" if r.nothing_left_device else "pill-accent"
            self._append_message_card(
                "assistant",
                result.final_output,
                meta=r.cloud_models_used if not r.nothing_left_device else r.local_model_used,
                badge_text=badge,
                badge_style=b_style,
            )

            self.receipt_expander.set_subtitle(
                _esc(f"Mode: {r.mode_executed} · Masked: {r.pii_flagged_count} · Restored: {r.pii_restored_count} · Zero Cloud History")
            )
            self.receipt_meta_row.set_title(_esc(f"Receipt SHA-256: {r.receipt_signature_sha256[:24]}…"))
            self.receipt_meta_row.set_subtitle(
                _esc(f"Local: {r.local_model_used} | Cloud: {r.cloud_models_used} | Categories: {', '.join(r.pii_categories) or 'none'}")
            )
            self.receipt_payload_row.set_subtitle(
                _esc((result.cloud_prompt_sent or "(none — stayed 100% on this Ubuntu PC)")[:380])
            )
            self._refresh_sessions_list()
            return False

        def _on_session_search_changed(self, entry: Any) -> None:
            self._session_filter = entry.get_text().strip().lower()
            self._refresh_sessions_list()

        def _refresh_sessions_list(self) -> None:
            child = self.session_listbox.get_first_child()
            while child is not None:
                nxt = child.get_next_sibling()
                self.session_listbox.remove(child)
                child = nxt
            sessions = self.orchestrator.history_manager.load_sessions()
            for s in sessions:
                if self._session_filter and self._session_filter not in s.title.lower():
                    continue
                row = Adw.ActionRow(
                    title=_esc(s.title),
                    subtitle=_esc(f"{len(s.messages)} msgs · {s.retention_policy}"),
                )
                row._session_id = s.session_id
                del_btn = Gtk.Button(icon_name="user-trash-symbolic", tooltip_text="Delete conversation")
                del_btn.add_css_class("flat")
                del_btn.set_valign(Gtk.Align.CENTER)
                del_btn.connect("clicked", self._on_delete_session, s.session_id)
                row.add_suffix(del_btn)
                self.session_listbox.append(row)

        def _on_delete_session(self, _btn: Any, session_id: str) -> None:
            self.orchestrator.history_manager.delete_session(session_id)
            if self.active_session_id == session_id:
                self._on_new_chat(None)
            self._refresh_sessions_list()
            self._toast("Deleted conversation")

        def _on_session_selected(self, _listbox: Any, row: Any) -> None:
            if row is None or not hasattr(row, "_session_id"):
                return
            sid = row._session_id
            for s in self.orchestrator.history_manager.load_sessions():
                if s.session_id == sid:
                    self.active_session_id = sid
                    self._clear_box(self.messages_box)
                    self._showing_welcome = False
                    for m in s.messages:
                        self._append_message_card(
                            m.role,
                            m.content,
                            meta=m.compute_mode.upper(),
                            badge_text=(f"{m.pii_masked_count} PII Masked" if m.pii_masked_count else ""),
                        )
                    break

        # ------------------------------------------------------------------
        # View 2: Privacy Gate (Native Adw.PreferencesPage)
        # ------------------------------------------------------------------
        def _build_privacy_page(self) -> Any:
            page = Adw.PreferencesPage()

            policy_group = Adw.PreferencesGroup(
                title="On-Device Privacy Gate Policy",
                description="Scans prompts and attached workspace files locally on Ubuntu before any cloud call.",
            )
            self._policy_values = [p.value for p in GuardianPolicy]
            policy_row = Adw.ComboRow(title="PII Handling Mode")
            policy_row.add_prefix(Gtk.Image.new_from_icon_name("security-high-symbolic"))
            policy_row.set_model(
                Gtk.StringList.new(
                    ["Reversible Mask ([PERSON_1])", "Strict Redact (No Restore)", "Force Local When PII Detected"]
                )
            )
            policy_row.connect("notify::selected", self._on_policy_changed)
            policy_group.add(policy_row)

            self.custom_terms_row = Adw.EntryRow(title="Custom Sensitive Terms (comma-separated)")
            self.custom_terms_row.set_show_apply_button(True)
            self.custom_terms_row.connect("apply", self._on_terms_apply)
            policy_group.add(self.custom_terms_row)

            self.allowlist_row = Adw.EntryRow(title="Allowlist Terms (comma-separated)")
            self.allowlist_row.set_show_apply_button(True)
            self.allowlist_row.connect("apply", self._on_terms_apply)
            policy_group.add(self.allowlist_row)
            page.add(policy_group)

            sandbox_group = Adw.PreferencesGroup(
                title="Live Privacy Gate Sandbox",
                description="Preview exactly what leaves this Ubuntu PC and how values are restored locally.",
            )
            self.sandbox_input = Adw.EntryRow(title="Sample Text to Scan")
            self.sandbox_input.set_text(
                "Prepared for Jane Doe (jane@acme.org, 415-555-0199) with key sk-demo1234567890abcdef1234"
            )
            scan_btn = Gtk.Button(label="Scan")
            scan_btn.add_css_class("suggested-action")
            scan_btn.set_valign(Gtk.Align.CENTER)
            scan_btn.connect("clicked", self._on_sandbox_scan)
            self.sandbox_input.add_suffix(scan_btn)
            sandbox_group.add(self.sandbox_input)

            self.sandbox_status_row = Adw.ActionRow(
                title="Detected Entities",
                subtitle="Click Scan to audit sample text on-device.",
            )
            self.sandbox_status_row.add_prefix(Gtk.Image.new_from_icon_name("dialog-information-symbolic"))
            sandbox_group.add(self.sandbox_status_row)

            self.sandbox_cloud_row = Adw.ActionRow(
                title="Sanitized Cloud Payload",
                subtitle="(nothing scanned yet)",
            )
            self.sandbox_cloud_row.add_prefix(Gtk.Image.new_from_icon_name("weather-overcast-symbolic"))
            sandbox_group.add(self.sandbox_cloud_row)

            self.sandbox_restored_row = Adw.ActionRow(
                title="Restored Locally from PIIVault",
                subtitle="(nothing scanned yet)",
            )
            self.sandbox_restored_row.add_prefix(Gtk.Image.new_from_icon_name("emblem-ok-symbolic"))
            sandbox_group.add(self.sandbox_restored_row)

            page.add(sandbox_group)
            return page

        def _on_policy_changed(self, row: Any, _param: Any) -> None:
            idx = row.get_selected()
            if 0 <= idx < len(self._policy_values):
                self.orchestrator.update_config({"guardian_policy": self._policy_values[idx]})
                self._toast(f"Privacy Gate set to {self._policy_values[idx]}")

        def _on_terms_apply(self, _row: Any) -> None:
            custom = [t.strip() for t in self.custom_terms_row.get_text().split(",") if t.strip()]
            allow = [t.strip() for t in self.allowlist_row.get_text().split(",") if t.strip()]
            self.orchestrator.update_config({"custom_sensitive_terms": custom, "allowlist_terms": allow})
            self._toast("Saved Privacy Gate custom terms & allowlist")

        def _on_sandbox_scan(self, _btn: Any) -> None:
            sample = self.sandbox_input.get_text()
            red = self.orchestrator.guardian.redact(sample)
            restored, rest_n = self.orchestrator.guardian.restore(red.sanitized_text)
            cats = ", ".join(red.categories) or "none"
            self.sandbox_status_row.set_subtitle(
                _esc(f"{red.pii_count} sensitive item(s) flagged ({cats}) · Forced local: {red.forced_local}")
            )
            self.sandbox_cloud_row.set_subtitle(_esc(red.sanitized_text))
            self.sandbox_restored_row.set_subtitle(_esc(f"{restored} ({rest_n} restored locally)"))

        # ------------------------------------------------------------------
        # View 3: Ubuntu Hardware Profiler & Local AI (Native Adw.ActionRows)
        # ------------------------------------------------------------------
        def _build_hardware_page(self) -> Any:
            page = Adw.PreferencesPage()

            self.hw_group = Adw.PreferencesGroup(
                title=_esc("Ubuntu System & Accelerator Profile"),
                description=_esc("Live zero-root CPU, RAM, GPU, NPU, thermal, and local inference telemetry."),
            )
            btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            ref_btn = Gtk.Button(icon_name="view-refresh-symbolic", tooltip_text="Refresh Hardware")
            ref_btn.connect("clicked", lambda _b: self._refresh_hardware_view())
            btn_box.append(ref_btn)

            self.bench_btn = Gtk.Button(label="Run Benchmark")
            self.bench_btn.add_css_class("suggested-action")
            self.bench_btn.connect("clicked", self._on_run_benchmark)
            btn_box.append(self.bench_btn)
            self.hw_group.set_header_suffix(btn_box)
            page.add(self.hw_group)

            self.bench_group = Adw.PreferencesGroup(title="On-Device Inference Benchmark")
            self.bench_row = Adw.ActionRow(
                title="Not run yet",
                subtitle="Click 'Run Benchmark' to measure TTFT, Prefill tok/s, and Decode tok/s.",
            )
            self.bench_row.add_prefix(Gtk.Image.new_from_icon_name("utilities-system-monitor-symbolic"))
            self.bench_group.add(self.bench_row)
            page.add(self.bench_group)

            self.models_group = Adw.PreferencesGroup(
                title="Hardware-Matched Local Models",
                description="Sized automatically to your Ubuntu PC's available RAM/VRAM budget.",
            )
            page.add(self.models_group)
            return page

        def _refresh_hardware_view(self) -> None:
            for r in self._hw_dynamic_rows:
                self.hw_group.remove(r)
            self._hw_dynamic_rows.clear()
            for r in self._model_dynamic_rows:
                self.models_group.remove(r)
            self._model_dynamic_rows.clear()

            prof = LinuxHardwareProfiler.profile(
                security_settings=self.orchestrator.get_model_security_settings()
            )
            temp_s = f"{prof.cpu_temp_celsius:.1f}°C" if prof.cpu_temp_celsius is not None else "n/a"

            rows_spec = [
                ("OS & Kernel", f"{prof.os_name} · Linux {prof.kernel_version} ({prof.architecture})", "computer-symbolic", prof.hardware_tier, "pill-muted"),
                ("Processor", f"{prof.cpu_brand} ({prof.cpu_cores_physical}P / {prof.cpu_cores_total}T)", "application-x-executable-symbolic", f"{prof.cpu_busy_percent}% load", "pill-accent"),
                ("Graphics (GPU)", f"{prof.gpu_name} · VRAM {prof.gpu_vram_gb:.1f} GB", "video-display-symbolic", prof.gpu_backend, "pill-ok" if prof.gpu_backend != "cpu_only" else "pill-muted"),
                ("AI Accelerator (NPU)", prof.npu_name if prof.npu_available else "Not detected on this system", "applications-science-symbolic", "READY" if prof.npu_available else "N/A", "pill-ok" if prof.npu_available else "pill-muted"),
                ("Memory & Budget", f"{prof.total_memory_gb} GB RAM · {prof.available_memory_gb:.1f} GB free · Inference budget {prof.inference_budget_gb:.1f} GB", "drive-harddisk-symbolic", f"{prof.memory_used_percent}% used", "pill-warn" if prof.memory_used_percent >= 80 else "pill-ok"),
                ("Thermal & Guardrail", f"Thermal: {prof.thermal_state} ({temp_s}) · Pressure: {prof.memory_pressure_level}" + (f" · {prof.guardrail_reason}" if prof.guardrail_triggered else ""), "weather-clear-symbolic", "GUARDRAIL" if prof.guardrail_triggered else prof.thermal_state.upper(), "pill-warn" if prof.guardrail_triggered else "pill-ok"),
                ("Local Runtime", f"Ollama: {'running' if prof.ollama_running else 'stopped'} · llama.cpp: {'installed' if prof.llama_cpp_available else 'not found'} · Selected: {prof.selected_local_model}", "network-server-symbolic", "ONLINE" if prof.ollama_running else "OFFLINE", "pill-ok" if prof.ollama_running else "pill-muted"),
            ]
            for title, subtitle, icon, badge, bstyle in rows_spec:
                row = Adw.ActionRow(title=_esc(title), subtitle=_esc(subtitle))
                row.add_prefix(Gtk.Image.new_from_icon_name(icon))
                row.add_suffix(_make_pill(Gtk, badge, bstyle))
                self.hw_group.add(row)
                self._hw_dynamic_rows.append(row)

            for rec in prof.recommendations:
                row = Adw.ActionRow(
                    title=_esc(f"{rec.model_id}  ({rec.parameter_count} · {rec.quantization})"),
                    subtitle=_esc(f"~{rec.estimated_memory_gb} GB · {rec.expected_tps_range} — {rec.rationale}"),
                )
                row.add_prefix(Gtk.Image.new_from_icon_name("package-x-generic-symbolic"))
                if rec.is_ready_locally:
                    row.add_suffix(_make_pill(Gtk, "CACHED", "pill-ok"))
                elif rec.fits_in_memory_budget:
                    row.add_suffix(_make_pill(Gtk, "FITS", "pill-accent"))
                else:
                    row.add_suffix(_make_pill(Gtk, "LARGE", "pill-warn"))
                self.models_group.add(row)
                self._model_dynamic_rows.append(row)

        def _on_run_benchmark(self, _btn: Any) -> None:
            self.bench_btn.set_sensitive(False)
            self.bench_row.set_title("Running Ubuntu local inference benchmark…")

            def _worker() -> None:
                res = LinuxHardwareProfiler.run_benchmark()
                GLib.idle_add(self._on_benchmark_done, res)

            threading.Thread(target=_worker, daemon=True).start()

        def _on_benchmark_done(self, res: Any) -> bool:
            self.bench_btn.set_sensitive(True)
            self.bench_row.set_title(_esc(f"{res.model_id} — {res.decode_tps} tok/s decode ({res.backend})"))
            self.bench_row.set_subtitle(
                _esc(f"TTFT: {res.ttft_ms} ms · Prefill: {res.prefill_tps} tok/s · Peak RAM: {res.peak_memory_gb} GB · Thermal: {res.thermal_state}")
            )
            return False

        # ------------------------------------------------------------------
        # View 4: Cloud Providers, Security & XDG History
        # ------------------------------------------------------------------
        def _build_settings_page(self) -> Any:
            page = Adw.PreferencesPage()

            # RAM-only API credentials
            key_group = Adw.PreferencesGroup(
                title="Cloud AI Credentials (RAM-Only)",
                description="Session keys stay strictly in memory and are wiped when UbuntuHybridAI exits.",
            )
            self._key_providers = [p["id"] for p in self.orchestrator.list_cloud_providers()]
            self.key_provider_row = Adw.ComboRow(title="Cloud Provider")
            self.key_provider_row.set_model(Gtk.StringList.new(self._key_providers))
            key_group.add(self.key_provider_row)

            self.api_key_row = Adw.PasswordEntryRow(title="Session API Key")
            self.api_key_row.set_show_apply_button(True)
            self.api_key_row.connect("apply", self._on_save_ram_key)
            key_group.add(self.api_key_row)

            self.providers_expander = Adw.ExpanderRow(
                title="All Supported Cloud AI Providers",
                subtitle="Every provider is gated by Station 2 Privacy Gate with zero cloud history.",
            )
            key_group.add(self.providers_expander)
            page.add(key_group)

            # Local Backend & Supply-Chain Security
            local_group = Adw.PreferencesGroup(
                title=_esc("Local Runtime & Model Supply-Chain Security"),
                description=_esc("Strict mode enforces trust_remote_code=False and blocks pickle/executable artifacts."),
            )
            self.local_url_row = Adw.EntryRow(title="Local OpenAI-Compatible Endpoint URL")
            self.local_url_row.set_text(self.orchestrator.config.local_base_url)
            self.local_url_row.set_show_apply_button(True)
            self.local_url_row.connect("apply", self._on_local_settings_apply)
            local_group.add(self.local_url_row)

            self.local_model_row = Adw.EntryRow(title="Local Model Override (blank = auto-select)")
            self.local_model_row.set_text(self.orchestrator.config.local_model)
            self.local_model_row.set_show_apply_button(True)
            self.local_model_row.connect("apply", self._on_local_settings_apply)
            local_group.add(self.local_model_row)

            sec_row = Adw.SwitchRow(
                title="Strict Local-Verified Only Mode",
                subtitle="Allow only local Ollama models and verified local directories (blocks remote HF repos).",
            )
            sec_row.set_active(self.orchestrator.config.local_verified_only)
            sec_row.connect("notify::active", self._on_strict_local_toggled)
            local_group.add(sec_row)
            page.add(local_group)

            # Zero-Cloud XDG Prompt History
            hist_group = Adw.PreferencesGroup(
                title=_esc("Zero-Cloud Prompt History & XDG Storage"),
                description=_esc(f"Active path: {self.orchestrator.history_manager.active_file_path}"),
            )
            self._storage_vals = [loc.value for loc in HistoryStorageLocation]
            storage_row = Adw.ComboRow(title="Storage Destination")
            storage_row.set_model(
                Gtk.StringList.new(
                    [
                        "Local XDG (~/.local/share/ubuntuhybridai)",
                        "Synced Folder (Nextcloud / Syncthing)",
                        "Google Drive (GNOME Online Accounts GVFS)",
                    ]
                )
            )
            storage_row.connect("notify::selected", self._on_storage_changed)
            hist_group.add(storage_row)

            self._retention_vals = [r.value for r in HistoryRetentionPolicy]
            ret_row = Adw.ComboRow(title="Auto-Delete Retention")
            ret_row.set_model(Gtk.StringList.new([r.display_label for r in HistoryRetentionPolicy]))
            ret_row.set_selected(2)
            ret_row.connect("notify::selected", self._on_retention_changed)
            hist_group.add(ret_row)

            enc_row = Adw.SwitchRow(
                title="Encrypt History at Rest",
                subtitle="Authenticated SHA256-CTR-HMAC encryption with chmod 600 local key.",
            )
            enc_row.connect("notify::active", self._on_encrypt_toggled)
            hist_group.add(enc_row)

            red_row = Adw.SwitchRow(
                title="Store Redacted Prompts Only",
                subtitle="Save Privacy Gate sanitized prompts instead of raw PII text.",
            )
            red_row.connect("notify::active", self._on_redacted_toggled)
            hist_group.add(red_row)

            clear_row = Adw.ActionRow(
                title="Clear All Local Chat History",
                subtitle="Permanently removes saved conversations from local storage.",
            )
            clear_btn = Gtk.Button(label="Clear History")
            clear_btn.add_css_class("destructive-action")
            clear_btn.set_valign(Gtk.Align.CENTER)
            clear_btn.connect("clicked", self._on_clear_history)
            clear_row.add_suffix(clear_btn)
            hist_group.add(clear_row)
            page.add(hist_group)

            return page

        def _refresh_provider_rows(self) -> None:
            for r in self._provider_dynamic_rows:
                self.providers_expander.remove(r)
            self._provider_dynamic_rows.clear()
            for p in self.orchestrator.list_cloud_providers():
                row = Adw.ActionRow(
                    title=_esc(f"{p['name']} ({p['id']})"),
                    subtitle=_esc(f"{p['default_model']} · {p['protocol']}"),
                )
                ready = bool(p.get("configured", False))
                row.add_suffix(_make_pill(Gtk, "READY" if ready else "NOT SET", "pill-ok" if ready else "pill-muted"))
                self.providers_expander.add_row(row)
                self._provider_dynamic_rows.append(row)

        def _on_save_ram_key(self, _row: Any) -> None:
            idx = self.key_provider_row.get_selected()
            if 0 <= idx < len(self._key_providers):
                pid = self._key_providers[idx]
                secret = self.api_key_row.get_text().strip()
                self.orchestrator.update_config({"api_keys": {pid: secret}})
                self.api_key_row.set_text("")
                self._refresh_provider_rows()
                self._toast(f"Loaded RAM-only session key for {pid}")

        def _on_local_settings_apply(self, _row: Any) -> None:
            self.orchestrator.update_config(
                {
                    "local_base_url": self.local_url_row.get_text().strip(),
                    "local_model": self.local_model_row.get_text().strip(),
                }
            )
            self._toast("Updated local runtime settings")

        def _on_strict_local_toggled(self, row: Any, _param: Any) -> None:
            self.orchestrator.update_config(
                {"local_verified_only": row.get_active(), "persist_security_settings": True}
            )
            self._toast("Updated local model supply-chain policy")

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
            self._toast("History encryption updated")

        def _on_redacted_toggled(self, row: Any, _param: Any) -> None:
            self.orchestrator.update_config({"history_redacted_only": row.get_active()})

        def _on_clear_history(self, _btn: Any) -> None:
            cleared = self.orchestrator.history_manager.clear_all()
            self.active_session_id = None
            self._show_welcome_state()
            self._refresh_sessions_list()
            self._toast(f"Cleared {cleared} local conversation(s)")

    class UbuntuHybridApplication(Adw.Application):
        def __init__(self) -> None:
            super().__init__(application_id="org.ubuntuhybridai.Studio")
            self.orchestrator = HybridOrchestrator()

        def do_startup(self) -> None:
            Adw.Application.do_startup(self)
            Gtk.Window.set_default_icon_name("ubuntuhybridai")

            # Follow Ubuntu's system light/dark & Yaru accent color by default
            Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.DEFAULT)

            provider = Gtk.CssProvider()
            provider.load_from_string(_UBUNTU_YARU_CSS)
            display = Gdk.Display.get_default()
            if display is not None:
                Gtk.StyleContext.add_provider_for_display(
                    display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
                )

            # Register GNOME primary menu actions
            theme_action = Gio.SimpleAction.new_stateful(
                "theme", GLib.VariantType.new("s"), GLib.Variant.new_string("system")
            )
            theme_action.connect("activate", self._on_theme_action)
            self.add_action(theme_action)

            open_hist = Gio.SimpleAction.new("open-history", None)
            open_hist.connect("activate", self._on_open_history)
            self.add_action(open_hist)

            about_action = Gio.SimpleAction.new("about", None)
            about_action.connect("activate", self._on_about)
            self.add_action(about_action)

        def _on_theme_action(self, action: Any, param: Any) -> None:
            choice = param.get_string()
            action.set_state(param)
            mgr = Adw.StyleManager.get_default()
            if choice == "light":
                mgr.set_color_scheme(Adw.ColorScheme.FORCE_LIGHT)
            elif choice == "dark":
                mgr.set_color_scheme(Adw.ColorScheme.FORCE_DARK)
            else:
                mgr.set_color_scheme(Adw.ColorScheme.DEFAULT)

        def _on_open_history(self, _action: Any, _param: Any) -> None:
            target = str(self.orchestrator.history_manager.active_directory)
            os.makedirs(target, exist_ok=True)
            xdg_open = shutil.which("xdg-open")
            if not xdg_open:
                return
            try:
                subprocess.Popen(  # nosec B603
                    [xdg_open, target],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                pass

        def _on_about(self, _action: Any, _param: Any) -> None:
            about = Adw.AboutDialog(
                application_name="UbuntuHybridAI Studio",
                application_icon="ubuntuhybridai",
                developer_name="mzia",
                version=__version__,
                license_type=Gtk.License.MIT_X11,
                website="https://github.com/mzia/UbuntuHybridAI",
                issue_url="https://github.com/mzia/UbuntuHybridAI/issues",
                comments=(
                    "Native Ubuntu Linux Hybrid Compute AI Studio with On-Device PII Privacy Gate, "
                    "Linux CPU/GPU/NPU Hardware Profiler, Ollama/llama.cpp local inference, and Zero Cloud History."
                ),
            )
            about.present(self.props.active_window)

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
