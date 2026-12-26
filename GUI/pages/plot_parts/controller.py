"""PlotPageController composing the /plot page mixins and lifecycle."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from state import plot_app_state

from .constants import PLOT_HEAD_HTML, create_initial_plot_state
from .gl_bridge import _GlBridgeMixin
from .layers import _LayersMixin
from .sessions import _SessionsMixin
from .ui_sidebar import _SidebarUIMixin
from .ui_viewport import _ViewportUIMixin


class PlotPageController(
    _GlBridgeMixin,
    _LayersMixin,
    _SessionsMixin,
    _SidebarUIMixin,
    _ViewportUIMixin,
):
    """Per-client controller for the /plot WebGL2 multi-layer plotter page."""

    def __init__(self, page_client: Any) -> None:
        self.page_client = page_client
        self.ps = create_initial_plot_state()
        self.proj_ui: dict[str, Any] = {}
        self.mv_proj_selects: dict[int, Any] = {}
        self.busy_ui: dict[str, Any] = {
            "row": None,
            "lbl": None,
            "bar": None,
            "overlay": None,
            "ov_lbl": None,
            "ov_bar": None,
            "ov_det": None,
        }
        self.sent_styles: dict[str, dict[str, Any]] = {}
        self.studio_ref: dict[str, Any] = {"ctrl": None}
        self.pending_sessions: dict[str, dict[str, Any]] = {}
        self.session_writer = None

    async def build(self) -> None:
        """Render the /plot page layout, register event listeners, and schedule startup autoload."""
        ui.add_head_html(PLOT_HEAD_HTML)

        ui.on("metplot_time_sync", self._on_time_sync)
        ui.on("metplot_label_added", self._on_label_added)
        ui.on("metplot_panel_export_png", self._on_panel_export_png)
        ui.on("metplot_panel_export_video", self._on_panel_export_video)
        ui.on("metplot_point_picked", self._on_point_picked)
        ui.on("metplot_xsec_picked", self._on_xsec_picked)
        ui.on("metplot_figure_state", self._on_figure_state)
        ui.on("metplot_pick_cancelled", self._on_pick_cancelled)
        ui.on("metplot_playback_ended", self._on_playback_ended)
        ui.on("metplot_file_dropped", self._on_file_dropped)
        ui.on("metplot_view_box", self._on_view_box)
        ui.on("metplot_hotkey", self._on_hotkey)

        with ui.row().style(
            "margin-top: 56px; width: 100vw; height: calc(100vh - 56px); "
            "flex-wrap: nowrap; gap: 0; overflow: hidden;"
        ):
            self.build_sidebar()
            self.build_viewport()

        self.render_layer_stack()

        plot_app_state.active_snapshot_fn = self._build_plot_snapshot
        self.page_client.on_disconnect(self._on_plot_disconnect)
        ui.timer(8.0, lambda: self._save_session_snapshot(persist_disk=True))
        ui.timer(0.1, self._startup_autoload, once=True)
