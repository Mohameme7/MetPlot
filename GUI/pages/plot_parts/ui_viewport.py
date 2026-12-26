"""Right multi-view map viewport, toolbar, timeline scrubber, and Studio panel."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import urllib.parse
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nicegui import background_tasks, run as run_nc, ui

from pages import plot_dialogs
from pages.analysis_dialogs import (
    open_cross_section_dialog,
    open_meteogram_dialog,
    open_skewt_dialog,
    open_trajectory_profile_dialog,
)
from pages.nd_plot_dialog import open_nd_plot_dialog
from pages.script_dialog import open_script_studio_dialog
from pages.studio_panel import build_studio_panel
from plotting_backend import (
    BUILTIN_COLORMAPS,
    DEFAULT_PROJECTION_CONFIG,
    cmap_stops_to_css_gradient,
    normalize_projection_config,
    parse_cpt_text,
    reverse_cmap_stops,
    stops_to_editor_points,
)
from state import (
    custom_colormaps,
    dataset_mgr,
    export_mgr,
    figure_layout_store,
    file_select_open,
    file_select_save,
    plot_app_state,
    preset_store,
)
from time_sync import TIME_MATCH_OPTIONS, build_layer_time_map, resolve_master_timeline

from .constants import (
    BASEMAP_OPTIONS,
    LABEL_COLORS,
    PROJECTION_OPTIONS,
    RENDER_MODE_NAMES,
    RENDER_MODES,
    UNIT_PRESETS,
    WIND_UNIT_PRESETS,
)


from .routes import _pending_png_saves


class _ViewportUIMixin:
    """Mixin constructing the right map viewport, toolbar, and playback bar."""

    def build_viewport(self) -> None:
        # Right Multi-View Map Area + Bottom 60 FPS Animation Bar
        self.mv_layer_selects: dict[int, ui.select] = {}
        self.mv_pane_headers: list = []
        self.mv_ui_state = SimpleNamespace(sidebar_open=True, clean_mode=False, theme="dark")

        def _mv_layer_opts() -> dict[str, str]:
            opts = {"__all__": "All Visible Layers"}
            for l in self.ps.layers:
                opts[l["id"]] = l.get("customName") or l.get("varKey") or l["id"]
            return opts

        def _refresh_mv_layer_dropdowns():
            opts = _mv_layer_opts()
            for vi, sel in self.mv_layer_selects.items():
                sel.set_options(opts)
                if self.ps.mv_views[vi]["layer"] not in opts:
                    self.ps.mv_views[vi]["layer"] = "__all__"
                    sel.set_value("__all__")
        self._refresh_mv_layer_dropdowns = _refresh_mv_layer_dropdowns

        with ui.column().style("flex: 1; height: 100%; gap: 0; overflow: hidden;"):
            # Compact Multi-View & Space Toolbar
            with ui.row().style(
                "width: 100%; height: 38px; background: #141418; border-bottom: 1px solid #27272a; "
                "padding: 0 10px; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: nowrap;"
            ):
                with ui.row().style("align-items: center; gap: 8px; flex-wrap: nowrap;"):
                    def _toggle_sidebar():
                        self.mv_ui_state.sidebar_open = not self.mv_ui_state.sidebar_open
                        self.sidebar_col.set_visibility(self.mv_ui_state.sidebar_open)
                        self.sb_btn.props("icon=chevron_left" if self.mv_ui_state.sidebar_open else "icon=chevron_right")

                    self.sb_btn = ui.button(icon="chevron_left", on_click=_toggle_sidebar, color="#27272a").props("dense size=sm").tooltip(
                        "Collapse / Expand Sidebar for Full-Width Canvas"
                    )

                    async def _on_layout_change(e):
                        self.ps.mv_layout = e.value or "1"
                        self.clean_sw.set_visibility(self.ps.mv_layout != "1")
                        self.sync_cam_sw.set_visibility(self.ps.mv_layout != "1")
                        self._rebuild_extra_views()
                        await asyncio.sleep(0.25)
                        await self.sync_layers_to_gl()
                        for vi in range(self._mv_count()):
                            pr = self.ps.mv_views[vi].get("proj", "mercator")
                            if pr != "mercator":
                                self._push_projection_cfg(view_idx=vi, reset=True)
                        await self.push_global_map_settings()
                        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setCanvasTheme', {json.dumps(self.mv_ui_state.theme)})")
                        await self.push_hud_config()
                        await self.push_map_labels()

                    self.layout_sel = ui.select(
                        options={
                            "1": "Single View (1)",
                            "1x2": "Side-by-Side (1×2)",
                            "2x1": "Stacked (2×1)",
                            "2x2": "Quad Grid (2×2)",
                        },
                        value="1",
                        on_change=_on_layout_change,
                    ).props("dense outlined").style("width: 165px;")

                    def _on_theme_change(e):
                        self.mv_ui_state.theme = e.value or "dark"
                        bg = "#f8fafc" if self.mv_ui_state.theme == "light" else "#060b16"
                        self.views_grid.style(f"background: {bg};")
                        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setCanvasTheme', {json.dumps(self.mv_ui_state.theme)})")

                    self.theme_sel = ui.select(
                        options={"dark": "Dark Canvas", "light": "Light Paper"},
                        value="dark",
                        on_change=_on_theme_change,
                    ).props("dense outlined").style("width: 122px;").tooltip("Background theme for Globe / Polar / Flat projections")

                    def _on_toolbar_proj_change(e):
                        if self.ps.syncing_proj or not e.value:
                            return
                        self._set_primary_projection(e.value, reset=True)

                    self.toolbar_proj_sel = ui.select(
                        options={
                            "mercator": "Map (Mercator)",
                            "orthographic": "3D Globe",
                            "polar_north": "North Polar",
                            "polar_south": "South Polar",
                            "equirectangular": "Global Flat",
                        },
                        value=self.ps.proj_cfg.get("mode", "mercator"),
                        on_change=_on_toolbar_proj_change,
                    ).props("dense outlined").style("width: 142px;").tooltip("Switch primary map projection (60 FPS WebGL2)")
                    self.proj_ui["toolbar_proj_sel"] = self.toolbar_proj_sel

                    def _on_clean_toggle(e):
                        self.mv_ui_state.clean_mode = bool(e.value)
                        show_hdr = (self.ps.mv_layout != "1") and (not self.mv_ui_state.clean_mode)
                        for h in self.mv_pane_headers:
                            h.set_visibility(show_hdr)

                    self.clean_sw = ui.switch("Hide Pane Bars", value=False, on_change=_on_clean_toggle).props("dense")
                    self.clean_sw.set_visibility(False)

                    def _on_sync_cam_toggle(e):
                        self.mv_ui_state.sync_camera = bool(e.value)
                        self._run_js(f"window._metplotSyncCamera = {'true' if self.mv_ui_state.sync_camera else 'false'};")

                    self.sync_cam_sw = ui.switch("Sync Camera", value=False, on_change=_on_sync_cam_toggle).props("dense").tooltip(
                        "Lock pan, zoom & globe rotation across all Multi-View panes"
                    )
                    self.sync_cam_sw.set_visibility(False)

                async def _export_mv_png():
                    default_name = "metplot_multiview.png" if self._mv_count() > 1 else "metplot_snapshot.png"
                    out_path = await file_select_save(
                        save_filename=default_name,
                        file_types=("PNG Image (*.png)", "All files (*.*)"),
                    )
                    if not out_path:
                        return
                    if not out_path.lower().endswith(".png"):
                        out_path += ".png"
                    tok = uuid.uuid4().hex
                    _pending_png_saves[tok] = out_path
                    bg_hex = "#f8fafc" if self.mv_ui_state.theme == "light" else "#060b16"
                    try:
                        await self._run_js(
                            f"window._metplotExportMultiView({self._mv_count()}, {self._mv_cols()}, {json.dumps(f'/api/plot/export/png?tok={tok}')}, {json.dumps(bg_hex)})",
                            timeout=30.0,
                        )
                        ui.notify(f"Saved PNG snapshot to: {out_path}", type="positive")
                    except Exception as exc:
                        _pending_png_saves.pop(tok, None)
                        ui.notify(f"Snapshot PNG failed: {exc}", type="negative")

                with ui.row().style("align-items: center; gap: 8px; flex-wrap: nowrap;"):
                    with ui.row().style("align-items: center; gap: 6px; padding: 2px 10px; border-radius: 999px; background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.35);") as self._busy_row:
                        ui.spinner("dots", size="xs", color="red-4")
                        self._busy_lbl = ui.label("Working...").style("font-size: 11px; color: #fca5a5; font-weight: 600;")
                        self._busy_bar = ui.linear_progress(value=0.0, show_value=False, color="cyan-4").props("instant-feedback rounded").style("width: 72px; height: 5px;")
                        self._busy_bar.set_visibility(False)
                    self._busy_row.set_visibility(False)
                    self.busy_ui["row"] = self._busy_row
                    self.busy_ui["lbl"] = self._busy_lbl
                    self.busy_ui["bar"] = self._busy_bar

                    def _toggle_figure_studio():
                        ctrl = self.studio_ref.get("ctrl")
                        if ctrl is None:
                            return
                        is_on = ctrl.toggle_studio()
                        if is_on:
                            self.empty_state_overlay.set_visibility(False)
                        self.studio_btn.props(f"dense size=sm color={'cyan-7' if is_on else 'grey-9'}")
                        self._save_session_snapshot()

                    self.studio_btn = ui.button(
                        "Figure Studio",
                        icon="design_services",
                        on_click=_toggle_figure_studio,
                        color="#27272a",
                    ).props("dense size=sm").tooltip(
                        "Toggle Matplotlib-style Figure Builder Studio (outer border, draggable widgets, live formula labels)"
                    )

                    self.mv_save_btn = ui.button("Snapshot PNG", icon="photo_camera", on_click=_export_mv_png, color="#ef4444").props("dense size=sm").tooltip(
                        "One-click PNG snapshot of the current view (or stitched Multi-View)"
                    )

            # Seamless borderless Views Grid Container (gap: 0, no dividers choking plots!)
            with ui.element("div").style("flex: 1; width: 100%; min-height: 0; position: relative; display: flex; flex-direction: column; overflow: hidden;"):
                self.views_grid = ui.element("div").style(
                    "flex: 1; width: 100%; min-height: 0; display: grid; grid-template-columns: 1fr; "
                    "grid-template-rows: 1fr; gap: 0; background: #060b16; overflow: hidden;"
                )

                with ui.element("div").style(
                    "position: absolute; top: 14px; left: 50%; transform: translateX(-50%); z-index: 30; "
                    "pointer-events: none; width: min(380px, calc(100% - 32px));"
                ) as self._prog_overlay:
                    with ui.card().style(
                        "background: rgba(15, 23, 42, 0.92); backdrop-filter: blur(8px); "
                        "border: 1px solid rgba(34, 211, 238, 0.45); border-radius: 10px; "
                        "padding: 10px 14px; gap: 6px; box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);"
                    ).classes("w-full"):
                        with ui.row().classes("w-full items-center gap-2 no-wrap"):
                            ui.spinner("dots", size="xs", color="cyan-4")
                            self._ov_lbl = ui.label("Working...").style(
                                "font-size: 12px; color: #f8fafc; font-weight: 700;"
                            )
                        self._ov_bar = ui.linear_progress(
                            value=0.0, show_value=False, color="cyan-5"
                        ).props("instant-feedback rounded").classes("w-full")
                        self._ov_det = ui.label("").style(
                            "font-size: 11px; color: #94a3b8; font-weight: 500;"
                        )
                self._prog_overlay.set_visibility(False)
                self.busy_ui["overlay"] = self._prog_overlay
                self.busy_ui["ov_lbl"] = self._ov_lbl
                self.busy_ui["ov_bar"] = self._ov_bar
                self.busy_ui["ov_det"] = self._ov_det

                with ui.column().style(
                    "position: absolute; inset: 0; z-index: 20; align-items: center; justify-content: center; "
                    "pointer-events: none; padding: 24px;"
                ) as self.empty_state_overlay:
                    with ui.card().style(
                        "position: relative; pointer-events: auto; background: rgba(24, 24, 27, 0.92); backdrop-filter: blur(8px); "
                        "border: 1px solid #3f3f46; border-radius: 14px; padding: 26px 30px; max-width: 440px; "
                        "align-items: center; text-align: center; gap: 10px; box-shadow: 0 18px 40px rgba(0,0,0,0.45);"
                    ):
                        ui.button(
                            icon="close",
                            on_click=lambda: self.empty_state_overlay.set_visibility(False),
                            color="transparent",
                        ).props("flat round dense size=sm text-color=grey-4").style(
                            "position: absolute; top: 8px; right: 8px;"
                        ).tooltip("Dismiss")
                        ui.icon("public", size="44px", color="red-5")
                        ui.label("No Weather Dataset Loaded").style("font-size: 18px; font-weight: 700; color: #f8fafc;")
                        ui.label(
                            "Open a NetCDF or GRIB2 file to start plotting on 3D Globes, Polar discs, or interactive maps."
                        ).style("font-size: 12px; color: #94a3b8; line-height: 1.45;")
                        with ui.row().classes("w-full justify-center gap-2 mt-2 flex-wrap"):
                            ui.button("Open File", icon="folder_open", on_click=lambda: self.pick_data_file(False), color="#ef4444").props("dense")
                            ui.button("Apply .metplot", icon="style", on_click=self.open_project_action, color="#27272a").props("dense")
                            ui.button("Download Data", icon="cloud_download", on_click=lambda: ui.navigate.to("/download"), color="#27272a").props("dense")
                        self.recent_existing = [p for p in preset_store.get_recent_files() if Path(p).exists()][:4]
                        if self.recent_existing:
                            ui.separator().classes("my-2")
                            ui.label("OR REOPEN A RECENT FILE").style("font-size: 10px; font-weight: 700; color: #94a3b8;")
                            with ui.row().classes("w-full justify-center gap-1 flex-wrap"):
                                for rf in self.recent_existing:
                                    async def _open_emp_r(fp: str = rf) -> None:
                                        rsnap = preset_store.get_recent_session(fp)
                                        if rsnap:
                                            await self._load_files_and_apply_session(rsnap, fallback_file=fp)
                                        else:
                                            await self.load_dataset_path(fp, False)

                                    self.r_sum = preset_store.get_recent_session_summary(rf)
                                    self.r_lbl = Path(rf).name + (f" ({self.r_sum['n_layers']}L)" if self.r_sum and self.r_sum.get("n_layers") else "")
                                    ui.button(
                                        self.r_lbl,
                                        icon="restore" if self.r_sum else "history",
                                        on_click=_open_emp_r,
                                        color="#27272a",
                                    ).props("dense no-caps size=xs outline").style("color: #cbd5e1; border-color: #3f3f46;")

            def _build_pane_header(vi: int):
                with ui.row().style(
                    "width: 100%; height: 30px; background: #18181b; border-bottom: 1px solid #27272a; "
                    "padding: 0 8px; align-items: center; gap: 6px; flex-wrap: nowrap;"
                ) as hdr:
                    ui.label(f"View {vi + 1}").style("font-size: 11px; font-weight: 700; color: #f87171; min-width: 44px;")

                    async def _on_v_layer(e, idx=vi):
                        self.ps.mv_views[idx]["layer"] = e.value or "__all__"
                        await self.sync_view_to_gl(idx, fit_bounds=False)

                    async def _on_v_proj(e, idx=vi):
                        if self.ps.syncing_proj:
                            return
                        pr = e.value or "mercator"
                        if idx == 0:
                            self._set_primary_projection(pr, reset=True)
                            return
                        self.ps.mv_views[idx]["proj"] = pr
                        self._push_projection_cfg(view_idx=idx, reset=True)

                    l_sel = ui.select(
                        options=_mv_layer_opts(),
                        value=self.ps.mv_views[vi]["layer"],
                        on_change=_on_v_layer,
                    ).props("dense borderless").style("flex: 1; min-width: 110px; font-size: 11px;")
                    self.mv_layer_selects[vi] = l_sel

                    p_sel = ui.select(
                        options={
                            "mercator": "Map (Mercator)",
                            "orthographic": "3D Globe",
                            "polar_north": "North Polar",
                            "polar_south": "South Polar",
                            "equirectangular": "Global Flat",
                        },
                        value=self.ps.mv_views[vi]["proj"],
                        on_change=self._guard_proj(_on_v_proj),
                    ).props("dense borderless").style("width: 125px; font-size: 11px;")
                    self.mv_proj_selects[vi] = p_sel
                self.mv_pane_headers.append(hdr)
                return hdr

            self.extra_pane_els: list = []

            with self.views_grid:
                # Primary Pane 0 (always mounted, zero borders!)
                with ui.column().style("width: 100%; height: 100%; gap: 0; overflow: hidden; min-height: 0;"):
                    self.pane0_hdr = _build_pane_header(0)
                    self.pane0_hdr.set_visibility(False)
                    ui.element("iframe").props('id="plot-frame" src="/plot_canvas"').style(
                        "flex: 1; width: 100%; height: 100%; min-height: 0; border: none; display: block;"
                    )

            def _rebuild_extra_views():
                for el in self.extra_pane_els:
                    try:
                        el.delete()
                    except Exception:
                        pass
                self.extra_pane_els.clear()
                self.mv_pane_headers[:] = [self.pane0_hdr]
                for k in list(self.mv_layer_selects.keys()):
                    if k != 0:
                        self.mv_layer_selects.pop(k, None)
                for k in list(self.mv_proj_selects.keys()):
                    if k != 0:
                        self.mv_proj_selects.pop(k, None)

                layout = self.ps.mv_layout
                show_hdr = (layout != "1") and (not self.mv_ui_state.clean_mode)
                self.pane0_hdr.set_visibility(show_hdr)
                bg = "#f8fafc" if self.mv_ui_state.theme == "light" else "#060b16"
                cols_css = "1fr 1fr" if layout in ("1x2", "2x2") else "1fr"
                rows_css = "1fr 1fr" if layout in ("2x1", "2x2") else "1fr"
                self.views_grid.style(
                    f"flex: 1; width: 100%; min-height: 0; display: grid; grid-template-columns: {cols_css}; "
                    f"grid-template-rows: {rows_css}; gap: 0; background: {bg}; overflow: hidden;"
                )
                if layout == "1":
                    return

                with self.views_grid:
                    for vi in range(1, self._mv_count()):
                        with ui.column().style(
                            "width: 100%; height: 100%; gap: 0; overflow: hidden; min-height: 0; border: none;"
                        ) as pane_col:
                            h = _build_pane_header(vi)
                            h.set_visibility(show_hdr)
                            ui.element("iframe").props(f'id="plot-frame-{vi}" src="/plot_canvas"').style(
                                "flex: 1; width: 100%; height: 100%; min-height: 0; border: none; display: block;"
                            )
                            self.extra_pane_els.append(pane_col)
            self._rebuild_extra_views = _rebuild_extra_views

            with ui.row().style(
                "width: 100%; height: 58px; background-color: #18181b; "
                "border-top: 1px solid #27272a; padding: 0 14px; "
                "align-items: center; gap: 10px; flex-wrap: nowrap;"
            ):
                self.play_btn = ui.button(icon="play_arrow", on_click=self.toggle_play, color="#ef4444").props("round dense")
                ui.button(icon="skip_previous", on_click=lambda: self.step_frame(-1), color="#27272a").props("round dense")
                ui.button(icon="skip_next", on_click=lambda: self.step_frame(1), color="#27272a").props("round dense")

                self.loop_meta = {
                    "loop": ("repeat", "Loop Mode: Repeat", "grey-9"),
                    "pingpong": ("sync_alt", "Loop Mode: Ping-Pong (Bounce)", "cyan-8"),
                    "once": ("trending_flat", "Loop Mode: Play Once", "amber-9"),
                }

                async def _cycle_loop_mode() -> None:
                    order = ("loop", "pingpong", "once")
                    self.ps.loop_mode = order[(order.index(self.ps.loop_mode) + 1) % len(order)]
                    ic, tip, col = self.loop_meta[self.ps.loop_mode]
                    self.loop_btn.props(f"round dense icon={ic} color={col}")
                    self.loop_btn.tooltip(tip)
                    await self.push_playback()

                self.loop_btn = ui.button(icon="repeat", on_click=_cycle_loop_mode, color="#27272a").props("round dense").tooltip(
                    "Loop Mode: Repeat"
                )

                self.trim_btn = ui.button("A–B", icon="content_cut", color="#27272a").props("dense no-caps size=sm").tooltip(
                    "Set A–B loop trim window"
                )
                with self.trim_btn, ui.menu().props("dark") as self.trim_menu:
                    with ui.column().style("padding: 12px; width: 250px; gap: 8px;"):
                        ui.label("A–B Playback Trim Range").style("font-size: 13px; font-weight: 700; color: #f8fafc;")

                        async def _apply_trim(_=None) -> None:
                            max_i = max(0, int(self.ps.num_times) - 1)
                            self.ps.trim_enabled = bool(self.trim_en_sw.value)
                            self.ps.trim_start = max(0, min(max_i, int(self.trim_a_in.value or 0)))
                            self.ps.trim_end = max(self.ps.trim_start, min(max_i, int(self.trim_b_in.value if self.trim_b_in.value is not None else max_i)))
                            self._refresh_trim_controls()
                            await self.push_playback()

                        self.trim_en_sw = ui.switch("Enable A–B Trim", value=False, on_change=_apply_trim).props("dense color=amber-5")
                        with ui.row().classes("w-full gap-2"):
                            self.trim_a_in = ui.number(label="Start (A)", value=0, min=0, step=1, on_change=_apply_trim).props("dense outlined").classes("flex-1")
                            self.trim_b_in = ui.number(label="End (B)", value=0, min=0, step=1, on_change=_apply_trim).props("dense outlined").classes("flex-1")
                        with ui.row().classes("w-full gap-1"):
                            async def _set_trim_now(which: str) -> None:
                                cur_i = max(0, min(max(0, int(self.ps.num_times) - 1), int(round(self.ps.time_float))))
                                if which == "a":
                                    self.trim_a_in.set_value(cur_i)
                                else:
                                    self.trim_b_in.set_value(cur_i)
                                self.trim_en_sw.set_value(True)
                                await _apply_trim()

                            async def _reset_trim() -> None:
                                self.trim_en_sw.set_value(False)
                                self.trim_a_in.set_value(0)
                                self.trim_b_in.set_value(max(0, int(self.ps.num_times) - 1))
                                await _apply_trim()

                            ui.button("Set A", on_click=lambda: _set_trim_now("a"), color="#27272a").props("dense no-caps size=xs").classes("flex-1")
                            ui.button("Set B", on_click=lambda: _set_trim_now("b"), color="#27272a").props("dense no-caps size=xs").classes("flex-1")
                            ui.button("Reset", on_click=_reset_trim, color="#3f3f46").props("dense no-caps size=xs").classes("flex-1")

                def _refresh_trim_controls() -> None:
                    max_i = max(0, int(self.ps.num_times) - 1)
                    self.trim_a_in.props(f"max={max_i}")
                    self.trim_b_in.props(f"max={max_i}")
                    self.trim_a_in.set_value(self.ps.trim_start)
                    self.trim_b_in.set_value(self.ps.trim_end)
                    if self.ps.trim_enabled:
                        self.trim_btn.set_text(f"{self.ps.trim_start + 1}–{self.ps.trim_end + 1}")
                        self.trim_btn.props("dense no-caps size=sm color=amber-9")
                    else:
                        self.trim_btn.set_text("A–B")
                        self.trim_btn.props("dense no-caps size=sm color=grey-9")
                self._refresh_trim_controls = _refresh_trim_controls

                async def _pause_for_scrub():
                    if self.ps.playing:
                        self.ps.playing = False
                        self.play_btn.props("icon=play_arrow")
                        await self.push_playback()

                async def _on_slider_change(e):
                    if self.ps.syncing_slider:
                        return
                    await _pause_for_scrub()
                    new_t = float(e.value or 0.0)
                    if abs(new_t - self.ps.time_float) > 1e-4:
                        self.ps.time_float = new_t
                        self._update_time_badges()

                self.time_slider = ui.slider(min=0, max=0, step=0.02, value=0, on_change=self._guard_slider(_on_slider_change)).classes("flex-1")
                self.time_slider.on("update:model-value", js_handler="value => window._metplotScrub(value)")
                self.time_slider.on("mousedown", _pause_for_scrub)
                self.time_slider.on("touchstart", _pause_for_scrub)

                self.step_badge = ui.label("Step 1 / 1").style(
                    "font-size: 11px; font-weight: 700; color: #38bdf8; background: #27272a; "
                    "border: 1px solid #3f3f46; border-radius: 999px; padding: 2px 9px; "
                    "white-space: nowrap; font-variant-numeric: tabular-nums;"
                )

                async def _on_clock_driver_change(e):
                    if self.ps.syncing_editor:
                        return
                    new_clock = str(e.value or "auto")
                    if new_clock == self.ps.time_clock_id:
                        return
                    old_label = self._resolve_step_time_label(max(0, int(self.ps.time_float)))
                    self.ps.time_clock_id = new_clock
                    self._refresh_master_timeline()
                    if old_label and self.ps.master_times:
                        remapped = build_layer_time_map([old_label], self.ps.master_times, mode="nearest")
                        self.ps.time_float = float(remapped[0]) if remapped else 0.0
                    else:
                        self.ps.time_float = 0.0
                    await self.sync_layers_to_gl(fit_bounds=False)
                    await self.push_playback()

                self.clock_sel = ui.select(
                    options={"auto": "Clock: Auto"},
                    value="auto",
                    on_change=self._guard_editor(_on_clock_driver_change),
                ).props("dense outlined options-dense").style("min-width: 140px; max-width: 210px;").tooltip(
                    "Choose which layer drives the master timeline when layers have different time steps"
                )
                self.clock_sel.set_visibility(False)

                def _refresh_clock_selector() -> None:
                    opts: dict[str, str] = {"auto": f"Clock: Auto ({self.ps.num_times})"}
                    valid_ids = {"auto"}
                    for layer in self.ps.layers:
                        if layer.get("type") == "trajectory":
                            continue
                        lt = self._layer_times(layer)
                        if lt:
                            lid = str(layer["id"])
                            valid_ids.add(lid)
                            nm = str(layer.get("customName") or layer.get("varName") or layer.get("varKey") or lid)
                            if len(nm) > 18:
                                nm = nm[:16] + "…"
                            opts[lid] = f"{nm} ({len(lt)})"
                    if self.ps.time_clock_id not in valid_ids:
                        self.ps.time_clock_id = "auto"
                    prev_sync = self.ps.syncing_editor
                    self.ps.syncing_editor = True
                    try:
                        self.clock_sel.set_options(opts)
                        self.clock_sel.set_value(self.ps.time_clock_id)
                    finally:
                        self.ps.syncing_editor = prev_sync
                    self.clock_sel.set_visibility(bool(self.ps.has_time_mismatch))
                self._refresh_clock_selector = _refresh_clock_selector
                self.time_readout = ui.label("--").style(
                    "font-size: 12px; color: #e2e8f0; min-width: 145px; text-align: right; "
                    "white-space: nowrap; font-variant-numeric: tabular-nums;"
                )

                async def _on_smooth_toggle(e):
                    self.ps.smooth_interp = bool(e.value)
                    self.time_slider.props(f"step={0.02 if self.ps.smooth_interp else 1}")
                    await self.push_playback()
                    if not self.ps.playing:
                        await self.render_current_time()

                self.smooth_sw = ui.switch("Interpolate playback", value=True, on_change=_on_smooth_toggle).props("dense")

                def _on_follow_cam_toggle(e):
                    self.ps.traj_follow_cam = bool(e.value)
                    self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setTrajFollowCam', {json.dumps(self.ps.traj_follow_cam)})")

                self.follow_cam_sw = ui.switch("Follow Track", value=False, on_change=_on_follow_cam_toggle).props("dense color=cyan").tooltip(
                    "Keep the map / 3D globe centered on the moving air parcel or tracked core during playback & MP4/GIF export"
                )
                self.follow_cam_sw.set_visibility(False)

                async def _on_speed_change(e):
                    self.ps.steps_per_sec = float(e.value)
                    await self.push_playback()

                self.speed_sel = ui.select(
                    options={0.5: "0.5x", 1.0: "1x", 2.0: "2x", 4.0: "4x", 8.0: "8x", 12.0: "12x"},
                    value=2.0,
                    label="Speed",
                    on_change=_on_speed_change,
                ).props("dense outlined").style("width: 86px;")

        self.studio_ref["ctrl"] = build_studio_panel(self.ps, figure_layout_store, self._run_js, self._mv_count)

