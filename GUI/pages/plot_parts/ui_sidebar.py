"""Left sidebar UI builder (data header, Layers, Style, and Labels & Map tabs)."""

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


class _SidebarUIMixin:
    """Mixin constructing the left control sidebar inside /plot."""

    def build_sidebar(self) -> None:
        self.sidebar_col = ui.column().style(
            "width: 360px; min-width: 360px; height: 100%; overflow: hidden; "
            "background-color: #18181b; border-right: 1px solid #27272a; padding: 12px; gap: 8px;"
        )
        with self.sidebar_col:
            with ui.row().classes("w-full gap-1"):
                ui.button("Open", on_click=lambda: self.pick_data_file(False), color="#ef4444").props("dense").classes("flex-1")
                ui.button("+ Merge", on_click=lambda: self.pick_data_file(True), color="#27272a").props("dense").classes("flex-1")
                self.recent_btn = ui.button(icon="history", color="#27272a").props("dense").tooltip("Recent Datasets & Templates")
                with self.recent_btn, ui.menu().props("dark") as self.recent_menu:
                    self.recent_menu_col = ui.column().style("min-width: 280px; max-width: 400px; padding: 6px; gap: 4px;")

                    def _populate_recent_menu() -> None:
                        self.recent_menu_col.clear()
                        rfiles = [p for p in preset_store.get_recent_files() if Path(p).exists()]
                        rprojs = [p for p in preset_store.get_recent_projects() if Path(p).exists()]
                        with self.recent_menu_col:
                            if not rfiles and not rprojs:
                                ui.label("No recent files or templates yet.").style(
                                    "font-size: 12px; color: #94a3b8; padding: 6px 8px;"
                                )
                                return
                            if rfiles:
                                ui.label("RECENT DATASETS").style(
                                    "font-size: 10px; font-weight: 700; color: #94a3b8; padding: 2px 6px;"
                                )
                                for fpath in rfiles[:8]:
                                    p = Path(fpath)
                                    r_sum = preset_store.get_recent_session_summary(fpath)

                                    async def _open_r(fp: str = fpath, app_flag: bool = False) -> None:
                                        self.recent_menu.close()
                                        if not app_flag:
                                            rsnap = preset_store.get_recent_session(fp)
                                            if rsnap:
                                                await self._load_files_and_apply_session(rsnap, fallback_file=fp)
                                                return
                                        await self.load_dataset_path(fp, append=app_flag)

                                    with ui.row().classes("w-full items-center justify-between no-wrap").style(
                                        "padding: 3px 6px; border-radius: 6px;"
                                    ):
                                        lbl_txt = p.name
                                        if r_sum and r_sum.get("n_layers"):
                                            lbl_txt += f" ({r_sum['n_layers']}L)"
                                        ui.button(
                                            lbl_txt,
                                            on_click=lambda fp=fpath: _open_r(fp, False),
                                        ).props("flat dense no-caps align=left color=grey-2").style(
                                            "flex: 1; min-width: 0; font-size: 12px; overflow: hidden; text-overflow: ellipsis;"
                                        ).tooltip(str(p))
                                        ui.button(
                                            icon="add",
                                            on_click=lambda fp=fpath: _open_r(fp, True),
                                        ).props("flat round dense size=xs color=light-blue-4").tooltip("Merge into current view")
                            if rprojs:
                                ui.separator()
                                ui.label("RECENT .METPLOT TEMPLATES").style(
                                    "font-size: 10px; font-weight: 700; color: #94a3b8; padding: 2px 6px;"
                                )
                                for ppath in rprojs[:5]:
                                    p = Path(ppath)

                                    async def _apply_rproj(pp: str = ppath) -> None:
                                        self.recent_menu.close()
                                        try:
                                            proj = json.loads(Path(pp).read_text(encoding="utf-8"))
                                            skipped = await self._apply_plot_snapshot(proj, is_session_restore=False)
                                            self._save_session_snapshot()
                                            msg = f"Applied template {Path(pp).name}"
                                            if skipped:
                                                msg += f" (unmatched: {', '.join(skipped)})"
                                            ui.notify(msg, type="positive" if not skipped else "warning")
                                        except Exception as exc:
                                            ui.notify(f"Failed to apply template: {exc}", type="negative")

                                    ui.button(
                                        p.name,
                                        icon="style",
                                        on_click=_apply_rproj,
                                    ).props("flat dense no-caps align=left color=light-blue-3").classes("w-full").style(
                                        "font-size: 12px;"
                                    ).tooltip(str(p))
                            ui.separator()
                            ui.button(
                                "Clear Recent",
                                icon="delete_sweep",
                                on_click=lambda: (
                                    preset_store.clear_recent_files(),
                                    preset_store.clear_recent_projects(),
                                    self.recent_menu.close(),
                                    ui.notify("Cleared recent history.", type="info"),
                                ),
                            ).props("flat dense no-caps size=sm color=red-4").classes("w-full")

                    self.recent_menu.on("before-show", _populate_recent_menu)

                ui.button(icon="folder_open", on_click=self.open_project_action, color="#27272a").props("dense").tooltip("Open .metplot Project")
                ui.button(icon="save", on_click=self.save_project_action, color="#27272a").props("dense").tooltip("Save .metplot Project")
                ui.button(icon="grid_view", on_click=self.open_panel_grid_dialog, color="#3f3f46").props("dense").tooltip("Panel / Ensemble Grid")
                ui.button(icon="movie", on_click=self.open_export_dialog, color="#3f3f46").props("dense").tooltip("Export MP4 / GIF")

            with ui.row().classes("w-full gap-1 items-center"):
                self.file_path_input = ui.input(placeholder="Paste .nc / .grib path...").props("dense outlined").classes("flex-1")
                ui.button("Load", on_click=lambda: self.load_dataset_path(self.file_path_input.value, False), color="#27272a").props("dense")

            self.analysis_btns: dict[str, ui.button] = {}

            def _pick_analysis(mode: str):
                if not self.ps.meta or not self.ps.meta.get("variables"):
                    ui.notify("Load a NetCDF or GRIB file first.", type="warning")
                    return
                if self.ps.pick_mode == mode:
                    self._on_pick_cancelled()
                    return
                self.ps.pick_mode = mode
                self._refresh_pick_buttons()
                self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setAnalysisPickMode', {json.dumps(mode)})")

            async def open_trajectory_dialog():
                await plot_dialogs.open_trajectory_dialog(self._dlg_ctx())

            async def open_nd_plot_dialog_action():
                await open_nd_plot_dialog(self._dlg_ctx())

            with ui.row().classes("w-full gap-1"):
                self.analysis_btns["meteogram"] = ui.button(
                    "Meteogram", icon="show_chart", on_click=lambda: _pick_analysis("meteogram"), color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Click map for Point Time Series / Ensemble Plume")
                self.analysis_btns["skewt"] = ui.button(
                    "Skew-T", icon="thermostat", on_click=lambda: _pick_analysis("skewt"), color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Click map for Skew-T Log-P, Hodograph & STP/SHIP/SCP/EHI")
                self.analysis_btns["xsec"] = ui.button(
                    "Cross-Sec", icon="timeline", on_click=lambda: _pick_analysis("xsec"), color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Click A → B on map for Vertical Cross-Section")
                ui.button(
                    "Tracker", icon="near_me", on_click=open_trajectory_dialog, color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Air Parcel Wind Trajectory (RK4) & Feature / Core Tracker")

            ui.button(
                "N-D Plot Studio (Any Dims & Overlays)",
                icon="auto_graph",
                on_click=open_nd_plot_dialog_action,
                color="#27272a",
            ).props("dense size=sm no-caps").classes("w-full").tooltip(
                "Plot any 1D/2D dimension combination (Hovmöller, Lat×Time, Time×Pressure, Line, Contourf + Contour overlays)"
            )

            self.status_label = ui.label("No file loaded").style("font-size: 11px; color: #94a3b8;")

            # Sidebar Tabs
            with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as self.sidebar_tabs:
                self.tab_layers = ui.tab("Layers")
                self.tab_style = ui.tab("Style")
                self.tab_labels = ui.tab("Map & Labels")

            with ui.tab_panels(self.sidebar_tabs, value=self.tab_layers).style(
                "flex: 1; width: 100%; overflow-y: auto; background: transparent;"
            ):
                # -------- TAB 1: MULTI-LAYER STACK --------
                with ui.tab_panel(self.tab_layers).style("padding: 8px 2px;"):
                    with ui.row().classes("w-full gap-1 mb-1"):
                        ui.button(
                            "+ Scalar",
                            on_click=lambda: self.add_scalar_layer_action(mode=4 if self.ps.layers else 0, opacity=1.0),
                            color="#27272a",
                        ).props("dense").classes("flex-1")
                        ui.button(
                            "+ Wind",
                            on_click=self.open_add_wind_dialog,
                            color="#27272a",
                        ).props("dense").classes("flex-1")
                        ui.button(
                            "+ Formula",
                            icon="functions",
                            on_click=self.open_formula_dialog,
                            color="#3f3f46",
                        ).props("dense").classes("flex-1")
                        ui.button(
                            "+ Script",
                            icon="terminal",
                            on_click=self.open_script_dialog,
                            color="#3f3f46",
                        ).props("dense").classes("flex-1").tooltip("Python Script Studio (xarray / NumPy / SciPy in isolated worker)")

                    async def open_diff_dialog():
                        await plot_dialogs.open_diff_dialog(self._dlg_ctx())

                    async def open_ensemble_dialog():
                        await plot_dialogs.open_ensemble_dialog(self._dlg_ctx())

                    with ui.row().classes("w-full gap-1 mb-2"):
                        ui.button("Diff (A − B)", icon="difference", on_click=open_diff_dialog, color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Auto-regrid & subtract two models or runs (A − B)")
                        ui.button("Ensemble / Spaghetti", icon="ssid_chart", on_click=open_ensemble_dialog, color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Ensemble Mean, Spread, Exceedance Probability % & Spaghetti Contours")

                    # Multi-Layer Plot Presets Bar
                    with ui.row().classes("w-full gap-1 items-center mb-2"):
                        self.plot_preset_sel = ui.select(
                            label="Plot Preset",
                            options=list(preset_store.plot_presets.keys()),
                            value=None,
                        ).props("dense outlined clearable").classes("flex-1")
                        ui.button(icon="play_arrow", on_click=self.apply_plot_preset_action, color="#ef4444").props("dense").tooltip("Apply Plot Preset")
                        ui.button(icon="save", on_click=self.open_save_plot_preset_dialog, color="#27272a").props("dense").tooltip("Save Current Layers as Preset")

                        def _del_plot_preset():
                            if not self.plot_preset_sel.value:
                                return
                            preset_store.delete_plot_preset(self.plot_preset_sel.value)
                            self.plot_preset_sel.set_options(list(preset_store.plot_presets.keys()))
                            self.plot_preset_sel.set_value(None)
                            ui.notify("Plot preset deleted.", type="info")

                        ui.button(icon="delete", on_click=_del_plot_preset, color="#27272a").props("dense").tooltip("Delete Selected Plot Preset")

                    ui.label("Click a layer to edit its dimensions, opacity, contours, units & colormap in Style.").style(
                        "font-size: 11px; color: #71717a; margin-bottom: 6px;"
                    )
                    self.layer_stack_col = ui.column().classes("w-full gap-2")

                    # Swipe / Split-Screen Compare Mode
                    ui.separator().classes("my-2")
                    with ui.column().classes("w-full gap-1"):
                        def _sync_swipe(_=None):
                            self.ps.swipe_enabled = bool(self.swipe_sw.value)
                            self.ps.swipe_left = self.swipe_l_sel.value
                            self.ps.swipe_right = self.swipe_r_sel.value
                            opts_s = {l["id"]: l.get("customName") or l["id"] for l in self.ps.layers if l["type"] == "scalar"}
                            self.swipe_l_sel.set_options(opts_s)
                            self.swipe_r_sel.set_options(opts_s)
                            if self.ps.swipe_enabled and (not self.ps.swipe_left or not self.ps.swipe_right):
                                ids = list(opts_s.keys())
                                if len(ids) >= 2:
                                    self.ps.swipe_left, self.ps.swipe_right = ids[0], ids[1]
                                    self.swipe_l_sel.set_value(self.ps.swipe_left)
                                    self.swipe_r_sel.set_value(self.ps.swipe_right)
                            self._run_js(
                                f"window._metplotCall('setSwipeCompare', {json.dumps({'enabled': self.ps.swipe_enabled, 'leftId': self.ps.swipe_left, 'rightId': self.ps.swipe_right})})"
                            )

                        self.swipe_sw = ui.switch("Swipe / Split-Screen Compare", value=False, on_change=_sync_swipe).props("dense")
                        with ui.row().classes("w-full gap-1") as self.swipe_row:
                            self.swipe_l_sel = ui.select(label="Left Layer", options={}, on_change=_sync_swipe).props("dense outlined").classes("flex-1")
                            self.swipe_r_sel = ui.select(label="Right Layer", options={}, on_change=_sync_swipe).props("dense outlined").classes("flex-1")
                        self.swipe_row.bind_visibility_from(self.swipe_sw, "value")

                with ui.tab_panel(self.tab_style).style("padding: 8px 2px;"):
                    self.style_header = ui.label("No active layer selected").style(
                        "font-size: 13px; font-weight: 700; color: #f87171; margin-bottom: 6px;"
                    )

                    def _refresh_cmap_preview(cmap_name: str, rev: bool) -> None:
                        grad = cmap_stops_to_css_gradient(self._get_cmap_stops(cmap_name), reverse=rev)
                        self.sc_cmap_preview_bar.style(
                            f"width: 100%; height: 26px; border-radius: 6px; border: 1px solid #3f3f46; "
                            f"background: {grad}; cursor: pointer; display: flex; align-items: center; "
                            f"justify-content: space-between; padding: 0 8px;"
                        )
                        suffix = " (Rev)" if rev else ""
                        self.sc_cmap_preview_lbl.set_text(f"{cmap_name}{suffix}")
                    self._refresh_cmap_preview = _refresh_cmap_preview

                    def _open_visual_cmap_picker() -> None:
                        l_cur = self._active_layer()
                        if not l_cur or l_cur["type"] != "scalar":
                            return
                        cur_name = l_cur.get("cmapName", "Turbo")
                        cur_rev = bool(l_cur.get("cmapReverse", False))
                        with ui.dialog() as cdlg, ui.card().style(
                            "padding: 16px; width: 460px; max-width: 94vw; max-height: 82vh; gap: 8px;"
                        ):
                            with ui.row().classes("w-full items-center justify-between"):
                                ui.label("Choose Colormap").style("font-size: 16px; font-weight: 700;")
                                ui.button(icon="close", on_click=cdlg.close).props("flat round dense size=sm color=grey-4")
                            cm_search = ui.input(placeholder="Filter colormaps...").props("dense outlined clearable").classes("w-full")
                            cm_list = ui.column().classes("w-full gap-2").style("max-height: 54vh; overflow-y: auto;")

                            def _render_cm_items(_=None) -> None:
                                q = (cm_search.value or "").strip().lower()
                                cm_list.clear()
                                with cm_list:
                                    for cname in self._all_cmap_names():
                                        if q and q not in cname.lower():
                                            continue
                                        is_sel = (cname == cur_name)
                                        grad = cmap_stops_to_css_gradient(self._get_cmap_stops(cname), reverse=cur_rev)

                                        async def _pick_cm(nm: str = cname) -> None:
                                            l_now = self._active_layer()
                                            if l_now and l_now["type"] == "scalar":
                                                l_now["cmapName"] = nm
                                                self.ps.syncing_editor = True
                                                try:
                                                    self.sc_cmap_select.set_value(nm)
                                                finally:
                                                    self.ps.syncing_editor = False
                                                self.cpt_bounds_btn.set_enabled(nm in custom_colormaps)
                                                self._refresh_cmap_preview(nm, bool(l_now.get("cmapReverse", False)))
                                                self.render_layer_stack()
                                                await self.push_layer_style(l_now)
                                            cdlg.close()

                                        with ui.column().style(
                                            "width: 100%; padding: 6px 8px; border-radius: 7px; cursor: pointer; gap: 4px; "
                                            + (
                                                "background: rgba(239, 68, 68, 0.14); border: 1px solid #ef4444;"
                                                if is_sel
                                                else "background: #1f1f23; border: 1px solid #27272a;"
                                            )
                                        ).on("click", _pick_cm):
                                            with ui.row().classes("w-full items-center justify-between"):
                                                ui.label(cname).style("font-size: 12px; font-weight: 600; color: #f8fafc;")
                                                tag = "CPT" if cname in custom_colormaps else "Built-in"
                                                ui.label(tag).style("font-size: 10px; color: #94a3b8;")
                                            ui.element("div").style(
                                                f"width: 100%; height: 16px; border-radius: 4px; background: {grad}; "
                                                "border: 1px solid rgba(255,255,255,0.16);"
                                            )

                            cm_search.on_value_change(_render_cm_items)
                            _render_cm_items()
                        cdlg.open()

                    with ui.column().classes("w-full gap-2") as self.scalar_editor_col:
                        with ui.expansion("Data & Render Mode", icon="layers", value=True).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _sc_name_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["customName"] = e.value or ""
                                        self.style_header.set_text(f"Editing: {l['customName'] or l['id']}")
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                self.sc_name_input = ui.input(label="Layer Display Name", on_change=self._guard_editor(_sc_name_change)).props("dense outlined").classes("w-full")

                                async def _sc_var_change(e):
                                    if self.ps.syncing_editor or not e.value:
                                        return
                                    l = self._active_layer()
                                    if l and l["type"] == "scalar":
                                        if l.get("varKey") == e.value:
                                            return
                                        vinfo = self._get_var_info(e.value)
                                        l["varKey"] = e.value
                                        l["levelIdx"] = 0
                                        l["dimIndices"] = self._default_dim_indices(vinfo)
                                        l["numTimes"] = len(vinfo["times"]) if vinfo else 1
                                        l["customName"] = vinfo["var_name"] if vinfo else e.value
                                        l["displayUnit"] = vinfo["units"] if vinfo else ""
                                        l["scale"] = 1.0
                                        l["offset"] = 0.0
                                        await self._autoscale_layer_frame(l)
                                        self.render_layer_stack()
                                        self.populate_style_editor()
                                        await self.sync_layers_to_gl(fit_bounds=False)

                                self.sc_var_select = ui.select(label="Variable", options={}, with_input=True, on_change=self._guard_editor(_sc_var_change)).props("dense outlined").classes("w-full")

                                self.sc_dims_col = ui.column().classes("w-full gap-1")
                                self.sc_dims_col.set_visibility(False)

                                async def _sc_mode_change(e):
                                    if self.ps.syncing_editor or not e.value:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["mode"] = RENDER_MODES[e.value]
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                self.sc_mode_select = ui.select(
                                    label="Render Mode", options=list(RENDER_MODES.keys()),
                                    value="Smooth", on_change=self._guard_editor(_sc_mode_change),
                                ).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                                    self.sc_opacity_lbl = ui.label("78%").style("font-size: 12px; color: #94a3b8;")

                                async def _sc_opacity_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["opacity"] = float(e.value)
                                        self.sc_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                self.sc_opacity_slider = ui.slider(min=0.05, max=1.0, step=0.01, value=0.78, on_change=self._guard_editor(_sc_opacity_change)).classes("w-full")

                                async def _sc_time_match_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l and l.get("type") == "scalar":
                                        l["timeMatch"] = str(e.value or "auto")
                                        await self.sync_layers_to_gl(fit_bounds=False)

                                self.sc_time_match_sel = ui.select(
                                    label="Time Sync (Mixed Cadence)",
                                    options=TIME_MATCH_OPTIONS,
                                    value="auto",
                                    on_change=self._guard_editor(_sc_time_match_change),
                                ).props("dense outlined").classes("w-full").tooltip(
                                    "How this layer aligns when other layers have different time steps (e.g. daily mean vs 3-hourly)"
                                )

                        with ui.expansion("Colormap & Value Range", icon="palette", value=True).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                with ui.row().style(
                                    "width: 100%; height: 26px; border-radius: 6px; border: 1px solid #3f3f46; "
                                    "cursor: pointer; align-items: center; justify-content: space-between; padding: 0 8px;"
                                ).on("click", _open_visual_cmap_picker).tooltip("Click to browse visual colormap swatches") as self.sc_cmap_preview_bar:
                                    self.sc_cmap_preview_lbl = ui.label("Turbo").style(
                                        "font-size: 11px; font-weight: 700; color: #ffffff; "
                                        "text-shadow: 0 1px 3px rgba(0,0,0,0.95); background: rgba(0,0,0,0.45); "
                                        "padding: 1px 6px; border-radius: 4px;"
                                    )
                                    ui.icon("palette", size="14px").style(
                                        "color: #ffffff; filter: drop-shadow(0 1px 2px rgba(0,0,0,0.9));"
                                    )

                                async def _sc_cmap_change(e):
                                    if self.ps.syncing_editor or not e.value:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["cmapName"] = e.value
                                        self.cpt_bounds_btn.set_enabled(e.value in custom_colormaps)
                                        self._refresh_cmap_preview(e.value, bool(l.get("cmapReverse", False)))
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                async def _sc_cmap_rev_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["cmapReverse"] = bool(e.value)
                                        self._refresh_cmap_preview(l["cmapName"], l["cmapReverse"])
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                                    self.sc_cmap_select = ui.select(
                                        label="Colormap", options=self._all_cmap_names(), value="Turbo", on_change=self._guard_editor(_sc_cmap_change)
                                    ).props("dense outlined").classes("flex-1")
                                    self.sc_cmap_rev_switch = ui.switch("Flip", value=False, on_change=self._guard_editor(_sc_cmap_rev_change)).props(
                                        "dense color=red-5"
                                    ).tooltip("Reverse colormap direction")

                                with ui.row().classes("w-full gap-2"):
                                    async def _sc_bounds(e):
                                        if self.ps.syncing_editor:
                                            return
                                        l = self._active_layer()
                                        if l and self.sc_vmin_input.value is not None and self.sc_vmax_input.value is not None:
                                            l["vmin"] = float(self.sc_vmin_input.value)
                                            l["vmax"] = float(self.sc_vmax_input.value)
                                            self.render_layer_stack()
                                            await self.push_layer_style(l)

                                    self.sc_vmin_input = ui.number(label="Min (vmin)", value=0.0, format="%.5g", on_change=self._guard_editor(_sc_bounds)).props("dense outlined").classes("flex-1")
                                    self.sc_vmax_input = ui.number(label="Max (vmax)", value=1.0, format="%.5g", on_change=self._guard_editor(_sc_bounds)).props("dense outlined").classes("flex-1")

                                with ui.row().classes("w-full gap-1"):
                                    async def _btn_auto_frame():
                                        l = self._active_layer()
                                        if l:
                                            await self._autoscale_layer_frame(l)
                                            self.populate_style_editor()
                                            self.render_layer_stack()
                                            await self.push_layer_style(l)

                                    async def _btn_auto_all():
                                        l = self._active_layer()
                                        if l:
                                            await self._autoscale_layer_all(l)
                                            self.populate_style_editor()
                                            self.render_layer_stack()
                                            await self.push_layer_style(l)

                                    async def _btn_sym_bounds():
                                        l = self._active_layer()
                                        if l:
                                            mag = max(abs(float(l.get("vmin", 0.0))), abs(float(l.get("vmax", 1.0))))
                                            if mag <= 0.0:
                                                mag = 1.0
                                            l["vmin"] = round(-mag, 4)
                                            l["vmax"] = round(mag, 4)
                                            self.populate_style_editor()
                                            self.render_layer_stack()
                                            await self.push_layer_style(l)

                                    async def _btn_cpt_bounds():
                                        l = self._active_layer()
                                        if l and l["cmapName"] in custom_colormaps:
                                            c = custom_colormaps[l["cmapName"]]
                                            l["vmin"] = round(c["vmin"], 4)
                                            l["vmax"] = round(c["vmax"], 4)
                                            self.populate_style_editor()
                                            self.render_layer_stack()
                                            await self.push_layer_style(l)

                                    ui.button("Frame", on_click=_btn_auto_frame, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Auto-fit Min/Max to current frame")
                                    ui.button("All", on_click=_btn_auto_all, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Auto-fit Min/Max across all time steps")
                                    ui.button("±Sym", on_click=_btn_sym_bounds, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Center symmetric bounds around 0 (±Max)")
                                    self.cpt_bounds_btn = ui.button("CPT", on_click=_btn_cpt_bounds, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Use native .CPT bounds")
                                    self.cpt_bounds_btn.disable()

                                ui.button("Upload Custom .CPT", icon="upload_file", on_click=self.upload_cpt_native, color="#3f3f46").props("dense no-caps size=sm").classes("w-full")

                        with ui.expansion("Contours & H / L Extrema", icon="ssid_chart", value=False).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Contour Levels").style("font-size: 12px; color: #cbd5e1;")
                                    self.sc_contour_lbl = ui.label("14").style("font-size: 12px; color: #94a3b8;")

                                async def _sc_contour_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["contourLevels"] = int(e.value)
                                        self.sc_contour_lbl.set_text(str(l["contourLevels"]))
                                        await self.push_layer_style(l)

                                self.sc_contour_slider = ui.slider(min=4, max=40, step=1, value=14, on_change=self._guard_editor(_sc_contour_change)).classes("w-full")

                                async def _sc_cstep_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["contourStep"] = float(e.value or 0.0)
                                        await self.push_layer_style(l)

                                async def _sc_clbl_hl_change(e=None):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["showContourLabels"] = bool(self.sc_clbl_switch.value)
                                        l["showHL"] = bool(self.sc_hl_switch.value)
                                        await self.push_layer_style(l)

                                self.sc_cstep_input = ui.number(
                                    label="Exact Contour Interval (0 = auto, e.g. 4 hPa)",
                                    value=0.0, min=0.0, format="%.5g", on_change=self._guard_editor(_sc_cstep_change),
                                ).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full justify-between"):
                                    self.sc_clbl_switch = ui.switch("Contour Labels", value=False, on_change=self._guard_editor(_sc_clbl_hl_change)).props("dense")
                                    self.sc_hl_switch = ui.switch("Auto H / L", value=False, on_change=self._guard_editor(_sc_clbl_hl_change)).props("dense")

                                with ui.row().classes("w-full gap-2"):
                                    async def _sc_lw(e):
                                        if self.ps.syncing_editor:
                                            return
                                        l = self._active_layer()
                                        if l:
                                            l["lineWidth"] = float(e.value or 1.2)
                                            await self.push_layer_style(l)

                                    async def _sc_lc(e):
                                        if self.ps.syncing_editor:
                                            return
                                        l = self._active_layer()
                                        if l:
                                            l["lineColorName"] = e.value
                                            await self.push_layer_style(l)

                                    self.sc_lw_input = ui.number(label="Line Width", value=1.3, min=0.4, max=4.0, step=0.2, on_change=self._guard_editor(_sc_lw)).props("dense outlined").classes("flex-1")
                                    self.sc_lc_select = ui.select(label="Line Color", options=["Dark", "Light"], value="Dark", on_change=self._guard_editor(_sc_lc)).props("dense outlined").classes("flex-1")

                        with ui.expansion("Units, Transform & Masking", icon="tune", value=False).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _sc_preset_change(e):
                                    if self.ps.syncing_editor or not e.value:
                                        return
                                    l = self._active_layer()
                                    if l and e.value in UNIT_PRESETS:
                                        sc, off, un = UNIT_PRESETS[e.value]
                                        l["scale"] = sc
                                        l["offset"] = off
                                        if un:
                                            l["displayUnit"] = un
                                        await self._autoscale_layer_frame(l)
                                        self.render_layer_stack()
                                        self.populate_style_editor()
                                        await self.push_layer_style(l)

                                ui.select(label="Unit Preset", options=list(UNIT_PRESETS.keys()), value="Custom / Raw", on_change=self._guard_editor(_sc_preset_change)).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full gap-1"):
                                    async def _sc_scale_off(e):
                                        if self.ps.syncing_editor:
                                            return
                                        l = self._active_layer()
                                        if l:
                                            l["scale"] = float(self.sc_scale_input.value if self.sc_scale_input.value is not None else 1.0)
                                            l["offset"] = float(self.sc_offset_input.value if self.sc_offset_input.value is not None else 0.0)
                                            l["displayUnit"] = self.sc_unit_input.value or ""
                                            self.render_layer_stack()
                                            await self.push_layer_style(l)

                                    self.sc_scale_input = ui.number(label="Scale (×)", value=1.0, format="%.6g", on_change=self._guard_editor(_sc_scale_off)).props("dense outlined").classes("flex-1")
                                    self.sc_offset_input = ui.number(label="Offset (+)", value=0.0, format="%.6g", on_change=self._guard_editor(_sc_scale_off)).props("dense outlined").classes("flex-1")
                                    self.sc_unit_input = ui.input(label="Unit", value="", on_change=self._guard_editor(_sc_scale_off)).props("dense outlined").style("width: 72px;")

                                async def _sc_clip(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["clipOutOfRange"] = bool(e.value)
                                        await self.push_layer_style(l)

                                async def _sc_mask_change(e=None):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l:
                                        l["maskBelow"] = bool(self.sc_mask_switch.value)
                                        l["maskThreshold"] = float(self.sc_mask_thresh_input.value if self.sc_mask_thresh_input.value is not None else 0.0)
                                        await self.push_layer_style(l)

                                with ui.row().classes("w-full items-center gap-2"):
                                    self.sc_mask_switch = ui.switch("Hide ≤ threshold", value=False, on_change=self._guard_editor(_sc_mask_change)).props("dense").classes("flex-1")
                                    self.sc_mask_thresh_input = ui.number(label="≤ Val", value=0.0, format="%.4g", on_change=self._guard_editor(_sc_mask_change)).props("dense outlined").style("width: 82px;")

                                self.sc_clip_switch = ui.switch("Hide out-of-range (< Min / > Max)", value=False, on_change=self._guard_editor(_sc_clip)).props("dense")

                                ui.separator().classes("my-1 bg-zinc-800")

                                async def _sc_relief_change(e=None):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l and l["type"] == "scalar":
                                        rel_on = bool(self.sc_relief_switch.value)
                                        rel_str = float(self.sc_relief_strength_slider.value or 1.2)
                                        rel_az = int(round(float(self.sc_relief_az_slider.value or 315)))
                                        rel_el = int(round(float(self.sc_relief_el_slider.value or 40)))
                                        rel_style = str(self.sc_relief_style_select.value or "wispy")
                                        rel_vol = bool(self.sc_relief_vol_switch.value)
                                        l["reliefEnabled"] = rel_on
                                        l["reliefStrength"] = rel_str
                                        l["reliefAzimuth"] = rel_az
                                        l["reliefElevation"] = rel_el
                                        l["reliefStyle"] = rel_style
                                        l["reliefVolumetric"] = rel_vol
                                        self.sc_relief_strength_lbl.set_text(f"{rel_str:.2f}")
                                        self.sc_relief_az_lbl.set_text(f"{rel_az}°")
                                        self.sc_relief_el_lbl.set_text(f"{rel_el}°")
                                        self.sc_relief_controls_col.set_visibility(rel_on)
                                        await self.push_layer_style(l)

                                self.sc_relief_switch = ui.switch(
                                    "Data Relief Shading (Atmospheric)", value=False, on_change=self._guard_editor(_sc_relief_change)
                                ).props("dense").tooltip(
                                    "Illuminate fine-scale wisps, swirls, and ridges directly from the scalar data field"
                                )
                                with ui.column().classes("w-full gap-1 pl-2") as self.sc_relief_controls_col:
                                    self.sc_relief_style_select = ui.select(
                                        label="Shading Style",
                                        options={"wispy": "Atmospheric Wispy (Filaments)", "sculpted": "Sculpted 3D Relief"},
                                        value="wispy",
                                        on_change=self._guard_editor(_sc_relief_change),
                                    ).props("dense outlined").classes("w-full")
                                    self.sc_relief_vol_switch = ui.switch(
                                        "Volumetric Glow Fade (transparent lows)",
                                        value=False,
                                        on_change=self._guard_editor(_sc_relief_change),
                                    ).props("dense").tooltip(
                                        "Smoothly dissolve low values into transparency so shaded plumes glow over the map"
                                    )
                                    with ui.row().classes("w-full items-center gap-2"):
                                        ui.label("Depth").classes("text-xs text-zinc-400").style("width: 48px;")
                                        self.sc_relief_strength_slider = ui.slider(
                                            min=0.1, max=3.0, step=0.05, value=1.2, on_change=self._guard_editor(_sc_relief_change)
                                        ).classes("flex-1")
                                        self.sc_relief_strength_lbl = ui.label("1.20").classes("text-xs text-zinc-300 font-mono").style("width: 34px; text-align: right;")
                                    with ui.row().classes("w-full items-center gap-2"):
                                        ui.label("Sun Az").classes("text-xs text-zinc-400").style("width: 48px;")
                                        self.sc_relief_az_slider = ui.slider(
                                            min=0, max=360, step=5, value=315, on_change=self._guard_editor(_sc_relief_change)
                                        ).classes("flex-1")
                                        self.sc_relief_az_lbl = ui.label("315°").classes("text-xs text-zinc-300 font-mono").style("width: 34px; text-align: right;")
                                    with ui.row().classes("w-full items-center gap-2"):
                                        ui.label("Sun El").classes("text-xs text-zinc-400").style("width: 48px;")
                                        self.sc_relief_el_slider = ui.slider(
                                            min=10, max=80, step=2, value=40, on_change=self._guard_editor(_sc_relief_change)
                                        ).classes("flex-1")
                                        self.sc_relief_el_lbl = ui.label("40°").classes("text-xs text-zinc-300 font-mono").style("width: 34px; text-align: right;")
                                self.sc_relief_controls_col.set_visibility(False)

                    with ui.column().classes("w-full gap-2") as self.wind_editor_col:
                        with ui.expansion("Wind Components & Style", icon="air", value=True).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _w_name_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l and l["type"] == "wind":
                                        l["customName"] = e.value or "Wind"
                                        self.style_header.set_text(f"Editing: {l['customName']}")
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                self.w_name_input = ui.input(label="Layer Name", on_change=self._guard_editor(_w_name_change)).props("dense outlined").classes("w-full")

                                async def _w_uv_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l and l["type"] == "wind":
                                        if l.get("uVarKey") == self.w_u_select.value and l.get("vVarKey") == self.w_v_select.value:
                                            return
                                        l["uVarKey"] = self.w_u_select.value
                                        l["vVarKey"] = self.w_v_select.value
                                        uinfo = self._get_var_info(l["uVarKey"])
                                        l["levelIdx"] = 0
                                        l["dimIndices"] = self._default_dim_indices(uinfo)
                                        l["numTimes"] = len(uinfo["times"]) if uinfo else 1
                                        self.populate_style_editor()
                                        await self.sync_layers_to_gl(fit_bounds=False)

                                self.w_u_select = ui.select(label="U-Component", options={}, with_input=True, on_change=self._guard_editor(_w_uv_change)).props("dense outlined").classes("w-full")
                                self.w_v_select = ui.select(label="V-Component", options={}, with_input=True, on_change=self._guard_editor(_w_uv_change)).props("dense outlined").classes("w-full")

                                self.w_dims_col = ui.column().classes("w-full gap-1")
                                self.w_dims_col.set_visibility(False)

                                async def _w_style_update(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l and l["type"] == "wind":
                                        prev_style = l.get("vectorStyle")
                                        l["vectorStyle"] = self.w_style_select.value
                                        if prev_style != l["vectorStyle"] and l["vectorStyle"] == "static_streamlines":
                                            self.ps.syncing_editor = True
                                            try:
                                                self.w_stream_arrows_switch.set_value(True)
                                            finally:
                                                self.ps.syncing_editor = False
                                        l["colorMode"] = self.w_color_select.value
                                        l["spacing"] = int(self.w_spacing_slider.value)
                                        l["vectorScale"] = float(self.w_scale_slider.value)
                                        l["streamArrows"] = bool(self.w_stream_arrows_switch.value)
                                        l["streamSpeed"] = float(self.w_stream_speed_slider.value)
                                        l["opacity"] = float(self.w_opacity_slider.value)
                                        self.w_spacing_lbl.set_text(f"{l['spacing']} px")
                                        self.w_scale_lbl.set_text(f"{l['vectorScale']:.1f}x")
                                        self.w_stream_speed_lbl.set_text(f"{l['streamSpeed']:.1f}x")
                                        self.w_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                        is_stream = l["vectorStyle"] in ("streamlines", "static_streamlines")
                                        self.w_stream_arrows_switch.set_visibility(is_stream)
                                        self.w_stream_speed_col.set_visibility(l["vectorStyle"] == "streamlines")
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                self.w_style_select = ui.select(
                                    label="Vector Style",
                                    options={
                                        "arrows": "Arrows",
                                        "barbs": "Wind Barbs (kt)",
                                        "streamlines": "Animated Streamlines",
                                        "static_streamlines": "Static Streamlines",
                                    },
                                    value="arrows", on_change=self._guard_editor(_w_style_update),
                                ).props("dense outlined").classes("w-full")
                                self.w_stream_arrows_switch = ui.switch(
                                    "Streamline Arrowheads", value=False, on_change=self._guard_editor(_w_style_update)
                                ).props("dense")
                                self.w_stream_arrows_switch.set_visibility(False)
                                with ui.column().classes("w-full gap-0") as self.w_stream_speed_col:
                                    with ui.row().classes("w-full items-center justify-between"):
                                        ui.label("Flow Speed").style("font-size: 12px; color: #cbd5e1;")
                                        self.w_stream_speed_lbl = ui.label("1.0x").style("font-size: 12px; color: #94a3b8;")
                                    self.w_stream_speed_slider = ui.slider(min=0.2, max=3.0, step=0.1, value=1.0, on_change=self._guard_editor(_w_style_update)).classes("w-full")
                                self.w_stream_speed_col.set_visibility(False)
                                self.w_color_select = ui.select(
                                    label="Vector Color",
                                    options={"white": "White", "black": "Black", "cyan": "Cyan", "yellow": "Yellow", "speed": "Color by Speed"},
                                    value="white", on_change=self._guard_editor(_w_style_update),
                                ).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Spacing (Density)").style("font-size: 12px; color: #cbd5e1;")
                                    self.w_spacing_lbl = ui.label("36 px").style("font-size: 12px; color: #94a3b8;")
                                self.w_spacing_slider = ui.slider(min=18, max=80, step=2, value=36, on_change=self._guard_editor(_w_style_update)).classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Vector / Line Size").style("font-size: 12px; color: #cbd5e1;")
                                    self.w_scale_lbl = ui.label("1.0x").style("font-size: 12px; color: #94a3b8;")
                                self.w_scale_slider = ui.slider(min=0.4, max=2.5, step=0.1, value=1.0, on_change=self._guard_editor(_w_style_update)).classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                                    self.w_opacity_lbl = ui.label("90%").style("font-size: 12px; color: #94a3b8;")
                                self.w_opacity_slider = ui.slider(min=0.1, max=1.0, step=0.05, value=0.9, on_change=self._guard_editor(_w_style_update)).classes("w-full")

                                async def _w_time_match_change(e):
                                    if self.ps.syncing_editor:
                                        return
                                    l = self._active_layer()
                                    if l and l.get("type") == "wind":
                                        l["timeMatch"] = str(e.value or "auto")
                                        await self.sync_layers_to_gl(fit_bounds=False)

                                self.w_time_match_sel = ui.select(
                                    label="Time Sync (Mixed Cadence)",
                                    options=TIME_MATCH_OPTIONS,
                                    value="auto",
                                    on_change=self._guard_editor(_w_time_match_change),
                                ).props("dense outlined").classes("w-full").tooltip(
                                    "How this wind layer aligns when other layers have different time steps"
                                )

                        with ui.expansion("Wind Units & Scaling", icon="straighten", value=False).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _w_unit_preset(e):
                                    if self.ps.syncing_editor or not e.value:
                                        return
                                    l = self._active_layer()
                                    if l and l["type"] == "wind" and e.value in WIND_UNIT_PRESETS:
                                        sc, un = WIND_UNIT_PRESETS[e.value]
                                        l["scale"] = sc
                                        l["displayUnit"] = un
                                        self.populate_style_editor()
                                        self.render_layer_stack()
                                        await self.push_layer_style(l)

                                ui.select(label="Wind Unit Preset", options=list(WIND_UNIT_PRESETS.keys()), value="m/s (×1)", on_change=self._guard_editor(_w_unit_preset)).props("dense outlined").classes("w-full")
                                with ui.row().classes("w-full gap-2"):
                                    async def _w_unit_manual(e):
                                        if self.ps.syncing_editor:
                                            return
                                        l = self._active_layer()
                                        if l and l["type"] == "wind":
                                            l["scale"] = float(self.w_unit_mult_input.value or 1.0)
                                            l["displayUnit"] = self.w_unit_label_input.value or "m/s"
                                            self.render_layer_stack()
                                            await self.push_layer_style(l)

                                    self.w_unit_mult_input = ui.number(label="Scale (×)", value=1.0, format="%.5g", on_change=self._guard_editor(_w_unit_manual)).props("dense outlined").classes("flex-1")
                                    self.w_unit_label_input = ui.input(label="Unit", value="m/s", on_change=self._guard_editor(_w_unit_manual)).props("dense outlined").classes("flex-1")

                    # -- Trajectory Layer Editor --
                    with ui.column().classes("w-full gap-2") as self.traj_editor_col:
                        async def _tr_style_change(_=None):
                            if self.ps.syncing_editor:
                                return
                            l = self._active_layer()
                            if l and l.get("type") == "trajectory":
                                previous_target = l.get("targetView", "all")
                                l["customName"] = self.tr_name_input.value or "Trajectory"
                                l["targetView"] = self.tr_view_sel.value or "all"
                                l["colorMode"] = self.tr_color_sel.value or "pressure"
                                l["showLabels"] = bool(self.tr_show_labels_sw.value)
                                l["labelFormat"] = str(self.tr_label_fmt_sel.value or "date")
                                l["markerIntervalHours"] = int(self.tr_interval_sel.value if self.tr_interval_sel.value is not None else 24)
                                l["progressiveDraw"] = bool(self.tr_progressive_sw.value)
                                l["trailHours"] = int(self.tr_trail_sel.value if self.tr_trail_sel.value is not None else 0)
                                self.tr_label_fmt_sel.set_visibility(l["showLabels"])
                                self.tr_trail_sel.set_visibility(l["progressiveDraw"])
                                l["opacity"] = float(self.tr_opacity_slider.value or 1.0)
                                self.tr_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                self.render_layer_stack()
                                if previous_target != l["targetView"]:
                                    await self.sync_layers_to_gl(fit_bounds=False)
                                else:
                                    await self.push_layer_style(l)

                        async def _open_active_traj_profile():
                            l = self._active_layer()
                            if not l or l.get("type") != "trajectory" or not l.get("trajData"):
                                ui.notify("Select a trajectory layer first.", type="warning")
                                return
                            await open_trajectory_profile_dialog(
                                l["trajData"],
                                l.get("customName", "Trajectory"),
                                _pending_png_saves,
                                self._run_js,
                            )

                        self.tr_name_input = ui.input(label="Trajectory Name", on_change=self._guard_editor(_tr_style_change)).props("dense outlined").classes("w-full")
                        self.tr_color_sel = ui.select(
                            label="Color Track By",
                            options={
                                "pressure": "Pressure / Altitude (hPa)",
                                "time": "Elapsed Time",
                                "speed": "Wind Speed (m/s)",
                                "omega": "Vertical Velocity ω (Pa/s)",
                            },
                            value="pressure",
                            on_change=self._guard_editor(_tr_style_change),
                        ).props("dense outlined").classes("w-full")
                        self.tr_interval_sel = ui.select(
                            label="Dot / Label Interval",
                            options={
                                6: "Every 6 hours",
                                12: "Every 12 hours",
                                24: "Every 24 hours (1d)",
                                48: "Every 48 hours (2d)",
                                72: "Every 72 hours (3d)",
                                0: "Start & End Only",
                            },
                            value=24,
                            on_change=self._guard_editor(_tr_style_change),
                        ).props("dense outlined").classes("w-full")
                        self.tr_show_labels_sw = ui.switch(
                            "Show Marker Labels",
                            value=True,
                            on_change=self._guard_editor(_tr_style_change),
                        ).props("dense")
                        self.tr_label_fmt_sel = ui.select(
                            label="Label Format",
                            options={
                                "date": "Calendar Date (11 Nov / 11 Nov 12Z)",
                                "relative": "Relative (D+1 / +12h)",
                            },
                            value="date",
                            on_change=self._guard_editor(_tr_style_change),
                        ).props("dense outlined").classes("w-full")
                        self.tr_progressive_sw = ui.switch(
                            "Draw Line Over Time (Animate)",
                            value=False,
                            on_change=self._guard_editor(_tr_style_change),
                        ).props("dense color=cyan").tooltip(
                            "Progressively draw the trajectory line and markers as the animation plays or scrubs through time"
                        )
                        self.tr_trail_sel = ui.select(
                            label="Animated Trail Window",
                            options={
                                0: "Full Path (Keep Drawn)",
                                12: "Last 12 hours (Fading Tail)",
                                24: "Last 24 hours (Fading Tail)",
                                48: "Last 48 hours (Fading Tail)",
                                72: "Last 72 hours (Fading Tail)",
                            },
                            value=0,
                            on_change=self._guard_editor(_tr_style_change),
                        ).props("dense outlined").classes("w-full")
                        self.tr_trail_sel.set_visibility(False)
                        self.tr_view_sel = ui.select(
                            label="Show on Map View",
                            options={
                                "all": "All Views",
                                "0": "View 1 Only",
                                "1": "View 2 Only",
                                "2": "View 3 Only",
                                "3": "View 4 Only",
                            },
                            value="all",
                            on_change=self._guard_editor(_tr_style_change),
                        ).props("dense outlined").classes("w-full")
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                            self.tr_opacity_lbl = ui.label("100%").style("font-size: 12px; color: #94a3b8;")
                        self.tr_opacity_slider = ui.slider(min=0.1, max=1.0, step=0.05, value=1.0, on_change=self._guard_editor(_tr_style_change)).classes("w-full")
                        self.tr_profile_btn = ui.button(
                            "Open Vertical Profile (P / ω / Wind)",
                            icon="stacked_line_chart",
                            on_click=_open_active_traj_profile,
                            color="#0284c7",
                        ).props("dense").classes("w-full mt-1")

                    self.scalar_editor_col.set_visibility(False)
                    self.wind_editor_col.set_visibility(False)
                    self.traj_editor_col.set_visibility(False)

                with ui.tab_panel(self.tab_labels).style("padding: 8px 2px;"):
                    ui.label("MAP PROJECTION (60 FPS GPU)").style("font-size: 10px; font-weight: 700; color: #f87171;")

                    async def _on_proj_change(e):
                        if self.ps.syncing_proj or not e.value:
                            return
                        self._set_primary_projection(e.value, reset=True)

                    def _on_proj_opts_change(_=None):
                        if self.ps.syncing_proj:
                            return
                        self.ps.proj_cfg = normalize_projection_config({
                            "mode": self.ps.proj_cfg.get("mode", "mercator"),
                            "centerLon": float(self.clon_slider.value or 0.0),
                            "polarMinLat": float(self.minlat_slider.value or 0.0),
                            "showGraticule": bool(self.grat_sw.value),
                            "showGratLabels": bool(self.grat_lbl_sw.value),
                            "gratSpacing": self.grat_sp_sel.value or "auto",
                            "rimStyle": self.rim_sel.value or "crisp",
                            "discBackdrop": self.backdrop_sel.value or "auto",
                        })
                        self.clon_lbl.set_text(self._format_meridian_text(self.ps.proj_cfg["centerLon"]))
                        self.minlat_lbl.set_text(self._format_polar_cutoff_text(self.ps.proj_cfg["polarMinLat"], self.ps.proj_cfg["mode"]))
                        self._push_projection_cfg(view_idx=None, reset=False)
                        self._save_session_snapshot(persist_disk=False)

                    def _set_meridian_preset(lon_val: float) -> None:
                        self.clon_slider.set_value(float(lon_val))
                        _on_proj_opts_change()

                    def _set_cutoff_preset(lat_val: float) -> None:
                        self.minlat_slider.set_value(float(lat_val))
                        _on_proj_opts_change()

                    with ui.row().classes("w-full gap-1 items-center mb-1"):
                        self.proj_sel = ui.select(
                            label="Projection",
                            options=PROJECTION_OPTIONS,
                            value="mercator",
                            on_change=self._guard_proj(_on_proj_change),
                        ).props("dense outlined").classes("flex-1")
                        ui.button(
                            icon="restart_alt",
                            on_click=lambda: self._set_primary_projection(self.proj_sel.value or "mercator", reset=True),
                            color="#27272a",
                        ).props("dense").tooltip("Reset Projection View (Left-drag: Rotate, Right-drag: Pan, Wheel: Zoom)")

                    with ui.column().classes("w-full gap-1 mb-2").style(
                        "background: rgba(15, 23, 42, 0.45); border: 1px solid #27272a; "
                        "border-radius: 8px; padding: 8px;"
                    ) as self.non_merc_box:
                        with ui.row().classes("w-full justify-between items-center"):
                            ui.label("Central Meridian").style("font-size: 11px; color: #cbd5e1; font-weight: 600;")
                            self.clon_lbl = ui.label("0°").style("font-size: 11px; color: #38bdf8; font-weight: 700;")
                        self.clon_slider = ui.slider(
                            min=-180,
                            max=180,
                            step=5,
                            value=0,
                            on_change=_on_proj_opts_change,
                        ).classes("w-full")
                        with ui.row().classes("w-full gap-1 flex-wrap"):
                            for m_lbl, m_val in (("0°", 0.0), ("45°E", 45.0), ("105°E", 105.0), ("180°", 180.0), ("90°W", -90.0)):
                                ui.button(
                                    m_lbl,
                                    on_click=lambda v=m_val: _set_meridian_preset(v),
                                    color="#27272a",
                                ).props("dense no-caps size=xs outline").style("color: #cbd5e1; border-color: #3f3f46;")

                        with ui.column().classes("w-full gap-1 mt-1") as self.polar_only_box:
                            with ui.row().classes("w-full justify-between items-center"):
                                ui.label("Bounding Latitude").style("font-size: 11px; color: #cbd5e1; font-weight: 600;")
                                self.minlat_lbl = ui.label("0° (Full Hemisphere)").style("font-size: 11px; color: #38bdf8; font-weight: 700;")
                            self.minlat_slider = ui.slider(
                                min=0,
                                max=70,
                                step=5,
                                value=0,
                                on_change=_on_proj_opts_change,
                            ).classes("w-full")
                            with ui.row().classes("w-full gap-1 flex-wrap"):
                                for c_lbl, c_val in (
                                    ("0° Hem", 0.0),
                                    ("15°", 15.0),
                                    ("20° Mid", 20.0),
                                    ("30° Vortex", 30.0),
                                    ("45° Polar", 45.0),
                                ):
                                    ui.button(
                                        c_lbl,
                                        on_click=lambda v=c_val: _set_cutoff_preset(v),
                                        color="#27272a",
                                    ).props("dense no-caps size=xs outline").style("color: #cbd5e1; border-color: #3f3f46;")

                        with ui.row().classes("w-full justify-between items-center mt-1"):
                            self.grat_sw = ui.switch("Graticule", value=True, on_change=_on_proj_opts_change).props("dense")
                            self.grat_lbl_sw = ui.switch("Degree Labels", value=True, on_change=_on_proj_opts_change).props("dense")

                        with ui.row().classes("w-full gap-1 mt-1"):
                            self.grat_sp_sel = ui.select(
                                label="Grid",
                                options={
                                    "auto": "Auto",
                                    "10x30": "10°/30°",
                                    "15x30": "15°/30°",
                                    "20x30": "20°/30°",
                                    "30x60": "30°/60°",
                                },
                                value="auto",
                                on_change=_on_proj_opts_change,
                            ).props("dense outlined").classes("flex-1")
                            self.rim_sel = ui.select(
                                label="Rim",
                                options={
                                    "crisp": "Crisp",
                                    "cyan": "Cyan",
                                    "subtle": "Subtle",
                                    "none": "None",
                                },
                                value="crisp",
                                on_change=_on_proj_opts_change,
                            ).props("dense outlined").classes("flex-1")
                            self.backdrop_sel = ui.select(
                                label="Disc",
                                options={
                                    "auto": "Auto",
                                    "black": "Black",
                                    "navy": "Navy",
                                    "white": "White",
                                    "transparent": "None",
                                },
                                value="auto",
                                on_change=_on_proj_opts_change,
                            ).props("dense outlined").classes("flex-1")

                        ui.label("Left-drag: Rotate • Right-drag: Pan • Wheel: Zoom • Dbl-click: Center").style(
                            "font-size: 10px; color: #94a3b8; margin-top: 2px;"
                        )

                    self.non_merc_box.set_visibility(False)
                    self.polar_only_box.set_visibility(False)
                    self.proj_ui.update({
                        "proj_sel": self.proj_sel,
                        "non_merc_box": self.non_merc_box,
                        "polar_only_box": self.polar_only_box,
                        "clon_slider": self.clon_slider,
                        "clon_lbl": self.clon_lbl,
                        "minlat_slider": self.minlat_slider,
                        "minlat_lbl": self.minlat_lbl,
                        "grat_sw": self.grat_sw,
                        "grat_lbl_sw": self.grat_lbl_sw,
                        "grat_sp_sel": self.grat_sp_sel,
                        "rim_sel": self.rim_sel,
                        "backdrop_sel": self.backdrop_sel,
                    })

                    ui.separator().classes("mb-2")
                    ui.label("BASEMAP & TILE OVERLAYS (MANAGE IN /settings)").style("font-size: 10px; font-weight: 700; color: #94a3b8;")

                    self.basemap_names = [k for k, v in preset_store.map_layers.items() if not v.get("isOverlay")]
                    self.overlay_names = [k for k, v in preset_store.map_layers.items() if v.get("isOverlay")]

                    async def _on_basemap_change(e):
                        if not e.value or e.value not in preset_store.map_layers:
                            return
                        self.ps.basemap = e.value
                        cfg = preset_store.map_layers[e.value]
                        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setBasemapConfig', {json.dumps(cfg)})")

                    async def _on_overlays_change(e):
                        self.ps.tile_overlays = list(e.value or [])
                        cfgs = [preset_store.map_layers[n] for n in self.ps.tile_overlays if n in preset_store.map_layers]
                        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setTileOverlays', {json.dumps(cfgs)})")

                    ui.select(
                        label="Basemap",
                        options=self.basemap_names or ["OpenStreetMap"],
                        value=(self.basemap_names[0] if self.basemap_names else "OpenStreetMap"),
                        on_change=_on_basemap_change,
                    ).props("dense outlined").classes("w-full mb-1")

                    if self.overlay_names:
                        self.default_ov = (
                            ["Clean Borders & Labels (Light)"]
                            if "Clean Borders & Labels (Light)" in self.overlay_names
                            else ([self.overlay_names[0]] if self.overlay_names else [])
                        )
                        self.ps.tile_overlays = list(self.default_ov)
                        ui.select(
                            label="Top Borders & Labels Overlays",
                            options=self.overlay_names,
                            multiple=True,
                            value=self.default_ov,
                            on_change=_on_overlays_change,
                        ).props("dense outlined use-chips").classes("w-full mb-2")

                    with ui.row().classes("w-full gap-2 mb-2 items-center"):
                        ui.button("Fit Data", on_click=lambda: self._run_js(f"window._metplotCallAll({self._mv_count()}, 'fitDataBounds')"), color="#27272a").props("dense").classes("flex-1")
                        ui.button("Clear Box", on_click=lambda: self._run_js(f"window._metplotCallAll({self._mv_count()}, 'clearRegionBox')"), color="#27272a").props("dense").classes("flex-1")
                    ui.switch(
                        "Data Box Only (Hide outside map)",
                        value=False,
                        on_change=lambda e: self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setDataBoxOnly', {json.dumps(bool(e.value))})"),
                    ).props("dense").tooltip("Mask everything outside the data's bounding box and crop exports tightly to data")

                    ui.separator()
                    ui.label("VECTOR COASTLINES & COUNTRY BORDERS (ON TOP)").style("font-size: 10px; font-weight: 700; color: #f87171; margin-top: 6px;")

                    async def _on_vector_borders_change(_=None):
                        cfg = {
                            "enabled": bool(self.vb_sw.value),
                            "showLabels": bool(self.vb_lbl_sw.value),
                            "color": self.vb_col_sel.value or "#111111",
                            "width": float(self.vb_w_sel.value or 1.4),
                        }
                        self.ps.vb_cfg = cfg
                        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setVectorBorders', {json.dumps(cfg)})")

                    with ui.row().classes("w-full justify-between"):
                        self.vb_sw = ui.switch("Borders", value=True, on_change=_on_vector_borders_change).props("dense")
                        self.vb_lbl_sw = ui.switch("Country & City Labels", value=True, on_change=_on_vector_borders_change).props("dense")
                    with ui.row().classes("w-full gap-2 mb-1"):
                        self.vb_col_sel = ui.select(
                            label="Border Color",
                            options={"#111111": "Black", "#ffffff": "White", "#334155": "Dark Slate", "#fde047": "Yellow"},
                            value="#111111",
                            on_change=_on_vector_borders_change,
                        ).props("dense outlined").classes("flex-1")
                        self.vb_w_sel = ui.select(
                            label="Width",
                            options={1.0: "1.0 px", 1.4: "1.4 px", 2.0: "2.0 px", 2.6: "2.6 px"},
                            value=1.4,
                            on_change=_on_vector_borders_change,
                        ).props("dense outlined").style("width: 105px;")

                    ui.separator()
                    async def _on_blend_change(_=None):
                        self.ps.blend_mode = self.blend_mode_sel.value or "normal"
                        self._run_js(
                            f"window._metplotCallAll({self._mv_count()}, 'setRenderQuality', {json.dumps({'blendMode': self.ps.blend_mode})})"
                        )

                    self.blend_mode_sel = ui.select(
                        label="Data Layer Blend Mode",
                        options={
                            "normal": "Normal (100% Vivid Data)",
                            "multiply": "Multiply (Light Maps)",
                            "screen": "Screen (Glow — Dark Maps)",
                        },
                        value="normal",
                        on_change=_on_blend_change,
                    ).props("dense outlined").classes("w-full my-1")

                    ui.separator()
                    ui.label("MAP TITLE, COLORBAR & WATERMARK").style("font-size: 10px; font-weight: 700; color: #94a3b8; margin-top: 6px;")

                    self.hud_syncing = {"busy": False}

                    def _on_hud_target_change(e=None):
                        self.ps.hud_target = self.hud_target_sel.value or "all"
                        self.hud_syncing["busy"] = True
                        try:
                            if self.ps.hud_target == "all":
                                self.hud_title_in.set_value(self.ps.hud_title)
                                self.hud_sub_in.set_value(self.ps.hud_subtitle)
                                self.hud_wm_in.set_value(self.ps.hud_watermark)
                            else:
                                vc = self.ps.mv_views[int(self.ps.hud_target)]
                                self.hud_title_in.set_value(vc.get("title", ""))
                                self.hud_sub_in.set_value(vc.get("subtitle", ""))
                                self.hud_wm_in.set_value(vc.get("watermark", ""))
                        finally:
                            self.hud_syncing["busy"] = False

                    self.hud_target_sel = ui.select(
                        label="Edit Target View (Title / Labels)",
                        options={
                            "all": "All Views (Global)",
                            "0": "View 1 Only",
                            "1": "View 2 Only",
                            "2": "View 3 Only",
                            "3": "View 4 Only",
                        },
                        value="all",
                        on_change=_on_hud_target_change,
                    ).props("dense outlined").classes("w-full")

                    async def _on_hud_change(e=None):
                        if self.hud_syncing["busy"]:
                            return
                        if self.ps.hud_target == "all":
                            self.ps.hud_title = self.hud_title_in.value or ""
                            self.ps.hud_subtitle = self.hud_sub_in.value or ""
                            self.ps.hud_watermark = self.hud_wm_in.value or ""
                        else:
                            vc = self.ps.mv_views[int(self.ps.hud_target)]
                            vc["title"] = self.hud_title_in.value or ""
                            vc["subtitle"] = self.hud_sub_in.value or ""
                            vc["watermark"] = self.hud_wm_in.value or ""
                        self.ps.colorbar_pos = self.cb_pos_sel.value or "bottom-right"
                        self.ps.show_title = bool(self.show_title_sw.value)
                        self.ps.show_colorbar = bool(self.show_cb_sw.value)
                        self.ps.show_zoom = bool(self.show_zoom_sw.value)
                        self.ps.show_hover = bool(self.show_hover_sw.value)
                        preset_store.set_setting("show_zoom_buttons", self.ps.show_zoom)
                        preset_store.set_setting("show_hover_hud", self.ps.show_hover)
                        await self.push_hud_config()

                    self._hud_change_guarded = self._guard_flag(lambda: self.hud_syncing["busy"], _on_hud_change)
                    self.hud_title_in = ui.input(label="Custom Title (blank = auto)", on_change=self._hud_change_guarded).props("dense outlined").classes("w-full")
                    self.hud_sub_in = ui.input(label="Custom Subtitle / Note", on_change=self._hud_change_guarded).props("dense outlined").classes("w-full")
                    self.hud_wm_in = ui.input(label="Watermark / Credit Text", placeholder="e.g. MetPlot • @yourhandle", on_change=self._hud_change_guarded).props("dense outlined").classes("w-full")
                    self.cb_pos_sel = ui.select(
                        label="Colorbar Position",
                        options={
                            "bottom-right": "Bottom Right (Inside)",
                            "bottom-center": "Bottom Center (Inside)",
                            "top-right": "Top Right (Inside)",
                            "dock-bottom": "Outside Map (Docked Below)",
                        },
                        value="bottom-right",
                        on_change=self._hud_change_guarded,
                    ).props("dense outlined").classes("w-full")
                    with ui.row().classes("w-full justify-between"):
                        self.show_title_sw = ui.switch("Show Title", value=True, on_change=self._hud_change_guarded).props("dense")
                        self.show_cb_sw = ui.switch("Show Colorbar", value=True, on_change=self._hud_change_guarded).props("dense")
                    with ui.row().classes("w-full justify-between"):
                        self.show_zoom_sw = ui.switch("Show Zoom Buttons", value=self.ps.show_zoom, on_change=self._hud_change_guarded).props("dense")
                        self.show_hover_sw = ui.switch("Show Lat/Lon Readout", value=self.ps.show_hover, on_change=self._hud_change_guarded).props("dense")

                    ui.separator()
                    ui.label("CUSTOM MAP PINS & LABELS (PER VIEW)").style("font-size: 10px; font-weight: 700; color: #94a3b8; margin-top: 6px;")

                    with ui.row().classes("w-full gap-2"):
                        self.lbl_text_in = ui.input(label="Label Text", value="City / Storm").props("dense outlined").classes("flex-1")
                        self.lbl_color_sel = ui.select(label="Color", options=list(LABEL_COLORS.keys()), value="White").props("dense outlined").style("width: 100px;")

                    async def _toggle_place_mode():
                        self.ps.place_label_mode = not self.ps.place_label_mode
                        self.place_lbl_btn.props("color=red" if self.ps.place_label_mode else "color=grey-9")
                        self.place_lbl_btn.set_text("Stop Placing Labels" if self.ps.place_label_mode else "Click Map to Place Label")
                        col_hex = LABEL_COLORS.get(self.lbl_color_sel.value, "#ffffff")
                        if self.ps.hud_target == "all":
                            self._run_js(
                                f"window._metplotCallAll({self._mv_count()}, 'setLabelPlacementMode', {json.dumps(self.ps.place_label_mode)}, "
                                f"{json.dumps(self.lbl_text_in.value or 'Label')}, {json.dumps(col_hex)})"
                            )
                        else:
                            t_vi = int(self.ps.hud_target)
                            for i in range(self._mv_count()):
                                en = self.ps.place_label_mode and (i == t_vi)
                                self._run_js(
                                    f"window._metplotCallView({i}, 'setLabelPlacementMode', {json.dumps(en)}, "
                                    f"{json.dumps(self.lbl_text_in.value or 'Label')}, {json.dumps(col_hex)})"
                                )

                    self.place_lbl_btn = ui.button("Click Map to Place Label", on_click=_toggle_place_mode, color="#27272a").props("dense").classes("w-full mt-1")

                    with ui.row().classes("w-full gap-1 mt-2 items-center"):
                        self.pin_lat_in = ui.number(label="Lat", value=25.0, format="%.3f").props("dense outlined").classes("flex-1")
                        self.pin_lon_in = ui.number(label="Lon", value=55.0, format="%.3f").props("dense outlined").classes("flex-1")

                        async def _add_manual_pin():
                            new_pin = {
                                "id": f"pin_{uuid.uuid4().hex[:6]}",
                                "lat": float(self.pin_lat_in.value or 0.0),
                                "lon": float(self.pin_lon_in.value or 0.0),
                                "text": self.lbl_text_in.value or "Label",
                                "color": LABEL_COLORS.get(self.lbl_color_sel.value, "#ffffff"),
                                "fontSize": 13,
                            }
                            if self.ps.hud_target == "all":
                                self.ps.map_labels.append(new_pin)
                            else:
                                self.ps.mv_views[int(self.ps.hud_target)].setdefault("labels", []).append(new_pin)
                            await self.push_map_labels()

                        ui.button("Add", on_click=_add_manual_pin, color="#ef4444").props("dense")

                    with ui.row().classes("w-full justify-between items-center mt-2"):
                        ui.label("Placed Labels").style("font-size: 11px; color: #94a3b8;")
                        async def _clear_labels():
                            if self.ps.hud_target == "all":
                                self.ps.map_labels = []
                                for v in self.ps.mv_views:
                                    v["labels"] = []
                            else:
                                self.ps.mv_views[int(self.ps.hud_target)]["labels"] = []
                            await self.push_map_labels()
                        ui.button("Clear", on_click=_clear_labels).props("flat dense size=xs color=red-4")

                    self.labels_list_col = ui.column().classes("w-full gap-1 mt-1")
                    self.render_labels_list()

