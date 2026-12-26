"""Multi-panel postage-stamp dialog, session snapshots, projects, and startup autoload."""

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


class _SessionsMixin:
    """Mixin managing panel grid dialog, session/project persistence, and startup autoload."""

    async def open_panel_grid_dialog(self):
        if not self.ps.layers or not self.ps.meta:
            ui.notify("Load a dataset and add at least one layer first.", type="warning")
            return
        self.ps.playing = False
        self.play_btn.props("icon=play_arrow")
        await self.push_playback()

        active = self._active_layer() or self.ps.layers[0]
        vk = active.get("varKey") if active["type"] == "scalar" else active.get("uVarKey")
        vinfo = self._get_var_info(vk) or {}
        times_list = vinfo.get("times") or ["Frame 0"]
        n_times = max(1, len(times_list))
        extra_dims = vinfo.get("extra_dims") or []
        dim_names = [ed["dim"] for ed in extra_dims]
        dim_map = {ed["dim"]: ed for ed in extra_dims}

        mode_opts = {"time": "Over Time (Forecast Steps)"}
        if dim_names:
            mode_opts["dim"] = f"Over Dimension ({', '.join(dim_names)})"
            mode_opts["dim_time"] = "2D Grid: Dimension × Time"

        with ui.dialog() as pgdlg, ui.card().style("padding: 20px; width: 490px; max-width: 95vw;"):
            ui.label("Panel / Postage-Stamp Grid").style("font-size: 18px; font-weight: 700;")
            ui.label(
                "Plot multiple times, ensemble members, levels, or runs together on a flexible scrollable grid. "
                "Uses your current map viewport, layers, colormap & contours."
            ).style("font-size: 11px; color: #94a3b8; margin-bottom: 6px;")

            mode_sel = ui.select(
                label="Grid Mode",
                options=mode_opts,
                value="dim" if ("number" in dim_names) else "time",
            ).props("dense outlined").classes("w-full")

            # Dimension selector (shown for 'dim' and 'dim_time')
            dim_box = ui.column().classes("w-full gap-1")
            with dim_box:
                dim_sel = ui.select(
                    label="Facet Dimension",
                    options={d: f"{d} ({len(dim_map[d]['values'])})" for d in dim_names} if dim_names else {},
                    value=("number" if "number" in dim_names else (dim_names[0] if dim_names else None)),
                ).props("dense outlined").classes("w-full")
                with ui.row().classes("w-full gap-2"):
                    d_start = ui.number(label="Dim Start", value=0, min=0, step=1).props("dense outlined").classes("flex-1")
                    d_end = ui.number(label="Dim End", value=0, min=0, step=1).props("dense outlined").classes("flex-1")
                    d_step = ui.number(label="Stride", value=1, min=1, step=1).props("dense outlined").style("width: 85px;")

            # Time range selector (shown for 'time' and 'dim_time')
            time_box = ui.column().classes("w-full gap-1")
            with time_box:
                with ui.row().classes("w-full gap-2"):
                    t_start = ui.number(label="Time Start", value=0, min=0, max=max(0, n_times - 1), step=1).props("dense outlined").classes("flex-1")
                    t_end = ui.number(label="Time End", value=min(n_times - 1, 8), min=0, max=max(0, n_times - 1), step=1).props("dense outlined").classes("flex-1")
                    t_step = ui.number(label="Stride", value=1, min=1, step=1).props("dense outlined").style("width: 85px;")

            # Flexible layout settings (columns + min panel width + projection)
            with ui.row().classes("w-full gap-2 mt-1"):
                cols_in = ui.number(
                    label="Columns (0 = Auto)",
                    value=0,
                    min=0,
                    max=12,
                    step=1,
                ).props("dense outlined").classes("flex-1")
                minw_sel = ui.select(
                    label="Min Panel Width",
                    options={260: "260 px (Compact)", 340: "340 px (Balanced)", 440: "440 px (Large)", 560: "560 px (XL)"},
                    value=340,
                ).props("dense outlined").classes("flex-1")
                qual_sel = ui.select(
                    label="Panel Quality",
                    options={1.2: "Standard (1.2×)", 1.8: "Sharp (1.8×)", 2.5: "HD (2.5×)", 3.2: "Ultra (3.2×)"},
                    value=1.8,
                ).props("dense outlined").classes("flex-1")

            pg_proj_sel = ui.select(
                label="Panel Projection (keep current or switch to Globe / Polar!)",
                options={"": "Keep Current Map Projection", **PROJECTION_OPTIONS},
                value="",
            ).props("dense outlined").classes("w-full")

            fit_all_sw = ui.switch("Fit all panels on one screen (you can still zoom +/- inside grid)", value=False).props("dense")

            preview_lbl = ui.label("").style("font-size: 12px; color: #38bdf8; margin-top: 4px;")

            def _sync_dim_bounds():
                dn = dim_sel.value
                if dn and dn in dim_map:
                    n_d = len(dim_map[dn]["values"])
                    d_start._props["max"] = max(0, n_d - 1)
                    d_end._props["max"] = max(0, n_d - 1)
                    d_start.set_value(0)
                    d_end.set_value(max(0, n_d - 1))

            def _update_visibility_and_count(_=None):
                m = mode_sel.value
                dim_box.set_visibility(m in ("dim", "dim_time"))
                time_box.set_visibility(m in ("time", "dim_time"))
                dn = dim_sel.value
                d_n = len(dim_map[dn]["values"]) if (dn and dn in dim_map) else 1
                ds_i = max(0, min(d_n - 1, int(d_start.value or 0)))
                de_i = max(ds_i, min(d_n - 1, int(d_end.value or 0)))
                dk = max(1, int(d_step.value or 1))
                d_cnt = len(range(ds_i, de_i + 1, dk))

                ts_i = max(0, min(n_times - 1, int(t_start.value or 0)))
                te_i = max(ts_i, min(n_times - 1, int(t_end.value or 0)))
                tk = max(1, int(t_step.value or 1))
                t_cnt = len(range(ts_i, te_i + 1, tk))

                if m == "time":
                    preview_lbl.set_text(f"Will render {t_cnt} time panels (scrollable).")
                elif m == "dim":
                    preview_lbl.set_text(f"Will render {d_cnt} panels across '{dn}' at current time step.")
                else:
                    preview_lbl.set_text(f"Will render {d_cnt} × {t_cnt} = {d_cnt * t_cnt} panels ({dn} rows × time cols).")

            _sync_dim_bounds()
            _update_visibility_and_count()
            dim_sel.on_value_change(lambda _: (_sync_dim_bounds(), _update_visibility_and_count()))
            for ctrl in (mode_sel, d_start, d_end, d_step, t_start, t_end, t_step):
                ctrl.on_value_change(_update_visibility_and_count)

            async def _launch_grid():
                m = mode_sel.value
                dn = dim_sel.value
                d_vals = dim_map[dn]["values"] if (dn and dn in dim_map) else []
                d_units = dim_map[dn].get("units", "") if (dn and dn in dim_map) else ""
                cur_t = max(0, min(n_times - 1, int(round(self.ps.time_float))))

                specs = []
                grid_cols = int(cols_in.value or 0)
                base_title = active.get("customName") or vk

                if m == "time":
                    ts_i = max(0, min(n_times - 1, int(t_start.value or 0)))
                    te_i = max(ts_i, min(n_times - 1, int(t_end.value or 0)))
                    tk = max(1, int(t_step.value or 1))
                    for ti in range(ts_i, te_i + 1, tk):
                        specs.append({
                            "title": f"[{ti + 1}] {times_list[ti]}",
                            "timeIdx": ti,
                            "dimOverrides": {},
                        })
                    grid_title = f"{base_title} — Time Panels ({len(specs)})"
                elif m == "dim" and dn:
                    ds_i = max(0, min(len(d_vals) - 1, int(d_start.value or 0)))
                    de_i = max(ds_i, min(len(d_vals) - 1, int(d_end.value or 0)))
                    dk = max(1, int(d_step.value or 1))
                    for di in range(ds_i, de_i + 1, dk):
                        v_lbl = f"{d_vals[di]} {d_units}".strip()
                        specs.append({
                            "title": f"{dn}={v_lbl}",
                            "timeIdx": cur_t,
                            "dimOverrides": {dn: di},
                        })
                    grid_title = f"{base_title} — {dn} Panels @ {times_list[cur_t]}"
                elif m == "dim_time" and dn:
                    ds_i = max(0, min(len(d_vals) - 1, int(d_start.value or 0)))
                    de_i = max(ds_i, min(len(d_vals) - 1, int(d_end.value or 0)))
                    dk = max(1, int(d_step.value or 1))
                    ts_i = max(0, min(n_times - 1, int(t_start.value or 0)))
                    te_i = max(ts_i, min(n_times - 1, int(t_end.value or 0)))
                    tk = max(1, int(t_step.value or 1))
                    t_indices = list(range(ts_i, te_i + 1, tk))
                    if grid_cols == 0:
                        grid_cols = len(t_indices)
                    for di in range(ds_i, de_i + 1, dk):
                        v_lbl = f"{d_vals[di]} {d_units}".strip()
                        for ti in t_indices:
                            specs.append({
                                "title": f"{dn}={v_lbl} • {times_list[ti]}",
                                "dimPrefix": f"{dn}={v_lbl}",
                                "timeIdx": ti,
                                "dimOverrides": {dn: di},
                            })
                    grid_title = f"{base_title} — {dn} × Time ({len(specs)} panels)"
                else:
                    ui.notify("No dimension available for this mode.", type="warning")
                    return

                if not specs:
                    ui.notify("Selection produced 0 panels.", type="warning")
                    return

                pgdlg.close()
                if pg_proj_sel.value:
                    self._set_primary_projection(pg_proj_sel.value, reset=True, persist=False)
                opts = {
                    "cols": grid_cols,
                    "minPanelWidth": int(minw_sel.value or 340),
                    "qualityScale": float(qual_sel.value or 1.8),
                    "fitAll": bool(fit_all_sw.value),
                    "gridTitle": grid_title,
                    "baseTitle": base_title,
                    "dimName": dn or "",
                    "liveTime": (m == "dim"),
                    "anchorTimeIdx": int(t_start.value or 0) if m in ("time", "dim_time") else cur_t,
                    "timesList": times_list,
                }
                self._run_js(f"window._metplotCall('renderPanelGrid', {json.dumps(specs)}, {json.dumps(opts)})")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=pgdlg.close, color="#3f3f46").props("dense")
                ui.button("Render Panel Grid", icon="grid_view", on_click=_launch_grid, color="#ef4444").props("dense")
        pgdlg.open()

    def _build_plot_snapshot(self, view_box=None) -> dict[str, Any]:
        """Serialize the complete /plot state (layers, HUD, multi-view, Figure Studio)."""
        saved_layers = []
        for l in self.ps.layers:
            lc = copy.deepcopy(l)
            if lc.get("type") == "scalar":
                vi = self._get_var_info(lc.get("varKey", ""))
                if vi:
                    lc["varName"] = vi.get("var_name", "")
            elif lc.get("type") == "wind":
                viu = self._get_var_info(lc.get("uVarKey", ""))
                viv = self._get_var_info(lc.get("vVarKey", ""))
                if viu:
                    lc["uVarName"] = viu.get("var_name", "")
                if viv:
                    lc["vVarName"] = viv.get("var_name", "")
            saved_layers.append(lc)

        ctrl = self.studio_ref.get("ctrl")
        fig_snap = ctrl.get_snapshot() if ctrl is not None else None
        return {
            "version": 4,
            "loaded_files": list(self.ps.loaded_files),
            "layers": saved_layers,
            "active_id": self.ps.active_id,
            "solo_id": self.ps.solo_id,
            "time_float": float(self.ps.time_float),
            "loop_mode": str(self.ps.loop_mode or "loop"),
            "trim_enabled": bool(self.ps.trim_enabled),
            "trim_start": int(self.ps.trim_start),
            "trim_end": int(self.ps.trim_end),
            "steps_per_sec": float(self.ps.steps_per_sec),
            "smooth_interp": bool(self.ps.smooth_interp),
            "basemap": self.ps.basemap,
            "tile_overlays": list(self.ps.tile_overlays),
            "vb_cfg": dict(self.ps.vb_cfg),
            "blend_mode": self.ps.blend_mode,
            "mv_layout": self.ps.mv_layout,
            "mv_views": copy.deepcopy(self.ps.mv_views),
            "proj_cfg": normalize_projection_config(self.ps.proj_cfg),
            "theme": self.mv_ui_state.theme,
            "clean_mode": self.mv_ui_state.clean_mode,
            "sync_camera": getattr(self.mv_ui_state, "sync_camera", False),
            "hud": {
                "title": self.ps.hud_title,
                "subtitle": self.ps.hud_subtitle,
                "watermark": self.ps.hud_watermark,
                "colorbar_pos": self.ps.colorbar_pos,
                "show_title": self.ps.show_title,
                "show_colorbar": self.ps.show_colorbar,
                "show_zoom": self.ps.show_zoom,
                "show_hover": self.ps.show_hover,
            },
            "map_labels": copy.deepcopy(self.ps.map_labels),
            "view_box": view_box if view_box is not None else self.ps.view_box,
            "figure_studio": copy.deepcopy(fig_snap),
        }


    async def _flush_sessions(self) -> None:
        try:
            while self.pending_sessions:
                key = next(iter(self.pending_sessions))
                snapshot = self.pending_sessions.pop(key)
                try:
                    await run_nc.io_bound(preset_store.persist_plot_session, snapshot)
                except Exception:
                    logging.exception("Failed to save plot session")
        finally:
            self.session_writer = None

    def _save_session_snapshot(self, persist_disk: bool = True, allow_empty: bool = False) -> None:
        """Persist current /plot state in memory and to disk for exit and recent-file restore."""
        if not self.ps.session_ready:
            return
        try:
            snap = self._build_plot_snapshot()
            has_content = bool(snap.get("loaded_files") or snap.get("layers"))
            if not has_content and not allow_empty:
                return
            plot_app_state.saved_session = snap
            if not persist_disk or not has_content:
                return
            key = (snap.get("loaded_files") or [""])[0]
            self.pending_sessions.pop(key, None)
            self.pending_sessions[key] = snap
            if self.session_writer is None:
                self.session_writer = background_tasks.create(self._flush_sessions())
        except Exception:
            logging.exception("Failed to capture plot session")

    async def _apply_plot_snapshot(self, proj: dict[str, Any], is_session_restore: bool = False) -> list[str]:
        """Apply a .metplot template or saved navigation session snapshot to /plot."""
        restored_layers = []
        skipped: list[str] = []
        if self.ps.meta:
            for l in (proj.get("layers") or []):
                lc = copy.deepcopy(l)
                if is_session_restore and (
                    (lc.get("type") == "scalar" and self._get_var_info(lc.get("varKey") or ""))
                    or (lc.get("type") == "wind" and self._get_var_info(lc.get("uVarKey") or "") and self._get_var_info(lc.get("vVarKey") or ""))
                ):
                    restored_layers.append(lc)
                elif lc.get("formulaExpr"):
                    try:
                        vk, new_meta = await run_nc.io_bound(
                            dataset_mgr.add_formula_variable,
                            lc.get("customName") or "formula",
                            lc["formulaExpr"],
                            lc.get("displayUnit", ""),
                            preset_store,
                        )
                        self.ps.meta = new_meta
                        self._refresh_var_dropdowns()
                        lc["varKey"] = vk
                        restored_layers.append(lc)
                    except Exception:
                        skipped.append(lc.get("customName") or "formula")
                elif lc.get("type") == "wind":
                    uk, _ = dataset_mgr.resolve_var_for_preset(lc.get("uVarKey") or lc.get("uVarName") or "", preset_store)
                    if not uk and lc.get("uVarName"):
                        uk, _ = dataset_mgr.resolve_var_for_preset(lc["uVarName"], preset_store)
                    vk, _ = dataset_mgr.resolve_var_for_preset(lc.get("vVarKey") or lc.get("vVarName") or "", preset_store)
                    if not vk and lc.get("vVarName"):
                        vk, _ = dataset_mgr.resolve_var_for_preset(lc["vVarName"], preset_store)
                    if uk and vk:
                        lc["uVarKey"], lc["vVarKey"] = uk, vk
                        restored_layers.append(lc)
                    else:
                        skipped.append("Wind")
                else:
                    vk, resolved_dims = dataset_mgr.resolve_var_for_preset(lc.get("varKey") or "", preset_store)
                    if not vk and lc.get("varName"):
                        vk, resolved_dims = dataset_mgr.resolve_var_for_preset(lc["varName"], preset_store)
                    if vk:
                        lc["varKey"] = vk
                        if resolved_dims:
                            lc.setdefault("dimIndices", {}).update(resolved_dims)
                        restored_layers.append(lc)
                    else:
                        skipped.append(lc.get("varName") or lc.get("varKey") or "layer")

        if restored_layers:
            self.ps.layers = restored_layers
            self.ps.active_id = proj.get("active_id") or restored_layers[-1]["id"]
            self.ps.solo_id = proj.get("solo_id")
            self.ps.next_layer_num = max(self.ps.next_layer_num, len(restored_layers) + 2)
        if is_session_restore and "time_float" in proj:
            self.ps.time_float = float(proj.get("time_float") or 0.0)
        if "loop_mode" in proj:
            lm = str(proj.get("loop_mode") or "loop")
            if lm in self.loop_meta:
                self.ps.loop_mode = lm
                ic, tip, col = self.loop_meta[lm]
                self.loop_btn.props(f"round dense icon={ic} color={col}")
                self.loop_btn.tooltip(tip)
        if "trim_enabled" in proj:
            self.ps.trim_enabled = bool(proj.get("trim_enabled", False))
            self.ps.trim_start = int(proj.get("trim_start", 0) or 0)
            self.ps.trim_end = int(proj.get("trim_end", 0) or 0)
            self.trim_en_sw.set_value(self.ps.trim_enabled)
        if "smooth_interp" in proj:
            self.ps.smooth_interp = bool(proj.get("smooth_interp", True))
            self.smooth_sw.set_value(self.ps.smooth_interp)
        if "steps_per_sec" in proj:
            self.ps.steps_per_sec = float(proj.get("steps_per_sec", 2.0) or 2.0)
            if self.ps.steps_per_sec in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0):
                self.speed_sel.set_value(self.ps.steps_per_sec)

        if proj.get("basemap"):
            self.ps.basemap = proj["basemap"]
        if proj.get("tile_overlays") is not None:
            self.ps.tile_overlays = list(proj["tile_overlays"])
        if isinstance(proj.get("vb_cfg"), dict):
            self.ps.vb_cfg = dict(proj["vb_cfg"])
            self.vb_sw.set_value(bool(self.ps.vb_cfg.get("enabled", True)))
            self.vb_lbl_sw.set_value(bool(self.ps.vb_cfg.get("showLabels", True)))
            self.vb_col_sel.set_value(self.ps.vb_cfg.get("color", "#111111"))
            self.vb_w_sel.set_value(float(self.ps.vb_cfg.get("width", 1.4)))
        if proj.get("blend_mode"):
            self.ps.blend_mode = proj["blend_mode"]
            self.blend_mode_sel.set_value(self.ps.blend_mode)

        self.ps.map_labels = list(proj.get("map_labels") or [])
        hud = proj.get("hud") or {}
        self.ps.hud_title = hud.get("title", "")
        self.ps.hud_subtitle = hud.get("subtitle", "")
        self.ps.hud_watermark = hud.get("watermark", "")
        self.ps.colorbar_pos = hud.get("colorbar_pos", "bottom-right")
        self.ps.show_title = bool(hud.get("show_title", True))
        self.ps.show_colorbar = bool(hud.get("show_colorbar", True))
        if "show_zoom" in hud:
            self.ps.show_zoom = bool(hud["show_zoom"])
            self.show_zoom_sw.set_value(self.ps.show_zoom)
        if "show_hover" in hud:
            self.ps.show_hover = bool(hud["show_hover"])
            self.show_hover_sw.set_value(self.ps.show_hover)
        self.cb_pos_sel.set_value(self.ps.colorbar_pos)
        self.show_title_sw.set_value(self.ps.show_title)
        self.show_cb_sw.set_value(self.ps.show_colorbar)

        if isinstance(proj.get("mv_views"), list):
            for i in range(min(4, len(proj["mv_views"]))):
                v_in = proj["mv_views"][i] or {}
                self.ps.mv_views[i] = {
                    "layer": v_in.get("layer", "__all__"),
                    "proj": v_in.get("proj", "mercator"),
                    "title": v_in.get("title", ""),
                    "subtitle": v_in.get("subtitle", ""),
                    "watermark": v_in.get("watermark", ""),
                    "labels": list(v_in.get("labels") or []),
                }

        raw_proj_cfg = proj.get("proj_cfg") if isinstance(proj.get("proj_cfg"), dict) else {}
        merged_proj_cfg = dict(raw_proj_cfg)
        if "mode" not in merged_proj_cfg:
            merged_proj_cfg["mode"] = self.ps.mv_views[0].get("proj", "mercator")
        self.ps.proj_cfg = normalize_projection_config(merged_proj_cfg)
        self.ps.mv_views[0]["proj"] = self.ps.proj_cfg["mode"]
        self._sync_proj_ui_widgets()

        self.mv_ui_state.theme = proj.get("theme", "dark")
        self.theme_sel.set_value(self.mv_ui_state.theme)
        bg = "#f8fafc" if self.mv_ui_state.theme == "light" else "#060b16"
        self.views_grid.style(f"background: {bg};")

        self.mv_ui_state.clean_mode = bool(proj.get("clean_mode", False))
        self.clean_sw.set_value(self.mv_ui_state.clean_mode)
        self.mv_ui_state.sync_camera = bool(proj.get("sync_camera", False))
        self.sync_cam_sw.set_value(self.mv_ui_state.sync_camera)
        self._run_js(f"window._metplotSyncCamera = {'true' if self.mv_ui_state.sync_camera else 'false'};")

        self.ps.mv_layout = proj.get("mv_layout", "1")
        self.layout_sel.set_value(self.ps.mv_layout)
        self.clean_sw.set_visibility(self.ps.mv_layout != "1")
        self.sync_cam_sw.set_visibility(self.ps.mv_layout != "1")
        self._rebuild_extra_views()
        await asyncio.sleep(0.25)

        self.render_layer_stack()
        self.populate_style_editor()
        if self.ps.layers:
            await self.sync_layers_to_gl(fit_bounds=False)
        for vi in range(self._mv_count()):
            pr = self.ps.mv_views[vi].get("proj", "mercator")
            if vi == 0 or pr != "mercator":
                self._push_projection_cfg(view_idx=vi, reset=True)
        await self.push_global_map_settings()
        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setCanvasTheme', {json.dumps(self.mv_ui_state.theme)})")
        await self.push_hud_config()
        await self.push_map_labels()

        fs_snap = proj.get("figure_studio")
        ctrl = self.studio_ref.get("ctrl")
        if ctrl is not None and isinstance(fs_snap, dict):
            is_fs_on = ctrl.apply_snapshot(fs_snap)
            self.studio_btn.props(f"dense size=sm color={'cyan-7' if is_fs_on else 'grey-9'}")
            if is_fs_on:
                self.empty_state_overlay.set_visibility(False)

        if proj.get("view_box"):
            self._run_js(f"window._metplotCall('setViewBounds', {json.dumps(proj['view_box'])})")
        return skipped

    async def save_project_action(self):
        out_path = await file_select_save(
            save_filename="template.metplot",
            file_types=("MetPlot Template (*.metplot)", "All files (*.*)"),
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".metplot"):
            out_path += ".metplot"
        try:
            view_box = await self._run_js("window._metplotCall('getCurrentViewBounds')", timeout=5.0)
        except Exception:
            view_box = None

        proj = self._build_plot_snapshot(view_box=view_box)
        Path(out_path).write_text(json.dumps(proj, indent=2), encoding="utf-8")
        preset_store.add_recent_project(out_path)
        ui.notify(f"Saved file-independent template: {Path(out_path).name}", type="positive")

    async def open_project_action(self):
        res = await file_select_open(file_types=("MetPlot Template (*.metplot)", "All files (*.*)"))
        if not res:
            return
        fpath = res[0] if isinstance(res, (tuple, list)) else res
        try:
            proj = json.loads(Path(fpath).read_text(encoding="utf-8"))
        except Exception as exc:
            ui.notify(f"Invalid .metplot template: {exc}", type="negative")
            return

        skipped = await self._apply_plot_snapshot(proj, is_session_restore=False)
        preset_store.add_recent_project(fpath)
        self._save_session_snapshot()
        msg = f"Applied template {Path(fpath).name}"
        if skipped:
            msg += f" (unmatched on current file: {', '.join(skipped)})"
        ui.notify(msg, type="positive" if not skipped else "warning")


    def _on_plot_disconnect(self) -> None:
        if self.ps.session_ready:
            self._save_session_snapshot(persist_disk=True)
        if plot_app_state.active_snapshot_fn == self._build_plot_snapshot:
            plot_app_state.active_snapshot_fn = None


    async def _load_files_and_apply_session(self, snap: dict[str, Any], fallback_file: str | None = None) -> None:
        """Load dataset file(s) recorded in snap and restore full layers, styles, timeline, and Studio."""
        files = [f for f in (snap.get("loaded_files") or []) if isinstance(f, str) and Path(f).exists()]
        if not files and fallback_file and Path(fallback_file).exists():
            files = [fallback_file]
        if not files:
            return
        await self.load_dataset_path(files[0], append=False)
        for extra_f in files[1:]:
            await self.load_dataset_path(extra_f, append=True)
        await self._apply_plot_snapshot(snap, is_session_restore=True)
        await self.push_playback()
        self.ps.session_ready = True
        self._save_session_snapshot(persist_disk=True)

    async def _startup_autoload(self):
        try:
            await asyncio.sleep(0.35)
            await self.push_hud_config()
            if plot_app_state.pending_file:
                target = plot_app_state.pending_file
                want_restore = bool(plot_app_state.restore_recent_session)
                plot_app_state.pending_file = None
                plot_app_state.restore_recent_session = False
                if want_restore:
                    rsnap = preset_store.get_recent_session(target)
                    if rsnap:
                        await self._load_files_and_apply_session(rsnap, fallback_file=target)
                        ui.notify(f"Restored saved plot settings for {Path(target).name}.", type="positive")
                    else:
                        await self.load_dataset_path(target, append=False)
                        self.ps.session_ready = True
                        self._save_session_snapshot()
                else:
                    await self.load_dataset_path(target, append=False)
                    self.ps.session_ready = True
                    self._save_session_snapshot()
            elif dataset_mgr.file_path:
                self.empty_state_overlay.set_visibility(False)
                self.ps.meta = dataset_mgr.get_metadata()
                saved = plot_app_state.saved_session
                if not (isinstance(saved, dict) and (saved.get("layers") or [])):
                    saved = preset_store.get_recent_session(dataset_mgr.file_path)
                saved_files = (saved or {}).get("loaded_files") if isinstance(saved, dict) else None
                self.ps.loaded_files = (
                    list(saved_files)
                    if (isinstance(saved_files, list) and saved_files)
                    else [self.ps.meta["file_path"]]
                )
                self.file_path_input.set_value(self.ps.meta["file_path"])
                self.status_label.set_text(f"Loaded: {self.ps.meta['file_name']} ({len(self.ps.meta['variables'])} vars)")
                var_opts = {v["key"]: v["label"] for v in self.ps.meta["variables"]}
                self.sc_var_select.set_options(var_opts)
                self.w_u_select.set_options(var_opts)
                self.w_v_select.set_options(var_opts)
                if isinstance(saved, dict) and (saved.get("layers") or []):
                    await self._apply_plot_snapshot(saved, is_session_restore=True)
                    await self.push_playback()
                if not self.ps.layers and self.ps.meta.get("variables"):
                    await self.add_scalar_layer_action(self.ps.meta["variables"][0]["key"], mode=0, opacity=1.0, fit=True)
                self.ps.session_ready = True
                self._save_session_snapshot(persist_disk=False)
            if plot_app_state.pending_project:
                proj_path = plot_app_state.pending_project
                plot_app_state.pending_project = None
                if Path(proj_path).exists():
                    try:
                        proj = json.loads(Path(proj_path).read_text(encoding="utf-8"))
                        skipped = await self._apply_plot_snapshot(proj, is_session_restore=False)
                        self.ps.session_ready = True
                        self._save_session_snapshot()
                        msg = f"Applied template {Path(proj_path).name}"
                        if skipped:
                            msg += f" (unmatched: {', '.join(skipped)})"
                        ui.notify(msg, type="positive" if not skipped else "warning")
                    except Exception as exc:
                        ui.notify(f"Failed to apply template: {exc}", type="negative")
        finally:
            self.ps.session_ready = True

