"""WebGL2 JS bridge, projection sync, timeline sync, and iframe event handlers."""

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


class _GlBridgeMixin:
    """Mixin managing JS iframe calls, projection sync, layer push, and canvas events."""

    def _run_js(self, code: str, timeout: float | None = None):
        if timeout is not None:
            return self.page_client.run_javascript(code, timeout=timeout)
        return self.page_client.run_javascript(code)


    def _guard_flag(self, flag_getter, handler):
        """Wrap a UI change handler so programmatic set_value() while a sync flag is True is ignored synchronously."""
        def _wrapped(e):
            if flag_getter():
                return None
            return handler(e)
        return _wrapped

    def _guard_editor(self, handler):
        """Guard a Style-tab handler against programmatic set_value() while ps.syncing_editor is True."""
        return self._guard_flag(lambda: self.ps.syncing_editor, handler)

    def _guard_slider(self, handler):
        """Guard a timeline slider handler against programmatic set_value() while ps.syncing_slider is True."""
        return self._guard_flag(lambda: self.ps.syncing_slider, handler)

    def _guard_proj(self, handler):
        """Guard a projection handler against programmatic set_value() while ps.syncing_proj is True."""
        return self._guard_flag(lambda: self.ps.syncing_proj, handler)

    def _format_meridian_text(self, lon_deg: float) -> str:
        """Format central meridian longitude into a readable compass label."""
        val = int(round(float(lon_deg)))
        if val == 0:
            return "0°"
        if abs(val) >= 180:
            return "180°"
        return f"{val}°E" if val > 0 else f"{-val}°W"

    def _format_polar_cutoff_text(self, min_lat: float, mode: str) -> str:
        """Format bounding latitude range for North or South Polar Stereographic."""
        v = int(round(float(min_lat)))
        if v <= 0:
            return "0° (Full Hemisphere)"
        hem = "S" if mode == "polar_south" else "N"
        return f"{v}°{hem} – 90°{hem}"

    def _proj_payload(self, mode_override: str | None = None, reset: bool = False) -> dict[str, Any]:
        """Build a normalized JS setProjection payload from current projection settings."""
        cfg = normalize_projection_config(self.ps.proj_cfg)
        if mode_override:
            cfg["mode"] = mode_override
        if reset:
            cfg["reset"] = True
        return cfg

    def _sync_proj_ui_widgets(self) -> None:
        """Synchronize Tab 3, toolbar, and pane 0 projection widgets with ps.proj_cfg."""
        cfg = normalize_projection_config(self.ps.proj_cfg)
        self.ps.proj_cfg = cfg
        mode = cfg["mode"]
        is_non_merc = mode != "mercator"
        is_polar = mode in ("polar_north", "polar_south")
        self.ps.syncing_proj = True
        try:
            for key in ("proj_sel", "toolbar_proj_sel"):
                widget = self.proj_ui.get(key)
                if widget is not None and widget.value != mode:
                    widget.set_value(mode)
            pane0_sel = self.mv_proj_selects.get(0)
            if pane0_sel is not None and pane0_sel.value != mode:
                pane0_sel.set_value(mode)
            if self.proj_ui.get("non_merc_box") is not None:
                self.proj_ui["non_merc_box"].set_visibility(is_non_merc)
            if self.proj_ui.get("polar_only_box") is not None:
                self.proj_ui["polar_only_box"].set_visibility(is_polar)
            if self.proj_ui.get("grat_lbl_sw") is not None:
                self.proj_ui["grat_lbl_sw"].set_visibility(is_polar)
                self.proj_ui["grat_lbl_sw"].set_value(bool(cfg["showGratLabels"]))
            if self.proj_ui.get("clon_slider") is not None:
                self.proj_ui["clon_slider"].set_value(float(cfg["centerLon"]))
            if self.proj_ui.get("clon_lbl") is not None:
                self.proj_ui["clon_lbl"].set_text(self._format_meridian_text(cfg["centerLon"]))
            if self.proj_ui.get("minlat_slider") is not None:
                self.proj_ui["minlat_slider"].set_value(float(cfg["polarMinLat"]))
            if self.proj_ui.get("minlat_lbl") is not None:
                self.proj_ui["minlat_lbl"].set_text(self._format_polar_cutoff_text(cfg["polarMinLat"], mode))
            if self.proj_ui.get("grat_sw") is not None:
                self.proj_ui["grat_sw"].set_value(bool(cfg["showGraticule"]))
            if self.proj_ui.get("grat_sp_sel") is not None:
                self.proj_ui["grat_sp_sel"].set_value(cfg["gratSpacing"])
            if self.proj_ui.get("rim_sel") is not None:
                self.proj_ui["rim_sel"].set_value(cfg["rimStyle"])
            if self.proj_ui.get("backdrop_sel") is not None:
                self.proj_ui["backdrop_sel"].set_value(cfg["discBackdrop"])
        finally:
            self.ps.syncing_proj = False

    def _push_projection_cfg(self, view_idx: int | None = None, reset: bool = False) -> None:
        """Push projection styling and orientation to one or all non-Mercator views."""
        if view_idx is not None:
            pr = self.ps.mv_views[view_idx].get("proj", self.ps.proj_cfg.get("mode", "mercator"))
            payload = self._proj_payload(mode_override=pr, reset=reset)
            self._run_js(f"window._metplotCallView({view_idx}, 'setProjection', {json.dumps(payload)})")
            return
        for vi in range(self._mv_count()):
            pr = self.ps.mv_views[vi].get("proj", "mercator")
            if vi == 0 or pr != "mercator":
                payload = self._proj_payload(mode_override=pr, reset=reset)
                self._run_js(f"window._metplotCallView({vi}, 'setProjection', {json.dumps(payload)})")

    def _set_primary_projection(self, mode: str, reset: bool = True, persist: bool = True) -> None:
        """Update primary view projection mode, sync all UI selectors, and notify WebGL."""
        norm = normalize_projection_config({**self.ps.proj_cfg, "mode": mode})
        self.ps.proj_cfg = norm
        self.ps.mv_views[0]["proj"] = norm["mode"]
        self._sync_proj_ui_widgets()
        self._push_projection_cfg(view_idx=0, reset=reset)
        if persist:
            self._save_session_snapshot(persist_disk=False)


    def set_busy(self, msg: str | None, progress: float | None = None, detail: str | None = None) -> None:
        """Show or hide the toolbar busy pill and optional floating progress bar overlay."""
        row = self.busy_ui.get("row")
        lbl = self.busy_ui.get("lbl")
        bar = self.busy_ui.get("bar")
        ov = self.busy_ui.get("overlay")
        ov_lbl = self.busy_ui.get("ov_lbl")
        ov_bar = self.busy_ui.get("ov_bar")
        ov_det = self.busy_ui.get("ov_det")
        if row is None or lbl is None:
            return
        if msg:
            lbl.set_text(msg)
            row.set_visibility(True)
            if progress is not None:
                frac = max(0.0, min(1.0, float(progress)))
                if bar is not None:
                    bar.set_value(frac)
                    bar.set_visibility(True)
                if ov is not None and ov_lbl is not None and ov_bar is not None and ov_det is not None:
                    ov_lbl.set_text(msg)
                    ov_bar.set_value(frac)
                    ov_det.set_text(detail or "")
                    ov_det.set_visibility(bool(detail))
                    ov.set_visibility(True)
            else:
                if bar is not None:
                    bar.set_visibility(False)
                if ov is not None:
                    ov.set_visibility(False)
        else:
            row.set_visibility(False)
            if bar is not None:
                bar.set_visibility(False)
            if ov is not None:
                ov.set_visibility(False)

    def _all_cmap_names(self):
        return list(BUILTIN_COLORMAPS.keys()) + list(custom_colormaps.keys())

    def _get_cmap_stops(self, name: str, reverse: bool = False):
        """Return normalized colormap stops, optionally reversed."""
        if name in custom_colormaps:
            base = custom_colormaps[name]["stops"]
        else:
            base = BUILTIN_COLORMAPS.get(name, BUILTIN_COLORMAPS["Turbo"])
        return reverse_cmap_stops(base) if reverse else base

    def _get_var_info(self, var_key: str):
        if not self.ps.meta:
            return None
        return next((v for v in self.ps.meta["variables"] if v["key"] == var_key), None)

    def _active_layer(self):
        return next((l for l in self.ps.layers if l["id"] == self.ps.active_id), None)

    def _layer_times(self, layer: dict) -> list[str]:
        if not layer or layer.get("type") == "trajectory":
            return []
        vk = layer.get("varKey") if layer.get("type") == "scalar" else layer.get("uVarKey")
        vi = self._get_var_info(vk)
        return list(vi["times"]) if vi and vi.get("times") else []

    def _refresh_master_timeline(self) -> int:
        clock_id, master_times, has_mismatch = resolve_master_timeline(
            self.ps.layers,
            lambda vk: (vi["times"] if (vi := self._get_var_info(vk)) else []),
            clock_id=self.ps.time_clock_id,
        )
        self.ps.clock_layer_id = clock_id
        self.ps.master_times = master_times
        self.ps.has_time_mismatch = has_mismatch
        return max(1, len(master_times))

    def _max_times(self):
        return self._refresh_master_timeline()

    def _serialize_style(self, l: dict) -> dict:
        out = dict(l)
        if l["type"] == "scalar":
            out["cmapStops"] = self._get_cmap_stops(l["cmapName"], bool(l.get("cmapReverse", False)))
            out["lineColor"] = [0.08, 0.08, 0.08] if l["lineColorName"] == "Dark" else [0.96, 0.96, 0.96]
        return out

    def _serialize_layer(self, l: dict) -> dict:
        out = self._serialize_style(l)
        if l.get("type") != "trajectory":
            l_times = self._layer_times(l)
            out["numTimes"] = max(1, len(l_times))
            t_match = str(l.get("timeMatch", "auto") or "auto")
            out["timeMatch"] = t_match
            out["timeMap"] = (
                build_layer_time_map(self.ps.master_times, l_times, mode=t_match)
                if self.ps.master_times
                else None
            )
            out["isClockDriver"] = bool(self.ps.clock_layer_id and l.get("id") == self.ps.clock_layer_id)
        return out

    def _mv_count(self) -> int:
        return {"1": 1, "1x2": 2, "2x1": 2, "2x2": 4}.get(self.ps.mv_layout, 1)

    def _mv_cols(self) -> int:
        return {"1": 1, "1x2": 2, "2x1": 1, "2x2": 2}.get(self.ps.mv_layout, 1)

    def _specs_for_view(self, view_idx: int) -> tuple[list[dict], str | None]:
        vcfg = self.ps.mv_views[view_idx] if view_idx < len(self.ps.mv_views) else {"layer": "__all__"}
        chosen = vcfg.get("layer", "__all__")
        solo_exists = bool(self.ps.solo_id and any(l["id"] == self.ps.solo_id for l in self.ps.layers))
        if self.ps.solo_id and not solo_exists:
            self.ps.solo_id = None

        def _apply_solo(layer_dict: dict) -> dict:
            ser = self._serialize_layer(layer_dict)
            if solo_exists:
                ser["visible"] = (layer_dict["id"] == self.ps.solo_id)
            return ser

        traj_for_view = [
            _apply_solo(l)
            for l in self.ps.layers
            if l.get("type") == "trajectory" and str(l.get("targetView", "all")) in ("all", str(view_idx))
        ]
        if chosen and chosen != "__all__":
            matched = [l for l in self.ps.layers if l["id"] == chosen]
            if matched:
                base = [self._serialize_layer(dict(matched[0], visible=True))]
                if matched[0].get("type") != "trajectory":
                    base.extend(traj_for_view)
                return base, matched[0]["id"]
        non_traj = [_apply_solo(l) for l in self.ps.layers if l.get("type") != "trajectory"]
        return non_traj + traj_for_view, self.ps.active_id

    async def sync_view_to_gl(self, view_idx: int, fit_bounds: bool = False):
        specs, act_id = self._specs_for_view(view_idx)
        return await self._run_js(
            f"window._metplotCallView({view_idx}, 'syncLayers', {json.dumps(specs)}, {json.dumps(act_id)}, "
            f"{int(self.ps.num_times)}, {json.dumps(fit_bounds)}, {int((self.ps.meta or {}).get('frame_generation', 0))}, "
            f"{float(self.ps.time_float)}, {json.dumps(bool(self.ps.smooth_interp))})", timeout=30.0,
        )


    async def sync_layers_to_gl(self, fit_bounds: bool = False):
        self.ps.num_times = self._max_times()
        max_idx = max(0, self.ps.num_times - 1)
        if self.ps.time_float > max_idx:
            self.ps.time_float = float(max_idx)
        self.time_slider.props(f"max={max_idx}")
        self.ps.syncing_slider = True
        try:
            self.time_slider.set_value(round(self.ps.time_float, 2))
        finally:
            self.ps.syncing_slider = False
        if self.ps.trim_end <= 0 or self.ps.trim_end > max_idx:
            self.ps.trim_end = max_idx
        if self.ps.trim_start > self.ps.trim_end:
            self.ps.trim_start = 0
        self._refresh_trim_controls()
        self._refresh_clock_selector()
        self._refresh_mv_layer_dropdowns()
        self._update_time_badges()
        n = self._mv_count()
        await self._run_js(f"window._metplotViewCount = {n}")
        self.sent_styles.clear()
        self.sent_styles.update((layer["id"], self._serialize_style(layer)) for layer in self.ps.layers)
        results = await asyncio.gather(*(self.sync_view_to_gl(vi, fit_bounds and vi == 0) for vi in range(n)))
        self._save_session_snapshot(persist_disk=False)
        return results[0]

    async def push_layer_style(self, layer: dict):
        if not layer:
            return
        style = self._serialize_style(layer)
        previous = self.sent_styles.get(layer["id"], {})
        patch = {k: v for k, v in style.items() if k not in previous or previous[k] != v}
        self.sent_styles[layer["id"]] = style
        patch.pop("visible", None)
        if not patch:
            return
        self._run_js(
            f"window._metplotCallAll({self._mv_count()}, 'updateLayerStyle', {json.dumps(layer['id'])}, {json.dumps(patch)})"
        )
        self._save_session_snapshot(persist_disk=False)

    async def push_playback(self, *, capture_pause: bool = False):
        max_idx = max(0, int(self.ps.num_times) - 1)
        t_start = max(0, min(max_idx, int(self.ps.trim_start))) if self.ps.trim_enabled else 0
        t_end = max(t_start, min(max_idx, int(self.ps.trim_end))) if self.ps.trim_enabled else None
        cfg0 = {
            "playing": bool(self.ps.playing),
            "stepsPerSec": float(self.ps.steps_per_sec),
            "smooth": bool(self.ps.smooth_interp),
            "numTimes": int(self.ps.num_times),
            "loopMode": str(self.ps.loop_mode or "loop"),
            "trimStart": t_start,
            "trimEnd": t_end,
        }
        command = f"window._metplotCallView(0, 'setPlayback', {json.dumps(cfg0)})"
        if capture_pause:
            previous_time = self.ps.time_float
            result = await self._run_js(command, timeout=10.0)
            if not self.ps.playing and self.ps.time_float == previous_time and isinstance(result, dict):
                self._set_timeline_position(float(result["time"]), result.get("timeLabel", ""))
        else:
            self._run_js(command)
        cfg_slave = dict(cfg0, playing=False)
        for vi in range(1, self._mv_count()):
            self._run_js(f"window._metplotCallView({vi}, 'setPlayback', {json.dumps(cfg_slave)})")

    async def push_hud_config(self):
        for vi in range(self._mv_count()):
            vcfg = self.ps.mv_views[vi]
            cfg = {
                "customTitle": vcfg.get("title") if vcfg.get("title") else self.ps.hud_title,
                "customSubtitle": vcfg.get("subtitle") if vcfg.get("subtitle") else self.ps.hud_subtitle,
                "watermark": vcfg.get("watermark") if vcfg.get("watermark") else self.ps.hud_watermark,
                "colorbarPos": self.ps.colorbar_pos,
                "showTitle": bool(self.ps.show_title),
                "showColorbar": bool(self.ps.show_colorbar),
                "showZoomControl": bool(self.ps.show_zoom),
                "showHoverHud": bool(self.ps.show_hover),
            }
            self._run_js(f"window._metplotCallView({vi}, 'setHudConfig', {json.dumps(cfg)})")

    async def push_map_labels(self):
        for vi in range(self._mv_count()):
            v_lbls = list(self.ps.map_labels) + list(self.ps.mv_views[vi].get("labels") or [])
            self._run_js(f"window._metplotCallView({vi}, 'setMapLabels', {json.dumps(v_lbls)})")
        self.render_labels_list()

    async def push_global_map_settings(self):
        n = self._mv_count()
        if self.ps.basemap and self.ps.basemap in preset_store.map_layers:
            self._run_js(f"window._metplotCallAll({n}, 'setBasemapConfig', {json.dumps(preset_store.map_layers[self.ps.basemap])})")
        if self.ps.tile_overlays:
            cfgs = [preset_store.map_layers[nm] for nm in self.ps.tile_overlays if nm in preset_store.map_layers]
            self._run_js(f"window._metplotCallAll({n}, 'setTileOverlays', {json.dumps(cfgs)})")
        self._run_js(f"window._metplotCallAll({n}, 'setVectorBorders', {json.dumps(self.ps.vb_cfg)})")
        self._run_js(f"window._metplotCallAll({n}, 'setRenderQuality', {json.dumps({'blendMode': self.ps.blend_mode})})")

    def _resolve_step_time_label(self, idx_i: int) -> str:
        """Look up a formatted valid-time label for step idx_i from the master clock or loaded datasets."""
        if self.ps.master_times and 0 <= idx_i < len(self.ps.master_times):
            return str(self.ps.master_times[idx_i])
        for layer in self.ps.layers:
            for key in (layer.get("varKey"), layer.get("uVarKey"), layer.get("vVarKey")):
                if key and key in dataset_mgr.variables:
                    times = dataset_mgr.variables[key].times
                    if times and 0 <= idx_i < len(times):
                        return str(times[idx_i])
        for entry in dataset_mgr.variables.values():
            if entry.times and 0 <= idx_i < len(entry.times):
                return str(entry.times[idx_i])
        return ""

    def _update_time_badges(self, time_label: str = "") -> None:
        """Immediately synchronize the step counter badge and date readout with ps.time_float."""
        n_times = max(1, int(self.ps.num_times))
        idx_i = max(0, min(n_times - 1, int(self.ps.time_float)))
        self.step_badge.set_text(f"Step {idx_i + 1} / {n_times}")
        resolved = time_label or self._resolve_step_time_label(idx_i)
        self.time_readout.set_text(resolved or "--")

    async def render_current_time(self, fit_bounds: bool = False):
        if not self.ps.layers and not self.ps.trajectories:
            self._update_time_badges()
            return
        if self.ps.loading_frame:
            self.ps.pending_render = True
            return
        self.ps.loading_frame = True
        try:
            while True:
                self.ps.pending_render = False
                target_t = float(self.ps.time_float)
                meta = await self._run_js(
                    f"window._metplotCallAll({self._mv_count()}, 'loadTime', {target_t}, {json.dumps(fit_bounds)})",
                    timeout=15.0,
                )
                fit_bounds = False
                t_label = meta.get("timeLabel", "") if isinstance(meta, dict) else ""
                self._update_time_badges(t_label)
                if not self.ps.pending_render:
                    break
        except Exception as exc:
            logging.error("Frame render error: %s", exc)
        finally:
            self.ps.loading_frame = False

    def _set_timeline_position(self, t: float, time_label: str = "") -> None:
        self.ps.time_float = t
        self.ps.syncing_slider = True
        try:
            self.time_slider.set_value(round(t, 2))
        finally:
            self.ps.syncing_slider = False
        self._update_time_badges(time_label)

    def _on_time_sync(self, e):
        if not self.ps.playing:
            return
        data = e.args or {}
        self._set_timeline_position(float(data.get("t", 0.0)), data.get("timeLabel", ""))

    def _on_label_added(self, e):
        args = e.args or {}
        lbl = args.get("label")
        vi = int(args.get("viewIdx", 0))
        if not lbl:
            return
        if self.ps.hud_target == "all" and self._mv_count() == 1:
            self.ps.map_labels.append(lbl)
        elif self.ps.hud_target == "all":
            # In Multi-View, clicking directly on View 1 or View 2 places the label on THAT specific view!
            self.ps.mv_views[vi].setdefault("labels", []).append(lbl)
        else:
            t_idx = int(self.ps.hud_target)
            self.ps.mv_views[t_idx].setdefault("labels", []).append(lbl)
        # Re-push per-view labels so only the intended pane shows it
        for i in range(self._mv_count()):
            v_lbls = list(self.ps.map_labels) + list(self.ps.mv_views[i].get("labels") or [])
            self._run_js(f"window._metplotCallView({i}, 'setMapLabels', {json.dumps(v_lbls)})")
        self.render_labels_list()

    async def _on_panel_export_png(self, e=None):
        out_path = await file_select_save(
            save_filename="metplot_panel_grid.png",
            file_types=("PNG Image (*.png)", "All files (*.*)"),
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".png"):
            out_path += ".png"
        tok = uuid.uuid4().hex
        _pending_png_saves[tok] = out_path
        try:
            await self._run_js(
                f"window._metplotCall('uploadPanelGridPng', {json.dumps(f'/api/plot/export/png?tok={tok}')})",
                timeout=30.0,
            )
            ui.notify(f"Saved panel grid PNG to: {out_path}", type="positive")
        except Exception as exc:
            _pending_png_saves.pop(tok, None)
            ui.notify(f"Export PNG failed: {exc}", type="negative")

    async def _on_panel_export_video(self, e=None):
        self.ps.playing = False
        self.play_btn.props("icon=play_arrow")
        await self.push_playback()
        n_t = max(1, int(self.ps.num_times))

        with ui.dialog() as pvdlg, ui.card().style("padding: 20px; width: 400px;"):
            ui.label("Export Animated Panel Grid (MP4 / GIF)").style("font-size: 16px; font-weight: 700;")
            ui.label(
                "Renders the full panel grid across the selected time steps and encodes it into an MP4 video or GIF."
            ).style("font-size: 11px; color: #94a3b8; margin-bottom: 6px;")

            fmt_sel = ui.select(
                label="Format",
                options={"mp4": "MP4 Video (.mp4)", "gif": "Animated GIF (.gif)"},
                value="mp4",
            ).props("dense outlined").classes("w-full")
            with ui.row().classes("w-full gap-2"):
                s_in = ui.number(label="Start Step", value=0, min=0, max=max(0, n_t - 1), step=1).props("dense outlined").classes("flex-1")
                e_in = ui.number(label="End Step", value=max(0, n_t - 1), min=0, max=max(0, n_t - 1), step=1).props("dense outlined").classes("flex-1")
                fps_in = ui.number(label="FPS", value=2, min=1, max=15, step=1).props("dense outlined").style("width: 85px;")

            pv_status = ui.label("").style("font-size: 12px; color: #38bdf8;")
            pv_spin = ui.spinner("dots", size="md", color="red")
            pv_spin.set_visibility(False)

            async def _start_pv_export():
                fmt = fmt_sel.value
                out_path = await file_select_save(
                    save_filename=f"metplot_panel_grid.{fmt}",
                    file_types=(
                        ("MP4 Video (*.mp4)" if fmt == "mp4" else "Animated GIF (*.gif)"),
                        "All files (*.*)",
                    ),
                )
                if not out_path:
                    return
                if not out_path.lower().endswith(f".{fmt}"):
                    out_path += f".{fmt}"

                st_i = max(0, min(n_t - 1, int(s_in.value or 0)))
                en_i = max(st_i, min(n_t - 1, int(e_in.value or 0)))
                fps_v = max(1, min(15, int(fps_in.value or 2)))

                go_btn.disable()
                pv_spin.set_visibility(True)
                pv_status.set_text(f"Rendering {en_i - st_i + 1} grid frames...")
                sid = export_mgr.start(out_path, fmt=fmt, fps=fps_v)
                try:
                    opts = {"sessionId": sid, "startIdx": st_i, "endIdx": en_i}
                    n_frames = await self._run_js(
                        f"window._metplotCall('exportPanelGridVideo', {json.dumps(opts)})",
                        timeout=600.0,
                    )
                    pv_status.set_text(f"Encoding {n_frames} frames to {fmt.upper()}...")
                    saved = await run_nc.io_bound(export_mgr.finish, sid)
                    pvdlg.close()
                    ui.notify(f"Saved animated panel grid to: {saved}", type="positive")
                except Exception as exc:
                    export_mgr.abort(sid)
                    pv_status.set_text(f"Export failed: {exc}")
                    ui.notify(f"Panel grid export failed: {exc}", type="negative")
                finally:
                    pv_spin.set_visibility(False)
                    go_btn.enable()

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=pvdlg.close, color="#3f3f46").props("dense")
                go_btn = ui.button("Export", icon="movie", on_click=_start_pv_export, color="#ef4444").props("dense")
        pvdlg.open()

    async def _on_point_picked(self, e):
        self.ps.pick_mode = None
        self._refresh_pick_buttons()
        data = e.args or {}
        mode = data.get("mode")
        lat = float(data.get("lat", 0.0))
        lon = float(data.get("lon", 0.0))
        active = self._active_layer()
        if mode == "meteogram":
            await open_meteogram_dialog(lat, lon, active, self.ps.meta, _pending_png_saves, self._run_js)
        elif mode == "skewt":
            dims = dict(active.get("dimIndices") or {}) if active else {}
            await open_skewt_dialog(lat, lon, int(round(self.ps.time_float)), self.ps.num_times, dims, _pending_png_saves, self._run_js)
        elif mode == "trajectory":
            cfg = self.ps.traj_cfg
            vi_clicked = int(data.get("viewIdx", 0))
            use_3d = bool(cfg.get("use_3d") and cfg.get("w_key"))
            mode_lbl = "3D Omega RK4 Trajectory" if use_3d else "2D RK4 Trajectory"
            prog_state = {"done": 0, "total": 1, "detail": "Initializing..."}

            def _on_traj_progress(done: int, total: int, detail: str) -> None:
                prog_state["done"] = int(done)
                prog_state["total"] = max(1, int(total))
                prog_state["detail"] = str(detail)

            def _poll_traj_progress() -> None:
                dn = prog_state["done"]
                tot = prog_state["total"]
                frac = max(0.0, min(1.0, dn / tot))
                pct = int(round(frac * 100))
                det = prog_state["detail"]
                self.set_busy(
                    f"Tracing {mode_lbl}... {pct}%",
                    progress=frac,
                    detail=f"Step {dn}/{tot} • {det}" if det else f"Step {dn}/{tot}",
                )

            self.set_busy(f"Tracing {mode_lbl}... 0%", progress=0.0, detail="Initializing...")
            prog_timer = ui.timer(0.1, _poll_traj_progress)
            try:
                res = await run_nc.io_bound(
                    dataset_mgr.compute_air_trajectory,
                    cfg.get("u_key", ""),
                    cfg.get("v_key", ""),
                    lat,
                    lon,
                    int(round(self.ps.time_float)),
                    cfg.get("direction", "forward"),
                    dict(cfg.get("dim_indices") or {}),
                    6,
                    bool(cfg.get("cluster", False)),
                    float(cfg.get("max_days") or 0) or None,
                    cfg.get("w_key") if use_3d else None,
                    cfg.get("start_pressure_hpa") if use_3d else None,
                    cfg.get("level_dim") if use_3d else None,
                    bool(cfg.get("vertical_cluster", False)) if use_3d else False,
                    _on_traj_progress,
                )
                lid = f"traj_{self.ps.next_layer_num}"
                self.ps.next_layer_num += 1
                d_short = {"forward": "Fwd", "backward": "Bwd", "both": "Fwd+Bwd"}.get(cfg.get("direction", "forward"), "Traj")
                tv = str(vi_clicked) if self._mv_count() > 1 else "all"
                p_tag = ""
                if res.get("is3D") and res.get("startPressure") is not None:
                    p0_lbl = int(round(float(res["startPressure"])))
                    p_tag = f" 3D {p0_lbl}hPa"
                color_mode = cfg.get("color_mode") or ("pressure" if res.get("is3D") else "time")
                self.ps.layers.append({
                    "id": lid,
                    "type": "trajectory",
                    "visible": True,
                    "opacity": 1.0,
                    "colorMode": color_mode,
                    "showLabels": True,
                    "labelFormat": "date",
                    "markerIntervalHours": 24,
                    "progressiveDraw": bool(cfg.get("progressive_draw", False)),
                    "trailHours": int(cfg.get("trail_hours", 0) or 0),
                    "customName": f"Traj ({d_short}{p_tag}) {lat:.1f}°, {lon:.1f}°",
                    "targetView": tv,
                    "trajData": res,
                })
                self.ps.active_id = lid
                self.render_layer_stack()
                self.populate_style_editor()
                await self.sync_layers_to_gl(fit_bounds=False)
                self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setTrajFollowCam', {json.dumps(self.ps.traj_follow_cam)})")
                self.follow_cam_sw.set_visibility(True)
                self.follow_cam_sw.set_value(self.ps.traj_follow_cam)
                n_pts = sum(len(t.get("points", [])) for t in res.get("tracks", []))
                view_note = f" on View {vi_clicked + 1}" if tv != "all" else ""
                vert_note = ""
                if res.get("is3D") and res.get("deltaPressure") is not None:
                    vert_note = f" | ΔP {res['deltaPressure']:+.0f} hPa"
                ui.notify(
                    f"Added trajectory layer{view_note} ({lat:.2f}°, {lon:.2f}°) — {n_pts} pts{vert_note}.",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"Trajectory failed: {exc}", type="negative")
            finally:
                prog_timer.cancel()
                self.set_busy(None)
        elif mode == "core_track":
            cfg = self.ps.core_track_cfg
            vi_clicked = int(data.get("viewIdx", 0))
            prog_state = {"done": 0, "total": 1, "detail": "Locating core..."}

            def _on_core_progress(done: int, total: int, detail: str) -> None:
                prog_state["done"] = int(done)
                prog_state["total"] = max(1, int(total))
                prog_state["detail"] = str(detail)

            def _poll_core_progress() -> None:
                dn = prog_state["done"]
                tot = prog_state["total"]
                frac = max(0.0, min(1.0, dn / tot))
                pct = int(round(frac * 100))
                det = prog_state["detail"]
                self.set_busy(
                    f"Tracking Feature Core... {pct}%",
                    progress=frac,
                    detail=f"Step {dn}/{tot} • {det}" if det else f"Step {dn}/{tot}",
                )

            self.set_busy("Tracking Feature Core... 0%", progress=0.0, detail="Locating core...")
            prog_timer = ui.timer(0.1, _poll_core_progress)
            try:
                res = await run_nc.io_bound(
                    dataset_mgr.compute_core_track,
                    cfg.get("var_key", ""),
                    lat,
                    lon,
                    int(round(self.ps.time_float)),
                    cfg.get("direction", "both"),
                    dict(cfg.get("dim_indices") or {}),
                    cfg.get("extremum", "max"),
                    cfg.get("track_center", "centroid"),
                    float(cfg.get("search_radius_km") or 600.0),
                    cfg.get("threshold"),
                    float(cfg.get("max_days") or 0.0) or None,
                    _on_core_progress,
                )
                lid = f"traj_{self.ps.next_layer_num}"
                self.ps.next_layer_num += 1
                d_short = {"forward": "Fwd", "backward": "Bwd", "both": "Fwd+Bwd"}.get(cfg.get("direction", "both"), "Core")
                tv = str(vi_clicked) if self._mv_count() > 1 else "all"
                vi_info = self._get_var_info(cfg.get("var_key", ""))
                v_short = str((vi_info or {}).get("var_name") or res.get("varLabel") or "Core")
                if len(v_short) > 16:
                    v_short = v_short[:15] + "…"
                extr_lbl = "Min" if res.get("extremum") == "min" else "Max"
                color_mode = cfg.get("color_mode") or "intensity"
                self.ps.layers.append({
                    "id": lid,
                    "type": "trajectory",
                    "visible": True,
                    "opacity": 1.0,
                    "colorMode": color_mode,
                    "showLabels": True,
                    "labelFormat": "date",
                    "markerIntervalHours": 24,
                    "progressiveDraw": bool(cfg.get("progressive_draw", False)),
                    "trailHours": int(cfg.get("trail_hours", 0) or 0),
                    "customName": f"Core ({extr_lbl} {v_short}, {d_short}) {res['startLat']:.1f}°, {res['startLon']:.1f}°",
                    "targetView": tv,
                    "trajData": res,
                })
                self.ps.active_id = lid
                self.render_layer_stack()
                self.populate_style_editor()
                await self.sync_layers_to_gl(fit_bounds=False)
                self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setTrajFollowCam', {json.dumps(self.ps.traj_follow_cam)})")
                self.follow_cam_sw.set_visibility(True)
                self.follow_cam_sw.set_value(self.ps.traj_follow_cam)
                n_pts = sum(len(t.get("points", [])) for t in res.get("tracks", []))
                view_note = f" on View {vi_clicked + 1}" if tv != "all" else ""
                pk = res.get("peakIntensity")
                unit_s = f" {res.get('units')}" if res.get("units") else ""
                pk_note = f" | {extr_lbl}: {pk:.1f}{unit_s}" if isinstance(pk, (int, float)) else ""
                ui.notify(
                    f"Added core track{view_note} ({res['startLat']:.2f}°, {res['startLon']:.2f}°) — {n_pts} pts{pk_note}.",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"Core tracking failed: {exc}", type="negative")
            finally:
                prog_timer.cancel()
                self.set_busy(None)

    async def _on_xsec_picked(self, e):
        self.ps.pick_mode = None
        self._refresh_pick_buttons()
        data = e.args or {}
        active = self._active_layer()
        dims = dict(active.get("dimIndices") or {}) if active else {}
        await open_cross_section_dialog(
            float(data.get("lat1", 0.0)),
            float(data.get("lon1", 0.0)),
            float(data.get("lat2", 0.0)),
            float(data.get("lon2", 0.0)),
            int(round(self.ps.time_float)),
            self.ps.num_times,
            dims,
            self.ps.meta,
            _pending_png_saves,
            self._run_js,
        )


    def _on_figure_state(self, e):
        ctrl = self.studio_ref.get("ctrl")
        if ctrl is not None:
            ctrl.handle_iframe_state(e.args or {})
            self._save_session_snapshot()

    def _refresh_pick_buttons(self) -> None:
        """Update visual active styling on the map-pick analysis tool buttons."""
        mapping = {
            "meteogram": self.analysis_btns.get("meteogram"),
            "skewt": self.analysis_btns.get("skewt"),
            "xsec": self.analysis_btns.get("xsec"),
        }
        for key, btn in mapping.items():
            if btn is None:
                continue
            if self.ps.pick_mode == key:
                btn.props("color=cyan-7")
            else:
                btn.props("color=grey-9")

    def _on_pick_cancelled(self, _=None) -> None:
        self.ps.pick_mode = None
        self._refresh_pick_buttons()
        if self.ps.place_label_mode:
            self.ps.place_label_mode = False
            self.place_lbl_btn.props("color=grey-9")
            self.place_lbl_btn.set_text("Click Map to Place Label")
        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setAnalysisPickMode', null)")
        self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setLabelPlacementMode', false, '', '#ffffff')")

    def _on_playback_ended(self, e) -> None:
        self.ps.playing = False
        self.play_btn.props("icon=play_arrow")
        data = e.args or {}
        if "t" in data:
            self._set_timeline_position(float(data["t"]))

    async def _apply_cpt_file_path(self, fpath: str) -> None:
        layer = self._active_layer()
        if not layer or layer["type"] != "scalar":
            ui.notify("Select a scalar/contour layer first to apply a .CPT colormap.", type="warning")
            return
        try:
            text = Path(fpath).read_text(encoding="utf-8", errors="ignore")
            parsed = parse_cpt_text(text, name=f"CPT: {Path(fpath).stem}")
            _, det_mode = stops_to_editor_points(parsed["stops"], parsed["vmin"], parsed["vmax"])
            parsed["mode"] = det_mode
            custom_colormaps[parsed["name"]] = parsed
            preset_store.upsert_custom_colormap(
                parsed["name"], parsed["stops"], parsed["vmin"], parsed["vmax"], mode=det_mode
            )
            self.sc_cmap_select.set_options(self._all_cmap_names())
            layer["cmapName"] = parsed["name"]
            layer["vmin"] = round(parsed["vmin"], 4)
            layer["vmax"] = round(parsed["vmax"], 4)
            self.populate_style_editor()
            self.render_layer_stack()
            await self.push_layer_style(layer)
            ui.notify(f"Loaded {parsed['name']} (bounds: {layer['vmin']} .. {layer['vmax']})", type="positive")
        except Exception as exc:
            ui.notify(f"Invalid CPT file: {exc}", type="negative")

    async def _on_file_dropped(self, e) -> None:
        data = e.args or {}
        if data.get("error"):
            ui.notify(str(data["error"]), type="warning")
            return
        fpath = data.get("path") or ""
        if not fpath and data.get("uri"):
            raw_uri = str(data["uri"]).splitlines()[0].strip()
            if raw_uri.lower().startswith("file:///"):
                fpath = urllib.parse.unquote(raw_uri[8:]).replace("/", "\\")
            else:
                fpath = raw_uri.strip('"')
        if not fpath or not Path(fpath).exists():
            ui.notify("Could not resolve dropped file path.", type="warning")
            return
        ext = Path(fpath).suffix.lower()
        if ext == ".cpt":
            await self._apply_cpt_file_path(fpath)
        elif ext == ".metplot":
            try:
                proj = json.loads(Path(fpath).read_text(encoding="utf-8"))
                skipped = await self._apply_plot_snapshot(proj, is_session_restore=False)
                preset_store.add_recent_project(fpath)
                self._save_session_snapshot()
                msg = f"Applied template {Path(fpath).name}"
                if skipped:
                    msg += f" (unmatched: {', '.join(skipped)})"
                ui.notify(msg, type="positive" if not skipped else "warning")
            except Exception as exc:
                ui.notify(f"Invalid .metplot template: {exc}", type="negative")
        elif ext in (".nc", ".nc4", ".grib", ".grib2", ".grb", ".grb2"):
            await self.load_dataset_path(fpath, append=False)
        else:
            ui.notify(f"Unsupported dropped file type: {ext or 'unknown'}", type="warning")

    def _on_view_box(self, e) -> None:
        """Track the latest Mercator viewport bounding box for autosave and exit restore."""
        data = e.args or {}
        bbox = data.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            self.ps.view_box = [float(x) for x in bbox]

    async def _on_hotkey(self, e) -> None:
        """Handle keyboard shortcuts forwarded from the parent page or map iframe."""
        data = e.args or {}
        key = str(data.get("key") or "")
        shift = bool(data.get("shiftKey", False))
        if key == " ":
            await self.toggle_play()
        elif key == "ArrowLeft":
            await self.step_frame(-4 if shift else -1)
        elif key == "ArrowRight":
            await self.step_frame(4 if shift else 1)
        elif key == "Home":
            t_start = int(self.ps.trim_start) if self.ps.trim_enabled else 0
            self._set_timeline_position(float(t_start))
            self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setTime', {float(t_start)}, false)")
        elif key == "End":
            t_end = int(self.ps.trim_end) if self.ps.trim_enabled else max(0, int(self.ps.num_times) - 1)
            self._set_timeline_position(float(t_end))
            self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setTime', {float(t_end)}, false)")
        elif key in ("[", "]"):
            layer = self._active_layer()
            if not layer:
                return
            vkey = layer.get("varKey") if layer.get("type") == "scalar" else layer.get("uVarKey")
            vi = self._get_var_info(vkey or "")
            extra_dims = (vi or {}).get("extra_dims") or []
            if not extra_dims:
                return
            lvl_dim = next(
                (ed for ed in extra_dims if ed["dim"].lower() in ("isobaricinhpa", "level", "plev", "pressure", "isobaric")),
                extra_dims[0],
            )
            dn = lvl_dim["dim"]
            n_vals = len(lvl_dim.get("values") or [])
            if n_vals < 2:
                return
            dim_indices = dict(layer.get("dimIndices") or {})
            cur = int(dim_indices.get(dn, 0))
            nxt = (cur + (1 if key == "]" else -1)) % n_vals
            dim_indices[dn] = nxt
            layer["dimIndices"] = dim_indices
            self.populate_style_editor()
            self.render_layer_stack()
            await self.sync_all_layers_to_gl(fit_bounds=False)
        elif key in ("f", "F"):
            self._run_js(f"window._metplotCallAll({self._mv_count()}, 'fitDataBounds')")
        elif key == "Escape":
            self._on_pick_cancelled(None)

