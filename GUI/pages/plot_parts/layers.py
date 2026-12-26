"""Layer factory, dataset loading, presets, and sidebar layer/style/label editors."""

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


class _LayersMixin:
    """Mixin managing layer creation, dataset loading, presets, and layer stack UI."""

    def _default_dim_indices(self, vinfo: dict | None) -> dict[str, int]:
        if not vinfo:
            return {}
        return {ed["dim"]: 0 for ed in (vinfo.get("extra_dims") or [])}

    def _make_scalar_layer(self, var_key: str, mode: int = 0, opacity: float = 1.0) -> dict:
        vinfo = self._get_var_info(var_key)
        lid = f"layer_{self.ps.next_layer_num}"
        self.ps.next_layer_num += 1
        is_rgb = bool(vinfo.get("is_rgb")) if vinfo else False
        vname_l = str(vinfo["var_name"]).lower() if vinfo else ""
        default_cmap = "Turbo"
        if vname_l in ("abi_c08", "abi_c09", "abi_c10"):
            default_cmap = "Water Vapor (WV °C)"
        elif vname_l.startswith("abi_c") and vinfo and "°c" in str(vinfo.get("units", "")).lower():
            default_cmap = "IR Enhanced (Cloud Tops °C)"
        return {
            "id": lid,
            "type": "scalar",
            "visible": True,
            "varKey": var_key,
            "isRgb": is_rgb,
            "levelIdx": 0,
            "dimIndices": self._default_dim_indices(vinfo),
            "numTimes": len(vinfo["times"]) if vinfo else 1,
            "customName": vinfo["var_name"] if vinfo else var_key,
            "displayUnit": vinfo["units"] if vinfo else "",
            "scale": 1.0,
            "offset": 0.0,
            "mode": 0 if is_rgb else mode,
            "opacity": opacity,
            "vmin": 0.0,
            "vmax": 255.0 if is_rgb else 1.0,
            "contourLevels": 14,
            "contourStep": 0.0,
            "showContourLabels": False,
            "showHL": False,
            "lineWidth": 1.3,
            "lineColorName": "Dark",
            "clipOutOfRange": False,
            "maskBelow": False,
            "maskThreshold": 0.0,
            "cmapName": default_cmap,
            "cmapReverse": False,
            "reliefEnabled": False,
            "reliefStrength": 1.2,
            "reliefAzimuth": 315,
            "reliefElevation": 40,
            "reliefStyle": "wispy",
            "reliefVolumetric": False,
        }

    def _make_wind_layer(self, u_key: str, v_key: str) -> dict:
        uinfo = self._get_var_info(u_key)
        lid = f"wind_{self.ps.next_layer_num}"
        self.ps.next_layer_num += 1
        return {
            "id": lid,
            "type": "wind",
            "visible": True,
            "uVarKey": u_key,
            "vVarKey": v_key,
            "levelIdx": 0,
            "dimIndices": self._default_dim_indices(uinfo),
            "numTimes": len(uinfo["times"]) if uinfo else 1,
            "customName": "Wind Vectors",
            "vectorStyle": "arrows",
            "spacing": 36,
            "vectorScale": 1.0,
            "streamArrows": False,
            "streamSpeed": 1.0,
            "colorMode": "white",
            "opacity": 0.9,
            "scale": 1.0,
            "displayUnit": "m/s",
        }

    async def _autoscale_layer_frame(self, layer: dict):
        if not layer or layer["type"] != "scalar":
            return
        try:
            _, fmeta = await run_nc.io_bound(
                dataset_mgr.get_frame,
                layer["varKey"],
                int(self.ps.time_float),
                int(layer.get("levelIdx", 0)),
                layer.get("dimIndices") or None,
            )
            sc = float(layer.get("scale", 1.0))
            off = float(layer.get("offset", 0.0))
            lo = fmeta["frameMin"] * sc + off
            hi = fmeta["frameMax"] * sc + off
            if hi < lo:
                lo, hi = hi, lo
            layer["vmin"] = round(lo, 4)
            layer["vmax"] = round(hi if hi > lo else lo + 1.0, 4)
        except Exception as exc:
            logging.error("Auto-frame failed: %s", exc)

    async def _autoscale_layer_all(self, layer: dict):
        if not layer or layer["type"] != "scalar":
            return
        try:
            gmin, gmax = await run_nc.io_bound(
                dataset_mgr.get_global_minmax,
                layer["varKey"],
                int(layer.get("levelIdx", 0)),
                layer.get("dimIndices") or None,
            )
            sc = float(layer.get("scale", 1.0))
            off = float(layer.get("offset", 0.0))
            lo = gmin * sc + off
            hi = gmax * sc + off
            if hi < lo:
                lo, hi = hi, lo
            layer["vmin"] = round(lo, 4)
            layer["vmax"] = round(hi if hi > lo else lo + 1.0, 4)
        except Exception as exc:
            ui.notify(f"Auto-scale failed: {exc}", type="negative")

    async def add_scalar_layer_action(self, var_key: str | None = None, mode: int = 0, opacity: float = 1.0, fit: bool = False):
        if not self.ps.meta or not self.ps.meta["variables"]:
            ui.notify("Load a NetCDF or GRIB file first.", type="warning")
            return
        vk = var_key or self.ps.meta["variables"][0]["key"]
        layer = self._make_scalar_layer(vk, mode=mode, opacity=opacity)
        await self._autoscale_layer_frame(layer)
        self.ps.layers.append(layer)
        self.ps.active_id = layer["id"]
        self.render_layer_stack()
        self.populate_style_editor()
        await self.sync_layers_to_gl(fit_bounds=fit)

    def _refresh_var_dropdowns(self):
        if not self.ps.meta:
            return
        var_opts = {v["key"]: v["label"] for v in self.ps.meta["variables"]}
        self.sc_var_select.set_options(var_opts)
        self.w_u_select.set_options(var_opts)
        self.w_v_select.set_options(var_opts)

    def _dlg_ctx(self) -> SimpleNamespace:
        return SimpleNamespace(
            ps=self.ps,
            run_js=self._run_js,
            mv_count=self._mv_count,
            mv_cols=self._mv_cols,
            mv_ui_state=self.mv_ui_state,
            get_var_info=self._get_var_info,
            active_layer=self._active_layer,
            all_cmap_names=self._all_cmap_names,
            make_scalar_layer=self._make_scalar_layer,
            make_wind_layer=self._make_wind_layer,
            autoscale_layer_frame=self._autoscale_layer_frame,
            add_scalar_layer_action=self.add_scalar_layer_action,
            render_layer_stack=self.render_layer_stack,
            populate_style_editor=self.populate_style_editor,
            sync_layers_to_gl=self.sync_layers_to_gl,
            push_layer_style=self.push_layer_style,
            push_playback=self.push_playback,
            refresh_var_dropdowns=self._refresh_var_dropdowns,
            set_busy=self.set_busy,
            sidebar_tabs=self.sidebar_tabs,
            plot_preset_sel=self.plot_preset_sel,
            play_btn=self.play_btn,
            follow_cam_sw=self.follow_cam_sw,
        )

    async def open_add_wind_dialog(self):
        await plot_dialogs.open_add_wind_dialog(self._dlg_ctx())

    async def open_formula_dialog(self):
        await plot_dialogs.open_formula_dialog(self._dlg_ctx())

    async def open_script_dialog(self):
        await open_script_studio_dialog(self._dlg_ctx())

    async def open_save_plot_preset_dialog(self):
        await plot_dialogs.open_save_plot_preset_dialog(self._dlg_ctx())

    async def apply_plot_preset_action(self):
        nm = self.plot_preset_sel.value
        if not nm or nm not in preset_store.plot_presets:
            ui.notify("Select a plot preset first.", type="warning")
            return
        if not self.ps.meta or not self.ps.meta["variables"]:
            ui.notify("Load a dataset first.", type="warning")
            return

        saved_layers = preset_store.plot_presets[nm]
        new_layers = []
        skipped = []
        for spec in saved_layers:
            if spec.get("type") == "wind":
                u_key, u_dims = dataset_mgr.resolve_var_for_preset(spec.get("uVarSpec", ""), preset_store)
                v_key, _ = dataset_mgr.resolve_var_for_preset(spec.get("vVarSpec", ""), preset_store)
                if not u_key or not v_key:
                    skipped.append(spec.get("customName") or "Wind")
                    continue
                wl = self._make_wind_layer(u_key, v_key)
                for k in ("visible", "customName", "vectorStyle", "spacing", "vectorScale", "streamArrows", "streamSpeed", "colorMode", "opacity", "scale", "displayUnit"):
                    if k in spec:
                        wl[k] = spec[k]
                if u_dims:
                    wl["dimIndices"].update(u_dims)
                elif isinstance(spec.get("dimIndices"), dict):
                    for dk, dv in spec["dimIndices"].items():
                        if dk in wl["dimIndices"]:
                            wl["dimIndices"][dk] = dv
                new_layers.append(wl)
            else:
                var_key = None
                resolved_dims = {}
                if spec.get("formulaExpr"):
                    try:
                        var_key, new_meta = await run_nc.io_bound(
                            dataset_mgr.add_formula_variable,
                            spec.get("customName") or spec.get("varSpec") or "formula",
                            spec["formulaExpr"],
                            spec.get("displayUnit", ""),
                            preset_store,
                        )
                        self.ps.meta = new_meta
                        self._refresh_var_dropdowns()
                    except Exception as exc:
                        skipped.append(f"{spec.get('customName', 'Formula')} ({exc})")
                        continue
                else:
                    var_key, resolved_dims = dataset_mgr.resolve_var_for_preset(spec.get("varSpec", ""), preset_store)
                    if not var_key:
                        skipped.append(spec.get("varSpec") or spec.get("customName") or "Layer")
                        continue

                sl = self._make_scalar_layer(var_key, mode=int(spec.get("mode", 0)), opacity=float(spec.get("opacity", 0.78)))
                for k in (
                    "visible", "customName", "displayUnit", "scale", "offset", "mode", "opacity",
                    "vmin", "vmax", "contourLevels", "lineWidth", "lineColorName",
                    "clipOutOfRange", "maskBelow", "maskThreshold", "cmapName", "cmapReverse", "formulaExpr",
                    "reliefEnabled", "reliefStrength", "reliefAzimuth", "reliefElevation",
                    "reliefStyle", "reliefVolumetric",
                ):
                    if k in spec:
                        sl[k] = spec[k]
                # Apply any user-configured per-model extra options (scale/offset/unit) for Unified IDs
                vspec = spec.get("varSpec", "")
                vi_matched = self._get_var_info(var_key)
                uid_extras = dataset_mgr.resolve_uid_extras(
                    vspec, preset_store, vi_matched["var_name"] if vi_matched else ""
                )
                if uid_extras:
                    if "scale" in uid_extras:
                        sl["scale"] = uid_extras["scale"]
                    if "offset" in uid_extras:
                        sl["offset"] = uid_extras["offset"]
                    if "unit" in uid_extras:
                        sl["displayUnit"] = uid_extras["unit"]
                if resolved_dims:
                    sl["dimIndices"].update(resolved_dims)
                elif isinstance(spec.get("dimIndices"), dict):
                    for dk, dv in spec["dimIndices"].items():
                        if dk in sl["dimIndices"]:
                            sl["dimIndices"][dk] = dv
                if sl["cmapName"] not in self._all_cmap_names():
                    sl["cmapName"] = "Turbo"
                new_layers.append(sl)

        if not new_layers:
            ui.notify(f"None of the preset layers matched loaded variables ({', '.join(skipped)}).", type="warning")
            return

        self.ps.layers = new_layers
        self.ps.active_id = self.ps.layers[-1]["id"]
        self.render_layer_stack()
        self.populate_style_editor()
        await self.sync_layers_to_gl(fit_bounds=False)
        msg = f"Applied '{nm}' ({len(new_layers)} layers)."
        if skipped:
            msg += f" Skipped: {', '.join(skipped)}"
        ui.notify(msg, type="positive" if not skipped else "warning")

    async def load_dataset_path(self, path_str: str, append: bool = False):
        if not path_str or not path_str.strip():
            return
        path_str = path_str.strip().strip('"')
        self.ps.playing = False
        self.play_btn.props("icon=play_arrow")
        await self.push_playback()
        self.status_label.set_text(f"Loading {Path(path_str).name} ...")
        self.set_busy(f"Loading {Path(path_str).name}...")
        try:
            meta = await run_nc.io_bound(dataset_mgr.load_file, path_str, append)
        except Exception as exc:
            self.status_label.set_text("Load failed")
            ui.notify(f"Failed to load file: {exc}", type="negative")
            return
        finally:
            self.set_busy(None)

        self.empty_state_overlay.set_visibility(False)
        self.ps.meta = meta
        if Path(path_str).exists():
            preset_store.add_recent_file(path_str)
        if append:
            if path_str not in self.ps.loaded_files:
                self.ps.loaded_files.append(path_str)
        else:
            self.ps.loaded_files = [path_str]
        self.file_path_input.set_value(meta["file_path"])
        self.status_label.set_text(f"Loaded: {meta['file_name']} ({len(meta['variables'])} vars)")

        var_opts = {v["key"]: v["label"] for v in meta["variables"]}
        self.sc_var_select.set_options(var_opts)
        self.w_u_select.set_options(var_opts)
        self.w_v_select.set_options(var_opts)

        if not append or not self.ps.layers:
            self.ps.layers = []
            self.ps.time_float = 0.0
            first_key = meta["variables"][0]["key"]
            await self.add_scalar_layer_action(first_key, mode=0, opacity=1.0, fit=True)
        else:
            ui.notify(f"Merged {Path(path_str).name} — add a new layer to overlay its variables!", type="positive")
            self.populate_style_editor()

    async def pick_data_file(self, append: bool = False):
        res = await file_select_open(
            file_types=("Weather Files (*.nc;*.nc4;*.grib;*.grib2;*.grb;*.grb2)", "All files (*.*)")
        )
        if res:
            fpath = res[0] if isinstance(res, (tuple, list)) else res
            await self.load_dataset_path(fpath, append=append)

    async def upload_cpt_native(self):
        layer = self._active_layer()
        if not layer or layer["type"] != "scalar":
            ui.notify("Select a scalar/contour layer first.", type="warning")
            return
        res = await file_select_open(file_types=("CPT Colormap (*.cpt)", "All files (*.*)"))
        if not res:
            return
        fpath = res[0] if isinstance(res, (tuple, list)) else res
        await self._apply_cpt_file_path(fpath)

    # ---------------- 60 FPS GPU Animation Controls ----------------
    async def toggle_play(self):
        if self.ps.num_times <= 1 or not self.ps.layers:
            return
        self.ps.playing = not self.ps.playing
        self.play_btn.props("icon=pause" if self.ps.playing else "icon=play_arrow")
        await self.push_playback(capture_pause=not self.ps.playing)

    async def step_frame(self, delta: int):
        if self.ps.num_times <= 1 or not self.ps.layers:
            return
        if self.ps.playing:
            self.ps.playing = False
            self.play_btn.props("icon=play_arrow")
            await self.push_playback()
        max_idx = self.ps.num_times - 1
        lo_idx = max(0, min(max_idx, int(self.ps.trim_start))) if self.ps.trim_enabled else 0
        hi_idx = max(lo_idx, min(max_idx, int(self.ps.trim_end))) if self.ps.trim_enabled else max_idx
        span = max(1, hi_idx - lo_idx + 1)
        base = int(round(self.ps.time_float))
        next_idx = lo_idx + ((base - lo_idx + delta) % span)
        self.ps.time_float = float(next_idx)
        self.ps.syncing_slider = True
        try:
            self.time_slider.set_value(self.ps.time_float)
        finally:
            self.ps.syncing_slider = False
        await self.render_current_time()

    # ---------------- Export Dialog ----------------
    async def open_export_dialog(self):
        await plot_dialogs.open_export_dialog(self._dlg_ctx())

    # ---------------- Dynamic UI Builders (Layer Stack, Style Editor, Labels) ----------------
    def render_layer_stack(self):
        """Render stacked layer cards with colormap accent strips, Solo, Duplicate, and Style jump."""
        self.layer_stack_col.clear()
        with self.layer_stack_col:
            if not self.ps.layers:
                ui.label("No layers yet. Open a NetCDF/GRIB file to start.").style("font-size: 12px; color: #71717a;")
                return
            for rev_i, layer in enumerate(reversed(self.ps.layers)):
                real_idx = len(self.ps.layers) - 1 - rev_i
                is_active = (layer["id"] == self.ps.active_id)
                is_solo = (self.ps.solo_id == layer["id"])
                dimmed = bool(self.ps.solo_id and not is_solo) or (not layer.get("visible", True))
                border = "1px solid #ef4444" if is_active else ("1px solid #f59e0b" if is_solo else "1px solid #27272a")
                bg = "#27272a" if is_active else "#1f1f23"
                opacity_css = "0.55" if dimmed else "1.0"

                if layer["type"] == "trajectory":
                    is_core_card = bool((layer.get("trajData") or {}).get("isCoreTrack"))
                    accent_bg = (
                        "linear-gradient(90deg, #f59e0b, #ef4444)"
                        if is_core_card
                        else "linear-gradient(90deg, #a855f7, #ec4899)"
                    )
                elif layer["type"] == "wind":
                    accent_bg = "linear-gradient(90deg, #0ea5e9, #38bdf8)"
                elif layer.get("mode") == 4:
                    accent_bg = "repeating-linear-gradient(90deg, #94a3b8 0 6px, transparent 6px 10px)"
                else:
                    accent_bg = cmap_stops_to_css_gradient(
                        self._get_cmap_stops(layer.get("cmapName", "Turbo")),
                        reverse=bool(layer.get("cmapReverse", False)),
                    )

                with ui.card().style(
                    f"width: 100%; padding: 0; background: {bg}; border: {border}; "
                    f"cursor: pointer; overflow: hidden; opacity: {opacity_css};"
                ):
                    ui.element("div").style(f"width: 100%; height: 4px; background: {accent_bg};")
                    with ui.column().style("width: 100%; padding: 7px 9px; gap: 4px;"):
                        with ui.row().classes("w-full items-center justify-between no-wrap"):
                            async def _select_layer(lid=layer["id"]):
                                self.ps.active_id = lid
                                self.render_layer_stack()
                                self.populate_style_editor()
                                self._run_js(f"window._metplotCall('setActiveLayer', {json.dumps(lid)})")

                            with ui.column().style("gap: 1px; flex: 1; min-width: 0;").on("click", _select_layer):
                                if layer["type"] == "trajectory":
                                    tv = str(layer.get("targetView", "all"))
                                    is_core_card = bool((layer.get("trajData") or {}).get("isCoreTrack"))
                                    badge_kind = "CORE" if is_core_card else "TRAJ"
                                    badge = badge_kind + (f" • V{int(tv) + 1}" if tv != "all" else " • ALL")
                                    if layer.get("progressiveDraw"):
                                        th = int(layer.get("trailHours", 0) or 0)
                                        badge += f" • ANIM {th}h" if th > 0 else " • ANIM"
                                    sub = f"{badge} • {int(round(layer['opacity'] * 100))}%"
                                elif layer["type"] == "wind":
                                    vs = str(layer.get("vectorStyle", "arrows")).replace("_", " ").title()
                                    sub = f"WIND • {vs} • {int(round(layer['opacity'] * 100))}%"
                                    if layer.get("displayUnit"):
                                        sub += f" • {layer['displayUnit']}"
                                else:
                                    badge = "CONTOUR" if layer["mode"] == 4 else "SCALAR"
                                    vmin_s = f"{float(layer.get('vmin', 0.0)):.4g}"
                                    vmax_s = f"{float(layer.get('vmax', 1.0)):.4g}"
                                    unit_s = f" {layer.get('displayUnit')}" if layer.get("displayUnit") else ""
                                    sub = f"{badge} • {int(round(layer['opacity'] * 100))}% • {vmin_s}..{vmax_s}{unit_s}"
                                title = layer.get("customName") or layer.get("varKey", "Layer")
                                if is_solo:
                                    title = f"[SOLO] {title}"
                                ui.label(title).style(
                                    "font-size: 13px; font-weight: 600; color: #f4f4f5; "
                                    "white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                                )
                                ui.label(sub).style(
                                    "font-size: 10px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                                )

                            async def _toggle_vis(l=layer):
                                l["visible"] = not l["visible"]
                                self.render_layer_stack()
                                await self.sync_layers_to_gl(fit_bounds=False)

                            async def _toggle_solo(lid=layer["id"]):
                                self.ps.solo_id = None if self.ps.solo_id == lid else lid
                                self.render_layer_stack()
                                await self.sync_layers_to_gl(fit_bounds=False)

                            async def _jump_style(lid=layer["id"]):
                                self.ps.active_id = lid
                                self.render_layer_stack()
                                self.populate_style_editor()
                                self._run_js(f"window._metplotCall('setActiveLayer', {json.dumps(lid)})")
                                self.sidebar_tabs.set_value("Style")

                            async def _duplicate_layer(l=layer):
                                cloned = copy.deepcopy(l)
                                prefix = "wind" if cloned.get("type") == "wind" else ("traj" if cloned.get("type") == "trajectory" else "layer")
                                cloned["id"] = f"{prefix}_{self.ps.next_layer_num}"
                                self.ps.next_layer_num += 1
                                base_name = cloned.get("customName") or cloned.get("varKey") or "Layer"
                                cloned["customName"] = f"{base_name} (Copy)"
                                self.ps.layers.append(cloned)
                                self.ps.active_id = cloned["id"]
                                self.render_layer_stack()
                                self.populate_style_editor()
                                await self.sync_layers_to_gl(fit_bounds=False)

                            async def _move(idx=real_idx, delta=1):
                                target = idx + delta
                                if 0 <= target < len(self.ps.layers):
                                    self.ps.layers[idx], self.ps.layers[target] = self.ps.layers[target], self.ps.layers[idx]
                                    self.render_layer_stack()
                                    await self.sync_layers_to_gl(fit_bounds=False)

                            async def _remove(lid=layer["id"]):
                                self.ps.layers = [x for x in self.ps.layers if x["id"] != lid]
                                if self.ps.solo_id == lid:
                                    self.ps.solo_id = None
                                if self.ps.active_id == lid:
                                    self.ps.active_id = self.ps.layers[-1]["id"] if self.ps.layers else None
                                if not any(x.get("type") == "trajectory" for x in self.ps.layers):
                                    self.ps.traj_follow_cam = False
                                    self.follow_cam_sw.set_value(False)
                                    self.follow_cam_sw.set_visibility(False)
                                    self._run_js(f"window._metplotCallAll({self._mv_count()}, 'setTrajFollowCam', false)")
                                self.render_layer_stack()
                                self.populate_style_editor()
                                await self.sync_layers_to_gl(fit_bounds=False)

                            with ui.row().style("gap: 0px; flex-wrap: nowrap;"):
                                ui.button(
                                    icon="center_focus_strong",
                                    on_click=_toggle_solo,
                                ).props(
                                    f"flat round dense size=xs color={'amber-4' if is_solo else 'grey-5'}"
                                ).tooltip("Solo / Isolate Layer")
                                ui.button(
                                    icon="tune",
                                    on_click=_jump_style,
                                ).props("flat round dense size=xs color=grey-4").tooltip("Edit in Style Tab")
                                ui.button(
                                    icon="content_copy",
                                    on_click=_duplicate_layer,
                                ).props("flat round dense size=xs color=grey-4").tooltip("Duplicate Layer")
                                ui.button(
                                    icon="visibility" if layer["visible"] else "visibility_off",
                                    on_click=_toggle_vis,
                                ).props("flat round dense size=xs color=grey-4").tooltip("Toggle Visibility")
                                ui.button(icon="arrow_upward", on_click=lambda idx=real_idx: _move(idx, 1)).props(
                                    "flat round dense size=xs color=grey-4"
                                ).tooltip("Move Up")
                                ui.button(icon="arrow_downward", on_click=lambda idx=real_idx: _move(idx, -1)).props(
                                    "flat round dense size=xs color=grey-4"
                                ).tooltip("Move Down")
                                ui.button(icon="delete", on_click=_remove).props(
                                    "flat round dense size=xs color=red-4"
                                ).tooltip("Remove Layer")

    def _render_dim_selectors(self, container, layer: dict, vinfo: dict | None, is_scalar: bool):
        container.clear()
        extra_dims = (vinfo.get("extra_dims") or []) if vinfo else []
        if not extra_dims:
            container.set_visibility(False)
            return
        container.set_visibility(True)
        dim_indices = layer.setdefault("dimIndices", {})
        with container:
            for d_pos, ed in enumerate(extra_dims):
                d_name = ed["dim"]
                d_units = ed.get("units", "")
                d_vals = ed.get("values", [])
                opts = {i: (f"{v} {d_units}".strip() if d_units else str(v)) for i, v in enumerate(d_vals)}
                cur = int(dim_indices.get(d_name, 0))
                if cur >= len(d_vals):
                    cur = 0
                dim_indices[d_name] = cur

                async def _on_dim_change(e, dn=d_name, pos=d_pos, scalar=is_scalar):
                    if self.ps.syncing_editor or e.value is None:
                        return
                    l = self._active_layer()
                    if not l:
                        return
                    l.setdefault("dimIndices", {})[dn] = int(e.value)
                    if pos == 0:
                        l["levelIdx"] = int(e.value)
                    if scalar:
                        await self._autoscale_layer_frame(l)
                        self.ps.syncing_editor = True
                        try:
                            self.sc_vmin_input.set_value(l["vmin"])
                            self.sc_vmax_input.set_value(l["vmax"])
                        finally:
                            self.ps.syncing_editor = False
                    await self.sync_layers_to_gl(fit_bounds=False)

                ui.select(
                    label=f"Dim: {d_name}",
                    options=opts,
                    value=cur,
                    with_input=True,
                    on_change=self._guard_editor(_on_dim_change),
                ).props("dense outlined").classes("w-full")

    def populate_style_editor(self):
        layer = self._active_layer()
        self.ps.syncing_editor = True
        try:
            if not layer:
                self.style_header.set_text("No active layer selected")
                self.scalar_editor_col.set_visibility(False)
                self.wind_editor_col.set_visibility(False)
                self.traj_editor_col.set_visibility(False)
                return

            self.style_header.set_text(f"Editing: {layer.get('customName', layer['id'])}")
            if layer["type"] == "trajectory":
                self.scalar_editor_col.set_visibility(False)
                self.wind_editor_col.set_visibility(False)
                self.traj_editor_col.set_visibility(True)
                tdata = layer.get("trajData") or {}
                is_core_layer = bool(tdata.get("isCoreTrack"))
                if is_core_layer:
                    self.tr_color_sel.set_options({
                        "intensity": "Core Intensity",
                        "speed": "Translation Speed (m/s)",
                        "time": "Elapsed Time",
                    })
                    default_cm = "intensity"
                    self.tr_profile_btn.set_text("Open Core Intensity & Speed Profile")
                else:
                    self.tr_color_sel.set_options({
                        "pressure": "Pressure / Altitude (hPa)",
                        "time": "Elapsed Time",
                        "speed": "Wind Speed (m/s)",
                        "omega": "Vertical Velocity ω (Pa/s)",
                    })
                    default_cm = "pressure" if tdata.get("is3D") else "time"
                    self.tr_profile_btn.set_text("Open Vertical Profile (P / ω / Wind)")
                self.tr_name_input.set_value(layer.get("customName", "Core Track" if is_core_layer else "Trajectory"))
                self.tr_view_sel.set_value(str(layer.get("targetView", "all")))
                self.tr_color_sel.set_value(str(layer.get("colorMode", default_cm)))
                show_lbl = bool(layer.get("showLabels", True))
                self.tr_show_labels_sw.set_value(show_lbl)
                self.tr_label_fmt_sel.set_value(str(layer.get("labelFormat", "date")))
                self.tr_label_fmt_sel.set_visibility(show_lbl)
                self.tr_interval_sel.set_value(int(layer.get("markerIntervalHours", 24)))
                prog_draw = bool(layer.get("progressiveDraw", False))
                self.tr_progressive_sw.set_value(prog_draw)
                self.tr_trail_sel.set_value(int(layer.get("trailHours", 0) or 0))
                self.tr_trail_sel.set_visibility(prog_draw)
                self.tr_opacity_slider.set_value(float(layer.get("opacity", 1.0)))
                self.tr_opacity_lbl.set_text(f"{int(round(float(layer.get('opacity', 1.0)) * 100))}%")
                return
            self.traj_editor_col.set_visibility(False)
            if layer["type"] == "scalar":
                self.scalar_editor_col.set_visibility(True)
                self.wind_editor_col.set_visibility(False)

                self.sc_name_input.set_value(layer.get("customName", ""))
                self.sc_var_select.set_value(layer["varKey"])
                vinfo = self._get_var_info(layer["varKey"])
                self._render_dim_selectors(self.sc_dims_col, layer, vinfo, is_scalar=True)

                self.sc_mode_select.set_value(RENDER_MODE_NAMES.get(layer["mode"], "Smooth"))
                self.sc_opacity_slider.set_value(layer["opacity"])
                self.sc_opacity_lbl.set_text(f"{int(round(layer['opacity'] * 100))}%")
                self.sc_time_match_sel.set_value(str(layer.get("timeMatch", "auto") or "auto"))
                self.sc_contour_slider.set_value(layer["contourLevels"])
                self.sc_contour_lbl.set_text(str(layer["contourLevels"]))
                self.sc_cstep_input.set_value(layer.get("contourStep", 0.0))
                self.sc_clbl_switch.set_value(bool(layer.get("showContourLabels", False)))
                self.sc_hl_switch.set_value(bool(layer.get("showHL", False)))
                self.sc_lw_input.set_value(layer["lineWidth"])
                self.sc_lc_select.set_value(layer["lineColorName"])

                self.sc_scale_input.set_value(layer["scale"])
                self.sc_offset_input.set_value(layer["offset"])
                self.sc_unit_input.set_value(layer["displayUnit"])

                self.sc_cmap_select.set_options(self._all_cmap_names())
                self.sc_cmap_select.set_value(layer["cmapName"])
                self.sc_cmap_rev_switch.set_value(bool(layer.get("cmapReverse", False)))
                self._refresh_cmap_preview(layer["cmapName"], bool(layer.get("cmapReverse", False)))
                self.sc_vmin_input.set_value(layer["vmin"])
                self.sc_vmax_input.set_value(layer["vmax"])
                self.sc_clip_switch.set_value(layer["clipOutOfRange"])
                self.sc_mask_switch.set_value(layer.get("maskBelow", False))
                self.sc_mask_thresh_input.set_value(layer.get("maskThreshold", 0.0))
                rel_on = bool(layer.get("reliefEnabled", False))
                rel_str = float(layer.get("reliefStrength", 1.2))
                rel_az = int(round(float(layer.get("reliefAzimuth", 315))))
                rel_el = int(round(float(layer.get("reliefElevation", 40))))
                rel_style = str(layer.get("reliefStyle", "wispy"))
                rel_vol = bool(layer.get("reliefVolumetric", False))
                self.sc_relief_switch.set_value(rel_on)
                self.sc_relief_style_select.set_value(rel_style if rel_style in ("wispy", "sculpted") else "wispy")
                self.sc_relief_vol_switch.set_value(rel_vol)
                self.sc_relief_strength_slider.set_value(rel_str)
                self.sc_relief_strength_lbl.set_text(f"{rel_str:.2f}")
                self.sc_relief_az_slider.set_value(rel_az)
                self.sc_relief_az_lbl.set_text(f"{rel_az}°")
                self.sc_relief_el_slider.set_value(rel_el)
                self.sc_relief_el_lbl.set_text(f"{rel_el}°")
                self.sc_relief_controls_col.set_visibility(rel_on)
                self.cpt_bounds_btn.set_enabled(layer["cmapName"] in custom_colormaps)
            else:
                self.scalar_editor_col.set_visibility(False)
                self.wind_editor_col.set_visibility(True)

                self.w_name_input.set_value(layer.get("customName", "Wind Vectors"))
                self.w_u_select.set_value(layer["uVarKey"])
                self.w_v_select.set_value(layer["vVarKey"])
                uinfo = self._get_var_info(layer["uVarKey"])
                self._render_dim_selectors(self.w_dims_col, layer, uinfo, is_scalar=False)

                self.w_style_select.set_value(layer["vectorStyle"])
                self.w_color_select.set_value(layer["colorMode"])
                self.w_spacing_slider.set_value(layer["spacing"])
                self.w_spacing_lbl.set_text(f"{layer['spacing']} px")
                self.w_scale_slider.set_value(layer["vectorScale"])
                self.w_scale_lbl.set_text(f"{layer['vectorScale']:.1f}x")
                self.w_stream_arrows_switch.set_value(bool(layer.get("streamArrows", False)))
                sp_val = float(layer.get("streamSpeed", 1.0))
                self.w_stream_speed_slider.set_value(sp_val)
                self.w_stream_speed_lbl.set_text(f"{sp_val:.1f}x")
                is_stream = layer["vectorStyle"] in ("streamlines", "static_streamlines")
                self.w_stream_arrows_switch.set_visibility(is_stream)
                self.w_stream_speed_col.set_visibility(layer["vectorStyle"] == "streamlines")
                self.w_opacity_slider.set_value(layer["opacity"])
                self.w_opacity_lbl.set_text(f"{int(round(layer['opacity'] * 100))}%")
                self.w_time_match_sel.set_value(str(layer.get("timeMatch", "auto") or "auto"))
                self.w_unit_mult_input.set_value(layer["scale"])
                self.w_unit_label_input.set_value(layer["displayUnit"])
        finally:
            self.ps.syncing_editor = False

    def render_labels_list(self):
        self.labels_list_col.clear()
        with self.labels_list_col:
            items = []
            for lbl in self.ps.map_labels:
                items.append(("all", lbl))
            for vi in range(4):
                for lbl in (self.ps.mv_views[vi].get("labels") or []):
                    items.append((str(vi), lbl))
            if not items:
                ui.label("No custom labels placed yet.").style("font-size: 11px; color: #71717a;")
                return
            for scope, lbl in items:
                tag = "[All] " if scope == "all" else f"[V{int(scope) + 1}] "
                with ui.row().classes("w-full items-center justify-between").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 4px 8px;"
                ):
                    ui.label(f"{tag}{lbl['text']} ({lbl['lat']:.2f}, {lbl['lon']:.2f})").style(
                        f"font-size: 12px; color: {lbl.get('color', '#ffffff')};"
                    )
                    async def _del_lbl(lid=lbl["id"], sc=scope):
                        if sc == "all":
                            self.ps.map_labels = [x for x in self.ps.map_labels if x["id"] != lid]
                        else:
                            vi_d = int(sc)
                            self.ps.mv_views[vi_d]["labels"] = [
                                x for x in (self.ps.mv_views[vi_d].get("labels") or []) if x["id"] != lid
                            ]
                        await self.push_map_labels()
                    ui.button(icon="close", on_click=_del_lbl).props("flat round dense size=xs color=red-4")

