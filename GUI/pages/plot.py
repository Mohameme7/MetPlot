"""WebGL2 Multi-Layer Plotter page (/plot) and its FastAPI data/export routes."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from pathlib import Path
from types import SimpleNamespace

from fastapi import Request, Response
from fastapi.responses import HTMLResponse
from nicegui import app, run as run_nc, ui

from components.navbar import global_navbar
from pages.analysis_dialogs import (
    open_cross_section_dialog,
    open_meteogram_dialog,
    open_skewt_dialog,
)
from plotting_backend import BUILTIN_COLORMAPS, parse_cpt_text
from state import (
    custom_colormaps,
    dataset_mgr,
    export_mgr,
    file_select_open,
    file_select_save,
    grid_ws_server,
    plot_app_state,
    plot_template_path,
    preset_store,
)


@app.get("/plot_canvas")
def serve_plot_canvas():
    ws_port = grid_ws_server.start()
    html = open(plot_template_path, encoding="utf-8").read()
    inject = f"<script>window.__METPLOT_WS_PORT__ = {int(ws_port)};</script>"
    html = html.replace("<head>", f"<head>\n{inject}", 1)
    return HTMLResponse(content=html)


@app.get("/api/plot/borders")
def api_plot_borders():
    bpath = Path(plot_template_path).parent / "borders_50m.json"
    if not bpath.exists():
        return Response(content='{"coasts":[],"borders":[]}', media_type="application/json")
    return Response(
        content=bpath.read_bytes(),
        media_type="application/json",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/api/plot/spaghetti")
def api_plot_spaghetti(
    var_key: str,
    iso_value: float,
    time_idx: int = 0,
    level_idx: int = 0,
    dim_indices: str = "",
    ens_dim: str = "",
    scale: float = 1.0,
    offset: float = 0.0,
):
    try:
        parsed_dims = json.loads(dim_indices) if dim_indices else None
        data = dataset_mgr.compute_spaghetti_contours(
            var_key=var_key,
            iso_value=iso_value,
            time_idx=time_idx,
            level_idx=level_idx,
            dim_indices=parsed_dims,
            ens_dim=ens_dim or None,
            scale=scale,
            offset=offset,
        )
        return Response(content=json.dumps(data), media_type="application/json")
    except Exception as exc:
        return Response(content=str(exc), status_code=400)


@app.get("/api/plot/grid")
def api_plot_grid(var_key: str, time_idx: int = 0, level_idx: int = 0, dim_indices: str = ""):
    try:
        parsed_dims = json.loads(dim_indices) if dim_indices else None
        raw_bytes, meta = dataset_mgr.get_frame(
            var_key, time_idx=time_idx, level_idx=level_idx, dim_indices=parsed_dims
        )
        return Response(
            content=raw_bytes,
            media_type="application/octet-stream",
            headers={
                "X-Grid-Meta": json.dumps(meta),
                "Cache-Control": "no-store",
            },
        )
    except Exception as exc:
        return Response(content=str(exc), status_code=400)


_pending_png_saves: dict[str, str] = {}


@app.post("/api/plot/export/frame")
async def api_plot_export_frame(request: Request, sid: str, idx: int):
    try:
        body = await request.body()
        count = export_mgr.add_frame(sid, idx, body)
        return {"ok": True, "count": count}
    except Exception as exc:
        return Response(content=str(exc), status_code=400)


@app.post("/api/plot/export/png")
async def api_plot_export_png(request: Request, tok: str):
    out_path = _pending_png_saves.pop(tok, None)
    if not out_path:
        return Response(content="Invalid or expired save token", status_code=400)
    try:
        body = await request.body()
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(body)
        return {"ok": True, "path": out_path}
    except Exception as exc:
        return Response(content=str(exc), status_code=400)




# ---------------- NEW PLOTTING PAGE ----------------
RENDER_MODES = {
    "Smooth": 0,
    "Filled Contours": 1,
    "Smooth + Contour Lines": 2,
    "Filled + Contour Lines": 3,
    "Contour Lines Only": 4,
}
RENDER_MODE_NAMES = {v: k for k, v in RENDER_MODES.items()}

PROJECTION_OPTIONS = {
    "mercator": "Web Mercator (Interactive Map)",
    "orthographic": "Orthographic (3D Spinning Globe)",
    "polar_north": "North Polar Stereographic (Arctic / Vortex)",
    "polar_south": "South Polar Stereographic (Antarctic)",
    "equirectangular": "Equirectangular (Global Flat)",
}

BASEMAP_OPTIONS = {
    "OpenStreetMap": "osm",
    "OpenTopoMap": "opentopo",
    "OSM Humanitarian": "osm_hot",
}

UNIT_PRESETS = {
    "Custom / Raw": (1.0, 0.0, ""),
    "K → °C (-273.15)": (1.0, -273.15, "°C"),
    "Pa → hPa (×0.01)": (0.01, 0.0, "hPa"),
    "m → mm (×1000)": (1000.0, 0.0, "mm"),
    "kg/m²/s → mm/h (×3600)": (3600.0, 0.0, "mm/h"),
    "m/s → kt (×1.94384)": (1.94384, 0.0, "kt"),
    "m/s → km/h (×3.6)": (3.6, 0.0, "km/h"),
    "gpm → dam (×0.1)": (0.1, 0.0, "dam"),
}

WIND_UNIT_PRESETS = {
    "m/s (×1)": (1.0, "m/s"),
    "kt (×1.94384)": (1.94384, "kt"),
    "km/h (×3.6)": (3.6, "km/h"),
}

LABEL_COLORS = {
    "White": "#ffffff",
    "Yellow": "#fde047",
    "Red": "#f87171",
    "Cyan": "#22d3ee",
    "Lime": "#4ade80",
}


@ui.page("/plot")
async def plot_page():
    global_navbar()
    page_client = ui.context.client

    def _run_js(code: str, timeout: float | None = None):
        if timeout is not None:
            return page_client.run_javascript(code, timeout=timeout)
        return page_client.run_javascript(code)

    ui.add_head_html(
        """
        <style>
          body { overflow: hidden; }
          .nicegui-content { padding: 0 !important; margin: 0 !important; }
        </style>
        <script>
          window._metplotFrameId = function(idx) {
            return idx === 0 ? 'plot-frame' : ('plot-frame-' + idx);
          };
          window._metplotCallView = function(idx, fnName, ...args) {
            return new Promise((resolve, reject) => {
              const start = Date.now();
              const fid = window._metplotFrameId(idx);
              function attempt() {
                const f = document.getElementById(fid);
                if (f && f.contentWindow && f.contentWindow.MetPlotGL) {
                  try {
                    const res = f.contentWindow.MetPlotGL[fnName](...args);
                    Promise.resolve(res).then(resolve).catch(reject);
                  } catch (e) {
                    reject(e);
                  }
                } else if (Date.now() - start > 10000) {
                  reject(new Error('Plot iframe timed out: ' + fid));
                } else {
                  setTimeout(attempt, 80);
                }
              }
              attempt();
            });
          };
          window._metplotCall = function(fnName, ...args) {
            return window._metplotCallView(0, fnName, ...args);
          };
          window._metplotCallAll = function(viewCount, fnName, ...args) {
            const jobs = [];
            for (let i = 0; i < Math.max(1, Number(viewCount || 1)); i++) {
              jobs.push(window._metplotCallView(i, fnName, ...args).catch(() => null));
            }
            return Promise.all(jobs).then(res => res[0]);
          };
          window._metplotExportMultiView = async function(viewCount, cols, saveUrl, bgHex) {
            const n = Math.max(1, Number(viewCount || 1));
            const blobs = [];
            for (let i = 0; i < n; i++) {
              const b = await window._metplotCallView(i, 'compositeFrameToBlob', true);
              blobs.push(b);
            }
            const bmps = await Promise.all(blobs.map(b => createImageBitmap(b)));
            const pw = bmps[0].width, ph = bmps[0].height;
            const c = Math.max(1, Number(cols || 1));
            const r = Math.ceil(n / c);
            const out = document.createElement('canvas');
            out.width = c * pw;
            out.height = r * ph;
            const ctx = out.getContext('2d');
            ctx.fillStyle = bgHex || '#060b16';
            ctx.fillRect(0, 0, out.width, out.height);
            for (let i = 0; i < n; i++) {
              const col = i % c, row = Math.floor(i / c);
              ctx.drawImage(bmps[i], col * pw, row * ph, pw, ph);
              bmps[i].close();
            }
            const pngBlob = await new Promise(res => out.toBlob(res, 'image/png'));
            const resp = await fetch(saveUrl, { method: 'POST', body: pngBlob });
            if (!resp.ok) throw new Error('Failed to save multi-view PNG');
            return true;
          };
          window._metplotExportMultiViewVideo = async function(viewCount, cols, bgHex, opts) {
            const n = Math.max(1, Number(viewCount || 1));
            const c = Math.max(1, Number(cols || 1));
            const r = Math.ceil(n / c);
            const subframes = Math.max(1, Math.round(opts.subframes || 1));
            for (let i = 0; i < n; i++) {
              await window._metplotCallView(i, 'setPlayback', { playing: false, smooth: subframes > 1 });
            }
            let frameNum = 0;
            const out = document.createElement('canvas');
            const ctx = out.getContext('2d');
            for (let t = opts.startIdx; t <= opts.endIdx; t++) {
              const kMax = (t < opts.endIdx) ? subframes : 1;
              for (let k = 0; k < kMax; k++) {
                const tf = t + (k / subframes);
                const loads = [];
                for (let i = 0; i < n; i++) {
                  loads.push(window._metplotCallView(i, 'loadTime', tf, false));
                }
                await Promise.all(loads);
                const blobs = [];
                for (let i = 0; i < n; i++) {
                  blobs.push(await window._metplotCallView(i, 'compositeFrameToBlob', Boolean(opts.includeHud)));
                }
                const bmps = await Promise.all(blobs.map(b => createImageBitmap(b)));
                const pw = bmps[0].width, ph = bmps[0].height;
                if (out.width !== c * pw || out.height !== r * ph) {
                  out.width = c * pw;
                  out.height = r * ph;
                }
                ctx.fillStyle = bgHex || '#060b16';
                ctx.fillRect(0, 0, out.width, out.height);
                for (let i = 0; i < n; i++) {
                  const col = i % c, row = Math.floor(i / c);
                  ctx.drawImage(bmps[i], col * pw, row * ph, pw, ph);
                  bmps[i].close();
                }
                const frameBlob = await new Promise(res => out.toBlob(res, 'image/png'));
                const resp = await fetch(
                  `/api/plot/export/frame?sid=${encodeURIComponent(opts.sessionId)}&idx=${frameNum}`,
                  { method: 'POST', body: frameBlob }
                );
                if (!resp.ok) throw new Error('Failed to upload multi-view export frame');
                frameNum++;
              }
            }
            return frameNum;
          };
          window._metplotSyncCamera = false;
          if (!window._metplotMsgBound) {
            window._metplotMsgBound = true;
            window.addEventListener('message', (e) => {
              if (!e.data) return;
              let viewIdx = 0;
              for (let i = 0; i < 4; i++) {
                const f = document.getElementById(window._metplotFrameId(i));
                if (f && f.contentWindow === e.source) { viewIdx = i; break; }
              }
              if (e.data.type === 'metplot_camera_sync') {
                if (!window._metplotSyncCamera) return;
                for (let i = 0; i < 4; i++) {
                  if (i === viewIdx) continue;
                  const f = document.getElementById(window._metplotFrameId(i));
                  if (f && f.contentWindow && f.contentWindow.MetPlotGL) {
                    try { f.contentWindow.MetPlotGL.applyCameraSync(e.data); } catch (_) {}
                  }
                }
              } else if (e.data.type === 'metplot_time_sync') {
                if (viewIdx !== 0) return;
                // Mirror View 0's master playback clock directly to Views 1..3 in lockstep
                for (let i = 1; i < 4; i++) {
                  const f = document.getElementById(window._metplotFrameId(i));
                  if (f && f.contentWindow && f.contentWindow.MetPlotGL) {
                    try { f.contentWindow.MetPlotGL.loadTime(e.data.t, false); } catch (_) {}
                  }
                }
                emitEvent('metplot_time_sync', e.data);
              } else if (e.data.type === 'metplot_label_added') {
                emitEvent('metplot_label_added', Object.assign({}, e.data, { viewIdx }));
              } else if (e.data.type === 'metplot_panel_export_png') {
                emitEvent('metplot_panel_export_png', e.data);
              } else if (e.data.type === 'metplot_panel_export_video') {
                emitEvent('metplot_panel_export_video', e.data);
              } else if (e.data.type === 'metplot_point_picked') {
                emitEvent('metplot_point_picked', e.data);
              } else if (e.data.type === 'metplot_xsec_picked') {
                emitEvent('metplot_xsec_picked', e.data);
              }
            });
          }
        </script>
        """
    )

    ps = SimpleNamespace(
        meta=None,
        loaded_files=[],    # list[str] of opened/merged file paths for .metplot project save
        layers=[],          # list[dict] ordered bottom -> top
        active_id=None,
        next_layer_num=1,
        time_float=0.0,
        num_times=1,
        playing=False,
        steps_per_sec=2.0,
        smooth_interp=True,
        syncing_slider=False,
        syncing_editor=False,
        basemap="OpenStreetMap",
        tile_overlays=[],
        loading_frame=False,
        map_labels=[],      # list[dict]
        place_label_mode=False,
        hud_title="",
        hud_subtitle="",
        hud_watermark="",
        colorbar_pos="bottom-right",
        show_title=True,
        show_colorbar=True,
        show_zoom=bool(preset_store.get_setting("show_zoom_buttons", True)),
        show_hover=bool(preset_store.get_setting("show_hover_hud", True)),
        hud_target="all",  # "all" | "0" | "1" | "2" | "3"
        vb_cfg={"enabled": True, "showLabels": True, "color": "#111111", "width": 1.4},
        blend_mode="normal",
        trajectories=[],
        traj_cfg={"u_key": "", "v_key": "", "direction": "forward", "dim_indices": {}, "cluster": False, "max_days": 5.0},
        swipe_enabled=False,
        swipe_left=None,
        swipe_right=None,
        mv_layout="1",  # "1" | "1x2" | "2x1" | "2x2"
        mv_views=[
            {"layer": "__all__", "proj": "mercator", "title": "", "subtitle": "", "watermark": "", "labels": []},
            {"layer": "__all__", "proj": "mercator", "title": "", "subtitle": "", "watermark": "", "labels": []},
            {"layer": "__all__", "proj": "mercator", "title": "", "subtitle": "", "watermark": "", "labels": []},
            {"layer": "__all__", "proj": "mercator", "title": "", "subtitle": "", "watermark": "", "labels": []},
        ],
    )

    def _all_cmap_names():
        return list(BUILTIN_COLORMAPS.keys()) + list(custom_colormaps.keys())

    def _get_cmap_stops(name: str):
        if name in custom_colormaps:
            return custom_colormaps[name]["stops"]
        return BUILTIN_COLORMAPS.get(name, BUILTIN_COLORMAPS["Turbo"])

    def _get_var_info(var_key: str):
        if not ps.meta:
            return None
        return next((v for v in ps.meta["variables"] if v["key"] == var_key), None)

    def _active_layer():
        return next((l for l in ps.layers if l["id"] == ps.active_id), None)

    def _max_times():
        if not ps.layers or not ps.meta:
            return 1
        mx = 1
        for l in ps.layers:
            vk = l.get("varKey") if l["type"] == "scalar" else l.get("uVarKey")
            vi = _get_var_info(vk)
            if vi:
                mx = max(mx, len(vi["times"]))
        return mx

    def _serialize_layer(l: dict) -> dict:
        out = dict(l)
        if l["type"] == "scalar":
            out["cmapStops"] = _get_cmap_stops(l["cmapName"])
            out["lineColor"] = [0.08, 0.08, 0.08] if l["lineColorName"] == "Dark" else [0.96, 0.96, 0.96]
        return out

    def _mv_count() -> int:
        return {"1": 1, "1x2": 2, "2x1": 2, "2x2": 4}.get(ps.mv_layout, 1)

    def _mv_cols() -> int:
        return {"1": 1, "1x2": 2, "2x1": 1, "2x2": 2}.get(ps.mv_layout, 1)

    def _specs_for_view(view_idx: int) -> tuple[list[dict], str | None]:
        vcfg = ps.mv_views[view_idx] if view_idx < len(ps.mv_views) else {"layer": "__all__"}
        chosen = vcfg.get("layer", "__all__")
        if chosen and chosen != "__all__":
            matched = [l for l in ps.layers if l["id"] == chosen]
            if matched:
                return [_serialize_layer(dict(matched[0], visible=True))], matched[0]["id"]
        return [_serialize_layer(l) for l in ps.layers], ps.active_id

    async def sync_view_to_gl(view_idx: int, fit_bounds: bool = False):
        specs, act_id = _specs_for_view(view_idx)
        res = None
        try:
            res = await _run_js(
                f"window._metplotCallView({view_idx}, 'syncLayers', {json.dumps(specs)}, {json.dumps(act_id)}, "
                f"{int(ps.num_times)}, {json.dumps(fit_bounds)})",
                timeout=20.0,
            )
        except TimeoutError:
            _run_js(
                f"window._metplotCallView({view_idx}, 'syncLayers', {json.dumps(specs)}, {json.dumps(act_id)}, "
                f"{int(ps.num_times)}, {json.dumps(fit_bounds)})"
            )
        if specs and ps.time_float > 0:
            _run_js(f"window._metplotCallView({view_idx}, 'loadTime', {float(ps.time_float)}, false)")
        return res

    async def sync_layers_to_gl(fit_bounds: bool = False):
        ps.num_times = _max_times()
        time_slider._props["max"] = max(0, ps.num_times - 1)
        time_slider.update()
        _refresh_mv_layer_dropdowns()
        n = _mv_count()
        first_meta = None
        for vi in range(n):
            m = await sync_view_to_gl(vi, fit_bounds=(fit_bounds and vi == 0))
            if vi == 0:
                first_meta = m
        return first_meta

    async def push_layer_style(layer: dict):
        if not layer:
            return
        patch = _serialize_layer(layer)
        _run_js(
            f"window._metplotCallAll({_mv_count()}, 'updateLayerStyle', {json.dumps(layer['id'])}, {json.dumps(patch)})"
        )

    async def push_playback():
        # View 0 is the master playback clock; Views 1..N follow View 0 in lockstep via metplot_time_sync
        cfg0 = {
            "playing": bool(ps.playing),
            "stepsPerSec": float(ps.steps_per_sec),
            "smooth": bool(ps.smooth_interp),
            "numTimes": int(ps.num_times),
        }
        _run_js(f"window._metplotCallView(0, 'setPlayback', {json.dumps(cfg0)})")
        cfg_slave = dict(cfg0, playing=False)
        for vi in range(1, _mv_count()):
            _run_js(f"window._metplotCallView({vi}, 'setPlayback', {json.dumps(cfg_slave)})")

    async def push_hud_config():
        for vi in range(_mv_count()):
            vcfg = ps.mv_views[vi]
            cfg = {
                "customTitle": vcfg.get("title") if vcfg.get("title") else ps.hud_title,
                "customSubtitle": vcfg.get("subtitle") if vcfg.get("subtitle") else ps.hud_subtitle,
                "watermark": vcfg.get("watermark") if vcfg.get("watermark") else ps.hud_watermark,
                "colorbarPos": ps.colorbar_pos,
                "showTitle": bool(ps.show_title),
                "showColorbar": bool(ps.show_colorbar),
                "showZoomControl": bool(ps.show_zoom),
                "showHoverHud": bool(ps.show_hover),
            }
            _run_js(f"window._metplotCallView({vi}, 'setHudConfig', {json.dumps(cfg)})")

    async def push_map_labels():
        for vi in range(_mv_count()):
            v_lbls = list(ps.map_labels) + list(ps.mv_views[vi].get("labels") or [])
            _run_js(f"window._metplotCallView({vi}, 'setMapLabels', {json.dumps(v_lbls)})")
        render_labels_list()

    async def push_global_map_settings():
        n = _mv_count()
        if ps.basemap and ps.basemap in preset_store.map_layers:
            _run_js(f"window._metplotCallAll({n}, 'setBasemapConfig', {json.dumps(preset_store.map_layers[ps.basemap])})")
        if ps.tile_overlays:
            cfgs = [preset_store.map_layers[nm] for nm in ps.tile_overlays if nm in preset_store.map_layers]
            _run_js(f"window._metplotCallAll({n}, 'setTileOverlays', {json.dumps(cfgs)})")
        _run_js(f"window._metplotCallAll({n}, 'setVectorBorders', {json.dumps(ps.vb_cfg)})")
        _run_js(f"window._metplotCallAll({n}, 'setRenderQuality', {json.dumps({'blendMode': ps.blend_mode})})")

    async def render_current_time(fit_bounds: bool = False):
        if not ps.layers or ps.loading_frame:
            return
        ps.loading_frame = True
        try:
            meta = await _run_js(
                f"window._metplotCallAll({_mv_count()}, 'loadTime', {float(ps.time_float)}, {json.dumps(fit_bounds)})",
                timeout=15.0,
            )
            if meta:
                idx_i = max(0, min(ps.num_times - 1, int(ps.time_float)))
                time_readout.set_text(f"{meta.get('timeLabel', '')}   ({idx_i + 1} / {ps.num_times})")
        except Exception as exc:
            logging.error("Frame render error: %s", exc)
        finally:
            ps.loading_frame = False

    def _on_time_sync(e):
        if not ps.playing:
            return
        data = e.args or {}
        t = float(data.get("t", 0.0))
        tlabel = data.get("timeLabel", "")
        n_times = int(data.get("numTimes", 1))
        ps.time_float = t
        ps.syncing_slider = True
        try:
            time_slider.set_value(round(t, 2))
        finally:
            ps.syncing_slider = False
        idx_disp = min(n_times, int(t) + 1)
        time_readout.set_text(f"{tlabel}   ({idx_disp} / {n_times})")

    def _on_label_added(e):
        args = e.args or {}
        lbl = args.get("label")
        vi = int(args.get("viewIdx", 0))
        if not lbl:
            return
        if ps.hud_target == "all" and _mv_count() == 1:
            ps.map_labels.append(lbl)
        elif ps.hud_target == "all":
            # In Multi-View, clicking directly on View 1 or View 2 places the label on THAT specific view!
            ps.mv_views[vi].setdefault("labels", []).append(lbl)
        else:
            t_idx = int(ps.hud_target)
            ps.mv_views[t_idx].setdefault("labels", []).append(lbl)
        # Re-push per-view labels so only the intended pane shows it
        for i in range(_mv_count()):
            v_lbls = list(ps.map_labels) + list(ps.mv_views[i].get("labels") or [])
            _run_js(f"window._metplotCallView({i}, 'setMapLabels', {json.dumps(v_lbls)})")
        render_labels_list()

    async def _on_panel_export_png(e=None):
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
            await _run_js(
                f"window._metplotCall('uploadPanelGridPng', {json.dumps(f'/api/plot/export/png?tok={tok}')})",
                timeout=30.0,
            )
            ui.notify(f"Saved panel grid PNG to: {out_path}", type="positive")
        except Exception as exc:
            _pending_png_saves.pop(tok, None)
            ui.notify(f"Export PNG failed: {exc}", type="negative")

    async def _on_panel_export_video(e=None):
        ps.playing = False
        play_btn.props("icon=play_arrow")
        await push_playback()
        n_t = max(1, int(ps.num_times))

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
                    n_frames = await _run_js(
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

    async def _on_point_picked(e):
        data = e.args or {}
        mode = data.get("mode")
        lat = float(data.get("lat", 0.0))
        lon = float(data.get("lon", 0.0))
        active = _active_layer()
        if mode == "meteogram":
            await open_meteogram_dialog(lat, lon, active, ps.meta, _pending_png_saves, _run_js)
        elif mode == "skewt":
            dims = dict(active.get("dimIndices") or {}) if active else {}
            await open_skewt_dialog(lat, lon, int(round(ps.time_float)), ps.num_times, dims, _pending_png_saves, _run_js)
        elif mode == "trajectory":
            cfg = ps.traj_cfg
            try:
                res = await run_nc.io_bound(
                    dataset_mgr.compute_air_trajectory,
                    cfg.get("u_key", ""),
                    cfg.get("v_key", ""),
                    lat,
                    lon,
                    int(round(ps.time_float)),
                    cfg.get("direction", "forward"),
                    dict(cfg.get("dim_indices") or {}),
                    6,
                    bool(cfg.get("cluster", False)),
                    float(cfg.get("max_days") or 0) or None,
                )
                ps.trajectories.append(res)
                _run_js(f"window._metplotCallAll({_mv_count()}, 'setTrajectories', {json.dumps(ps.trajectories)})")
                n_pts = sum(len(t.get("points", [])) for t in res.get("tracks", []))
                ui.notify(
                    f"Traced {cfg.get('direction', 'forward')} trajectory from ({lat:.2f}°, {lon:.2f}°) — {n_pts} pts.",
                    type="positive",
                )
            except Exception as exc:
                ui.notify(f"Trajectory failed: {exc}", type="negative")

    async def _on_xsec_picked(e):
        data = e.args or {}
        active = _active_layer()
        dims = dict(active.get("dimIndices") or {}) if active else {}
        await open_cross_section_dialog(
            float(data.get("lat1", 0.0)),
            float(data.get("lon1", 0.0)),
            float(data.get("lat2", 0.0)),
            float(data.get("lon2", 0.0)),
            int(round(ps.time_float)),
            ps.num_times,
            dims,
            ps.meta,
            _pending_png_saves,
            _run_js,
        )

    ui.on("metplot_time_sync", _on_time_sync)
    ui.on("metplot_label_added", _on_label_added)
    ui.on("metplot_panel_export_png", _on_panel_export_png)
    ui.on("metplot_panel_export_video", _on_panel_export_video)
    ui.on("metplot_point_picked", _on_point_picked)
    ui.on("metplot_xsec_picked", _on_xsec_picked)

    # ---------------- Layer Factory & Management ----------------
    def _default_dim_indices(vinfo: dict | None) -> dict[str, int]:
        if not vinfo:
            return {}
        return {ed["dim"]: 0 for ed in (vinfo.get("extra_dims") or [])}

    def _make_scalar_layer(var_key: str, mode: int = 0, opacity: float = 1.0) -> dict:
        vinfo = _get_var_info(var_key)
        lid = f"layer_{ps.next_layer_num}"
        ps.next_layer_num += 1
        return {
            "id": lid,
            "type": "scalar",
            "visible": True,
            "varKey": var_key,
            "levelIdx": 0,
            "dimIndices": _default_dim_indices(vinfo),
            "numTimes": len(vinfo["times"]) if vinfo else 1,
            "customName": vinfo["var_name"] if vinfo else var_key,
            "displayUnit": vinfo["units"] if vinfo else "",
            "scale": 1.0,
            "offset": 0.0,
            "mode": mode,
            "opacity": opacity,
            "vmin": 0.0,
            "vmax": 1.0,
            "contourLevels": 14,
            "contourStep": 0.0,
            "showContourLabels": False,
            "showHL": False,
            "lineWidth": 1.3,
            "lineColorName": "Dark",
            "clipOutOfRange": False,
            "maskBelow": False,
            "maskThreshold": 0.0,
            "cmapName": "Turbo",
        }

    def _make_wind_layer(u_key: str, v_key: str) -> dict:
        uinfo = _get_var_info(u_key)
        lid = f"wind_{ps.next_layer_num}"
        ps.next_layer_num += 1
        return {
            "id": lid,
            "type": "wind",
            "visible": True,
            "uVarKey": u_key,
            "vVarKey": v_key,
            "levelIdx": 0,
            "dimIndices": _default_dim_indices(uinfo),
            "numTimes": len(uinfo["times"]) if uinfo else 1,
            "customName": "Wind Vectors",
            "vectorStyle": "arrows",
            "spacing": 36,
            "vectorScale": 1.0,
            "colorMode": "white",
            "opacity": 0.9,
            "scale": 1.0,
            "displayUnit": "m/s",
        }

    async def _autoscale_layer_frame(layer: dict):
        if not layer or layer["type"] != "scalar":
            return
        try:
            _, fmeta = await run_nc.io_bound(
                dataset_mgr.get_frame,
                layer["varKey"],
                int(ps.time_float),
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

    async def _autoscale_layer_all(layer: dict):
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

    async def add_scalar_layer_action(var_key: str | None = None, mode: int = 0, opacity: float = 1.0, fit: bool = False):
        if not ps.meta or not ps.meta["variables"]:
            ui.notify("Load a NetCDF or GRIB file first.", type="warning")
            return
        vk = var_key or ps.meta["variables"][0]["key"]
        layer = _make_scalar_layer(vk, mode=mode, opacity=opacity)
        await _autoscale_layer_frame(layer)
        ps.layers.append(layer)
        ps.active_id = layer["id"]
        render_layer_stack()
        populate_style_editor()
        await sync_layers_to_gl(fit_bounds=fit)

    async def open_add_wind_dialog():
        if not ps.meta or not ps.meta["variables"]:
            ui.notify("Load a NetCDF or GRIB file first.", type="warning")
            return
        var_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
        keys = list(var_opts.keys())
        # Auto-guess U and V variables if present
        guess_u = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("u", "u10", "u100", "ugrd", "u_component_of_wind")), keys[0])
        guess_v = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("v", "v10", "v100", "vgrd", "v_component_of_wind")), keys[min(1, len(keys) - 1)])

        with ui.dialog() as wdlg, ui.card().style("padding: 20px; width: 400px;"):
            ui.label("Add Wind Vector Layer").style("font-size: 17px; font-weight: 700;")
            u_sel = ui.select(label="U-Component (East-West)", options=var_opts, value=guess_u).classes("w-full")
            v_sel = ui.select(label="V-Component (North-South)", options=var_opts, value=guess_v).classes("w-full")
            style_sel = ui.select(
                label="Vector Style",
                options={"arrows": "Arrows", "barbs": "Wind Barbs (kt)", "streamlines": "Animated Streamlines"},
                value="arrows",
            ).classes("w-full")

            async def _confirm_wind():
                wl = _make_wind_layer(u_sel.value, v_sel.value)
                wl["vectorStyle"] = style_sel.value
                ps.layers.append(wl)
                ps.active_id = wl["id"]
                wdlg.close()
                render_layer_stack()
                populate_style_editor()
                await sync_layers_to_gl(fit_bounds=False)
                sidebar_tabs.set_value("Style")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=wdlg.close, color="#3f3f46")
                ui.button("Add Wind Layer", on_click=_confirm_wind, color="#ef4444")
        wdlg.open()

    def _refresh_var_dropdowns():
        if not ps.meta:
            return
        var_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
        sc_var_select.set_options(var_opts)
        w_u_select.set_options(var_opts)
        w_v_select.set_options(var_opts)

    async def open_formula_dialog():
        if not ps.meta or not ps.meta["variables"]:
            ui.notify("Load a NetCDF or GRIB file first.", type="warning")
            return

        # Build concise summary of loaded variable names & their extra/time dimensions
        var_hints = []
        for v in ps.meta["variables"]:
            dims = []
            if len(v.get("times") or []) > 1:
                dims.append(f"time({len(v['times'])})")
            for ed in v.get("extra_dims") or []:
                dims.append(f"{ed['dim']}({len(ed['values'])})")
            dim_s = f" [{', '.join(dims)}]" if dims else ""
            var_hints.append(f"{v['var_name']}{dim_s}")
        uid_hints = ", ".join(sorted(preset_store.unified_ids.keys()))

        with ui.dialog() as fdlg, ui.card().style("padding: 20px; width: 580px; max-width: 95vw;"):
            ui.label("Formula Builder & Saved Presets").style("font-size: 18px; font-weight: 700;")
            ui.label(f"Loaded vars: {', '.join(var_hints)}").style(
                "font-size: 11px; color: #38bdf8; word-break: break-word;"
            )
            ui.label(f"Unified IDs available in formulas: {uid_hints}").style(
                "font-size: 11px; color: #a1a1aa; word-break: break-word;"
            )
            ui.label(
                "Functions: sqrt, log10, exp, abs, clip, where, sum(x, dim='time'), mean(x, dim='number'), "
                "std, min, max, percentile(x, 90, dim='number'), prob(x > 10, dim='number'), diff(x, dim='time'), cumsum, sel, isel"
            ).style("font-size: 10px; color: #94a3b8; margin-bottom: 6px;")

            def _preset_names():
                return list(preset_store.formulas.keys())

            with ui.row().classes("w-full gap-2 items-center"):
                f_preset_sel = ui.select(
                    label="Load Formula Preset",
                    options=_preset_names(),
                    value=None,
                ).props("dense outlined clearable").classes("flex-1")

                def _del_f_preset():
                    if not f_preset_sel.value:
                        return
                    preset_store.delete_formula(f_preset_sel.value)
                    f_preset_sel.set_options(_preset_names())
                    f_preset_sel.set_value(None)
                    ui.notify("Formula preset deleted.", type="info")

                ui.button(icon="delete", on_click=_del_f_preset, color="#3f3f46").props("dense").tooltip("Delete selected preset")

            f_name_in = ui.input(label="Derived Parameter Name", placeholder="e.g. Reflectivity_dBZ or Total_7d_Precip").props("dense outlined").classes("w-full")
            f_expr_in = ui.textarea(
                label="Formula Expression",
                placeholder="e.g. sum(tp, dim='time') * 1000  or  where(tprate > 0, 10*log10(200*(tprate*3600)**1.6 + 1e-6), nan)",
            ).props("dense outlined rows=3").classes("w-full").style("font-family: monospace;")
            f_units_in = ui.input(label="Display Units", placeholder="e.g. dBZ, mm, m/s, %").props("dense outlined").classes("w-full")
            f_desc_lbl = ui.label("").style("font-size: 11px; color: #94a3b8;")

            def _on_pick_f_preset(e):
                if e.value and e.value in preset_store.formulas:
                    item = preset_store.formulas[e.value]
                    f_name_in.set_value(e.value)
                    f_expr_in.set_value(item.get("expression", ""))
                    f_units_in.set_value(item.get("units", ""))
                    f_desc_lbl.set_text(item.get("description", ""))

            f_preset_sel.on_value_change(_on_pick_f_preset)

            def _save_f_preset():
                nm = (f_name_in.value or "").strip()
                ex = (f_expr_in.value or "").strip()
                if not nm or not ex:
                    ui.notify("Enter both a Name and Expression to save.", type="warning")
                    return
                preset_store.upsert_formula(nm, ex, f_units_in.value or "")
                f_preset_sel.set_options(_preset_names())
                f_preset_sel.set_value(nm)
                ui.notify(f"Saved formula preset '{nm}'.", type="positive")

            async def _eval_and_add():
                nm = (f_name_in.value or "").strip()
                ex = (f_expr_in.value or "").strip()
                un = (f_units_in.value or "").strip()
                if not nm or not ex:
                    ui.notify("Enter both a Name and Expression.", type="warning")
                    return
                try:
                    new_key, new_meta = await run_nc.io_bound(
                        dataset_mgr.add_formula_variable, nm, ex, un, preset_store
                    )
                    ps.meta = new_meta
                    _refresh_var_dropdowns()
                    layer = _make_scalar_layer(new_key, mode=0, opacity=1.0)
                    layer["customName"] = nm
                    layer["formulaExpr"] = ex
                    if un:
                        layer["displayUnit"] = un
                    await _autoscale_layer_frame(layer)
                    ps.layers.append(layer)
                    ps.active_id = layer["id"]
                    fdlg.close()
                    render_layer_stack()
                    populate_style_editor()
                    await sync_layers_to_gl(fit_bounds=False)
                    ui.notify(f"Computed '{nm}' and added layer!", type="positive")
                except Exception as exc:
                    ui.notify(f"Formula error: {exc}", type="negative")

            with ui.row().classes("w-full justify-between items-center mt-3"):
                ui.button("Save as Preset", icon="bookmark_add", on_click=_save_f_preset, color="#27272a").props("dense")
                with ui.row().classes("gap-2"):
                    ui.button("Cancel", on_click=fdlg.close, color="#3f3f46").props("dense")
                    ui.button("Evaluate & Add Layer", icon="functions", on_click=_eval_and_add, color="#ef4444").props("dense")
        fdlg.open()

    async def open_save_plot_preset_dialog():
        if not ps.layers:
            ui.notify("Add at least one layer before saving a plot preset.", type="warning")
            return
        with ui.dialog() as spdlg, ui.card().style("padding: 20px; width: 400px;"):
            ui.label("Save Multi-Layer Plot Preset").style("font-size: 16px; font-weight: 700;")
            ui.label(
                "Saves your current layer stack (e.g. gh contours + tp shading + wind) so you can "
                "re-apply it across any model or forecast file."
            ).style("font-size: 11px; color: #94a3b8;")
            p_name_in = ui.input(label="Preset Name", placeholder="e.g. 500hPa GH + Total Precip").props("dense outlined").classes("w-full")

            def _confirm_save():
                nm = (p_name_in.value or "").strip()
                if not nm:
                    ui.notify("Enter a preset name.", type="warning")
                    return
                saved_layers = []
                for l in ps.layers:
                    entry = dict(l)
                    entry.pop("id", None)
                    if l["type"] == "scalar":
                        vi = _get_var_info(l["varKey"])
                        entry["varSpec"] = vi["var_name"] if vi else l["varKey"]
                    else:
                        ui_v = _get_var_info(l["uVarKey"])
                        vi_v = _get_var_info(l["vVarKey"])
                        entry["uVarSpec"] = ui_v["var_name"] if ui_v else l["uVarKey"]
                        entry["vVarSpec"] = vi_v["var_name"] if vi_v else l["vVarKey"]
                    saved_layers.append(entry)
                preset_store.upsert_plot_preset(nm, saved_layers)
                plot_preset_sel.set_options(list(preset_store.plot_presets.keys()))
                plot_preset_sel.set_value(nm)
                spdlg.close()
                ui.notify(f"Saved plot preset '{nm}' ({len(saved_layers)} layers).", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=spdlg.close, color="#3f3f46").props("dense")
                ui.button("Save Preset", on_click=_confirm_save, color="#ef4444").props("dense")
        spdlg.open()

    async def apply_plot_preset_action():
        nm = plot_preset_sel.value
        if not nm or nm not in preset_store.plot_presets:
            ui.notify("Select a plot preset first.", type="warning")
            return
        if not ps.meta or not ps.meta["variables"]:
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
                wl = _make_wind_layer(u_key, v_key)
                for k in ("visible", "customName", "vectorStyle", "spacing", "vectorScale", "colorMode", "opacity", "scale", "displayUnit"):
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
                        ps.meta = new_meta
                        _refresh_var_dropdowns()
                    except Exception as exc:
                        skipped.append(f"{spec.get('customName', 'Formula')} ({exc})")
                        continue
                else:
                    var_key, resolved_dims = dataset_mgr.resolve_var_for_preset(spec.get("varSpec", ""), preset_store)
                    if not var_key:
                        skipped.append(spec.get("varSpec") or spec.get("customName") or "Layer")
                        continue

                sl = _make_scalar_layer(var_key, mode=int(spec.get("mode", 0)), opacity=float(spec.get("opacity", 0.78)))
                for k in (
                    "visible", "customName", "displayUnit", "scale", "offset", "mode", "opacity",
                    "vmin", "vmax", "contourLevels", "lineWidth", "lineColorName",
                    "clipOutOfRange", "maskBelow", "maskThreshold", "cmapName", "formulaExpr",
                ):
                    if k in spec:
                        sl[k] = spec[k]
                # Apply any user-configured per-model extra options (scale/offset/unit) for Unified IDs
                vspec = spec.get("varSpec", "")
                vi_matched = _get_var_info(var_key)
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
                if sl["cmapName"] not in _all_cmap_names():
                    sl["cmapName"] = "Turbo"
                new_layers.append(sl)

        if not new_layers:
            ui.notify(f"None of the preset layers matched loaded variables ({', '.join(skipped)}).", type="warning")
            return

        ps.layers = new_layers
        ps.active_id = ps.layers[-1]["id"]
        render_layer_stack()
        populate_style_editor()
        await sync_layers_to_gl(fit_bounds=False)
        msg = f"Applied '{nm}' ({len(new_layers)} layers)."
        if skipped:
            msg += f" Skipped: {', '.join(skipped)}"
        ui.notify(msg, type="positive" if not skipped else "warning")

    async def load_dataset_path(path_str: str, append: bool = False):
        if not path_str or not path_str.strip():
            return
        path_str = path_str.strip().strip('"')
        ps.playing = False
        play_btn.props("icon=play_arrow")
        await push_playback()
        status_label.set_text(f"Loading {Path(path_str).name} ...")
        try:
            meta = await run_nc.io_bound(dataset_mgr.load_file, path_str, append)
        except Exception as exc:
            status_label.set_text("Load failed")
            ui.notify(f"Failed to load file: {exc}", type="negative")
            return

        ps.meta = meta
        if append:
            if path_str not in ps.loaded_files:
                ps.loaded_files.append(path_str)
        else:
            ps.loaded_files = [path_str]
        file_path_input.set_value(meta["file_path"])
        status_label.set_text(f"Loaded: {meta['file_name']} ({len(meta['variables'])} vars)")

        var_opts = {v["key"]: v["label"] for v in meta["variables"]}
        sc_var_select.set_options(var_opts)
        w_u_select.set_options(var_opts)
        w_v_select.set_options(var_opts)

        if not append or not ps.layers:
            ps.layers = []
            ps.time_float = 0.0
            first_key = meta["variables"][0]["key"]
            await add_scalar_layer_action(first_key, mode=0, opacity=1.0, fit=True)
        else:
            ui.notify(f"Merged {Path(path_str).name} — add a new layer to overlay its variables!", type="positive")
            populate_style_editor()

    async def pick_data_file(append: bool = False):
        res = await file_select_open(
            file_types=("Weather Files (*.nc;*.nc4;*.grib;*.grib2;*.grb;*.grb2)", "All files (*.*)")
        )
        if res:
            fpath = res[0] if isinstance(res, (tuple, list)) else res
            await load_dataset_path(fpath, append=append)

    async def upload_cpt_native():
        layer = _active_layer()
        if not layer or layer["type"] != "scalar":
            ui.notify("Select a scalar/contour layer first.", type="warning")
            return
        res = await file_select_open(file_types=("CPT Colormap (*.cpt)", "All files (*.*)"))
        if not res:
            return
        fpath = res[0] if isinstance(res, (tuple, list)) else res
        try:
            text = Path(fpath).read_text(encoding="utf-8", errors="ignore")
            parsed = parse_cpt_text(text, name=f"CPT: {Path(fpath).stem}")
            custom_colormaps[parsed["name"]] = parsed
            sc_cmap_select.set_options(_all_cmap_names())
            layer["cmapName"] = parsed["name"]
            layer["vmin"] = round(parsed["vmin"], 4)
            layer["vmax"] = round(parsed["vmax"], 4)
            populate_style_editor()
            await push_layer_style(layer)
            ui.notify(f"Loaded {parsed['name']} (bounds: {layer['vmin']} .. {layer['vmax']})", type="positive")
        except Exception as exc:
            ui.notify(f"Invalid CPT file: {exc}", type="negative")

    # ---------------- 60 FPS GPU Animation Controls ----------------
    async def toggle_play():
        if ps.num_times <= 1 or not ps.layers:
            return
        ps.playing = not ps.playing
        play_btn.props("icon=pause" if ps.playing else "icon=play_arrow")
        await push_playback()

    async def step_frame(delta: int):
        if ps.num_times <= 1 or not ps.layers:
            return
        if ps.playing:
            ps.playing = False
            play_btn.props("icon=play_arrow")
            await push_playback()
        base = int(round(ps.time_float))
        ps.time_float = float((base + delta) % ps.num_times)
        ps.syncing_slider = True
        try:
            time_slider.set_value(ps.time_float)
        finally:
            ps.syncing_slider = False
        await render_current_time()

    # ---------------- Export Dialog ----------------
    async def open_export_dialog():
        if not ps.layers:
            ui.notify("Load a dataset first before exporting.", type="warning")
            return
        ps.playing = False
        play_btn.props("icon=play_arrow")
        await push_playback()

        n_times = ps.num_times
        drawn_box = await ui.run_javascript("window._metplotCall('getRegionBounds')", timeout=10.0)
        view_box = await ui.run_javascript("window._metplotCall('getCurrentViewBounds')", timeout=10.0)
        init_box = drawn_box or view_box or [45.0, 10.0, 20.0, 60.0]

        with ui.dialog() as exp_dlg, ui.card().style("padding: 22px; width: 450px;"):
            ui.label("Export Multi-Layer Animation (Video / GIF)").style("font-size: 18px; font-weight: 700;")
            ui.label(
                "Exports all visible layers (shading, contours, wind vectors, map labels, "
                "OSM basemap & HUD) with smooth transitions."
            ).style("font-size: 12px; color: #94a3b8; margin-bottom: 8px;")

            fmt_select = ui.select(
                label="Output Format",
                options={"mp4": "MP4 Video (.mp4)", "gif": "Animated GIF (.gif)"},
                value="mp4",
            ).classes("w-full")

            region_mode = ui.select(
                label="Region",
                options={
                    "view": "Current Map Viewport",
                    "drawn": "Drawn Box (Shift+Drag)" if drawn_box else "Drawn Box (none drawn yet)",
                    "custom": "Custom Lat/Lon Bounding Box",
                },
                value="drawn" if drawn_box else "view",
            ).classes("w-full")

            with ui.grid(columns=2).classes("w-full gap-2") as bbox_grid:
                exp_top = ui.number(label="Top Lat", value=init_box[0], format="%.3f")
                exp_bot = ui.number(label="Bottom Lat", value=init_box[1], format="%.3f")
                exp_left = ui.number(label="Left Lon", value=init_box[2], format="%.3f")
                exp_right = ui.number(label="Right Lon", value=init_box[3], format="%.3f")
            bbox_grid.bind_visibility_from(region_mode, "value", backward=lambda v: v == "custom")

            with ui.row().classes("w-full gap-2"):
                start_in = ui.number(label="Start Step", value=0, min=0, max=max(0, n_times - 1), step=1).classes("flex-1")
                end_in = ui.number(label="End Step", value=max(0, n_times - 1), min=0, max=max(0, n_times - 1), step=1).classes("flex-1")

            with ui.row().classes("w-full gap-2"):
                subframes_select = ui.select(
                    label="Smoothness (Sub-frames/step)",
                    options={
                        1: "1 (Discrete steps)",
                        3: "3 (Light smooth)",
                        6: "6 (Smooth)",
                        12: "12 (Ultra smooth)",
                    },
                    value=6 if ps.smooth_interp else 1,
                ).classes("flex-1")
                fps_in = ui.number(label="Output FPS", value=24 if ps.smooth_interp else 6, min=1, max=60, step=1).classes("w-28")

            include_hud_cb = ui.checkbox("Include Title, Timestamp & Colorbar HUD", value=True)
            exp_progress = ui.linear_progress(value=0).classes("w-full")
            exp_progress.set_visibility(False)
            exp_status = ui.label("").style("font-size: 12px; color: #cbd5e1;")

            async def run_export_action():
                s_idx = max(0, min(n_times - 1, int(start_in.value or 0)))
                e_idx = max(s_idx, min(n_times - 1, int(end_in.value or 0)))
                subf = max(1, int(subframes_select.value or 1))
                fps_val = max(1, min(60, int(fps_in.value or 24)))
                fmt = fmt_select.value

                bbox = None
                if region_mode.value == "drawn":
                    if not drawn_box:
                        ui.notify("No Shift+Drag box drawn; using current map view.", type="warning")
                    else:
                        bbox = drawn_box
                elif region_mode.value == "custom":
                    bbox = [
                        float(exp_top.value), float(exp_bot.value),
                        float(exp_left.value), float(exp_right.value),
                    ]

                out_path = await file_select_save(
                    save_filename=f"metplot_animation.{fmt}",
                    file_types=(("MP4 Video (*.mp4)",) if fmt == "mp4" else ("Animated GIF (*.gif)",)),
                )
                if not out_path:
                    return
                if not out_path.lower().endswith(f".{fmt}"):
                    out_path += f".{fmt}"

                total_frames = (e_idx - s_idx) * subf + 1
                export_go_btn.disable()
                exp_progress.set_visibility(True)
                exp_progress.set_value(0.05)
                exp_status.set_text(f"Rendering {total_frames} multi-layer frames...")

                sid = export_mgr.start(out_path, fmt=fmt, fps=fps_val)
                try:
                    opts = {
                        "sessionId": sid,
                        "startIdx": s_idx,
                        "endIdx": e_idx,
                        "includeHud": bool(include_hud_cb.value),
                        "bbox": bbox,
                        "subframes": subf,
                    }
                    timeout_sec = max(90.0, total_frames * 1.4 * _mv_count())
                    if _mv_count() > 1:
                        bg_hex = "#f8fafc" if mv_ui_state.theme == "light" else "#060b16"
                        await _run_js(
                            f"window._metplotExportMultiViewVideo({_mv_count()}, {_mv_cols()}, {json.dumps(bg_hex)}, {json.dumps(opts)})",
                            timeout=timeout_sec,
                        )
                    else:
                        await _run_js(
                            f"window._metplotCall('runExport', {json.dumps(opts)})",
                            timeout=timeout_sec,
                        )
                    exp_progress.set_value(0.85)
                    exp_status.set_text(f"Encoding {fmt.upper()} file...")
                    saved = await run_nc.io_bound(export_mgr.finish, sid)
                    exp_progress.set_value(1.0)
                    exp_status.set_text(f"Saved: {saved}")
                    ui.notify(f"Exported successfully to {saved}", type="positive")
                except Exception as exc:
                    export_mgr.abort(sid)
                    exp_status.set_text(f"Export failed: {exc}")
                    ui.notify(f"Export failed: {exc}", type="negative")
                finally:
                    export_go_btn.enable()

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=exp_dlg.close, color="#3f3f46")
                export_go_btn = ui.button("Save & Export", on_click=run_export_action, color="#ef4444")

        exp_dlg.open()

    # ---------------- Dynamic UI Builders (Layer Stack, Style Editor, Labels) ----------------
    def render_layer_stack():
        layer_stack_col.clear()
        with layer_stack_col:
            if not ps.layers:
                ui.label("No layers yet. Open a NetCDF/GRIB file to start.").style("font-size: 12px; color: #71717a;")
                return
            # Display top layer first (visual stacking order)
            for rev_i, layer in enumerate(reversed(ps.layers)):
                real_idx = len(ps.layers) - 1 - rev_i
                is_active = (layer["id"] == ps.active_id)
                border = "1px solid #ef4444" if is_active else "1px solid #27272a"
                bg = "#27272a" if is_active else "#1f1f23"

                with ui.card().style(
                    f"width: 100%; padding: 8px 10px; background: {bg}; border: {border}; cursor: pointer;"
                ):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        async def _select_layer(lid=layer["id"]):
                            ps.active_id = lid
                            render_layer_stack()
                            populate_style_editor()
                            _run_js(f"window._metplotCall('setActiveLayer', {json.dumps(lid)})")

                        with ui.column().style("gap: 1px; flex: 1; min-width: 0;").on("click", _select_layer):
                            badge = "WIND" if layer["type"] == "wind" else ("CONTOUR" if layer["mode"] == 4 else "SCALAR")
                            title = layer.get("customName") or layer.get("varKey", "Layer")
                            unit_s = layer.get("displayUnit", "")
                            sub = f"{badge} • {int(round(layer['opacity'] * 100))}%"
                            if unit_s:
                                sub += f" • {unit_s}"
                            ui.label(title).style("font-size: 13px; font-weight: 600; color: #f4f4f5; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;")
                            ui.label(sub).style("font-size: 10px; color: #94a3b8;")

                        with ui.row().style("gap: 2px; flex-wrap: nowrap;"):
                            async def _toggle_vis(l=layer):
                                l["visible"] = not l["visible"]
                                render_layer_stack()
                                await sync_layers_to_gl(fit_bounds=False)

                            async def _move(idx=real_idx, delta=1):
                                target = idx + delta
                                if 0 <= target < len(ps.layers):
                                    ps.layers[idx], ps.layers[target] = ps.layers[target], ps.layers[idx]
                                    render_layer_stack()
                                    await sync_layers_to_gl(fit_bounds=False)

                            async def _remove(lid=layer["id"]):
                                ps.layers = [x for x in ps.layers if x["id"] != lid]
                                if ps.active_id == lid:
                                    ps.active_id = ps.layers[-1]["id"] if ps.layers else None
                                render_layer_stack()
                                populate_style_editor()
                                await sync_layers_to_gl(fit_bounds=False)

                            ui.button(
                                icon="visibility" if layer["visible"] else "visibility_off",
                                on_click=_toggle_vis,
                            ).props("flat round dense size=sm color=grey-4")
                            ui.button(icon="arrow_upward", on_click=lambda idx=real_idx: _move(idx, 1)).props("flat round dense size=sm color=grey-4")
                            ui.button(icon="arrow_downward", on_click=lambda idx=real_idx: _move(idx, -1)).props("flat round dense size=sm color=grey-4")
                            ui.button(icon="delete", on_click=_remove).props("flat round dense size=sm color=red-4")

    def _render_dim_selectors(container, layer: dict, vinfo: dict | None, is_scalar: bool):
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
                    if ps.syncing_editor or e.value is None:
                        return
                    l = _active_layer()
                    if not l:
                        return
                    l.setdefault("dimIndices", {})[dn] = int(e.value)
                    if pos == 0:
                        l["levelIdx"] = int(e.value)
                    if scalar:
                        await _autoscale_layer_frame(l)
                        ps.syncing_editor = True
                        try:
                            sc_vmin_input.set_value(l["vmin"])
                            sc_vmax_input.set_value(l["vmax"])
                        finally:
                            ps.syncing_editor = False
                    await sync_layers_to_gl(fit_bounds=False)

                ui.select(
                    label=f"Dim: {d_name}",
                    options=opts,
                    value=cur,
                    on_change=_on_dim_change,
                ).props("dense outlined").classes("w-full")

    def populate_style_editor():
        layer = _active_layer()
        ps.syncing_editor = True
        try:
            if not layer:
                style_header.set_text("No active layer selected")
                scalar_editor_col.set_visibility(False)
                wind_editor_col.set_visibility(False)
                return

            style_header.set_text(f"Editing: {layer.get('customName', layer['id'])}")
            if layer["type"] == "scalar":
                scalar_editor_col.set_visibility(True)
                wind_editor_col.set_visibility(False)

                sc_name_input.set_value(layer.get("customName", ""))
                sc_var_select.set_value(layer["varKey"])
                vinfo = _get_var_info(layer["varKey"])
                _render_dim_selectors(sc_dims_col, layer, vinfo, is_scalar=True)

                sc_mode_select.set_value(RENDER_MODE_NAMES.get(layer["mode"], "Smooth"))
                sc_opacity_slider.set_value(layer["opacity"])
                sc_opacity_lbl.set_text(f"{int(round(layer['opacity'] * 100))}%")
                sc_contour_slider.set_value(layer["contourLevels"])
                sc_contour_lbl.set_text(str(layer["contourLevels"]))
                sc_cstep_input.set_value(layer.get("contourStep", 0.0))
                sc_clbl_switch.set_value(bool(layer.get("showContourLabels", False)))
                sc_hl_switch.set_value(bool(layer.get("showHL", False)))
                sc_lw_input.set_value(layer["lineWidth"])
                sc_lc_select.set_value(layer["lineColorName"])

                sc_scale_input.set_value(layer["scale"])
                sc_offset_input.set_value(layer["offset"])
                sc_unit_input.set_value(layer["displayUnit"])

                sc_cmap_select.set_options(_all_cmap_names())
                sc_cmap_select.set_value(layer["cmapName"])
                sc_vmin_input.set_value(layer["vmin"])
                sc_vmax_input.set_value(layer["vmax"])
                sc_clip_switch.set_value(layer["clipOutOfRange"])
                sc_mask_switch.set_value(layer.get("maskBelow", False))
                sc_mask_thresh_input.set_value(layer.get("maskThreshold", 0.0))
                cpt_bounds_btn.set_enabled(layer["cmapName"] in custom_colormaps)
            else:
                scalar_editor_col.set_visibility(False)
                wind_editor_col.set_visibility(True)

                w_name_input.set_value(layer.get("customName", "Wind Vectors"))
                w_u_select.set_value(layer["uVarKey"])
                w_v_select.set_value(layer["vVarKey"])
                uinfo = _get_var_info(layer["uVarKey"])
                _render_dim_selectors(w_dims_col, layer, uinfo, is_scalar=False)

                w_style_select.set_value(layer["vectorStyle"])
                w_color_select.set_value(layer["colorMode"])
                w_spacing_slider.set_value(layer["spacing"])
                w_spacing_lbl.set_text(f"{layer['spacing']} px")
                w_scale_slider.set_value(layer["vectorScale"])
                w_scale_lbl.set_text(f"{layer['vectorScale']:.1f}x")
                w_opacity_slider.set_value(layer["opacity"])
                w_opacity_lbl.set_text(f"{int(round(layer['opacity'] * 100))}%")
                w_unit_mult_input.set_value(layer["scale"])
                w_unit_label_input.set_value(layer["displayUnit"])
        finally:
            ps.syncing_editor = False

    def render_labels_list():
        labels_list_col.clear()
        with labels_list_col:
            items = []
            for lbl in ps.map_labels:
                items.append(("all", lbl))
            for vi in range(4):
                for lbl in (ps.mv_views[vi].get("labels") or []):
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
                            ps.map_labels = [x for x in ps.map_labels if x["id"] != lid]
                        else:
                            vi_d = int(sc)
                            ps.mv_views[vi_d]["labels"] = [
                                x for x in (ps.mv_views[vi_d].get("labels") or []) if x["id"] != lid
                            ]
                        await push_map_labels()
                    ui.button(icon="close", on_click=_del_lbl).props("flat round dense size=xs color=red-4")

    # ---------------- Flexible Panel / Postage-Stamp Grid Dialog ----------------
    async def open_panel_grid_dialog():
        if not ps.layers or not ps.meta:
            ui.notify("Load a dataset and add at least one layer first.", type="warning")
            return
        ps.playing = False
        play_btn.props("icon=play_arrow")
        await push_playback()

        active = _active_layer() or ps.layers[0]
        vk = active.get("varKey") if active["type"] == "scalar" else active.get("uVarKey")
        vinfo = _get_var_info(vk) or {}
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
                cur_t = max(0, min(n_times - 1, int(round(ps.time_float))))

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
                    _run_js(f"window._metplotCall('setProjection', {json.dumps({'mode': pg_proj_sel.value, 'reset': True})})")
                opts = {
                    "cols": grid_cols,
                    "minPanelWidth": int(minw_sel.value or 340),
                    "fitAll": bool(fit_all_sw.value),
                    "gridTitle": grid_title,
                    "baseTitle": base_title,
                    "dimName": dn or "",
                    "liveTime": (m == "dim"),
                    "anchorTimeIdx": int(t_start.value or 0) if m in ("time", "dim_time") else cur_t,
                    "timesList": times_list,
                }
                _run_js(f"window._metplotCall('renderPanelGrid', {json.dumps(specs)}, {json.dumps(opts)})")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=pgdlg.close, color="#3f3f46").props("dense")
                ui.button("Render Panel Grid", icon="grid_view", on_click=_launch_grid, color="#ef4444").props("dense")
        pgdlg.open()

    async def save_project_action():
        out_path = await file_select_save(
            save_filename="template.metplot",
            file_types=("MetPlot Template (*.metplot)", "All files (*.*)"),
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".metplot"):
            out_path += ".metplot"
        try:
            view_box = await _run_js("window._metplotCall('getCurrentViewBounds')", timeout=5.0)
        except Exception:
            view_box = None

        # File-independent layer specs (annotated with varName so they apply to ANY loaded dataset!)
        saved_layers = []
        for l in ps.layers:
            lc = dict(l)
            if lc.get("type") == "scalar":
                vi = _get_var_info(lc.get("varKey", ""))
                if vi:
                    lc["varName"] = vi.get("var_name", "")
            elif lc.get("type") == "wind":
                viu = _get_var_info(lc.get("uVarKey", ""))
                viv = _get_var_info(lc.get("vVarKey", ""))
                if viu:
                    lc["uVarName"] = viu.get("var_name", "")
                if viv:
                    lc["vVarName"] = viv.get("var_name", "")
            saved_layers.append(lc)

        proj = {
            "version": 2,
            "layers": saved_layers,
            "active_id": ps.active_id,
            "basemap": ps.basemap,
            "tile_overlays": ps.tile_overlays,
            "vb_cfg": ps.vb_cfg,
            "blend_mode": ps.blend_mode,
            "mv_layout": ps.mv_layout,
            "mv_views": ps.mv_views,
            "theme": mv_ui_state.theme,
            "clean_mode": mv_ui_state.clean_mode,
            "sync_camera": getattr(mv_ui_state, "sync_camera", False),
            "hud": {
                "title": ps.hud_title,
                "subtitle": ps.hud_subtitle,
                "watermark": ps.hud_watermark,
                "colorbar_pos": ps.colorbar_pos,
                "show_title": ps.show_title,
                "show_colorbar": ps.show_colorbar,
                "show_zoom": ps.show_zoom,
                "show_hover": ps.show_hover,
            },
            "map_labels": ps.map_labels,
            "view_box": view_box,
        }
        Path(out_path).write_text(json.dumps(proj, indent=2), encoding="utf-8")
        ui.notify(f"Saved file-independent template: {Path(out_path).name}", type="positive")

    async def open_project_action():
        res = await file_select_open(file_types=("MetPlot Template (*.metplot)", "All files (*.*)"))
        if not res:
            return
        fpath = res[0] if isinstance(res, (tuple, list)) else res
        try:
            proj = json.loads(Path(fpath).read_text(encoding="utf-8"))
        except Exception as exc:
            ui.notify(f"Invalid .metplot template: {exc}", type="negative")
            return

        # File-independent: match saved layers to whatever dataset is currently loaded
        restored_layers = []
        skipped = []
        if ps.meta:
            for l in (proj.get("layers") or []):
                lc = dict(l)
                if lc.get("formulaExpr"):
                    try:
                        vk, new_meta = await run_nc.io_bound(
                            dataset_mgr.add_formula_variable,
                            lc.get("customName") or "formula",
                            lc["formulaExpr"],
                            lc.get("displayUnit", ""),
                            preset_store,
                        )
                        ps.meta = new_meta
                        _refresh_var_dropdowns()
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
            ps.layers = restored_layers
            ps.active_id = proj.get("active_id") or restored_layers[-1]["id"]
            ps.next_layer_num = max(ps.next_layer_num, len(restored_layers) + 2)

        # Restore global map & HUD settings
        if proj.get("basemap"):
            ps.basemap = proj["basemap"]
        if proj.get("tile_overlays") is not None:
            ps.tile_overlays = list(proj["tile_overlays"])
        if isinstance(proj.get("vb_cfg"), dict):
            ps.vb_cfg = dict(proj["vb_cfg"])
            vb_sw.set_value(bool(ps.vb_cfg.get("enabled", True)))
            vb_lbl_sw.set_value(bool(ps.vb_cfg.get("showLabels", True)))
            vb_col_sel.set_value(ps.vb_cfg.get("color", "#111111"))
            vb_w_sel.set_value(float(ps.vb_cfg.get("width", 1.4)))
        if proj.get("blend_mode"):
            ps.blend_mode = proj["blend_mode"]
            blend_mode_sel.set_value(ps.blend_mode)

        ps.map_labels = list(proj.get("map_labels") or [])
        hud = proj.get("hud") or {}
        ps.hud_title = hud.get("title", "")
        ps.hud_subtitle = hud.get("subtitle", "")
        ps.hud_watermark = hud.get("watermark", "")
        ps.colorbar_pos = hud.get("colorbar_pos", "bottom-right")
        ps.show_title = bool(hud.get("show_title", True))
        ps.show_colorbar = bool(hud.get("show_colorbar", True))
        if "show_zoom" in hud:
            ps.show_zoom = bool(hud["show_zoom"])
            show_zoom_sw.set_value(ps.show_zoom)
        if "show_hover" in hud:
            ps.show_hover = bool(hud["show_hover"])
            show_hover_sw.set_value(ps.show_hover)
        cb_pos_sel.set_value(ps.colorbar_pos)
        show_title_sw.set_value(ps.show_title)
        show_cb_sw.set_value(ps.show_colorbar)

        # Restore Multi-View layout, per-view configs, theme, clean mode, and sync camera
        if isinstance(proj.get("mv_views"), list):
            for i in range(min(4, len(proj["mv_views"]))):
                v_in = proj["mv_views"][i] or {}
                ps.mv_views[i] = {
                    "layer": v_in.get("layer", "__all__"),
                    "proj": v_in.get("proj", "mercator"),
                    "title": v_in.get("title", ""),
                    "subtitle": v_in.get("subtitle", ""),
                    "watermark": v_in.get("watermark", ""),
                    "labels": list(v_in.get("labels") or []),
                }

        mv_ui_state.theme = proj.get("theme", "dark")
        theme_sel.set_value(mv_ui_state.theme)
        bg = "#f8fafc" if mv_ui_state.theme == "light" else "#060b16"
        views_grid.style(replace=f"background: {bg};")

        mv_ui_state.clean_mode = bool(proj.get("clean_mode", False))
        clean_sw.set_value(mv_ui_state.clean_mode)
        mv_ui_state.sync_camera = bool(proj.get("sync_camera", False))
        sync_cam_sw.set_value(mv_ui_state.sync_camera)
        _run_js(f"window._metplotSyncCamera = {'true' if mv_ui_state.sync_camera else 'false'};")

        ps.mv_layout = proj.get("mv_layout", "1")
        layout_sel.set_value(ps.mv_layout)
        clean_sw.set_visibility(ps.mv_layout != "1")
        sync_cam_sw.set_visibility(ps.mv_layout != "1")
        _rebuild_extra_views()
        await asyncio.sleep(0.25)

        render_layer_stack()
        populate_style_editor()
        await sync_layers_to_gl(fit_bounds=False)
        for vi in range(_mv_count()):
            pr = ps.mv_views[vi].get("proj", "mercator")
            if pr != "mercator":
                _run_js(f"window._metplotCallView({vi}, 'setProjection', {json.dumps({'mode': pr, 'reset': True})})")
        await push_global_map_settings()
        _run_js(f"window._metplotCallAll({_mv_count()}, 'setCanvasTheme', {json.dumps(mv_ui_state.theme)})")
        await push_hud_config()
        await push_map_labels()
        if proj.get("view_box"):
            _run_js(f"window._metplotCall('setViewBounds', {json.dumps(proj['view_box'])})")
        msg = f"Applied template {Path(fpath).name}"
        if skipped:
            msg += f" (unmatched on current file: {', '.join(skipped)})"
        ui.notify(msg, type="positive" if not skipped else "warning")

    # ---------------- Page Layout ----------------
    with ui.row().style(
        "margin-top: 74px; width: 100vw; height: calc(100vh - 74px); "
        "flex-wrap: nowrap; gap: 0; overflow: hidden;"
    ):
        # Left Sidebar (collapsible 360px -> full-screen canvas!)
        sidebar_col = ui.column().style(
            "width: 360px; min-width: 360px; height: 100%; overflow: hidden; "
            "background-color: #18181b; border-right: 1px solid #27272a; padding: 12px; gap: 8px;"
        )
        with sidebar_col:
            # Top File Bar
            with ui.row().classes("w-full gap-1"):
                ui.button("Open", on_click=lambda: pick_data_file(False), color="#ef4444").props("dense").classes("flex-1")
                ui.button("+ Merge", on_click=lambda: pick_data_file(True), color="#27272a").props("dense").classes("flex-1")
                ui.button(icon="folder_open", on_click=open_project_action, color="#27272a").props("dense").tooltip("Open .metplot Project")
                ui.button(icon="save", on_click=save_project_action, color="#27272a").props("dense").tooltip("Save .metplot Project")
                ui.button(icon="grid_view", on_click=open_panel_grid_dialog, color="#3f3f46").props("dense").tooltip("Panel / Ensemble Grid")
                ui.button(icon="movie", on_click=open_export_dialog, color="#3f3f46").props("dense").tooltip("Export MP4 / GIF")

            with ui.row().classes("w-full gap-1 items-center"):
                file_path_input = ui.input(placeholder="Paste .nc / .grib path...").props("dense outlined").classes("flex-1")
                ui.button("Load", on_click=lambda: load_dataset_path(file_path_input.value, False), color="#27272a").props("dense")

            # Analysis Tool Strip (Click-on-Map Meteogram, Skew-T + Hodograph/STP/SHIP, Cross-Section)
            def _pick_analysis(mode: str):
                if not ps.meta or not ps.meta.get("variables"):
                    ui.notify("Load a NetCDF or GRIB file first.", type="warning")
                    return
                _run_js(f"window._metplotCallAll({_mv_count()}, 'setAnalysisPickMode', {json.dumps(mode)})")
                msg = {
                    "meteogram": "Click any point on the map for Meteogram / Ensemble Plume.",
                    "skewt": "Click any point on the map for Skew-T + Hodograph + STP/SHIP.",
                    "xsec": "Click Point A, then Point B on the map for Vertical Cross-Section.",
                }.get(mode, "")
                if msg:
                    ui.notify(msg, type="info")

            async def open_trajectory_dialog():
                if not ps.meta or not ps.meta.get("variables"):
                    ui.notify("Load a dataset with U and V wind components first.", type="warning")
                    return
                v_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
                keys = list(v_opts.keys())
                # Auto-detect U and V wind keys
                auto_u = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("u", "u10", "u100", "ugrd", "u_10m")), keys[0])
                auto_v = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("v", "v10", "v100", "vgrd", "v_10m")), keys[min(1, len(keys) - 1)])

                with ui.dialog() as tdlg, ui.card().style("min-width: 440px; max-width: 520px; padding: 18px;"):
                    ui.label("Air Parcel Trajectory Follower (RK4)").style("font-size: 16px; font-weight: 700;")
                    ui.label(
                        "Trace where an airmass travels (Forward) or came from (Backward) using 4th-order Runge-Kutta wind advection."
                    ).style("font-size: 11px; color: #94a3b8; margin-bottom: 4px;")

                    dir_sel = ui.select(
                        label="Direction",
                        options={
                            "forward": "Forward (Where airmass goes →)",
                            "backward": "Backward (Where airmass came from ←)",
                            "both": "Both Forward & Backward (← →)",
                        },
                        value=ps.traj_cfg.get("direction", "forward"),
                    ).props("dense outlined").classes("w-full")

                    with ui.row().classes("w-full gap-2"):
                        tu_sel = ui.select(label="U-Wind", options=v_opts, value=ps.traj_cfg.get("u_key") if ps.traj_cfg.get("u_key") in v_opts else auto_u).props("dense outlined").classes("flex-1")
                        tv_sel = ui.select(label="V-Wind", options=v_opts, value=ps.traj_cfg.get("v_key") if ps.traj_cfg.get("v_key") in v_opts else auto_v).props("dense outlined").classes("flex-1")

                    lvl_box = ui.column().classes("w-full gap-1")
                    lvl_state = {"dim": None, "idx": 0}

                    def _refresh_lvl():
                        lvl_box.clear()
                        vi = _get_var_info(tu_sel.value)
                        if vi and vi.get("extra_dims"):
                            ed = vi["extra_dims"][0]
                            lvl_state["dim"] = ed["dim"]
                            opts = {i: f"{val} {ed.get('units', '')}".strip() for i, val in enumerate(ed["values"])}
                            with lvl_box:
                                ui.select(
                                    label=f"Level / {ed['dim']}",
                                    options=opts,
                                    value=0,
                                    on_change=lambda e: lvl_state.__setitem__("idx", int(e.value or 0)),
                                ).props("dense outlined").classes("w-full")
                        else:
                            lvl_state["dim"] = None

                    tu_sel.on_value_change(lambda _: _refresh_lvl())
                    _refresh_lvl()

                    with ui.row().classes("w-full gap-2 items-center mt-1"):
                        max_days_in = ui.number(
                            label="Max Days (0 = full file)",
                            value=float(ps.traj_cfg.get("max_days", 5.0)),
                            min=0,
                            max=60,
                            step=1,
                        ).props("dense outlined").classes("flex-1")
                        clust_sw = ui.switch("5-Parcel Cluster (±0.6°)", value=bool(ps.traj_cfg.get("cluster", False))).props("dense")

                    def _start_traj_pick():
                        ps.traj_cfg = {
                            "u_key": tu_sel.value,
                            "v_key": tv_sel.value,
                            "direction": dir_sel.value or "forward",
                            "dim_indices": ({lvl_state["dim"]: lvl_state["idx"]} if lvl_state["dim"] else {}),
                            "cluster": bool(clust_sw.value),
                            "max_days": float(max_days_in.value or 0.0),
                        }
                        tdlg.close()
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setAnalysisPickMode', 'trajectory')")
                        ui.notify("Click anywhere on the map to launch the air parcel trajectory!", type="info")

                    def _clear_trajs():
                        ps.trajectories = []
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setTrajectories', [])")
                        tdlg.close()
                        ui.notify("Cleared all trajectories.", type="info")

                    with ui.row().classes("w-full justify-between items-center mt-3"):
                        ui.button("Clear All", on_click=_clear_trajs, color="#3f3f46").props("dense")
                        with ui.row().classes("gap-2"):
                            ui.button("Cancel", on_click=tdlg.close, color="#27272a").props("dense")
                            ui.button("Click Map to Trace", icon="near_me", on_click=_start_traj_pick, color="#ef4444").props("dense")
                tdlg.open()

            with ui.row().classes("w-full gap-1"):
                ui.button("Meteogram", icon="show_chart", on_click=lambda: _pick_analysis("meteogram"), color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Click map for Point Time Series / Ensemble Plume")
                ui.button("Skew-T", icon="thermostat", on_click=lambda: _pick_analysis("skewt"), color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Click map for Skew-T Log-P, Hodograph & STP/SHIP/SCP/EHI")
                ui.button("Cross-Sec", icon="timeline", on_click=lambda: _pick_analysis("xsec"), color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Click A → B on map for Vertical Cross-Section")
                ui.button("Traj", icon="near_me", on_click=open_trajectory_dialog, color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Forward / Backward Air Parcel Trajectory Follower (RK4)")

            status_label = ui.label("No file loaded").style("font-size: 11px; color: #94a3b8;")

            # Sidebar Tabs
            with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as sidebar_tabs:
                tab_layers = ui.tab("Layers")
                tab_style = ui.tab("Style")
                tab_labels = ui.tab("Map & Labels")

            with ui.tab_panels(sidebar_tabs, value=tab_layers).style(
                "flex: 1; width: 100%; overflow-y: auto; background: transparent;"
            ):
                # -------- TAB 1: MULTI-LAYER STACK --------
                with ui.tab_panel(tab_layers).style("padding: 8px 2px;"):
                    with ui.row().classes("w-full gap-1 mb-1"):
                        ui.button(
                            "+ Scalar",
                            on_click=lambda: add_scalar_layer_action(mode=4 if ps.layers else 0, opacity=1.0),
                            color="#27272a",
                        ).props("dense").classes("flex-1")
                        ui.button(
                            "+ Wind",
                            on_click=open_add_wind_dialog,
                            color="#27272a",
                        ).props("dense").classes("flex-1")
                        ui.button(
                            "+ Formula",
                            icon="functions",
                            on_click=open_formula_dialog,
                            color="#3f3f46",
                        ).props("dense").classes("flex-1")

                    async def open_diff_dialog():
                        if not ps.meta or not ps.meta.get("variables"):
                            ui.notify("Load (or + Merge) two models/variables first.", type="warning")
                            return
                        v_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
                        keys = list(v_opts.keys())
                        with ui.dialog() as ddlg, ui.card().style("min-width: 440px; max-width: 540px; padding: 18px;"):
                            ui.label("Model / Run Difference (A − B)").style("font-size: 16px; font-weight: 700;")
                            ui.label(
                                "Auto-regrids B onto A's lat/lon grid (even across different models/resolutions) and plots A − B."
                            ).style("font-size: 11px; color: #94a3b8;")
                            va_sel = ui.select(label="Variable A (Target Grid)", options=v_opts, value=keys[0]).props("dense outlined").classes("w-full")
                            vb_sel = ui.select(label="Variable B (Subtracted)", options=v_opts, value=keys[min(1, len(keys) - 1)]).props("dense outlined").classes("w-full")
                            name_in = ui.input(label="Layer Name (optional)", placeholder="e.g. GFS − ECMWF 500hPa").props("dense outlined").classes("w-full")

                            async def _run_diff():
                                if not va_sel.value or not vb_sel.value:
                                    return
                                try:
                                    vk, new_meta = await run_nc.io_bound(
                                        dataset_mgr.add_diff_variable,
                                        va_sel.value,
                                        vb_sel.value,
                                        None,
                                        None,
                                        (name_in.value or "").strip() or None,
                                    )
                                except Exception as exc:
                                    ui.notify(f"Diff failed: {exc}", type="negative")
                                    return
                                ps.meta = new_meta
                                _refresh_var_dropdowns()
                                ddlg.close()
                                await add_scalar_layer_action(var_key=vk, mode=0, opacity=1.0, fit=False)
                                # Auto-apply diverging RdBu_r colormap centered symmetrically around 0
                                lyr = _active_layer()
                                if lyr and lyr.get("type") == "scalar":
                                    if "RdBu_r" in _all_cmap_names():
                                        lyr["cmapName"] = "RdBu_r"
                                    lim = max(abs(float(lyr.get("vmin", -1))), abs(float(lyr.get("vmax", 1))), 1e-4)
                                    lyr["vmin"] = round(-lim, 4)
                                    lyr["vmax"] = round(lim, 4)
                                    if (name_in.value or "").strip():
                                        lyr["customName"] = name_in.value.strip()
                                    populate_style_editor()
                                    await push_layer_style(lyr)
                                ui.notify("Added auto-regridded Model Diff (A − B) layer!", type="positive")

                            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                                ui.button("Cancel", on_click=ddlg.close, color="#3f3f46").props("dense")
                                ui.button("Compute A − B", icon="difference", on_click=_run_diff, color="#ef4444").props("dense")
                        ddlg.open()

                    async def open_ensemble_dialog():
                        if not ps.meta or not ps.meta.get("variables"):
                            ui.notify("Load an ensemble dataset first.", type="warning")
                            return
                        v_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
                        active = _active_layer()
                        default_vk = (active.get("varKey") if active and active.get("type") == "scalar" else None) or list(v_opts.keys())[0]

                        with ui.dialog() as edlg, ui.card().style("min-width: 470px; max-width: 560px; padding: 18px;"):
                            ui.label("Ensemble Statistics, Probability & Spaghetti").style("font-size: 16px; font-weight: 700;")
                            ev_sel = ui.select(label="Ensemble Variable", options=v_opts, value=default_vk).props("dense outlined").classes("w-full")

                            with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as etabs:
                                et_stat = ui.tab("Mean / Spread / Prob %")
                                et_spag = ui.tab("Spaghetti Contours")

                            with ui.tab_panels(etabs, value=et_stat).classes("w-full"):
                                with ui.tab_panel(et_stat).style("padding: 8px 0;"):
                                    stat_sel = ui.select(
                                        label="Statistic",
                                        options={
                                            "mean": "Ensemble Mean",
                                            "std": "Ensemble Spread (Std Dev σ)",
                                            "prob": "Exceedance Probability (%)",
                                            "min": "Ensemble Min",
                                            "max": "Ensemble Max",
                                        },
                                        value="mean",
                                    ).props("dense outlined").classes("w-full mb-2")
                                    with ui.row().classes("w-full gap-2 items-center") as prob_row:
                                        op_sel = ui.select(label="Condition", options={">": ">", ">=": "≥", "<": "<", "<=": "≤"}, value=">").props("dense outlined").style("width: 96px;")
                                        thr_in = ui.number(label="Threshold (scaled unit)", value=0.0, format="%.3f").props("dense outlined").classes("flex-1")
                                    prob_row.set_visibility(False)
                                    stat_sel.on_value_change(lambda e: prob_row.set_visibility(e.value == "prob"))
                                    ename_in = ui.input(label="Layer Name (optional)").props("dense outlined").classes("w-full mt-1")

                                    async def _run_ens_stat():
                                        cur = _active_layer()
                                        sc = float(cur.get("scale", 1.0)) if (cur and cur.get("varKey") == ev_sel.value) else 1.0
                                        off = float(cur.get("offset", 0.0)) if (cur and cur.get("varKey") == ev_sel.value) else 0.0
                                        try:
                                            vk, new_meta = await run_nc.io_bound(
                                                dataset_mgr.add_ensemble_stat_variable,
                                                ev_sel.value,
                                                stat_sel.value,
                                                None,
                                                float(thr_in.value or 0.0),
                                                op_sel.value or ">",
                                                sc,
                                                off,
                                                (ename_in.value or "").strip() or None,
                                            )
                                        except Exception as exc:
                                            ui.notify(f"Ensemble stat failed: {exc}", type="negative")
                                            return
                                        ps.meta = new_meta
                                        _refresh_var_dropdowns()
                                        edlg.close()
                                        await add_scalar_layer_action(var_key=vk, mode=0, opacity=1.0, fit=False)
                                        if stat_sel.value == "prob":
                                            lyr = _active_layer()
                                            if lyr:
                                                lyr["vmin"], lyr["vmax"] = 0.0, 100.0
                                                lyr["displayUnit"] = "%"
                                                populate_style_editor()
                                                await push_layer_style(lyr)
                                        ui.notify("Added Ensemble statistic layer!", type="positive")

                                    ui.button("Add Ensemble Layer", icon="layers", on_click=_run_ens_stat, color="#ef4444").props("dense").classes("w-full mt-3")

                                with ui.tab_panel(et_spag).style("padding: 8px 0;"):
                                    ui.label(
                                        "Draws one iso-contour per ensemble member (color-coded) + a bold Ensemble Mean contour on top across all projections."
                                    ).style("font-size: 11px; color: #94a3b8; margin-bottom: 6px;")
                                    iso_in = ui.number(label="Iso-Contour Value (e.g. 5520 gpm or 1000 hPa)", value=5520.0, format="%.2f").props("dense outlined").classes("w-full")

                                    async def _apply_spaghetti():
                                        cur = _active_layer()
                                        sc = float(cur.get("scale", 1.0)) if (cur and cur.get("varKey") == ev_sel.value) else 1.0
                                        off = float(cur.get("offset", 0.0)) if (cur and cur.get("varKey") == ev_sel.value) else 0.0
                                        didx = dict(cur.get("dimIndices") or {}) if (cur and cur.get("varKey") == ev_sel.value) else {}
                                        cfg = {
                                            "enabled": True,
                                            "varKey": ev_sel.value,
                                            "isoValue": float(iso_in.value or 0.0),
                                            "dimIndices": didx,
                                            "scale": sc,
                                            "offset": off,
                                        }
                                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setSpaghettiConfig', {json.dumps(cfg)})")
                                        edlg.close()
                                        ui.notify(f"Spaghetti overlay enabled @ {cfg['isoValue']:g}", type="positive")

                                    def _clear_spaghetti():
                                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setSpaghettiConfig', {json.dumps({'enabled': False})})")
                                        edlg.close()
                                        ui.notify("Spaghetti overlay cleared.", type="info")

                                    with ui.row().classes("w-full gap-2 mt-3"):
                                        ui.button("Clear Spaghetti", on_click=_clear_spaghetti, color="#3f3f46").props("dense").classes("flex-1")
                                        ui.button("Draw Spaghetti", icon="ssid_chart", on_click=_apply_spaghetti, color="#ef4444").props("dense").classes("flex-1")

                            with ui.row().classes("w-full justify-end mt-2"):
                                ui.button("Close", on_click=edlg.close, color="#27272a").props("dense")
                        edlg.open()

                    with ui.row().classes("w-full gap-1 mb-2"):
                        ui.button("Diff (A − B)", icon="difference", on_click=open_diff_dialog, color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Auto-regrid & subtract two models or runs (A − B)")
                        ui.button("Ensemble / Spaghetti", icon="ssid_chart", on_click=open_ensemble_dialog, color="#27272a").props("dense size=sm").classes("flex-1").tooltip("Ensemble Mean, Spread, Exceedance Probability % & Spaghetti Contours")

                    # Multi-Layer Plot Presets Bar
                    with ui.row().classes("w-full gap-1 items-center mb-2"):
                        plot_preset_sel = ui.select(
                            label="Plot Preset",
                            options=list(preset_store.plot_presets.keys()),
                            value=None,
                        ).props("dense outlined clearable").classes("flex-1")
                        ui.button(icon="play_arrow", on_click=apply_plot_preset_action, color="#ef4444").props("dense").tooltip("Apply Plot Preset")
                        ui.button(icon="save", on_click=open_save_plot_preset_dialog, color="#27272a").props("dense").tooltip("Save Current Layers as Preset")

                        def _del_plot_preset():
                            if not plot_preset_sel.value:
                                return
                            preset_store.delete_plot_preset(plot_preset_sel.value)
                            plot_preset_sel.set_options(list(preset_store.plot_presets.keys()))
                            plot_preset_sel.set_value(None)
                            ui.notify("Plot preset deleted.", type="info")

                        ui.button(icon="delete", on_click=_del_plot_preset, color="#27272a").props("dense").tooltip("Delete Selected Plot Preset")

                    ui.label("Click a layer to edit its dimensions, opacity, contours, units & colormap in Style.").style(
                        "font-size: 11px; color: #71717a; margin-bottom: 6px;"
                    )
                    layer_stack_col = ui.column().classes("w-full gap-2")

                    # Swipe / Split-Screen Compare Mode
                    ui.separator().classes("my-2")
                    with ui.column().classes("w-full gap-1"):
                        def _sync_swipe(_=None):
                            ps.swipe_enabled = bool(swipe_sw.value)
                            ps.swipe_left = swipe_l_sel.value
                            ps.swipe_right = swipe_r_sel.value
                            opts_s = {l["id"]: l.get("customName") or l["id"] for l in ps.layers if l["type"] == "scalar"}
                            swipe_l_sel.set_options(opts_s)
                            swipe_r_sel.set_options(opts_s)
                            if ps.swipe_enabled and (not ps.swipe_left or not ps.swipe_right):
                                ids = list(opts_s.keys())
                                if len(ids) >= 2:
                                    ps.swipe_left, ps.swipe_right = ids[0], ids[1]
                                    swipe_l_sel.set_value(ps.swipe_left)
                                    swipe_r_sel.set_value(ps.swipe_right)
                            _run_js(
                                f"window._metplotCall('setSwipeCompare', {json.dumps({'enabled': ps.swipe_enabled, 'leftId': ps.swipe_left, 'rightId': ps.swipe_right})})"
                            )

                        swipe_sw = ui.switch("Swipe / Split-Screen Compare", value=False, on_change=_sync_swipe).props("dense")
                        with ui.row().classes("w-full gap-1") as swipe_row:
                            swipe_l_sel = ui.select(label="Left Layer", options={}, on_change=_sync_swipe).props("dense outlined").classes("flex-1")
                            swipe_r_sel = ui.select(label="Right Layer", options={}, on_change=_sync_swipe).props("dense outlined").classes("flex-1")
                        swipe_row.bind_visibility_from(swipe_sw, "value")

                # -------- TAB 2: ACTIVE LAYER STYLE & UNITS --------
                with ui.tab_panel(tab_style).style("padding: 8px 2px;"):
                    style_header = ui.label("No active layer selected").style(
                        "font-size: 13px; font-weight: 700; color: #f87171; margin-bottom: 6px;"
                    )

                    # -- Scalar / Contour Editor --
                    with ui.column().classes("w-full gap-2") as scalar_editor_col:
                        async def _sc_name_change(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l:
                                l["customName"] = e.value or ""
                                render_layer_stack()
                                await push_layer_style(l)

                        sc_name_input = ui.input(label="Layer Display Name", on_change=_sc_name_change).props("dense outlined").classes("w-full")

                        async def _sc_var_change(e):
                            if ps.syncing_editor or not e.value: return
                            l = _active_layer()
                            if l and l["type"] == "scalar":
                                vinfo = _get_var_info(e.value)
                                l["varKey"] = e.value
                                l["levelIdx"] = 0
                                l["dimIndices"] = _default_dim_indices(vinfo)
                                l["numTimes"] = len(vinfo["times"]) if vinfo else 1
                                l["customName"] = vinfo["var_name"] if vinfo else e.value
                                l["displayUnit"] = vinfo["units"] if vinfo else ""
                                l["scale"] = 1.0
                                l["offset"] = 0.0
                                await _autoscale_layer_frame(l)
                                render_layer_stack()
                                populate_style_editor()
                                await sync_layers_to_gl(fit_bounds=False)

                        sc_var_select = ui.select(label="Variable", options={}, on_change=_sc_var_change).props("dense outlined").classes("w-full")

                        sc_dims_col = ui.column().classes("w-full gap-1")
                        sc_dims_col.set_visibility(False)

                        async def _sc_mode_change(e):
                            if ps.syncing_editor or not e.value: return
                            l = _active_layer()
                            if l:
                                l["mode"] = RENDER_MODES[e.value]
                                render_layer_stack()
                                await push_layer_style(l)

                        sc_mode_select = ui.select(
                            label="Render Mode", options=list(RENDER_MODES.keys()),
                            value="Smooth", on_change=_sc_mode_change,
                        ).props("dense outlined").classes("w-full")

                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                            sc_opacity_lbl = ui.label("78%").style("font-size: 12px; color: #94a3b8;")

                        async def _sc_opacity_change(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l:
                                l["opacity"] = float(e.value)
                                sc_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                render_layer_stack()
                                await push_layer_style(l)

                        sc_opacity_slider = ui.slider(min=0.05, max=1.0, step=0.01, value=0.78, on_change=_sc_opacity_change).classes("w-full")

                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Contour Levels").style("font-size: 12px; color: #cbd5e1;")
                            sc_contour_lbl = ui.label("14").style("font-size: 12px; color: #94a3b8;")

                        async def _sc_contour_change(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l:
                                l["contourLevels"] = int(e.value)
                                sc_contour_lbl.set_text(str(l["contourLevels"]))
                                await push_layer_style(l)

                        sc_contour_slider = ui.slider(min=4, max=40, step=1, value=14, on_change=_sc_contour_change).classes("w-full")

                        async def _sc_cstep_change(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l:
                                l["contourStep"] = float(e.value or 0.0)
                                await push_layer_style(l)

                        async def _sc_clbl_hl_change(e=None):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l:
                                l["showContourLabels"] = bool(sc_clbl_switch.value)
                                l["showHL"] = bool(sc_hl_switch.value)
                                await push_layer_style(l)

                        sc_cstep_input = ui.number(
                            label="Exact Contour Interval (0 = auto count, e.g. 4 hPa / 6 dam)",
                            value=0.0, min=0.0, format="%.5g", on_change=_sc_cstep_change,
                        ).props("dense outlined").classes("w-full")

                        with ui.row().classes("w-full justify-between"):
                            sc_clbl_switch = ui.switch("Contour Labels", value=False, on_change=_sc_clbl_hl_change).props("dense")
                            sc_hl_switch = ui.switch("Auto H / L", value=False, on_change=_sc_clbl_hl_change).props("dense")

                        with ui.row().classes("w-full gap-2"):
                            async def _sc_lw(e):
                                if ps.syncing_editor: return
                                l = _active_layer()
                                if l:
                                    l["lineWidth"] = float(e.value or 1.2)
                                    await push_layer_style(l)

                            async def _sc_lc(e):
                                if ps.syncing_editor: return
                                l = _active_layer()
                                if l:
                                    l["lineColorName"] = e.value
                                    await push_layer_style(l)

                            sc_lw_input = ui.number(label="Line Width", value=1.3, min=0.4, max=4.0, step=0.2, on_change=_sc_lw).props("dense outlined").classes("flex-1")
                            sc_lc_select = ui.select(label="Line Color", options=["Dark", "Light"], value="Dark", on_change=_sc_lc).props("dense outlined").classes("flex-1")

                        ui.separator()
                        ui.label("UNITS & VALUE TRANSFORM (val × scale + offset)").style("font-size: 10px; font-weight: 700; color: #94a3b8;")

                        async def _sc_preset_change(e):
                            if ps.syncing_editor or not e.value: return
                            l = _active_layer()
                            if l and e.value in UNIT_PRESETS:
                                sc, off, un = UNIT_PRESETS[e.value]
                                l["scale"] = sc
                                l["offset"] = off
                                if un:
                                    l["displayUnit"] = un
                                await _autoscale_layer_frame(l)
                                render_layer_stack()
                                populate_style_editor()
                                await push_layer_style(l)

                        ui.select(label="Unit Preset", options=list(UNIT_PRESETS.keys()), value="Custom / Raw", on_change=_sc_preset_change).props("dense outlined").classes("w-full")

                        with ui.row().classes("w-full gap-1"):
                            async def _sc_scale_off(e):
                                if ps.syncing_editor: return
                                l = _active_layer()
                                if l:
                                    l["scale"] = float(sc_scale_input.value if sc_scale_input.value is not None else 1.0)
                                    l["offset"] = float(sc_offset_input.value if sc_offset_input.value is not None else 0.0)
                                    l["displayUnit"] = sc_unit_input.value or ""
                                    render_layer_stack()
                                    await push_layer_style(l)

                            sc_scale_input = ui.number(label="Scale (×)", value=1.0, format="%.6g", on_change=_sc_scale_off).props("dense outlined").classes("flex-1")
                            sc_offset_input = ui.number(label="Offset (+)", value=0.0, format="%.6g", on_change=_sc_scale_off).props("dense outlined").classes("flex-1")
                            sc_unit_input = ui.input(label="Unit", value="", on_change=_sc_scale_off).props("dense outlined").style("width: 72px;")

                        ui.separator()
                        ui.label("COLORMAP & BOUNDARIES").style("font-size: 10px; font-weight: 700; color: #94a3b8;")

                        async def _sc_cmap_change(e):
                            if ps.syncing_editor or not e.value: return
                            l = _active_layer()
                            if l:
                                l["cmapName"] = e.value
                                cpt_bounds_btn.set_enabled(e.value in custom_colormaps)
                                await push_layer_style(l)

                        sc_cmap_select = ui.select(label="Colormap", options=_all_cmap_names(), value="Turbo", on_change=_sc_cmap_change).props("dense outlined").classes("w-full")
                        ui.button("Upload Custom .CPT", on_click=upload_cpt_native, color="#3f3f46").props("dense").classes("w-full")

                        with ui.row().classes("w-full gap-2"):
                            async def _sc_bounds(e):
                                if ps.syncing_editor: return
                                l = _active_layer()
                                if l and sc_vmin_input.value is not None and sc_vmax_input.value is not None:
                                    l["vmin"] = float(sc_vmin_input.value)
                                    l["vmax"] = float(sc_vmax_input.value)
                                    await push_layer_style(l)

                            sc_vmin_input = ui.number(label="Min (vmin)", value=0.0, format="%.5g", on_change=_sc_bounds).props("dense outlined").classes("flex-1")
                            sc_vmax_input = ui.number(label="Max (vmax)", value=1.0, format="%.5g", on_change=_sc_bounds).props("dense outlined").classes("flex-1")

                        with ui.row().classes("w-full gap-1"):
                            async def _btn_auto_frame():
                                l = _active_layer()
                                if l:
                                    await _autoscale_layer_frame(l)
                                    populate_style_editor()
                                    await push_layer_style(l)

                            async def _btn_auto_all():
                                l = _active_layer()
                                if l:
                                    await _autoscale_layer_all(l)
                                    populate_style_editor()
                                    await push_layer_style(l)

                            async def _btn_cpt_bounds():
                                l = _active_layer()
                                if l and l["cmapName"] in custom_colormaps:
                                    c = custom_colormaps[l["cmapName"]]
                                    l["vmin"] = round(c["vmin"], 4)
                                    l["vmax"] = round(c["vmax"], 4)
                                    populate_style_editor()
                                    await push_layer_style(l)

                            ui.button("Auto Frame", on_click=_btn_auto_frame, color="#27272a").props("dense").classes("flex-1")
                            ui.button("Auto All", on_click=_btn_auto_all, color="#27272a").props("dense").classes("flex-1")
                            cpt_bounds_btn = ui.button("CPT Bounds", on_click=_btn_cpt_bounds, color="#27272a").props("dense").classes("flex-1")
                            cpt_bounds_btn.disable()

                        async def _sc_clip(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l:
                                l["clipOutOfRange"] = bool(e.value)
                                await push_layer_style(l)

                        async def _sc_mask_change(e=None):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l:
                                l["maskBelow"] = bool(sc_mask_switch.value)
                                l["maskThreshold"] = float(sc_mask_thresh_input.value if sc_mask_thresh_input.value is not None else 0.0)
                                await push_layer_style(l)

                        with ui.row().classes("w-full items-center gap-2"):
                            sc_mask_switch = ui.switch("Hide ≤ threshold (transparent 0)", value=False, on_change=_sc_mask_change).props("dense").classes("flex-1")
                            sc_mask_thresh_input = ui.number(label="≤ Val", value=0.0, format="%.4g", on_change=_sc_mask_change).props("dense outlined").style("width: 82px;")

                        sc_clip_switch = ui.switch("Hide out-of-range (< Min / > Max)", value=False, on_change=_sc_clip).props("dense")

                    # -- Wind Vector Editor --
                    with ui.column().classes("w-full gap-2") as wind_editor_col:
                        async def _w_name_change(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l and l["type"] == "wind":
                                l["customName"] = e.value or "Wind"
                                render_layer_stack()
                                await push_layer_style(l)

                        w_name_input = ui.input(label="Layer Name", on_change=_w_name_change).props("dense outlined").classes("w-full")

                        async def _w_uv_change(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l and l["type"] == "wind":
                                l["uVarKey"] = w_u_select.value
                                l["vVarKey"] = w_v_select.value
                                uinfo = _get_var_info(l["uVarKey"])
                                l["levelIdx"] = 0
                                l["dimIndices"] = _default_dim_indices(uinfo)
                                l["numTimes"] = len(uinfo["times"]) if uinfo else 1
                                populate_style_editor()
                                await sync_layers_to_gl(fit_bounds=False)

                        w_u_select = ui.select(label="U-Component", options={}, on_change=_w_uv_change).props("dense outlined").classes("w-full")
                        w_v_select = ui.select(label="V-Component", options={}, on_change=_w_uv_change).props("dense outlined").classes("w-full")

                        w_dims_col = ui.column().classes("w-full gap-1")
                        w_dims_col.set_visibility(False)

                        async def _w_style_update(e):
                            if ps.syncing_editor: return
                            l = _active_layer()
                            if l and l["type"] == "wind":
                                l["vectorStyle"] = w_style_select.value
                                l["colorMode"] = w_color_select.value
                                l["spacing"] = int(w_spacing_slider.value)
                                l["vectorScale"] = float(w_scale_slider.value)
                                l["opacity"] = float(w_opacity_slider.value)
                                w_spacing_lbl.set_text(f"{l['spacing']} px")
                                w_scale_lbl.set_text(f"{l['vectorScale']:.1f}x")
                                w_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                render_layer_stack()
                                await push_layer_style(l)

                        w_style_select = ui.select(
                            label="Vector Style",
                            options={"arrows": "Arrows", "barbs": "Wind Barbs (kt)", "streamlines": "Animated Streamlines"},
                            value="arrows", on_change=_w_style_update,
                        ).props("dense outlined").classes("w-full")
                        w_color_select = ui.select(
                            label="Vector Color",
                            options={"white": "White", "black": "Black", "cyan": "Cyan", "yellow": "Yellow", "speed": "Color by Speed"},
                            value="white", on_change=_w_style_update,
                        ).props("dense outlined").classes("w-full")

                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Spacing (Density)").style("font-size: 12px; color: #cbd5e1;")
                            w_spacing_lbl = ui.label("36 px").style("font-size: 12px; color: #94a3b8;")
                        w_spacing_slider = ui.slider(min=18, max=80, step=2, value=36, on_change=_w_style_update).classes("w-full")

                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Arrow / Barb Size").style("font-size: 12px; color: #cbd5e1;")
                            w_scale_lbl = ui.label("1.0x").style("font-size: 12px; color: #94a3b8;")
                        w_scale_slider = ui.slider(min=0.4, max=2.5, step=0.1, value=1.0, on_change=_w_style_update).classes("w-full")

                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                            w_opacity_lbl = ui.label("90%").style("font-size: 12px; color: #94a3b8;")
                        w_opacity_slider = ui.slider(min=0.1, max=1.0, step=0.05, value=0.9, on_change=_w_style_update).classes("w-full")

                        ui.separator()
                        async def _w_unit_preset(e):
                            if ps.syncing_editor or not e.value: return
                            l = _active_layer()
                            if l and l["type"] == "wind" and e.value in WIND_UNIT_PRESETS:
                                sc, un = WIND_UNIT_PRESETS[e.value]
                                l["scale"] = sc
                                l["displayUnit"] = un
                                populate_style_editor()
                                render_layer_stack()
                                await push_layer_style(l)

                        ui.select(label="Wind Unit Preset", options=list(WIND_UNIT_PRESETS.keys()), value="m/s (×1)", on_change=_w_unit_preset).props("dense outlined").classes("w-full")
                        with ui.row().classes("w-full gap-2"):
                            async def _w_unit_manual(e):
                                if ps.syncing_editor: return
                                l = _active_layer()
                                if l and l["type"] == "wind":
                                    l["scale"] = float(w_unit_mult_input.value or 1.0)
                                    l["displayUnit"] = w_unit_label_input.value or "m/s"
                                    render_layer_stack()
                                    await push_layer_style(l)

                            w_unit_mult_input = ui.number(label="Scale (×)", value=1.0, format="%.5g", on_change=_w_unit_manual).props("dense outlined").classes("flex-1")
                            w_unit_label_input = ui.input(label="Unit", value="m/s", on_change=_w_unit_manual).props("dense outlined").classes("flex-1")

                    scalar_editor_col.set_visibility(False)
                    wind_editor_col.set_visibility(False)

                # -------- TAB 3: MAP BASEMAP, PROJECTION, TITLE & CUSTOM LABELS --------
                with ui.tab_panel(tab_labels).style("padding: 8px 2px;"):
                    ui.label("MAP PROJECTION (60 FPS GPU)").style("font-size: 10px; font-weight: 700; color: #f87171;")

                    async def _on_proj_change(e):
                        if not e.value:
                            return
                        _run_js(f"window._metplotCall('setProjection', {json.dumps({'mode': e.value, 'reset': True})})")

                    with ui.row().classes("w-full gap-1 items-center mb-2"):
                        proj_sel = ui.select(
                            label="Projection",
                            options=PROJECTION_OPTIONS,
                            value="mercator",
                            on_change=_on_proj_change,
                        ).props("dense outlined").classes("flex-1")
                        ui.button(
                            icon="restart_alt",
                            on_click=lambda: _run_js(f"window._metplotCall('setProjection', {json.dumps({'mode': proj_sel.value, 'reset': True})})"),
                            color="#27272a",
                        ).props("dense").tooltip("Reset Projection View (Drag to rotate, Wheel to zoom)")

                    ui.separator().classes("mb-2")
                    ui.label("BASEMAP & TILE OVERLAYS (MANAGE IN /settings)").style("font-size: 10px; font-weight: 700; color: #94a3b8;")

                    basemap_names = [k for k, v in preset_store.map_layers.items() if not v.get("isOverlay")]
                    overlay_names = [k for k, v in preset_store.map_layers.items() if v.get("isOverlay")]

                    async def _on_basemap_change(e):
                        if not e.value or e.value not in preset_store.map_layers:
                            return
                        ps.basemap = e.value
                        cfg = preset_store.map_layers[e.value]
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setBasemapConfig', {json.dumps(cfg)})")

                    async def _on_overlays_change(e):
                        ps.tile_overlays = list(e.value or [])
                        cfgs = [preset_store.map_layers[n] for n in ps.tile_overlays if n in preset_store.map_layers]
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setTileOverlays', {json.dumps(cfgs)})")

                    ui.select(
                        label="Basemap",
                        options=basemap_names or ["OpenStreetMap"],
                        value=(basemap_names[0] if basemap_names else "OpenStreetMap"),
                        on_change=_on_basemap_change,
                    ).props("dense outlined").classes("w-full mb-1")

                    if overlay_names:
                        default_ov = (
                            ["Clean Borders & Labels (Light)"]
                            if "Clean Borders & Labels (Light)" in overlay_names
                            else ([overlay_names[0]] if overlay_names else [])
                        )
                        ps.tile_overlays = list(default_ov)
                        ui.select(
                            label="Top Borders & Labels Overlays",
                            options=overlay_names,
                            multiple=True,
                            value=default_ov,
                            on_change=_on_overlays_change,
                        ).props("dense outlined use-chips").classes("w-full mb-2")

                    with ui.row().classes("w-full gap-2 mb-2"):
                        ui.button("Fit Data", on_click=lambda: _run_js(f"window._metplotCallAll({_mv_count()}, 'fitDataBounds')"), color="#27272a").props("dense").classes("flex-1")
                        ui.button("Clear Box", on_click=lambda: _run_js(f"window._metplotCallAll({_mv_count()}, 'clearRegionBox')"), color="#27272a").props("dense").classes("flex-1")

                    ui.separator()
                    ui.label("VECTOR COASTLINES & COUNTRY BORDERS (ON TOP)").style("font-size: 10px; font-weight: 700; color: #f87171; margin-top: 6px;")

                    async def _on_vector_borders_change(_=None):
                        cfg = {
                            "enabled": bool(vb_sw.value),
                            "showLabels": bool(vb_lbl_sw.value),
                            "color": vb_col_sel.value or "#111111",
                            "width": float(vb_w_sel.value or 1.4),
                        }
                        ps.vb_cfg = cfg
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setVectorBorders', {json.dumps(cfg)})")

                    with ui.row().classes("w-full justify-between"):
                        vb_sw = ui.switch("Borders", value=True, on_change=_on_vector_borders_change).props("dense")
                        vb_lbl_sw = ui.switch("Country & City Labels", value=True, on_change=_on_vector_borders_change).props("dense")
                    with ui.row().classes("w-full gap-2 mb-1"):
                        vb_col_sel = ui.select(
                            label="Border Color",
                            options={"#111111": "Black", "#ffffff": "White", "#334155": "Dark Slate", "#fde047": "Yellow"},
                            value="#111111",
                            on_change=_on_vector_borders_change,
                        ).props("dense outlined").classes("flex-1")
                        vb_w_sel = ui.select(
                            label="Width",
                            options={1.0: "1.0 px", 1.4: "1.4 px", 2.0: "2.0 px", 2.6: "2.6 px"},
                            value=1.4,
                            on_change=_on_vector_borders_change,
                        ).props("dense outlined").style("width: 105px;")

                    ui.separator()
                    async def _on_blend_change(_=None):
                        ps.blend_mode = blend_mode_sel.value or "normal"
                        _run_js(
                            f"window._metplotCallAll({_mv_count()}, 'setRenderQuality', {json.dumps({'blendMode': ps.blend_mode})})"
                        )

                    blend_mode_sel = ui.select(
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

                    hud_syncing = {"busy": False}

                    def _on_hud_target_change(e=None):
                        ps.hud_target = hud_target_sel.value or "all"
                        hud_syncing["busy"] = True
                        try:
                            if ps.hud_target == "all":
                                hud_title_in.set_value(ps.hud_title)
                                hud_sub_in.set_value(ps.hud_subtitle)
                                hud_wm_in.set_value(ps.hud_watermark)
                            else:
                                vc = ps.mv_views[int(ps.hud_target)]
                                hud_title_in.set_value(vc.get("title", ""))
                                hud_sub_in.set_value(vc.get("subtitle", ""))
                                hud_wm_in.set_value(vc.get("watermark", ""))
                        finally:
                            hud_syncing["busy"] = False

                    hud_target_sel = ui.select(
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
                        if hud_syncing["busy"]:
                            return
                        if ps.hud_target == "all":
                            ps.hud_title = hud_title_in.value or ""
                            ps.hud_subtitle = hud_sub_in.value or ""
                            ps.hud_watermark = hud_wm_in.value or ""
                        else:
                            vc = ps.mv_views[int(ps.hud_target)]
                            vc["title"] = hud_title_in.value or ""
                            vc["subtitle"] = hud_sub_in.value or ""
                            vc["watermark"] = hud_wm_in.value or ""
                        ps.colorbar_pos = cb_pos_sel.value or "bottom-right"
                        ps.show_title = bool(show_title_sw.value)
                        ps.show_colorbar = bool(show_cb_sw.value)
                        ps.show_zoom = bool(show_zoom_sw.value)
                        ps.show_hover = bool(show_hover_sw.value)
                        preset_store.set_setting("show_zoom_buttons", ps.show_zoom)
                        preset_store.set_setting("show_hover_hud", ps.show_hover)
                        await push_hud_config()

                    hud_title_in = ui.input(label="Custom Title (blank = auto)", on_change=_on_hud_change).props("dense outlined").classes("w-full")
                    hud_sub_in = ui.input(label="Custom Subtitle / Note", on_change=_on_hud_change).props("dense outlined").classes("w-full")
                    hud_wm_in = ui.input(label="Watermark / Credit Text", placeholder="e.g. MetPlot • @yourhandle", on_change=_on_hud_change).props("dense outlined").classes("w-full")
                    cb_pos_sel = ui.select(
                        label="Colorbar Position",
                        options={
                            "bottom-right": "Bottom Right (Inside)",
                            "bottom-center": "Bottom Center (Inside)",
                            "top-right": "Top Right (Inside)",
                            "dock-bottom": "Outside Map (Docked Below)",
                        },
                        value="bottom-right",
                        on_change=_on_hud_change,
                    ).props("dense outlined").classes("w-full")
                    with ui.row().classes("w-full justify-between"):
                        show_title_sw = ui.switch("Show Title", value=True, on_change=_on_hud_change).props("dense")
                        show_cb_sw = ui.switch("Show Colorbar", value=True, on_change=_on_hud_change).props("dense")
                    with ui.row().classes("w-full justify-between"):
                        show_zoom_sw = ui.switch("Show Zoom Buttons", value=ps.show_zoom, on_change=_on_hud_change).props("dense")
                        show_hover_sw = ui.switch("Show Lat/Lon Readout", value=ps.show_hover, on_change=_on_hud_change).props("dense")

                    ui.separator()
                    ui.label("CUSTOM MAP PINS & LABELS (PER VIEW)").style("font-size: 10px; font-weight: 700; color: #94a3b8; margin-top: 6px;")

                    with ui.row().classes("w-full gap-2"):
                        lbl_text_in = ui.input(label="Label Text", value="City / Storm").props("dense outlined").classes("flex-1")
                        lbl_color_sel = ui.select(label="Color", options=list(LABEL_COLORS.keys()), value="White").props("dense outlined").style("width: 100px;")

                    async def _toggle_place_mode():
                        ps.place_label_mode = not ps.place_label_mode
                        place_lbl_btn.props("color=red" if ps.place_label_mode else "color=grey-9")
                        place_lbl_btn.set_text("Stop Placing Labels" if ps.place_label_mode else "Click Map to Place Label")
                        col_hex = LABEL_COLORS.get(lbl_color_sel.value, "#ffffff")
                        if ps.hud_target == "all":
                            _run_js(
                                f"window._metplotCallAll({_mv_count()}, 'setLabelPlacementMode', {json.dumps(ps.place_label_mode)}, "
                                f"{json.dumps(lbl_text_in.value or 'Label')}, {json.dumps(col_hex)})"
                            )
                        else:
                            t_vi = int(ps.hud_target)
                            for i in range(_mv_count()):
                                en = ps.place_label_mode and (i == t_vi)
                                _run_js(
                                    f"window._metplotCallView({i}, 'setLabelPlacementMode', {json.dumps(en)}, "
                                    f"{json.dumps(lbl_text_in.value or 'Label')}, {json.dumps(col_hex)})"
                                )

                    place_lbl_btn = ui.button("Click Map to Place Label", on_click=_toggle_place_mode, color="#27272a").props("dense").classes("w-full mt-1")

                    with ui.row().classes("w-full gap-1 mt-2 items-center"):
                        pin_lat_in = ui.number(label="Lat", value=25.0, format="%.3f").props("dense outlined").classes("flex-1")
                        pin_lon_in = ui.number(label="Lon", value=55.0, format="%.3f").props("dense outlined").classes("flex-1")

                        async def _add_manual_pin():
                            new_pin = {
                                "id": f"pin_{uuid.uuid4().hex[:6]}",
                                "lat": float(pin_lat_in.value or 0.0),
                                "lon": float(pin_lon_in.value or 0.0),
                                "text": lbl_text_in.value or "Label",
                                "color": LABEL_COLORS.get(lbl_color_sel.value, "#ffffff"),
                                "fontSize": 13,
                            }
                            if ps.hud_target == "all":
                                ps.map_labels.append(new_pin)
                            else:
                                ps.mv_views[int(ps.hud_target)].setdefault("labels", []).append(new_pin)
                            await push_map_labels()

                        ui.button("Add", on_click=_add_manual_pin, color="#ef4444").props("dense")

                    with ui.row().classes("w-full justify-between items-center mt-2"):
                        ui.label("Placed Labels").style("font-size: 11px; color: #94a3b8;")
                        async def _clear_labels():
                            if ps.hud_target == "all":
                                ps.map_labels = []
                                for v in ps.mv_views:
                                    v["labels"] = []
                            else:
                                ps.mv_views[int(ps.hud_target)]["labels"] = []
                            await push_map_labels()
                        ui.button("Clear", on_click=_clear_labels).props("flat dense size=xs color=red-4")

                    labels_list_col = ui.column().classes("w-full gap-1 mt-1")
                    render_labels_list()

        # Right Multi-View Map Area + Bottom 60 FPS Animation Bar
        mv_layer_selects: dict[int, ui.select] = {}
        mv_pane_headers: list = []
        mv_ui_state = SimpleNamespace(sidebar_open=True, clean_mode=False, theme="dark")

        def _mv_layer_opts() -> dict[str, str]:
            opts = {"__all__": "All Visible Layers"}
            for l in ps.layers:
                opts[l["id"]] = l.get("customName") or l.get("varKey") or l["id"]
            return opts

        def _refresh_mv_layer_dropdowns():
            opts = _mv_layer_opts()
            for vi, sel in mv_layer_selects.items():
                sel.set_options(opts)
                if ps.mv_views[vi]["layer"] not in opts:
                    ps.mv_views[vi]["layer"] = "__all__"
                    sel.set_value("__all__")

        with ui.column().style("flex: 1; height: 100%; gap: 0; overflow: hidden;"):
            # Compact Multi-View & Space Toolbar
            with ui.row().style(
                "width: 100%; height: 38px; background: #141418; border-bottom: 1px solid #27272a; "
                "padding: 0 10px; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: nowrap;"
            ):
                with ui.row().style("align-items: center; gap: 8px; flex-wrap: nowrap;"):
                    def _toggle_sidebar():
                        mv_ui_state.sidebar_open = not mv_ui_state.sidebar_open
                        sidebar_col.set_visibility(mv_ui_state.sidebar_open)
                        sb_btn.props("icon=chevron_left" if mv_ui_state.sidebar_open else "icon=chevron_right")

                    sb_btn = ui.button(icon="chevron_left", on_click=_toggle_sidebar, color="#27272a").props("dense size=sm").tooltip(
                        "Collapse / Expand Sidebar for Full-Width Canvas"
                    )

                    async def _on_layout_change(e):
                        ps.mv_layout = e.value or "1"
                        clean_sw.set_visibility(ps.mv_layout != "1")
                        sync_cam_sw.set_visibility(ps.mv_layout != "1")
                        _rebuild_extra_views()
                        await asyncio.sleep(0.25)
                        for vi in range(_mv_count()):
                            await sync_view_to_gl(vi, fit_bounds=False)
                            pr = ps.mv_views[vi].get("proj", "mercator")
                            if pr != "mercator":
                                _run_js(f"window._metplotCallView({vi}, 'setProjection', {json.dumps({'mode': pr, 'reset': True})})")
                        await push_global_map_settings()
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setCanvasTheme', {json.dumps(mv_ui_state.theme)})")
                        await push_hud_config()
                        await push_map_labels()
                        if ps.layers:
                            _run_js(f"window._metplotCallAll({_mv_count()}, 'loadTime', {float(ps.time_float)}, false)")

                    layout_sel = ui.select(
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
                        mv_ui_state.theme = e.value or "dark"
                        bg = "#f8fafc" if mv_ui_state.theme == "light" else "#060b16"
                        views_grid.style(replace=f"background: {bg};")
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setCanvasTheme', {json.dumps(mv_ui_state.theme)})")

                    theme_sel = ui.select(
                        options={"dark": "Dark Canvas", "light": "Light Paper"},
                        value="dark",
                        on_change=_on_theme_change,
                    ).props("dense outlined").style("width: 122px;").tooltip("Background theme for Globe / Polar / Flat projections")

                    def _on_clean_toggle(e):
                        mv_ui_state.clean_mode = bool(e.value)
                        show_hdr = (ps.mv_layout != "1") and (not mv_ui_state.clean_mode)
                        for h in mv_pane_headers:
                            h.set_visibility(show_hdr)

                    clean_sw = ui.switch("Hide Pane Bars", value=False, on_change=_on_clean_toggle).props("dense")
                    clean_sw.set_visibility(False)

                    def _on_sync_cam_toggle(e):
                        mv_ui_state.sync_camera = bool(e.value)
                        _run_js(f"window._metplotSyncCamera = {'true' if mv_ui_state.sync_camera else 'false'};")

                    sync_cam_sw = ui.switch("Sync Camera", value=False, on_change=_on_sync_cam_toggle).props("dense").tooltip(
                        "Lock pan, zoom & globe rotation across all Multi-View panes"
                    )
                    sync_cam_sw.set_visibility(False)

                async def _export_mv_png():
                    default_name = "metplot_multiview.png" if _mv_count() > 1 else "metplot_snapshot.png"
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
                    bg_hex = "#f8fafc" if mv_ui_state.theme == "light" else "#060b16"
                    try:
                        await _run_js(
                            f"window._metplotExportMultiView({_mv_count()}, {_mv_cols()}, {json.dumps(f'/api/plot/export/png?tok={tok}')}, {json.dumps(bg_hex)})",
                            timeout=30.0,
                        )
                        ui.notify(f"Saved PNG snapshot to: {out_path}", type="positive")
                    except Exception as exc:
                        _pending_png_saves.pop(tok, None)
                        ui.notify(f"Snapshot PNG failed: {exc}", type="negative")

                mv_save_btn = ui.button("Snapshot PNG", icon="photo_camera", on_click=_export_mv_png, color="#ef4444").props("dense size=sm").tooltip(
                    "One-click PNG snapshot of the current view (or stitched Multi-View)"
                )

            # Seamless borderless Views Grid Container (gap: 0, no dividers choking plots!)
            views_grid = ui.element("div").style(
                "flex: 1; width: 100%; min-height: 0; display: grid; grid-template-columns: 1fr; "
                "grid-template-rows: 1fr; gap: 0; background: #060b16; overflow: hidden;"
            )

            def _build_pane_header(vi: int):
                with ui.row().style(
                    "width: 100%; height: 30px; background: #18181b; border-bottom: 1px solid #27272a; "
                    "padding: 0 8px; align-items: center; gap: 6px; flex-wrap: nowrap;"
                ) as hdr:
                    ui.label(f"View {vi + 1}").style("font-size: 11px; font-weight: 700; color: #f87171; min-width: 44px;")

                    async def _on_v_layer(e, idx=vi):
                        ps.mv_views[idx]["layer"] = e.value or "__all__"
                        await sync_view_to_gl(idx, fit_bounds=False)

                    async def _on_v_proj(e, idx=vi):
                        pr = e.value or "mercator"
                        ps.mv_views[idx]["proj"] = pr
                        _run_js(f"window._metplotCallView({idx}, 'setProjection', {json.dumps({'mode': pr, 'reset': True})})")

                    l_sel = ui.select(
                        options=_mv_layer_opts(),
                        value=ps.mv_views[vi]["layer"],
                        on_change=_on_v_layer,
                    ).props("dense borderless").style("flex: 1; min-width: 110px; font-size: 11px;")
                    mv_layer_selects[vi] = l_sel

                    ui.select(
                        options={
                            "mercator": "Map (Mercator)",
                            "orthographic": "3D Globe",
                            "polar_north": "North Polar",
                            "polar_south": "South Polar",
                            "equirectangular": "Global Flat",
                        },
                        value=ps.mv_views[vi]["proj"],
                        on_change=_on_v_proj,
                    ).props("dense borderless").style("width: 125px; font-size: 11px;")
                mv_pane_headers.append(hdr)
                return hdr

            extra_pane_els: list = []

            with views_grid:
                # Primary Pane 0 (always mounted, zero borders!)
                with ui.column().style("width: 100%; height: 100%; gap: 0; overflow: hidden; min-height: 0;"):
                    pane0_hdr = _build_pane_header(0)
                    pane0_hdr.set_visibility(False)
                    ui.element("iframe").props('id="plot-frame" src="/plot_canvas"').style(
                        "flex: 1; width: 100%; height: 100%; min-height: 0; border: none; display: block;"
                    )

            def _rebuild_extra_views():
                for el in extra_pane_els:
                    try:
                        el.delete()
                    except Exception:
                        pass
                extra_pane_els.clear()
                mv_pane_headers[:] = [pane0_hdr]
                for k in list(mv_layer_selects.keys()):
                    if k != 0:
                        mv_layer_selects.pop(k, None)

                layout = ps.mv_layout
                show_hdr = (layout != "1") and (not mv_ui_state.clean_mode)
                pane0_hdr.set_visibility(show_hdr)
                bg = "#f8fafc" if mv_ui_state.theme == "light" else "#060b16"
                cols_css = "1fr 1fr" if layout in ("1x2", "2x2") else "1fr"
                rows_css = "1fr 1fr" if layout in ("2x1", "2x2") else "1fr"
                views_grid.style(
                    f"flex: 1; width: 100%; min-height: 0; display: grid; grid-template-columns: {cols_css}; "
                    f"grid-template-rows: {rows_css}; gap: 0; background: {bg}; overflow: hidden;"
                )
                if layout == "1":
                    return

                with views_grid:
                    for vi in range(1, _mv_count()):
                        with ui.column().style(
                            "width: 100%; height: 100%; gap: 0; overflow: hidden; min-height: 0; border: none;"
                        ) as pane_col:
                            h = _build_pane_header(vi)
                            h.set_visibility(show_hdr)
                            ui.element("iframe").props(f'id="plot-frame-{vi}" src="/plot_canvas"').style(
                                "flex: 1; width: 100%; height: 100%; min-height: 0; border: none; display: block;"
                            )
                            extra_pane_els.append(pane_col)

            with ui.row().style(
                "width: 100%; height: 58px; background-color: #18181b; "
                "border-top: 1px solid #27272a; padding: 0 16px; "
                "align-items: center; gap: 12px; flex-wrap: nowrap;"
            ):
                play_btn = ui.button(icon="play_arrow", on_click=toggle_play, color="#ef4444").props("round dense")
                ui.button(icon="skip_previous", on_click=lambda: step_frame(-1), color="#27272a").props("round dense")
                ui.button(icon="skip_next", on_click=lambda: step_frame(1), color="#27272a").props("round dense")

                async def _pause_for_scrub():
                    if ps.playing:
                        ps.playing = False
                        play_btn.props("icon=play_arrow")
                        await push_playback()

                async def _on_slider_change(e):
                    if ps.syncing_slider or ps.playing:
                        return
                    new_t = float(e.value or 0.0)
                    if abs(new_t - ps.time_float) > 1e-4:
                        ps.time_float = new_t
                        await render_current_time()

                time_slider = ui.slider(min=0, max=0, step=0.02, value=0, on_change=_on_slider_change).classes("flex-1")
                time_slider.on("mousedown", _pause_for_scrub)
                time_slider.on("touchstart", _pause_for_scrub)
                time_readout = ui.label("--").style(
                    "font-size: 12px; color: #e2e8f0; min-width: 195px; text-align: right; font-variant-numeric: tabular-nums;"
                )

                async def _on_smooth_toggle(e):
                    ps.smooth_interp = bool(e.value)
                    time_slider._props["step"] = 0.02 if ps.smooth_interp else 1
                    time_slider.update()
                    await push_playback()
                    if not ps.playing:
                        await render_current_time()

                ui.switch("Smooth 60fps", value=True, on_change=_on_smooth_toggle).props("dense")

                async def _on_speed_change(e):
                    ps.steps_per_sec = float(e.value)
                    await push_playback()

                ui.select(
                    options={0.5: "0.5x", 1.0: "1x", 2.0: "2x", 4.0: "4x", 8.0: "8x", 12.0: "12x"},
                    value=2.0,
                    label="Speed",
                    on_change=_on_speed_change,
                ).props("dense outlined").style("width: 86px;")

    render_layer_stack()

    async def _startup_autoload():
        await asyncio.sleep(0.35)
        await push_hud_config()
        if plot_app_state.pending_file:
            target = plot_app_state.pending_file
            plot_app_state.pending_file = None
            await load_dataset_path(target, append=False)
        elif dataset_mgr.file_path:
            ps.meta = dataset_mgr.get_metadata()
            file_path_input.set_value(ps.meta["file_path"])
            status_label.set_text(f"Loaded: {ps.meta['file_name']} ({len(ps.meta['variables'])} vars)")
            var_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
            sc_var_select.set_options(var_opts)
            w_u_select.set_options(var_opts)
            w_v_select.set_options(var_opts)
            await add_scalar_layer_action(ps.meta["variables"][0]["key"], mode=0, opacity=1.0, fit=True)

    ui.timer(0.1, _startup_autoload, once=True)

