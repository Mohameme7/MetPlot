"""WebGL2 Multi-Layer Plotter page (/plot) and its FastAPI data/export routes."""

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

from fastapi import Request, Response
from fastapi.responses import HTMLResponse
from nicegui import app, run as run_nc, ui

from components.navbar import global_navbar
from pages import plot_dialogs
from pages.nd_plot_dialog import open_nd_plot_dialog
from pages.script_dialog import open_script_studio_dialog
from pages.studio_panel import build_studio_panel
from pages.analysis_dialogs import (
    open_cross_section_dialog,
    open_meteogram_dialog,
    open_skewt_dialog,
    open_trajectory_profile_dialog,
)
from plotting_backend import (
    BUILTIN_COLORMAPS,
    DEFAULT_PROJECTION_CONFIG,
    cmap_stops_to_css_gradient,
    normalize_projection_config,
    parse_cpt_text,
    reverse_cmap_stops,
    stops_to_editor_points,
)
from time_sync import TIME_MATCH_OPTIONS, build_layer_time_map, resolve_master_timeline
from state import (
    custom_colormaps,
    dataset_mgr,
    export_mgr,
    figure_layout_store,
    file_select_open,
    file_select_save,
    grid_ws_server,
    label_formula_engine,
    plot_app_state,
    plot_template_path,
    preset_store,
)
from theme import theme_css


@app.get("/plot_canvas")
def serve_plot_canvas():
    ws_port = grid_ws_server.start()
    html = open(plot_template_path, encoding="utf-8").read()
    css_text = theme_css(preset_store.get_setting("theme"), preset_store.custom_themes)
    inject = (
        f"<style id=\"metplot-theme-style\">{css_text}</style>"
        f"<script>window.__METPLOT_WS_PORT__ = {int(ws_port)};"
        f"window.__METPLOT_PLAYBACK__ = {json.dumps(dataset_mgr.playback_profile)};"
        f"window.__METPLOT_PLAYBACK_STATS__ = {json.dumps(bool(preset_store.get_setting('playback_stats', False)))};"
        "window.addEventListener('message', function(event) {"
        "if (!event.data || event.data.type !== 'metplot-theme') return;"
        "let style = document.getElementById('metplot-theme-style');"
        "if (!style) { style = document.createElement('style'); style.id = 'metplot-theme-style'; document.head.appendChild(style); }"
        "style.textContent = event.data.css || '';"
        "document.documentElement.dataset.metplotTheme = event.data.theme || '';"
        "});</script>"
    )
    html = html.replace("<head>", f"<head>\n{inject}", 1)
    return HTMLResponse(content=html)


@app.get("/static/figure_builder.js")
def serve_figure_builder_js():
    fpath = Path(plot_template_path).parent / "figure_builder.js"
    return Response(content=fpath.read_bytes(), media_type="application/javascript")


@app.get("/static/wind_glyphs.js")
def serve_wind_glyphs_js():
    fpath = Path(plot_template_path).parent / "wind_glyphs.js"
    return Response(content=fpath.read_bytes(), media_type="application/javascript")


@app.get("/api/plot/playback-memory")
def api_plot_playback_memory():
    try:
        import psutil
    except ImportError:
        return dataset_mgr.playback_memory(0)
    root = psutil.Process()
    rss = 0
    for proc in [root, *root.children(recursive=True)]:
        try:
            rss += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return dataset_mgr.playback_memory(rss)


@app.get("/static/figure_builder.css")
def serve_figure_builder_css():
    fpath = Path(plot_template_path).parent / "figure_builder.css"
    return Response(content=fpath.read_bytes(), media_type="text/css")


@app.post("/api/plot/eval_labels")
async def api_plot_eval_labels(request: Request):
    try:
        payload = await request.json()
        templates = payload.get("templates") or {}
        if not isinstance(templates, dict):
            return Response(content="Invalid templates payload", status_code=400)
        results = await run_nc.io_bound(
            label_formula_engine.evaluate_templates,
            templates,
            dataset_mgr,
            preset_store,
            payload.get("active_var_key"),
            int(payload.get("time_idx") or 0),
            int(payload.get("level_idx") or 0),
            payload.get("dim_indices"),
            payload.get("bbox"),
            payload.get("meta_context"),
        )
        return {"ok": True, "results": results}
    except Exception as exc:
        return Response(content=str(exc), status_code=400)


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
def api_plot_grid(
    var_key: str,
    time_idx: int = 0,
    level_idx: int = 0,
    dim_indices: str = "",
    stride: int = 1,
    crop: str = "",
):
    try:
        parsed_dims = json.loads(dim_indices) if dim_indices else None
        parsed_crop = None
        if crop:
            parts = [float(x) for x in crop.split(",")]
            if len(parts) == 4:
                parsed_crop = tuple(parts)
        raw_bytes, meta = dataset_mgr.get_frame(
            var_key,
            time_idx=time_idx,
            level_idx=level_idx,
            dim_indices=parsed_dims,
            stride=stride,
            crop_bbox=parsed_crop,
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


def _save_dropped_bytes(name: str, data: bytes) -> Path:
    """Persist a drag-and-dropped file into ~/.metplot_cache/dropped_files."""
    safe_name = Path(name or "dropped.bin").name
    dest_dir = Path.home() / ".metplot_cache" / "dropped_files"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / safe_name
    dest.write_bytes(data)
    return dest


@app.post("/api/plot/drop_upload")
async def api_plot_drop_upload(request: Request, name: str = "dropped.bin"):
    """Receive a drag-and-dropped file up to 250 MB and store it in the local cache."""
    body = await request.body()
    if len(body) > 250 * 1024 * 1024:
        return Response(content="Dropped file exceeds 250 MB limit.", status_code=413)
    try:
        dest = await run_nc.io_bound(_save_dropped_bytes, name, body)
        return {"ok": True, "path": str(dest), "ext": dest.suffix.lower()}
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
    global_navbar("/plot")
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
          window._metplotViewCount = 1;
          window._metplotReadPlaybackMemory = function() {
            const now = Date.now();
            if (!window._metplotMemoryRequest || now - window._metplotMemoryAt > 4500) {
              window._metplotMemoryAt = now;
              window._metplotMemoryRequest = fetch('/api/plot/playback-memory').then(r => r.json());
            }
            return window._metplotMemoryRequest;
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
            window._metplotViewCount = Math.max(1, Number(viewCount || 1));
            const jobs = [];
            for (let i = 0; i < Math.max(1, Number(viewCount || 1)); i++) {
              jobs.push(window._metplotCallView(i, fnName, ...args).catch(() => null));
            }
            return Promise.all(jobs).then(res => res[0]);
          };
          window._metplotExportMultiView = async function(viewCount, cols, saveUrl, bgHex, gapPx = 6) {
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
            const gap = n > 1 ? Math.max(0, Math.round(Number(gapPx || 0))) : 0;
            const out = document.createElement('canvas');
            out.width = c * pw + gap * (c - 1);
            out.height = r * ph + gap * (r - 1);
            const ctx = out.getContext('2d');
            ctx.fillStyle = bgHex || '#060b16';
            ctx.fillRect(0, 0, out.width, out.height);
            for (let i = 0; i < n; i++) {
              const col = i % c, row = Math.floor(i / c);
              ctx.drawImage(bmps[i], col * (pw + gap), row * (ph + gap), pw, ph);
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
            const expW = Number(opts.exportWidth || 0), expH = Number(opts.exportHeight || 0);
            const gap = n > 1 ? Math.max(0, Math.round(Number(opts.paneGap ?? 0))) : 0;
            const bbox = (Array.isArray(opts.bbox) && opts.bbox.length === 4) ? opts.bbox : null;
            const paneW = Number(opts.paneWidth || 0) > 0
              ? Math.round(Number(opts.paneWidth))
              : (expW > 0 ? Math.max(320, Math.floor((expW - gap * (c - 1)) / c)) : 0);
            const paneH = Number(opts.paneHeight || 0) > 0
              ? Math.round(Number(opts.paneHeight))
              : (expH > 0 ? Math.max(240, Math.floor((expH - gap * (r - 1)) / r)) : 0);
            const needsViewport = (paneW > 0 && paneH > 0) || Boolean(bbox);
            for (let i = 0; i < n; i++) {
              await window._metplotCallView(i, 'setPlayback', { playing: false, smooth: subframes > 1 });
              if (needsViewport) {
                await window._metplotCallView(i, 'setExportViewport', paneW, paneH, bbox);
              }
            }
            let frameNum = 0;
            const out = document.createElement('canvas');
            const ctx = out.getContext('2d');
            try {
            for (let t = opts.startIdx; t <= opts.endIdx; t++) {
              const kMax = (t < opts.endIdx) ? subframes : 1;
              for (let k = 0; k < kMax; k++) {
                const tf = t + (k / subframes);
                const loads = [];
                for (let i = 0; i < n; i++) {
                  loads.push(window._metplotCallView(i, 'loadTime', tf, false, true));
                }
                await Promise.all(loads);
                const blobs = [];
                for (let i = 0; i < n; i++) {
                  blobs.push(await window._metplotCallView(
                    i,
                    'compositeFrameToBlob',
                    Boolean(opts.includeHud),
                    Boolean(opts.cropDataOnly),
                    bbox,
                    Number(opts.hudScale || 1.0)
                  ));
                }
                const bmps = await Promise.all(blobs.map(b => createImageBitmap(b)));
                const pw = bmps[0].width, ph = bmps[0].height;
                const targetW = (expW > 0 && !opts.cropDataOnly)
                  ? Math.max(2, Math.floor(expW / 2) * 2)
                  : Math.max(2, Math.floor((c * pw + gap * (c - 1)) / 2) * 2);
                const targetH = (expH > 0 && !opts.cropDataOnly)
                  ? Math.max(2, Math.floor(expH / 2) * 2)
                  : Math.max(2, Math.floor((r * ph + gap * (r - 1)) / 2) * 2);
                if (out.width !== targetW || out.height !== targetH) {
                  out.width = targetW;
                  out.height = targetH;
                }
                ctx.fillStyle = bgHex || '#060b16';
                ctx.fillRect(0, 0, out.width, out.height);
                const cellW = (out.width - gap * (c - 1)) / c;
                const cellH = (out.height - gap * (r - 1)) / r;
                for (let i = 0; i < n; i++) {
                  const col = i % c, row = Math.floor(i / c);
                  const cellX = col * (cellW + gap);
                  const cellY = row * (cellH + gap);
                  const drawW = Math.min(cellW, bmps[i].width);
                  const drawH = Math.min(cellH, bmps[i].height);
                  const dx = Math.round(cellX + (cellW - drawW) / 2);
                  const dy = Math.round(cellY + (cellH - drawH) / 2);
                  ctx.drawImage(bmps[i], dx, dy, Math.round(drawW), Math.round(drawH));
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
            } finally {
              if (needsViewport) {
                for (let i = 0; i < n; i++) {
                  await window._metplotCallView(i, 'restoreExportViewport').catch(() => {});
                }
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
                for (let i = 1; i < 4; i++) {
                  const f = document.getElementById(window._metplotFrameId(i));
                  if (f && f.contentWindow && f.contentWindow.MetPlotGL) {
                    f.contentWindow.MetPlotGL.followPlaybackTime(e.data.t, e.data.moving);
                  }
                }
                if (e.data.syncUI !== false) emitEvent('metplot_time_sync', e.data);
              } else if (e.data.type === 'metplot_label_added') {
                emitEvent('metplot_label_added', Object.assign({}, e.data, { viewIdx }));
              } else if (e.data.type === 'metplot_panel_export_png') {
                emitEvent('metplot_panel_export_png', e.data);
              } else if (e.data.type === 'metplot_panel_export_video') {
                emitEvent('metplot_panel_export_video', e.data);
              } else if (e.data.type === 'metplot_point_picked') {
                emitEvent('metplot_point_picked', Object.assign({}, e.data, { viewIdx }));
              } else if (e.data.type === 'metplot_xsec_picked') {
                emitEvent('metplot_xsec_picked', e.data);
              } else if (e.data.type === 'metplot_figure_state') {
                if (viewIdx === 0) emitEvent('metplot_figure_state', e.data);
              } else if (e.data.type === 'metplot_pick_cancelled') {
                emitEvent('metplot_pick_cancelled', e.data);
              } else if (e.data.type === 'metplot_playback_ended') {
                if (viewIdx === 0) emitEvent('metplot_playback_ended', e.data);
              } else if (e.data.type === 'metplot_file_dropped') {
                emitEvent('metplot_file_dropped', e.data);
              }
            });
          }
        </script>
        """
    )

    ps = SimpleNamespace(
        meta=None,
        session_ready=False,
        loaded_files=[],    # list[str] of opened/merged file paths for .metplot project save
        layers=[],
        active_id=None,
        solo_id=None,
        pick_mode=None,
        next_layer_num=1,
        time_float=0.0,
        num_times=1,
        time_clock_id="auto",
        clock_layer_id=None,
        master_times=[],
        has_time_mismatch=False,
        playing=False,
        steps_per_sec=2.0,
        smooth_interp=True,
        loop_mode="loop",
        trim_enabled=False,
        trim_start=0,
        trim_end=0,
        syncing_slider=False,
        syncing_editor=False,
        basemap="OpenStreetMap",
        tile_overlays=[],
        loading_frame=False,
        pending_render=False,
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
        traj_follow_cam=False,
        traj_cfg={
            "u_key": "",
            "v_key": "",
            "w_key": "",
            "use_3d": True,
            "direction": "forward",
            "dim_indices": {},
            "start_pressure_hpa": None,
            "level_dim": None,
            "cluster": False,
            "vertical_cluster": False,
            "max_days": 5.0,
            "color_mode": "pressure",
        },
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
        proj_cfg=dict(DEFAULT_PROJECTION_CONFIG),
        syncing_proj=False,
    )

    proj_ui: dict[str, Any] = {}
    mv_proj_selects: dict[int, Any] = {}

    def _guard_flag(flag_getter, handler):
        """Wrap a UI change handler so programmatic set_value() while a sync flag is True is ignored synchronously."""
        def _wrapped(e):
            if flag_getter():
                return None
            return handler(e)
        return _wrapped

    def _guard_editor(handler):
        """Guard a Style-tab handler against programmatic set_value() while ps.syncing_editor is True."""
        return _guard_flag(lambda: ps.syncing_editor, handler)

    def _guard_slider(handler):
        """Guard a timeline slider handler against programmatic set_value() while ps.syncing_slider is True."""
        return _guard_flag(lambda: ps.syncing_slider, handler)

    def _guard_proj(handler):
        """Guard a projection handler against programmatic set_value() while ps.syncing_proj is True."""
        return _guard_flag(lambda: ps.syncing_proj, handler)

    def _format_meridian_text(lon_deg: float) -> str:
        """Format central meridian longitude into a readable compass label."""
        val = int(round(float(lon_deg)))
        if val == 0:
            return "0°"
        if abs(val) >= 180:
            return "180°"
        return f"{val}°E" if val > 0 else f"{-val}°W"

    def _format_polar_cutoff_text(min_lat: float, mode: str) -> str:
        """Format bounding latitude range for North or South Polar Stereographic."""
        v = int(round(float(min_lat)))
        if v <= 0:
            return "0° (Full Hemisphere)"
        hem = "S" if mode == "polar_south" else "N"
        return f"{v}°{hem} – 90°{hem}"

    def _proj_payload(mode_override: str | None = None, reset: bool = False) -> dict[str, Any]:
        """Build a normalized JS setProjection payload from current projection settings."""
        cfg = normalize_projection_config(ps.proj_cfg)
        if mode_override:
            cfg["mode"] = mode_override
        if reset:
            cfg["reset"] = True
        return cfg

    def _sync_proj_ui_widgets() -> None:
        """Synchronize Tab 3, toolbar, and pane 0 projection widgets with ps.proj_cfg."""
        cfg = normalize_projection_config(ps.proj_cfg)
        ps.proj_cfg = cfg
        mode = cfg["mode"]
        is_non_merc = mode != "mercator"
        is_polar = mode in ("polar_north", "polar_south")
        ps.syncing_proj = True
        try:
            for key in ("proj_sel", "toolbar_proj_sel"):
                widget = proj_ui.get(key)
                if widget is not None and widget.value != mode:
                    widget.set_value(mode)
            pane0_sel = mv_proj_selects.get(0)
            if pane0_sel is not None and pane0_sel.value != mode:
                pane0_sel.set_value(mode)
            if proj_ui.get("non_merc_box") is not None:
                proj_ui["non_merc_box"].set_visibility(is_non_merc)
            if proj_ui.get("polar_only_box") is not None:
                proj_ui["polar_only_box"].set_visibility(is_polar)
            if proj_ui.get("grat_lbl_sw") is not None:
                proj_ui["grat_lbl_sw"].set_visibility(is_polar)
                proj_ui["grat_lbl_sw"].set_value(bool(cfg["showGratLabels"]))
            if proj_ui.get("clon_slider") is not None:
                proj_ui["clon_slider"].set_value(float(cfg["centerLon"]))
            if proj_ui.get("clon_lbl") is not None:
                proj_ui["clon_lbl"].set_text(_format_meridian_text(cfg["centerLon"]))
            if proj_ui.get("minlat_slider") is not None:
                proj_ui["minlat_slider"].set_value(float(cfg["polarMinLat"]))
            if proj_ui.get("minlat_lbl") is not None:
                proj_ui["minlat_lbl"].set_text(_format_polar_cutoff_text(cfg["polarMinLat"], mode))
            if proj_ui.get("grat_sw") is not None:
                proj_ui["grat_sw"].set_value(bool(cfg["showGraticule"]))
            if proj_ui.get("grat_sp_sel") is not None:
                proj_ui["grat_sp_sel"].set_value(cfg["gratSpacing"])
            if proj_ui.get("rim_sel") is not None:
                proj_ui["rim_sel"].set_value(cfg["rimStyle"])
            if proj_ui.get("backdrop_sel") is not None:
                proj_ui["backdrop_sel"].set_value(cfg["discBackdrop"])
        finally:
            ps.syncing_proj = False

    def _push_projection_cfg(view_idx: int | None = None, reset: bool = False) -> None:
        """Push projection styling and orientation to one or all non-Mercator views."""
        if view_idx is not None:
            pr = ps.mv_views[view_idx].get("proj", ps.proj_cfg.get("mode", "mercator"))
            payload = _proj_payload(mode_override=pr, reset=reset)
            _run_js(f"window._metplotCallView({view_idx}, 'setProjection', {json.dumps(payload)})")
            return
        for vi in range(_mv_count()):
            pr = ps.mv_views[vi].get("proj", "mercator")
            if vi == 0 or pr != "mercator":
                payload = _proj_payload(mode_override=pr, reset=reset)
                _run_js(f"window._metplotCallView({vi}, 'setProjection', {json.dumps(payload)})")

    def _set_primary_projection(mode: str, reset: bool = True, persist: bool = True) -> None:
        """Update primary view projection mode, sync all UI selectors, and notify WebGL."""
        norm = normalize_projection_config({**ps.proj_cfg, "mode": mode})
        ps.proj_cfg = norm
        ps.mv_views[0]["proj"] = norm["mode"]
        _sync_proj_ui_widgets()
        _push_projection_cfg(view_idx=0, reset=reset)
        if persist:
            _save_session_snapshot(persist_disk=False)

    busy_ui: dict = {
        "row": None,
        "lbl": None,
        "bar": None,
        "overlay": None,
        "ov_lbl": None,
        "ov_bar": None,
        "ov_det": None,
    }

    def set_busy(msg: str | None, progress: float | None = None, detail: str | None = None) -> None:
        """Show or hide the toolbar busy pill and optional floating progress bar overlay."""
        row = busy_ui.get("row")
        lbl = busy_ui.get("lbl")
        bar = busy_ui.get("bar")
        ov = busy_ui.get("overlay")
        ov_lbl = busy_ui.get("ov_lbl")
        ov_bar = busy_ui.get("ov_bar")
        ov_det = busy_ui.get("ov_det")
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

    def _all_cmap_names():
        return list(BUILTIN_COLORMAPS.keys()) + list(custom_colormaps.keys())

    def _get_cmap_stops(name: str, reverse: bool = False):
        """Return normalized colormap stops, optionally reversed."""
        if name in custom_colormaps:
            base = custom_colormaps[name]["stops"]
        else:
            base = BUILTIN_COLORMAPS.get(name, BUILTIN_COLORMAPS["Turbo"])
        return reverse_cmap_stops(base) if reverse else base

    def _get_var_info(var_key: str):
        if not ps.meta:
            return None
        return next((v for v in ps.meta["variables"] if v["key"] == var_key), None)

    def _active_layer():
        return next((l for l in ps.layers if l["id"] == ps.active_id), None)

    def _layer_times(layer: dict) -> list[str]:
        if not layer or layer.get("type") == "trajectory":
            return []
        vk = layer.get("varKey") if layer.get("type") == "scalar" else layer.get("uVarKey")
        vi = _get_var_info(vk)
        return list(vi["times"]) if vi and vi.get("times") else []

    def _refresh_master_timeline() -> int:
        clock_id, master_times, has_mismatch = resolve_master_timeline(
            ps.layers,
            lambda vk: (vi["times"] if (vi := _get_var_info(vk)) else []),
            clock_id=ps.time_clock_id,
        )
        ps.clock_layer_id = clock_id
        ps.master_times = master_times
        ps.has_time_mismatch = has_mismatch
        return max(1, len(master_times))

    def _max_times():
        return _refresh_master_timeline()

    def _serialize_layer(l: dict) -> dict:
        out = dict(l)
        if l["type"] == "scalar":
            out["cmapStops"] = _get_cmap_stops(l["cmapName"], bool(l.get("cmapReverse", False)))
            out["lineColor"] = [0.08, 0.08, 0.08] if l["lineColorName"] == "Dark" else [0.96, 0.96, 0.96]
        if l.get("type") != "trajectory":
            l_times = _layer_times(l)
            out["numTimes"] = max(1, len(l_times))
            t_match = str(l.get("timeMatch", "auto") or "auto")
            out["timeMatch"] = t_match
            out["timeMap"] = (
                build_layer_time_map(ps.master_times, l_times, mode=t_match)
                if ps.master_times
                else None
            )
            out["isClockDriver"] = bool(ps.clock_layer_id and l.get("id") == ps.clock_layer_id)
        return out

    def _mv_count() -> int:
        return {"1": 1, "1x2": 2, "2x1": 2, "2x2": 4}.get(ps.mv_layout, 1)

    def _mv_cols() -> int:
        return {"1": 1, "1x2": 2, "2x1": 1, "2x2": 2}.get(ps.mv_layout, 1)

    def _specs_for_view(view_idx: int) -> tuple[list[dict], str | None]:
        vcfg = ps.mv_views[view_idx] if view_idx < len(ps.mv_views) else {"layer": "__all__"}
        chosen = vcfg.get("layer", "__all__")
        solo_exists = bool(ps.solo_id and any(l["id"] == ps.solo_id for l in ps.layers))
        if ps.solo_id and not solo_exists:
            ps.solo_id = None

        def _apply_solo(layer_dict: dict) -> dict:
            ser = _serialize_layer(layer_dict)
            if solo_exists:
                ser["visible"] = (layer_dict["id"] == ps.solo_id)
            return ser

        traj_for_view = [
            _apply_solo(l)
            for l in ps.layers
            if l.get("type") == "trajectory" and str(l.get("targetView", "all")) in ("all", str(view_idx))
        ]
        if chosen and chosen != "__all__":
            matched = [l for l in ps.layers if l["id"] == chosen]
            if matched:
                base = [_serialize_layer(dict(matched[0], visible=True))]
                if matched[0].get("type") != "trajectory":
                    base.extend(traj_for_view)
                return base, matched[0]["id"]
        non_traj = [_apply_solo(l) for l in ps.layers if l.get("type") != "trajectory"]
        return non_traj + traj_for_view, ps.active_id

    async def sync_view_to_gl(view_idx: int, fit_bounds: bool = False):
        specs, act_id = _specs_for_view(view_idx)
        res = None
        try:
            res = await _run_js(
                f"window._metplotCallView({view_idx}, 'syncLayers', {json.dumps(specs)}, {json.dumps(act_id)}, "
                f"{int(ps.num_times)}, {json.dumps(fit_bounds)}, {int((ps.meta or {}).get('frame_generation', 0))})",
                timeout=20.0,
            )
        except TimeoutError:
            _run_js(
                f"window._metplotCallView({view_idx}, 'syncLayers', {json.dumps(specs)}, {json.dumps(act_id)}, "
                f"{int(ps.num_times)}, {json.dumps(fit_bounds)}, {int((ps.meta or {}).get('frame_generation', 0))})"
            )
        if specs and ps.time_float > 0:
            _run_js(f"window._metplotCallView({view_idx}, 'loadTime', {float(ps.time_float)}, false)")
        return res

    async def sync_layers_to_gl(fit_bounds: bool = False):
        ps.num_times = _max_times()
        max_idx = max(0, ps.num_times - 1)
        if ps.time_float > max_idx:
            ps.time_float = float(max_idx)
        time_slider.props(f"max={max_idx}")
        ps.syncing_slider = True
        try:
            time_slider.set_value(round(ps.time_float, 2))
        finally:
            ps.syncing_slider = False
        if ps.trim_end <= 0 or ps.trim_end > max_idx:
            ps.trim_end = max_idx
        if ps.trim_start > ps.trim_end:
            ps.trim_start = 0
        _refresh_trim_controls()
        _refresh_clock_selector()
        _refresh_mv_layer_dropdowns()
        _update_time_badges()
        n = _mv_count()
        await _run_js(f"window._metplotViewCount = {n}")
        first_meta = None
        for vi in range(n):
            m = await sync_view_to_gl(vi, fit_bounds=(fit_bounds and vi == 0))
            if vi == 0:
                first_meta = m
        _save_session_snapshot(persist_disk=False)
        return first_meta

    async def push_layer_style(layer: dict):
        if not layer:
            return
        patch = _serialize_layer(layer)
        _run_js(
            f"window._metplotCallAll({_mv_count()}, 'updateLayerStyle', {json.dumps(layer['id'])}, {json.dumps(patch)})"
        )
        _save_session_snapshot(persist_disk=False)

    async def push_playback():
        max_idx = max(0, int(ps.num_times) - 1)
        t_start = max(0, min(max_idx, int(ps.trim_start))) if ps.trim_enabled else 0
        t_end = max(t_start, min(max_idx, int(ps.trim_end))) if ps.trim_enabled else None
        cfg0 = {
            "playing": bool(ps.playing),
            "stepsPerSec": float(ps.steps_per_sec),
            "smooth": bool(ps.smooth_interp),
            "numTimes": int(ps.num_times),
            "loopMode": str(ps.loop_mode or "loop"),
            "trimStart": t_start,
            "trimEnd": t_end,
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

    def _resolve_step_time_label(idx_i: int) -> str:
        """Look up a formatted valid-time label for step idx_i from the master clock or loaded datasets."""
        if ps.master_times and 0 <= idx_i < len(ps.master_times):
            return str(ps.master_times[idx_i])
        for layer in ps.layers:
            for key in (layer.get("varKey"), layer.get("uVarKey"), layer.get("vVarKey")):
                if key and key in dataset_mgr.variables:
                    times = dataset_mgr.variables[key].times
                    if times and 0 <= idx_i < len(times):
                        return str(times[idx_i])
        for entry in dataset_mgr.variables.values():
            if entry.times and 0 <= idx_i < len(entry.times):
                return str(entry.times[idx_i])
        return ""

    def _update_time_badges(time_label: str = "") -> None:
        """Immediately synchronize the step counter badge and date readout with ps.time_float."""
        n_times = max(1, int(ps.num_times))
        idx_i = max(0, min(n_times - 1, int(ps.time_float)))
        step_badge.set_text(f"Step {idx_i + 1} / {n_times}")
        resolved = time_label or _resolve_step_time_label(idx_i)
        time_readout.set_text(resolved or "--")

    async def render_current_time(fit_bounds: bool = False):
        if not ps.layers and not ps.trajectories:
            _update_time_badges()
            return
        if ps.loading_frame:
            ps.pending_render = True
            return
        ps.loading_frame = True
        try:
            while True:
                ps.pending_render = False
                target_t = float(ps.time_float)
                meta = await _run_js(
                    f"window._metplotCallAll({_mv_count()}, 'loadTime', {target_t}, {json.dumps(fit_bounds)})",
                    timeout=15.0,
                )
                fit_bounds = False
                t_label = meta.get("timeLabel", "") if isinstance(meta, dict) else ""
                _update_time_badges(t_label)
                if not ps.pending_render:
                    break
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
        step_badge.set_text(f"Step {idx_disp} / {n_times}")
        resolved = tlabel or _resolve_step_time_label(max(0, idx_disp - 1))
        time_readout.set_text(resolved or "--")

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
        ps.pick_mode = None
        _refresh_pick_buttons()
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
                set_busy(
                    f"Tracing {mode_lbl}... {pct}%",
                    progress=frac,
                    detail=f"Step {dn}/{tot} • {det}" if det else f"Step {dn}/{tot}",
                )

            set_busy(f"Tracing {mode_lbl}... 0%", progress=0.0, detail="Initializing...")
            prog_timer = ui.timer(0.1, _poll_traj_progress)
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
                    cfg.get("w_key") if use_3d else None,
                    cfg.get("start_pressure_hpa") if use_3d else None,
                    cfg.get("level_dim") if use_3d else None,
                    bool(cfg.get("vertical_cluster", False)) if use_3d else False,
                    _on_traj_progress,
                )
                lid = f"traj_{ps.next_layer_num}"
                ps.next_layer_num += 1
                d_short = {"forward": "Fwd", "backward": "Bwd", "both": "Fwd+Bwd"}.get(cfg.get("direction", "forward"), "Traj")
                tv = str(vi_clicked) if _mv_count() > 1 else "all"
                p_tag = ""
                if res.get("is3D") and res.get("startPressure") is not None:
                    p0_lbl = int(round(float(res["startPressure"])))
                    p_tag = f" 3D {p0_lbl}hPa"
                color_mode = cfg.get("color_mode") or ("pressure" if res.get("is3D") else "time")
                ps.layers.append({
                    "id": lid,
                    "type": "trajectory",
                    "visible": True,
                    "opacity": 1.0,
                    "colorMode": color_mode,
                    "customName": f"Traj ({d_short}{p_tag}) {lat:.1f}°, {lon:.1f}°",
                    "targetView": tv,
                    "trajData": res,
                })
                ps.active_id = lid
                render_layer_stack()
                populate_style_editor()
                await sync_layers_to_gl(fit_bounds=False)
                _run_js(f"window._metplotCallAll({_mv_count()}, 'setTrajFollowCam', {json.dumps(ps.traj_follow_cam)})")
                follow_cam_sw.set_visibility(True)
                follow_cam_sw.set_value(ps.traj_follow_cam)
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
                set_busy(None)

    async def _on_xsec_picked(e):
        ps.pick_mode = None
        _refresh_pick_buttons()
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

    studio_ref: dict[str, Any] = {"ctrl": None}

    def _on_figure_state(e):
        ctrl = studio_ref.get("ctrl")
        if ctrl is not None:
            ctrl.handle_iframe_state(e.args or {})
            _save_session_snapshot()

    def _refresh_pick_buttons() -> None:
        """Update visual active styling on the map-pick analysis tool buttons."""
        mapping = {
            "meteogram": analysis_btns.get("meteogram"),
            "skewt": analysis_btns.get("skewt"),
            "xsec": analysis_btns.get("xsec"),
        }
        for key, btn in mapping.items():
            if btn is None:
                continue
            if ps.pick_mode == key:
                btn.props("color=cyan-7")
            else:
                btn.props("color=grey-9")

    def _on_pick_cancelled(_=None) -> None:
        ps.pick_mode = None
        _refresh_pick_buttons()
        if ps.place_label_mode:
            ps.place_label_mode = False
            place_lbl_btn.props("color=grey-9")
            place_lbl_btn.set_text("Click Map to Place Label")
        _run_js(f"window._metplotCallAll({_mv_count()}, 'setAnalysisPickMode', null)")
        _run_js(f"window._metplotCallAll({_mv_count()}, 'setLabelPlacementMode', false, '', '#ffffff')")

    def _on_playback_ended(e) -> None:
        ps.playing = False
        play_btn.props("icon=play_arrow")
        data = e.args or {}
        if "t" in data:
            ps.time_float = float(data["t"])
            ps.syncing_slider = True
            try:
                time_slider.set_value(round(ps.time_float, 2))
            finally:
                ps.syncing_slider = False

    async def _apply_cpt_file_path(fpath: str) -> None:
        layer = _active_layer()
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
            sc_cmap_select.set_options(_all_cmap_names())
            layer["cmapName"] = parsed["name"]
            layer["vmin"] = round(parsed["vmin"], 4)
            layer["vmax"] = round(parsed["vmax"], 4)
            populate_style_editor()
            render_layer_stack()
            await push_layer_style(layer)
            ui.notify(f"Loaded {parsed['name']} (bounds: {layer['vmin']} .. {layer['vmax']})", type="positive")
        except Exception as exc:
            ui.notify(f"Invalid CPT file: {exc}", type="negative")

    async def _on_file_dropped(e) -> None:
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
            await _apply_cpt_file_path(fpath)
        elif ext == ".metplot":
            try:
                proj = json.loads(Path(fpath).read_text(encoding="utf-8"))
                skipped = await _apply_plot_snapshot(proj, is_session_restore=False)
                preset_store.add_recent_project(fpath)
                _save_session_snapshot()
                msg = f"Applied template {Path(fpath).name}"
                if skipped:
                    msg += f" (unmatched: {', '.join(skipped)})"
                ui.notify(msg, type="positive" if not skipped else "warning")
            except Exception as exc:
                ui.notify(f"Invalid .metplot template: {exc}", type="negative")
        elif ext in (".nc", ".nc4", ".grib", ".grib2", ".grb", ".grb2"):
            await load_dataset_path(fpath, append=False)
        else:
            ui.notify(f"Unsupported dropped file type: {ext or 'unknown'}", type="warning")

    ui.on("metplot_time_sync", _on_time_sync)
    ui.on("metplot_label_added", _on_label_added)
    ui.on("metplot_panel_export_png", _on_panel_export_png)
    ui.on("metplot_panel_export_video", _on_panel_export_video)
    ui.on("metplot_point_picked", _on_point_picked)
    ui.on("metplot_xsec_picked", _on_xsec_picked)
    ui.on("metplot_figure_state", _on_figure_state)
    ui.on("metplot_pick_cancelled", _on_pick_cancelled)
    ui.on("metplot_playback_ended", _on_playback_ended)
    ui.on("metplot_file_dropped", _on_file_dropped)

    # ---------------- Layer Factory & Management ----------------
    def _default_dim_indices(vinfo: dict | None) -> dict[str, int]:
        if not vinfo:
            return {}
        return {ed["dim"]: 0 for ed in (vinfo.get("extra_dims") or [])}

    def _make_scalar_layer(var_key: str, mode: int = 0, opacity: float = 1.0) -> dict:
        vinfo = _get_var_info(var_key)
        lid = f"layer_{ps.next_layer_num}"
        ps.next_layer_num += 1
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
            "dimIndices": _default_dim_indices(vinfo),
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
            "streamArrows": False,
            "streamSpeed": 1.0,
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

    def _refresh_var_dropdowns():
        if not ps.meta:
            return
        var_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
        sc_var_select.set_options(var_opts)
        w_u_select.set_options(var_opts)
        w_v_select.set_options(var_opts)

    def _dlg_ctx() -> SimpleNamespace:
        return SimpleNamespace(
            ps=ps,
            run_js=_run_js,
            mv_count=_mv_count,
            mv_cols=_mv_cols,
            mv_ui_state=mv_ui_state,
            get_var_info=_get_var_info,
            active_layer=_active_layer,
            all_cmap_names=_all_cmap_names,
            make_scalar_layer=_make_scalar_layer,
            make_wind_layer=_make_wind_layer,
            autoscale_layer_frame=_autoscale_layer_frame,
            add_scalar_layer_action=add_scalar_layer_action,
            render_layer_stack=render_layer_stack,
            populate_style_editor=populate_style_editor,
            sync_layers_to_gl=sync_layers_to_gl,
            push_layer_style=push_layer_style,
            push_playback=push_playback,
            refresh_var_dropdowns=_refresh_var_dropdowns,
            set_busy=set_busy,
            sidebar_tabs=sidebar_tabs,
            plot_preset_sel=plot_preset_sel,
            play_btn=play_btn,
            follow_cam_sw=follow_cam_sw,
            load_trajectory_demo_action=load_trajectory_demo_action,
        )

    async def open_add_wind_dialog():
        await plot_dialogs.open_add_wind_dialog(_dlg_ctx())

    async def open_formula_dialog():
        await plot_dialogs.open_formula_dialog(_dlg_ctx())

    async def open_script_dialog():
        await open_script_studio_dialog(_dlg_ctx())

    async def open_save_plot_preset_dialog():
        await plot_dialogs.open_save_plot_preset_dialog(_dlg_ctx())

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
                    "clipOutOfRange", "maskBelow", "maskThreshold", "cmapName", "cmapReverse", "formulaExpr",
                    "reliefEnabled", "reliefStrength", "reliefAzimuth", "reliefElevation",
                    "reliefStyle", "reliefVolumetric",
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
        set_busy(f"Loading {Path(path_str).name}...")
        try:
            meta = await run_nc.io_bound(dataset_mgr.load_file, path_str, append)
        except Exception as exc:
            status_label.set_text("Load failed")
            ui.notify(f"Failed to load file: {exc}", type="negative")
            return
        finally:
            set_busy(None)

        empty_state_overlay.set_visibility(False)
        ps.meta = meta
        if Path(path_str).exists():
            preset_store.add_recent_file(path_str)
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

    async def load_trajectory_demo_action():
        ps.playing = False
        play_btn.props("icon=play_arrow")
        await push_playback()
        status_label.set_text("Generating 4D Omega Baroclinic Demo...")
        set_busy("Generating 4D Baroclinic Cyclone + Omega Demo...")
        try:
            meta, demo_cfg = await run_nc.io_bound(dataset_mgr.load_trajectory_demo)
            empty_state_overlay.set_visibility(False)
            ps.meta = meta
            ps.loaded_files = [meta["file_path"]]
            file_path_input.set_value(meta["file_path"])
            status_label.set_text(f"Loaded: {meta['file_name']} ({len(meta['variables'])} vars)")

            var_opts = {v["key"]: v["label"] for v in meta["variables"]}
            sc_var_select.set_options(var_opts)
            w_u_select.set_options(var_opts)
            w_v_select.set_options(var_opts)

            ps.layers = []
            ps.time_float = 0.0

            w_layer = _make_scalar_layer(demo_cfg["bg_var_key"], mode=0, opacity=0.82)
            w_layer["customName"] = "500 hPa Omega ω (Pa/s)"
            w_layer["cmapName"] = "Coolwarm"
            w_layer["dimIndices"] = {"isobaricInhPa": demo_cfg["bg_level_idx"]}
            w_layer["vmin"] = -1.2
            w_layer["vmax"] = 1.2
            ps.layers.append(w_layer)

            gh_layer = _make_scalar_layer(demo_cfg["gh_var_key"], mode=4, opacity=0.9)
            gh_layer["customName"] = "500 hPa Geopotential Contours"
            gh_layer["dimIndices"] = {"isobaricInhPa": demo_cfg["bg_level_idx"]}
            gh_layer["showContours"] = True
            gh_layer["showLabels"] = True
            gh_layer["contourLevels"] = 12
            await _autoscale_layer_frame(gh_layer, 0)
            ps.layers.append(gh_layer)

            ps.traj_cfg = {
                "u_key": demo_cfg["u_key"],
                "v_key": demo_cfg["v_key"],
                "w_key": demo_cfg["w_key"],
                "use_3d": True,
                "direction": demo_cfg["direction"],
                "dim_indices": {"isobaricInhPa": 2},
                "start_pressure_hpa": demo_cfg["start_pressure_hpa"],
                "level_dim": "isobaricInhPa",
                "cluster": bool(demo_cfg["cluster"]),
                "vertical_cluster": bool(demo_cfg["vertical_cluster"]),
                "max_days": float(demo_cfg["max_days"]),
                "color_mode": "pressure",
            }

            demo_prog = {"done": 0, "total": 1, "detail": "Tracing 3D Omega Demo..."}

            def _on_demo_progress(done: int, total: int, detail: str) -> None:
                demo_prog["done"] = int(done)
                demo_prog["total"] = max(1, int(total))
                demo_prog["detail"] = str(detail)

            def _poll_demo_progress() -> None:
                dn = demo_prog["done"]
                tot = demo_prog["total"]
                frac = max(0.0, min(1.0, dn / tot))
                pct = int(round(frac * 100))
                det = demo_prog["detail"]
                set_busy(
                    f"Tracing 3D Omega Demo... {pct}%",
                    progress=frac,
                    detail=f"Step {dn}/{tot} • {det}" if det else f"Step {dn}/{tot}",
                )

            set_busy("Tracing 3D Omega Demo... 0%", progress=0.0, detail="Initializing...")
            demo_timer = ui.timer(0.1, _poll_demo_progress)
            try:
                traj_res = await run_nc.io_bound(
                    dataset_mgr.compute_air_trajectory,
                    demo_cfg["u_key"],
                    demo_cfg["v_key"],
                    demo_cfg["start_lat"],
                    demo_cfg["start_lon"],
                    demo_cfg["start_time_idx"],
                    demo_cfg["direction"],
                    {"isobaricInhPa": 2},
                    6,
                    bool(demo_cfg["cluster"]),
                    float(demo_cfg["max_days"]),
                    demo_cfg["w_key"],
                    demo_cfg["start_pressure_hpa"],
                    "isobaricInhPa",
                    bool(demo_cfg["vertical_cluster"]),
                    _on_demo_progress,
                )
            finally:
                demo_timer.cancel()
            lid = f"traj_{ps.next_layer_num}"
            ps.next_layer_num += 1
            ps.layers.append({
                "id": lid,
                "type": "trajectory",
                "visible": True,
                "opacity": 1.0,
                "colorMode": "pressure",
                "customName": "WCB 3D Omega Demo (850 hPa)",
                "targetView": "all",
                "trajData": traj_res,
            })
            ps.active_id = lid
            ps.num_times = _max_times()
            render_layer_stack()
            populate_style_editor()
            await sync_layers_to_gl(fit_bounds=True)
            follow_cam_sw.set_visibility(True)
            follow_cam_sw.set_value(ps.traj_follow_cam)
            dp = traj_res.get("deltaPressure", 0.0)
            ui.notify(
                f"3D Omega Demo ready! Warm Conveyor Belt parcel ΔP {dp:+.0f} hPa — press Play or open Vertical Profile.",
                type="positive",
            )
        except Exception as exc:
            ui.notify(f"Failed to load 3D Omega Demo: {exc}", type="negative")
        finally:
            set_busy(None)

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
        await _apply_cpt_file_path(fpath)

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
        max_idx = ps.num_times - 1
        lo_idx = max(0, min(max_idx, int(ps.trim_start))) if ps.trim_enabled else 0
        hi_idx = max(lo_idx, min(max_idx, int(ps.trim_end))) if ps.trim_enabled else max_idx
        span = max(1, hi_idx - lo_idx + 1)
        base = int(round(ps.time_float))
        next_idx = lo_idx + ((base - lo_idx + delta) % span)
        ps.time_float = float(next_idx)
        ps.syncing_slider = True
        try:
            time_slider.set_value(ps.time_float)
        finally:
            ps.syncing_slider = False
        await render_current_time()

    # ---------------- Export Dialog ----------------
    async def open_export_dialog():
        await plot_dialogs.open_export_dialog(_dlg_ctx())

    # ---------------- Dynamic UI Builders (Layer Stack, Style Editor, Labels) ----------------
    def render_layer_stack():
        """Render stacked layer cards with colormap accent strips, Solo, Duplicate, and Style jump."""
        layer_stack_col.clear()
        with layer_stack_col:
            if not ps.layers:
                ui.label("No layers yet. Open a NetCDF/GRIB file to start.").style("font-size: 12px; color: #71717a;")
                return
            for rev_i, layer in enumerate(reversed(ps.layers)):
                real_idx = len(ps.layers) - 1 - rev_i
                is_active = (layer["id"] == ps.active_id)
                is_solo = (ps.solo_id == layer["id"])
                dimmed = bool(ps.solo_id and not is_solo) or (not layer.get("visible", True))
                border = "1px solid #ef4444" if is_active else ("1px solid #f59e0b" if is_solo else "1px solid #27272a")
                bg = "#27272a" if is_active else "#1f1f23"
                opacity_css = "0.55" if dimmed else "1.0"

                if layer["type"] == "trajectory":
                    accent_bg = "linear-gradient(90deg, #a855f7, #ec4899)"
                elif layer["type"] == "wind":
                    accent_bg = "linear-gradient(90deg, #0ea5e9, #38bdf8)"
                elif layer.get("mode") == 4:
                    accent_bg = "repeating-linear-gradient(90deg, #94a3b8 0 6px, transparent 6px 10px)"
                else:
                    accent_bg = cmap_stops_to_css_gradient(
                        _get_cmap_stops(layer.get("cmapName", "Turbo")),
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
                                ps.active_id = lid
                                render_layer_stack()
                                populate_style_editor()
                                _run_js(f"window._metplotCall('setActiveLayer', {json.dumps(lid)})")

                            with ui.column().style("gap: 1px; flex: 1; min-width: 0;").on("click", _select_layer):
                                if layer["type"] == "trajectory":
                                    tv = str(layer.get("targetView", "all"))
                                    badge = "TRAJ" + (f" • V{int(tv) + 1}" if tv != "all" else " • ALL")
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
                                render_layer_stack()
                                await sync_layers_to_gl(fit_bounds=False)

                            async def _toggle_solo(lid=layer["id"]):
                                ps.solo_id = None if ps.solo_id == lid else lid
                                render_layer_stack()
                                await sync_layers_to_gl(fit_bounds=False)

                            async def _jump_style(lid=layer["id"]):
                                ps.active_id = lid
                                render_layer_stack()
                                populate_style_editor()
                                _run_js(f"window._metplotCall('setActiveLayer', {json.dumps(lid)})")
                                sidebar_tabs.set_value("Style")

                            async def _duplicate_layer(l=layer):
                                cloned = copy.deepcopy(l)
                                prefix = "wind" if cloned.get("type") == "wind" else ("traj" if cloned.get("type") == "trajectory" else "layer")
                                cloned["id"] = f"{prefix}_{ps.next_layer_num}"
                                ps.next_layer_num += 1
                                base_name = cloned.get("customName") or cloned.get("varKey") or "Layer"
                                cloned["customName"] = f"{base_name} (Copy)"
                                ps.layers.append(cloned)
                                ps.active_id = cloned["id"]
                                render_layer_stack()
                                populate_style_editor()
                                await sync_layers_to_gl(fit_bounds=False)

                            async def _move(idx=real_idx, delta=1):
                                target = idx + delta
                                if 0 <= target < len(ps.layers):
                                    ps.layers[idx], ps.layers[target] = ps.layers[target], ps.layers[idx]
                                    render_layer_stack()
                                    await sync_layers_to_gl(fit_bounds=False)

                            async def _remove(lid=layer["id"]):
                                ps.layers = [x for x in ps.layers if x["id"] != lid]
                                if ps.solo_id == lid:
                                    ps.solo_id = None
                                if ps.active_id == lid:
                                    ps.active_id = ps.layers[-1]["id"] if ps.layers else None
                                if not any(x.get("type") == "trajectory" for x in ps.layers):
                                    ps.traj_follow_cam = False
                                    follow_cam_sw.set_value(False)
                                    follow_cam_sw.set_visibility(False)
                                    _run_js(f"window._metplotCallAll({_mv_count()}, 'setTrajFollowCam', false)")
                                render_layer_stack()
                                populate_style_editor()
                                await sync_layers_to_gl(fit_bounds=False)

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
                    with_input=True,
                    on_change=_guard_editor(_on_dim_change),
                ).props("dense outlined").classes("w-full")

    def populate_style_editor():
        layer = _active_layer()
        ps.syncing_editor = True
        try:
            if not layer:
                style_header.set_text("No active layer selected")
                scalar_editor_col.set_visibility(False)
                wind_editor_col.set_visibility(False)
                traj_editor_col.set_visibility(False)
                return

            style_header.set_text(f"Editing: {layer.get('customName', layer['id'])}")
            if layer["type"] == "trajectory":
                scalar_editor_col.set_visibility(False)
                wind_editor_col.set_visibility(False)
                traj_editor_col.set_visibility(True)
                tr_name_input.set_value(layer.get("customName", "Trajectory"))
                tr_view_sel.set_value(str(layer.get("targetView", "all")))
                tr_color_sel.set_value(str(layer.get("colorMode", "pressure" if (layer.get("trajData") or {}).get("is3D") else "time")))
                tr_opacity_slider.set_value(float(layer.get("opacity", 1.0)))
                tr_opacity_lbl.set_text(f"{int(round(float(layer.get('opacity', 1.0)) * 100))}%")
                return
            traj_editor_col.set_visibility(False)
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
                sc_time_match_sel.set_value(str(layer.get("timeMatch", "auto") or "auto"))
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
                sc_cmap_rev_switch.set_value(bool(layer.get("cmapReverse", False)))
                _refresh_cmap_preview(layer["cmapName"], bool(layer.get("cmapReverse", False)))
                sc_vmin_input.set_value(layer["vmin"])
                sc_vmax_input.set_value(layer["vmax"])
                sc_clip_switch.set_value(layer["clipOutOfRange"])
                sc_mask_switch.set_value(layer.get("maskBelow", False))
                sc_mask_thresh_input.set_value(layer.get("maskThreshold", 0.0))
                rel_on = bool(layer.get("reliefEnabled", False))
                rel_str = float(layer.get("reliefStrength", 1.2))
                rel_az = int(round(float(layer.get("reliefAzimuth", 315))))
                rel_el = int(round(float(layer.get("reliefElevation", 40))))
                rel_style = str(layer.get("reliefStyle", "wispy"))
                rel_vol = bool(layer.get("reliefVolumetric", False))
                sc_relief_switch.set_value(rel_on)
                sc_relief_style_select.set_value(rel_style if rel_style in ("wispy", "sculpted") else "wispy")
                sc_relief_vol_switch.set_value(rel_vol)
                sc_relief_strength_slider.set_value(rel_str)
                sc_relief_strength_lbl.set_text(f"{rel_str:.2f}")
                sc_relief_az_slider.set_value(rel_az)
                sc_relief_az_lbl.set_text(f"{rel_az}°")
                sc_relief_el_slider.set_value(rel_el)
                sc_relief_el_lbl.set_text(f"{rel_el}°")
                sc_relief_controls_col.set_visibility(rel_on)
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
                w_stream_arrows_switch.set_value(bool(layer.get("streamArrows", False)))
                sp_val = float(layer.get("streamSpeed", 1.0))
                w_stream_speed_slider.set_value(sp_val)
                w_stream_speed_lbl.set_text(f"{sp_val:.1f}x")
                is_stream = layer["vectorStyle"] in ("streamlines", "static_streamlines")
                w_stream_arrows_switch.set_visibility(is_stream)
                w_stream_speed_col.set_visibility(layer["vectorStyle"] == "streamlines")
                w_opacity_slider.set_value(layer["opacity"])
                w_opacity_lbl.set_text(f"{int(round(layer['opacity'] * 100))}%")
                w_time_match_sel.set_value(str(layer.get("timeMatch", "auto") or "auto"))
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
                    _set_primary_projection(pg_proj_sel.value, reset=True, persist=False)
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
                _run_js(f"window._metplotCall('renderPanelGrid', {json.dumps(specs)}, {json.dumps(opts)})")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=pgdlg.close, color="#3f3f46").props("dense")
                ui.button("Render Panel Grid", icon="grid_view", on_click=_launch_grid, color="#ef4444").props("dense")
        pgdlg.open()

    def _build_plot_snapshot(view_box=None) -> dict[str, Any]:
        """Serialize the complete /plot state (layers, HUD, multi-view, Figure Studio)."""
        saved_layers = []
        for l in ps.layers:
            lc = copy.deepcopy(l)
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

        ctrl = studio_ref.get("ctrl")
        fig_snap = ctrl.get_snapshot() if ctrl is not None else None
        return {
            "version": 4,
            "loaded_files": list(ps.loaded_files),
            "layers": saved_layers,
            "active_id": ps.active_id,
            "solo_id": ps.solo_id,
            "time_float": float(ps.time_float),
            "loop_mode": str(ps.loop_mode or "loop"),
            "trim_enabled": bool(ps.trim_enabled),
            "trim_start": int(ps.trim_start),
            "trim_end": int(ps.trim_end),
            "steps_per_sec": float(ps.steps_per_sec),
            "smooth_interp": bool(ps.smooth_interp),
            "basemap": ps.basemap,
            "tile_overlays": list(ps.tile_overlays),
            "vb_cfg": dict(ps.vb_cfg),
            "blend_mode": ps.blend_mode,
            "mv_layout": ps.mv_layout,
            "mv_views": [dict(v) for v in ps.mv_views],
            "proj_cfg": normalize_projection_config(ps.proj_cfg),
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
            "map_labels": list(ps.map_labels),
            "view_box": view_box,
            "figure_studio": fig_snap,
        }

    _last_persisted_hash = SimpleNamespace(sig="")

    def _save_session_snapshot(persist_disk: bool = True, allow_empty: bool = False) -> None:
        """Persist current /plot state in memory and to disk for exit and recent-file restore."""
        if not ps.session_ready:
            return
        try:
            snap = _build_plot_snapshot()
            has_content = bool(snap.get("loaded_files") or snap.get("layers"))
            if not has_content and not allow_empty:
                return
            plot_app_state.saved_session = snap
            if not persist_disk or not has_content:
                return
            sig = json.dumps(snap, sort_keys=True, default=str)
            if sig == _last_persisted_hash.sig:
                return
            _last_persisted_hash.sig = sig
            preset_store.save_last_session(snap)
            files = snap.get("loaded_files") or []
            if files and isinstance(files[0], str) and Path(files[0]).exists():
                preset_store.save_recent_session(files[0], snap)
        except Exception:
            pass

    async def _apply_plot_snapshot(proj: dict[str, Any], is_session_restore: bool = False) -> list[str]:
        """Apply a .metplot template or saved navigation session snapshot to /plot."""
        restored_layers = []
        skipped: list[str] = []
        if ps.meta:
            for l in (proj.get("layers") or []):
                lc = copy.deepcopy(l)
                if is_session_restore and (
                    (lc.get("type") == "scalar" and _get_var_info(lc.get("varKey") or ""))
                    or (lc.get("type") == "wind" and _get_var_info(lc.get("uVarKey") or "") and _get_var_info(lc.get("vVarKey") or ""))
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
            ps.solo_id = proj.get("solo_id")
            ps.next_layer_num = max(ps.next_layer_num, len(restored_layers) + 2)
        if is_session_restore and "time_float" in proj:
            ps.time_float = float(proj.get("time_float") or 0.0)
        if "loop_mode" in proj:
            lm = str(proj.get("loop_mode") or "loop")
            if lm in loop_meta:
                ps.loop_mode = lm
                ic, tip, col = loop_meta[lm]
                loop_btn.props(f"round dense icon={ic} color={col}")
                loop_btn.tooltip(tip)
        if "trim_enabled" in proj:
            ps.trim_enabled = bool(proj.get("trim_enabled", False))
            ps.trim_start = int(proj.get("trim_start", 0) or 0)
            ps.trim_end = int(proj.get("trim_end", 0) or 0)
            trim_en_sw.set_value(ps.trim_enabled)
        if "smooth_interp" in proj:
            ps.smooth_interp = bool(proj.get("smooth_interp", True))
            smooth_sw.set_value(ps.smooth_interp)
        if "steps_per_sec" in proj:
            ps.steps_per_sec = float(proj.get("steps_per_sec", 2.0) or 2.0)
            if ps.steps_per_sec in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0):
                speed_sel.set_value(ps.steps_per_sec)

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

        raw_proj_cfg = proj.get("proj_cfg") if isinstance(proj.get("proj_cfg"), dict) else {}
        merged_proj_cfg = dict(raw_proj_cfg)
        if "mode" not in merged_proj_cfg:
            merged_proj_cfg["mode"] = ps.mv_views[0].get("proj", "mercator")
        ps.proj_cfg = normalize_projection_config(merged_proj_cfg)
        ps.mv_views[0]["proj"] = ps.proj_cfg["mode"]
        _sync_proj_ui_widgets()

        mv_ui_state.theme = proj.get("theme", "dark")
        theme_sel.set_value(mv_ui_state.theme)
        bg = "#f8fafc" if mv_ui_state.theme == "light" else "#060b16"
        views_grid.style(f"background: {bg};")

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
        if ps.layers:
            await sync_layers_to_gl(fit_bounds=False)
            if is_session_restore:
                _run_js(f"window._metplotCallAll({_mv_count()}, 'loadTime', {float(ps.time_float)}, false)")
        for vi in range(_mv_count()):
            pr = ps.mv_views[vi].get("proj", "mercator")
            if vi == 0 or pr != "mercator":
                _push_projection_cfg(view_idx=vi, reset=True)
        await push_global_map_settings()
        _run_js(f"window._metplotCallAll({_mv_count()}, 'setCanvasTheme', {json.dumps(mv_ui_state.theme)})")
        await push_hud_config()
        await push_map_labels()

        fs_snap = proj.get("figure_studio")
        ctrl = studio_ref.get("ctrl")
        if ctrl is not None and isinstance(fs_snap, dict):
            is_fs_on = ctrl.apply_snapshot(fs_snap)
            studio_btn.props(f"dense size=sm color={'cyan-7' if is_fs_on else 'grey-9'}")
            if is_fs_on:
                empty_state_overlay.set_visibility(False)

        if proj.get("view_box"):
            _run_js(f"window._metplotCall('setViewBounds', {json.dumps(proj['view_box'])})")
        return skipped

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

        proj = _build_plot_snapshot(view_box=view_box)
        Path(out_path).write_text(json.dumps(proj, indent=2), encoding="utf-8")
        preset_store.add_recent_project(out_path)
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

        skipped = await _apply_plot_snapshot(proj, is_session_restore=False)
        preset_store.add_recent_project(fpath)
        _save_session_snapshot()
        msg = f"Applied template {Path(fpath).name}"
        if skipped:
            msg += f" (unmatched on current file: {', '.join(skipped)})"
        ui.notify(msg, type="positive" if not skipped else "warning")

    # ---------------- Page Layout ----------------
    with ui.row().style(
        "margin-top: 56px; width: 100vw; height: calc(100vh - 56px); "
        "flex-wrap: nowrap; gap: 0; overflow: hidden;"
    ):
        sidebar_col = ui.column().style(
            "width: 360px; min-width: 360px; height: 100%; overflow: hidden; "
            "background-color: #18181b; border-right: 1px solid #27272a; padding: 12px; gap: 8px;"
        )
        with sidebar_col:
            with ui.row().classes("w-full gap-1"):
                ui.button("Open", on_click=lambda: pick_data_file(False), color="#ef4444").props("dense").classes("flex-1")
                ui.button("+ Merge", on_click=lambda: pick_data_file(True), color="#27272a").props("dense").classes("flex-1")
                recent_btn = ui.button(icon="history", color="#27272a").props("dense").tooltip("Recent Datasets & Templates")
                with recent_btn, ui.menu().props("dark") as recent_menu:
                    recent_menu_col = ui.column().style("min-width: 280px; max-width: 400px; padding: 6px; gap: 4px;")

                    def _populate_recent_menu() -> None:
                        recent_menu_col.clear()
                        rfiles = [p for p in preset_store.get_recent_files() if Path(p).exists()]
                        rprojs = [p for p in preset_store.get_recent_projects() if Path(p).exists()]
                        with recent_menu_col:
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
                                        recent_menu.close()
                                        if not app_flag:
                                            rsnap = preset_store.get_recent_session(fp)
                                            if rsnap:
                                                await _load_files_and_apply_session(rsnap, fallback_file=fp)
                                                return
                                        await load_dataset_path(fp, append=app_flag)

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
                                        recent_menu.close()
                                        try:
                                            proj = json.loads(Path(pp).read_text(encoding="utf-8"))
                                            skipped = await _apply_plot_snapshot(proj, is_session_restore=False)
                                            _save_session_snapshot()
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
                                    recent_menu.close(),
                                    ui.notify("Cleared recent history.", type="info"),
                                ),
                            ).props("flat dense no-caps size=sm color=red-4").classes("w-full")

                    recent_menu.on("before-show", _populate_recent_menu)

                ui.button(icon="folder_open", on_click=open_project_action, color="#27272a").props("dense").tooltip("Open .metplot Project")
                ui.button(icon="save", on_click=save_project_action, color="#27272a").props("dense").tooltip("Save .metplot Project")
                ui.button(icon="grid_view", on_click=open_panel_grid_dialog, color="#3f3f46").props("dense").tooltip("Panel / Ensemble Grid")
                ui.button(icon="movie", on_click=open_export_dialog, color="#3f3f46").props("dense").tooltip("Export MP4 / GIF")

            with ui.row().classes("w-full gap-1 items-center"):
                file_path_input = ui.input(placeholder="Paste .nc / .grib path...").props("dense outlined").classes("flex-1")
                ui.button("Load", on_click=lambda: load_dataset_path(file_path_input.value, False), color="#27272a").props("dense")

            analysis_btns: dict[str, ui.button] = {}

            def _pick_analysis(mode: str):
                if not ps.meta or not ps.meta.get("variables"):
                    ui.notify("Load a NetCDF or GRIB file first.", type="warning")
                    return
                if ps.pick_mode == mode:
                    _on_pick_cancelled()
                    return
                ps.pick_mode = mode
                _refresh_pick_buttons()
                _run_js(f"window._metplotCallAll({_mv_count()}, 'setAnalysisPickMode', {json.dumps(mode)})")

            async def open_trajectory_dialog():
                await plot_dialogs.open_trajectory_dialog(_dlg_ctx())

            async def open_nd_plot_dialog_action():
                await open_nd_plot_dialog(_dlg_ctx())

            with ui.row().classes("w-full gap-1"):
                analysis_btns["meteogram"] = ui.button(
                    "Meteogram", icon="show_chart", on_click=lambda: _pick_analysis("meteogram"), color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Click map for Point Time Series / Ensemble Plume")
                analysis_btns["skewt"] = ui.button(
                    "Skew-T", icon="thermostat", on_click=lambda: _pick_analysis("skewt"), color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Click map for Skew-T Log-P, Hodograph & STP/SHIP/SCP/EHI")
                analysis_btns["xsec"] = ui.button(
                    "Cross-Sec", icon="timeline", on_click=lambda: _pick_analysis("xsec"), color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Click A → B on map for Vertical Cross-Section")
                ui.button(
                    "Traj", icon="near_me", on_click=open_trajectory_dialog, color="#27272a"
                ).props("dense size=sm").classes("flex-1").tooltip("Forward / Backward Air Parcel Trajectory Follower (RK4)")

            ui.button(
                "N-D Plot Studio (Any Dims & Overlays)",
                icon="auto_graph",
                on_click=open_nd_plot_dialog_action,
                color="#27272a",
            ).props("dense size=sm no-caps").classes("w-full").tooltip(
                "Plot any 1D/2D dimension combination (Hovmöller, Lat×Time, Time×Pressure, Line, Contourf + Contour overlays)"
            )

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
                        ui.button(
                            "+ Script",
                            icon="terminal",
                            on_click=open_script_dialog,
                            color="#3f3f46",
                        ).props("dense").classes("flex-1").tooltip("Python Script Studio (xarray / NumPy / SciPy in isolated worker)")

                    async def open_diff_dialog():
                        await plot_dialogs.open_diff_dialog(_dlg_ctx())

                    async def open_ensemble_dialog():
                        await plot_dialogs.open_ensemble_dialog(_dlg_ctx())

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

                with ui.tab_panel(tab_style).style("padding: 8px 2px;"):
                    style_header = ui.label("No active layer selected").style(
                        "font-size: 13px; font-weight: 700; color: #f87171; margin-bottom: 6px;"
                    )

                    def _refresh_cmap_preview(cmap_name: str, rev: bool) -> None:
                        grad = cmap_stops_to_css_gradient(_get_cmap_stops(cmap_name), reverse=rev)
                        sc_cmap_preview_bar.style(
                            f"width: 100%; height: 26px; border-radius: 6px; border: 1px solid #3f3f46; "
                            f"background: {grad}; cursor: pointer; display: flex; align-items: center; "
                            f"justify-content: space-between; padding: 0 8px;"
                        )
                        suffix = " (Rev)" if rev else ""
                        sc_cmap_preview_lbl.set_text(f"{cmap_name}{suffix}")

                    def _open_visual_cmap_picker() -> None:
                        l_cur = _active_layer()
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
                                    for cname in _all_cmap_names():
                                        if q and q not in cname.lower():
                                            continue
                                        is_sel = (cname == cur_name)
                                        grad = cmap_stops_to_css_gradient(_get_cmap_stops(cname), reverse=cur_rev)

                                        async def _pick_cm(nm: str = cname) -> None:
                                            l_now = _active_layer()
                                            if l_now and l_now["type"] == "scalar":
                                                l_now["cmapName"] = nm
                                                ps.syncing_editor = True
                                                try:
                                                    sc_cmap_select.set_value(nm)
                                                finally:
                                                    ps.syncing_editor = False
                                                cpt_bounds_btn.set_enabled(nm in custom_colormaps)
                                                _refresh_cmap_preview(nm, bool(l_now.get("cmapReverse", False)))
                                                render_layer_stack()
                                                await push_layer_style(l_now)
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

                    with ui.column().classes("w-full gap-2") as scalar_editor_col:
                        with ui.expansion("Data & Render Mode", icon="layers", value=True).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _sc_name_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["customName"] = e.value or ""
                                        style_header.set_text(f"Editing: {l['customName'] or l['id']}")
                                        render_layer_stack()
                                        await push_layer_style(l)

                                sc_name_input = ui.input(label="Layer Display Name", on_change=_guard_editor(_sc_name_change)).props("dense outlined").classes("w-full")

                                async def _sc_var_change(e):
                                    if ps.syncing_editor or not e.value:
                                        return
                                    l = _active_layer()
                                    if l and l["type"] == "scalar":
                                        if l.get("varKey") == e.value:
                                            return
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

                                sc_var_select = ui.select(label="Variable", options={}, with_input=True, on_change=_guard_editor(_sc_var_change)).props("dense outlined").classes("w-full")

                                sc_dims_col = ui.column().classes("w-full gap-1")
                                sc_dims_col.set_visibility(False)

                                async def _sc_mode_change(e):
                                    if ps.syncing_editor or not e.value:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["mode"] = RENDER_MODES[e.value]
                                        render_layer_stack()
                                        await push_layer_style(l)

                                sc_mode_select = ui.select(
                                    label="Render Mode", options=list(RENDER_MODES.keys()),
                                    value="Smooth", on_change=_guard_editor(_sc_mode_change),
                                ).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                                    sc_opacity_lbl = ui.label("78%").style("font-size: 12px; color: #94a3b8;")

                                async def _sc_opacity_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["opacity"] = float(e.value)
                                        sc_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                        render_layer_stack()
                                        await push_layer_style(l)

                                sc_opacity_slider = ui.slider(min=0.05, max=1.0, step=0.01, value=0.78, on_change=_guard_editor(_sc_opacity_change)).classes("w-full")

                                async def _sc_time_match_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l and l.get("type") == "scalar":
                                        l["timeMatch"] = str(e.value or "auto")
                                        await sync_layers_to_gl(fit_bounds=False)
                                        await render_current_time()

                                sc_time_match_sel = ui.select(
                                    label="Time Sync (Mixed Cadence)",
                                    options=TIME_MATCH_OPTIONS,
                                    value="auto",
                                    on_change=_guard_editor(_sc_time_match_change),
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
                                ).on("click", _open_visual_cmap_picker).tooltip("Click to browse visual colormap swatches") as sc_cmap_preview_bar:
                                    sc_cmap_preview_lbl = ui.label("Turbo").style(
                                        "font-size: 11px; font-weight: 700; color: #ffffff; "
                                        "text-shadow: 0 1px 3px rgba(0,0,0,0.95); background: rgba(0,0,0,0.45); "
                                        "padding: 1px 6px; border-radius: 4px;"
                                    )
                                    ui.icon("palette", size="14px").style(
                                        "color: #ffffff; filter: drop-shadow(0 1px 2px rgba(0,0,0,0.9));"
                                    )

                                async def _sc_cmap_change(e):
                                    if ps.syncing_editor or not e.value:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["cmapName"] = e.value
                                        cpt_bounds_btn.set_enabled(e.value in custom_colormaps)
                                        _refresh_cmap_preview(e.value, bool(l.get("cmapReverse", False)))
                                        render_layer_stack()
                                        await push_layer_style(l)

                                async def _sc_cmap_rev_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["cmapReverse"] = bool(e.value)
                                        _refresh_cmap_preview(l["cmapName"], l["cmapReverse"])
                                        render_layer_stack()
                                        await push_layer_style(l)

                                with ui.row().classes("w-full items-center gap-2 no-wrap"):
                                    sc_cmap_select = ui.select(
                                        label="Colormap", options=_all_cmap_names(), value="Turbo", on_change=_guard_editor(_sc_cmap_change)
                                    ).props("dense outlined").classes("flex-1")
                                    sc_cmap_rev_switch = ui.switch("Flip", value=False, on_change=_guard_editor(_sc_cmap_rev_change)).props(
                                        "dense color=red-5"
                                    ).tooltip("Reverse colormap direction")

                                with ui.row().classes("w-full gap-2"):
                                    async def _sc_bounds(e):
                                        if ps.syncing_editor:
                                            return
                                        l = _active_layer()
                                        if l and sc_vmin_input.value is not None and sc_vmax_input.value is not None:
                                            l["vmin"] = float(sc_vmin_input.value)
                                            l["vmax"] = float(sc_vmax_input.value)
                                            render_layer_stack()
                                            await push_layer_style(l)

                                    sc_vmin_input = ui.number(label="Min (vmin)", value=0.0, format="%.5g", on_change=_guard_editor(_sc_bounds)).props("dense outlined").classes("flex-1")
                                    sc_vmax_input = ui.number(label="Max (vmax)", value=1.0, format="%.5g", on_change=_guard_editor(_sc_bounds)).props("dense outlined").classes("flex-1")

                                with ui.row().classes("w-full gap-1"):
                                    async def _btn_auto_frame():
                                        l = _active_layer()
                                        if l:
                                            await _autoscale_layer_frame(l)
                                            populate_style_editor()
                                            render_layer_stack()
                                            await push_layer_style(l)

                                    async def _btn_auto_all():
                                        l = _active_layer()
                                        if l:
                                            await _autoscale_layer_all(l)
                                            populate_style_editor()
                                            render_layer_stack()
                                            await push_layer_style(l)

                                    async def _btn_sym_bounds():
                                        l = _active_layer()
                                        if l:
                                            mag = max(abs(float(l.get("vmin", 0.0))), abs(float(l.get("vmax", 1.0))))
                                            if mag <= 0.0:
                                                mag = 1.0
                                            l["vmin"] = round(-mag, 4)
                                            l["vmax"] = round(mag, 4)
                                            populate_style_editor()
                                            render_layer_stack()
                                            await push_layer_style(l)

                                    async def _btn_cpt_bounds():
                                        l = _active_layer()
                                        if l and l["cmapName"] in custom_colormaps:
                                            c = custom_colormaps[l["cmapName"]]
                                            l["vmin"] = round(c["vmin"], 4)
                                            l["vmax"] = round(c["vmax"], 4)
                                            populate_style_editor()
                                            render_layer_stack()
                                            await push_layer_style(l)

                                    ui.button("Frame", on_click=_btn_auto_frame, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Auto-fit Min/Max to current frame")
                                    ui.button("All", on_click=_btn_auto_all, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Auto-fit Min/Max across all time steps")
                                    ui.button("±Sym", on_click=_btn_sym_bounds, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Center symmetric bounds around 0 (±Max)")
                                    cpt_bounds_btn = ui.button("CPT", on_click=_btn_cpt_bounds, color="#27272a").props("dense no-caps size=sm").classes("flex-1").tooltip("Use native .CPT bounds")
                                    cpt_bounds_btn.disable()

                                ui.button("Upload Custom .CPT", icon="upload_file", on_click=upload_cpt_native, color="#3f3f46").props("dense no-caps size=sm").classes("w-full")

                        with ui.expansion("Contours & H / L Extrema", icon="ssid_chart", value=False).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Contour Levels").style("font-size: 12px; color: #cbd5e1;")
                                    sc_contour_lbl = ui.label("14").style("font-size: 12px; color: #94a3b8;")

                                async def _sc_contour_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["contourLevels"] = int(e.value)
                                        sc_contour_lbl.set_text(str(l["contourLevels"]))
                                        await push_layer_style(l)

                                sc_contour_slider = ui.slider(min=4, max=40, step=1, value=14, on_change=_guard_editor(_sc_contour_change)).classes("w-full")

                                async def _sc_cstep_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["contourStep"] = float(e.value or 0.0)
                                        await push_layer_style(l)

                                async def _sc_clbl_hl_change(e=None):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["showContourLabels"] = bool(sc_clbl_switch.value)
                                        l["showHL"] = bool(sc_hl_switch.value)
                                        await push_layer_style(l)

                                sc_cstep_input = ui.number(
                                    label="Exact Contour Interval (0 = auto, e.g. 4 hPa)",
                                    value=0.0, min=0.0, format="%.5g", on_change=_guard_editor(_sc_cstep_change),
                                ).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full justify-between"):
                                    sc_clbl_switch = ui.switch("Contour Labels", value=False, on_change=_guard_editor(_sc_clbl_hl_change)).props("dense")
                                    sc_hl_switch = ui.switch("Auto H / L", value=False, on_change=_guard_editor(_sc_clbl_hl_change)).props("dense")

                                with ui.row().classes("w-full gap-2"):
                                    async def _sc_lw(e):
                                        if ps.syncing_editor:
                                            return
                                        l = _active_layer()
                                        if l:
                                            l["lineWidth"] = float(e.value or 1.2)
                                            await push_layer_style(l)

                                    async def _sc_lc(e):
                                        if ps.syncing_editor:
                                            return
                                        l = _active_layer()
                                        if l:
                                            l["lineColorName"] = e.value
                                            await push_layer_style(l)

                                    sc_lw_input = ui.number(label="Line Width", value=1.3, min=0.4, max=4.0, step=0.2, on_change=_guard_editor(_sc_lw)).props("dense outlined").classes("flex-1")
                                    sc_lc_select = ui.select(label="Line Color", options=["Dark", "Light"], value="Dark", on_change=_guard_editor(_sc_lc)).props("dense outlined").classes("flex-1")

                        with ui.expansion("Units, Transform & Masking", icon="tune", value=False).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _sc_preset_change(e):
                                    if ps.syncing_editor or not e.value:
                                        return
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

                                ui.select(label="Unit Preset", options=list(UNIT_PRESETS.keys()), value="Custom / Raw", on_change=_guard_editor(_sc_preset_change)).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full gap-1"):
                                    async def _sc_scale_off(e):
                                        if ps.syncing_editor:
                                            return
                                        l = _active_layer()
                                        if l:
                                            l["scale"] = float(sc_scale_input.value if sc_scale_input.value is not None else 1.0)
                                            l["offset"] = float(sc_offset_input.value if sc_offset_input.value is not None else 0.0)
                                            l["displayUnit"] = sc_unit_input.value or ""
                                            render_layer_stack()
                                            await push_layer_style(l)

                                    sc_scale_input = ui.number(label="Scale (×)", value=1.0, format="%.6g", on_change=_guard_editor(_sc_scale_off)).props("dense outlined").classes("flex-1")
                                    sc_offset_input = ui.number(label="Offset (+)", value=0.0, format="%.6g", on_change=_guard_editor(_sc_scale_off)).props("dense outlined").classes("flex-1")
                                    sc_unit_input = ui.input(label="Unit", value="", on_change=_guard_editor(_sc_scale_off)).props("dense outlined").style("width: 72px;")

                                async def _sc_clip(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["clipOutOfRange"] = bool(e.value)
                                        await push_layer_style(l)

                                async def _sc_mask_change(e=None):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l:
                                        l["maskBelow"] = bool(sc_mask_switch.value)
                                        l["maskThreshold"] = float(sc_mask_thresh_input.value if sc_mask_thresh_input.value is not None else 0.0)
                                        await push_layer_style(l)

                                with ui.row().classes("w-full items-center gap-2"):
                                    sc_mask_switch = ui.switch("Hide ≤ threshold", value=False, on_change=_guard_editor(_sc_mask_change)).props("dense").classes("flex-1")
                                    sc_mask_thresh_input = ui.number(label="≤ Val", value=0.0, format="%.4g", on_change=_guard_editor(_sc_mask_change)).props("dense outlined").style("width: 82px;")

                                sc_clip_switch = ui.switch("Hide out-of-range (< Min / > Max)", value=False, on_change=_guard_editor(_sc_clip)).props("dense")

                                ui.separator().classes("my-1 bg-zinc-800")

                                async def _sc_relief_change(e=None):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l and l["type"] == "scalar":
                                        rel_on = bool(sc_relief_switch.value)
                                        rel_str = float(sc_relief_strength_slider.value or 1.2)
                                        rel_az = int(round(float(sc_relief_az_slider.value or 315)))
                                        rel_el = int(round(float(sc_relief_el_slider.value or 40)))
                                        rel_style = str(sc_relief_style_select.value or "wispy")
                                        rel_vol = bool(sc_relief_vol_switch.value)
                                        l["reliefEnabled"] = rel_on
                                        l["reliefStrength"] = rel_str
                                        l["reliefAzimuth"] = rel_az
                                        l["reliefElevation"] = rel_el
                                        l["reliefStyle"] = rel_style
                                        l["reliefVolumetric"] = rel_vol
                                        sc_relief_strength_lbl.set_text(f"{rel_str:.2f}")
                                        sc_relief_az_lbl.set_text(f"{rel_az}°")
                                        sc_relief_el_lbl.set_text(f"{rel_el}°")
                                        sc_relief_controls_col.set_visibility(rel_on)
                                        await push_layer_style(l)

                                sc_relief_switch = ui.switch(
                                    "Data Relief Shading (Atmospheric)", value=False, on_change=_guard_editor(_sc_relief_change)
                                ).props("dense").tooltip(
                                    "Illuminate fine-scale wisps, swirls, and ridges directly from the scalar data field"
                                )
                                with ui.column().classes("w-full gap-1 pl-2") as sc_relief_controls_col:
                                    sc_relief_style_select = ui.select(
                                        label="Shading Style",
                                        options={"wispy": "Atmospheric Wispy (Filaments)", "sculpted": "Sculpted 3D Relief"},
                                        value="wispy",
                                        on_change=_guard_editor(_sc_relief_change),
                                    ).props("dense outlined").classes("w-full")
                                    sc_relief_vol_switch = ui.switch(
                                        "Volumetric Glow Fade (transparent lows)",
                                        value=False,
                                        on_change=_guard_editor(_sc_relief_change),
                                    ).props("dense").tooltip(
                                        "Smoothly dissolve low values into transparency so shaded plumes glow over the map"
                                    )
                                    with ui.row().classes("w-full items-center gap-2"):
                                        ui.label("Depth").classes("text-xs text-zinc-400").style("width: 48px;")
                                        sc_relief_strength_slider = ui.slider(
                                            min=0.1, max=3.0, step=0.05, value=1.2, on_change=_guard_editor(_sc_relief_change)
                                        ).classes("flex-1")
                                        sc_relief_strength_lbl = ui.label("1.20").classes("text-xs text-zinc-300 font-mono").style("width: 34px; text-align: right;")
                                    with ui.row().classes("w-full items-center gap-2"):
                                        ui.label("Sun Az").classes("text-xs text-zinc-400").style("width: 48px;")
                                        sc_relief_az_slider = ui.slider(
                                            min=0, max=360, step=5, value=315, on_change=_guard_editor(_sc_relief_change)
                                        ).classes("flex-1")
                                        sc_relief_az_lbl = ui.label("315°").classes("text-xs text-zinc-300 font-mono").style("width: 34px; text-align: right;")
                                    with ui.row().classes("w-full items-center gap-2"):
                                        ui.label("Sun El").classes("text-xs text-zinc-400").style("width: 48px;")
                                        sc_relief_el_slider = ui.slider(
                                            min=10, max=80, step=2, value=40, on_change=_guard_editor(_sc_relief_change)
                                        ).classes("flex-1")
                                        sc_relief_el_lbl = ui.label("40°").classes("text-xs text-zinc-300 font-mono").style("width: 34px; text-align: right;")
                                sc_relief_controls_col.set_visibility(False)

                    with ui.column().classes("w-full gap-2") as wind_editor_col:
                        with ui.expansion("Wind Components & Style", icon="air", value=True).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _w_name_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l and l["type"] == "wind":
                                        l["customName"] = e.value or "Wind"
                                        style_header.set_text(f"Editing: {l['customName']}")
                                        render_layer_stack()
                                        await push_layer_style(l)

                                w_name_input = ui.input(label="Layer Name", on_change=_guard_editor(_w_name_change)).props("dense outlined").classes("w-full")

                                async def _w_uv_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l and l["type"] == "wind":
                                        if l.get("uVarKey") == w_u_select.value and l.get("vVarKey") == w_v_select.value:
                                            return
                                        l["uVarKey"] = w_u_select.value
                                        l["vVarKey"] = w_v_select.value
                                        uinfo = _get_var_info(l["uVarKey"])
                                        l["levelIdx"] = 0
                                        l["dimIndices"] = _default_dim_indices(uinfo)
                                        l["numTimes"] = len(uinfo["times"]) if uinfo else 1
                                        populate_style_editor()
                                        await sync_layers_to_gl(fit_bounds=False)

                                w_u_select = ui.select(label="U-Component", options={}, with_input=True, on_change=_guard_editor(_w_uv_change)).props("dense outlined").classes("w-full")
                                w_v_select = ui.select(label="V-Component", options={}, with_input=True, on_change=_guard_editor(_w_uv_change)).props("dense outlined").classes("w-full")

                                w_dims_col = ui.column().classes("w-full gap-1")
                                w_dims_col.set_visibility(False)

                                async def _w_style_update(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l and l["type"] == "wind":
                                        prev_style = l.get("vectorStyle")
                                        l["vectorStyle"] = w_style_select.value
                                        if prev_style != l["vectorStyle"] and l["vectorStyle"] == "static_streamlines":
                                            ps.syncing_editor = True
                                            try:
                                                w_stream_arrows_switch.set_value(True)
                                            finally:
                                                ps.syncing_editor = False
                                        l["colorMode"] = w_color_select.value
                                        l["spacing"] = int(w_spacing_slider.value)
                                        l["vectorScale"] = float(w_scale_slider.value)
                                        l["streamArrows"] = bool(w_stream_arrows_switch.value)
                                        l["streamSpeed"] = float(w_stream_speed_slider.value)
                                        l["opacity"] = float(w_opacity_slider.value)
                                        w_spacing_lbl.set_text(f"{l['spacing']} px")
                                        w_scale_lbl.set_text(f"{l['vectorScale']:.1f}x")
                                        w_stream_speed_lbl.set_text(f"{l['streamSpeed']:.1f}x")
                                        w_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                        is_stream = l["vectorStyle"] in ("streamlines", "static_streamlines")
                                        w_stream_arrows_switch.set_visibility(is_stream)
                                        w_stream_speed_col.set_visibility(l["vectorStyle"] == "streamlines")
                                        render_layer_stack()
                                        await push_layer_style(l)

                                w_style_select = ui.select(
                                    label="Vector Style",
                                    options={
                                        "arrows": "Arrows",
                                        "barbs": "Wind Barbs (kt)",
                                        "streamlines": "Animated Streamlines",
                                        "static_streamlines": "Static Streamlines",
                                    },
                                    value="arrows", on_change=_guard_editor(_w_style_update),
                                ).props("dense outlined").classes("w-full")
                                w_stream_arrows_switch = ui.switch(
                                    "Streamline Arrowheads", value=False, on_change=_guard_editor(_w_style_update)
                                ).props("dense")
                                w_stream_arrows_switch.set_visibility(False)
                                with ui.column().classes("w-full gap-0") as w_stream_speed_col:
                                    with ui.row().classes("w-full items-center justify-between"):
                                        ui.label("Flow Speed").style("font-size: 12px; color: #cbd5e1;")
                                        w_stream_speed_lbl = ui.label("1.0x").style("font-size: 12px; color: #94a3b8;")
                                    w_stream_speed_slider = ui.slider(min=0.2, max=3.0, step=0.1, value=1.0, on_change=_guard_editor(_w_style_update)).classes("w-full")
                                w_stream_speed_col.set_visibility(False)
                                w_color_select = ui.select(
                                    label="Vector Color",
                                    options={"white": "White", "black": "Black", "cyan": "Cyan", "yellow": "Yellow", "speed": "Color by Speed"},
                                    value="white", on_change=_guard_editor(_w_style_update),
                                ).props("dense outlined").classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Spacing (Density)").style("font-size: 12px; color: #cbd5e1;")
                                    w_spacing_lbl = ui.label("36 px").style("font-size: 12px; color: #94a3b8;")
                                w_spacing_slider = ui.slider(min=18, max=80, step=2, value=36, on_change=_guard_editor(_w_style_update)).classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Vector / Line Size").style("font-size: 12px; color: #cbd5e1;")
                                    w_scale_lbl = ui.label("1.0x").style("font-size: 12px; color: #94a3b8;")
                                w_scale_slider = ui.slider(min=0.4, max=2.5, step=0.1, value=1.0, on_change=_guard_editor(_w_style_update)).classes("w-full")

                                with ui.row().classes("w-full items-center justify-between"):
                                    ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                                    w_opacity_lbl = ui.label("90%").style("font-size: 12px; color: #94a3b8;")
                                w_opacity_slider = ui.slider(min=0.1, max=1.0, step=0.05, value=0.9, on_change=_guard_editor(_w_style_update)).classes("w-full")

                                async def _w_time_match_change(e):
                                    if ps.syncing_editor:
                                        return
                                    l = _active_layer()
                                    if l and l.get("type") == "wind":
                                        l["timeMatch"] = str(e.value or "auto")
                                        await sync_layers_to_gl(fit_bounds=False)
                                        await render_current_time()

                                w_time_match_sel = ui.select(
                                    label="Time Sync (Mixed Cadence)",
                                    options=TIME_MATCH_OPTIONS,
                                    value="auto",
                                    on_change=_guard_editor(_w_time_match_change),
                                ).props("dense outlined").classes("w-full").tooltip(
                                    "How this wind layer aligns when other layers have different time steps"
                                )

                        with ui.expansion("Wind Units & Scaling", icon="straighten", value=False).classes(
                            "w-full bg-zinc-900 rounded"
                        ).props("dense"):
                            with ui.column().classes("w-full gap-2 p-2"):
                                async def _w_unit_preset(e):
                                    if ps.syncing_editor or not e.value:
                                        return
                                    l = _active_layer()
                                    if l and l["type"] == "wind" and e.value in WIND_UNIT_PRESETS:
                                        sc, un = WIND_UNIT_PRESETS[e.value]
                                        l["scale"] = sc
                                        l["displayUnit"] = un
                                        populate_style_editor()
                                        render_layer_stack()
                                        await push_layer_style(l)

                                ui.select(label="Wind Unit Preset", options=list(WIND_UNIT_PRESETS.keys()), value="m/s (×1)", on_change=_guard_editor(_w_unit_preset)).props("dense outlined").classes("w-full")
                                with ui.row().classes("w-full gap-2"):
                                    async def _w_unit_manual(e):
                                        if ps.syncing_editor:
                                            return
                                        l = _active_layer()
                                        if l and l["type"] == "wind":
                                            l["scale"] = float(w_unit_mult_input.value or 1.0)
                                            l["displayUnit"] = w_unit_label_input.value or "m/s"
                                            render_layer_stack()
                                            await push_layer_style(l)

                                    w_unit_mult_input = ui.number(label="Scale (×)", value=1.0, format="%.5g", on_change=_guard_editor(_w_unit_manual)).props("dense outlined").classes("flex-1")
                                    w_unit_label_input = ui.input(label="Unit", value="m/s", on_change=_guard_editor(_w_unit_manual)).props("dense outlined").classes("flex-1")

                    # -- Trajectory Layer Editor --
                    with ui.column().classes("w-full gap-2") as traj_editor_col:
                        async def _tr_style_change(_=None):
                            if ps.syncing_editor:
                                return
                            l = _active_layer()
                            if l and l.get("type") == "trajectory":
                                l["customName"] = tr_name_input.value or "Trajectory"
                                l["targetView"] = tr_view_sel.value or "all"
                                l["colorMode"] = tr_color_sel.value or "pressure"
                                l["opacity"] = float(tr_opacity_slider.value or 1.0)
                                tr_opacity_lbl.set_text(f"{int(round(l['opacity'] * 100))}%")
                                render_layer_stack()
                                await sync_layers_to_gl(fit_bounds=False)

                        async def _open_active_traj_profile():
                            l = _active_layer()
                            if not l or l.get("type") != "trajectory" or not l.get("trajData"):
                                ui.notify("Select a trajectory layer first.", type="warning")
                                return
                            await open_trajectory_profile_dialog(
                                l["trajData"],
                                l.get("customName", "Trajectory"),
                                _pending_png_saves,
                                _run_js,
                            )

                        tr_name_input = ui.input(label="Trajectory Name", on_change=_guard_editor(_tr_style_change)).props("dense outlined").classes("w-full")
                        tr_color_sel = ui.select(
                            label="Color Track By",
                            options={
                                "pressure": "Pressure / Altitude (hPa)",
                                "time": "Elapsed Time",
                                "speed": "Wind Speed (m/s)",
                                "omega": "Vertical Velocity ω (Pa/s)",
                            },
                            value="pressure",
                            on_change=_guard_editor(_tr_style_change),
                        ).props("dense outlined").classes("w-full")
                        tr_view_sel = ui.select(
                            label="Show on Map View",
                            options={
                                "all": "All Views",
                                "0": "View 1 Only",
                                "1": "View 2 Only",
                                "2": "View 3 Only",
                                "3": "View 4 Only",
                            },
                            value="all",
                            on_change=_guard_editor(_tr_style_change),
                        ).props("dense outlined").classes("w-full")
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label("Opacity").style("font-size: 12px; color: #cbd5e1;")
                            tr_opacity_lbl = ui.label("100%").style("font-size: 12px; color: #94a3b8;")
                        tr_opacity_slider = ui.slider(min=0.1, max=1.0, step=0.05, value=1.0, on_change=_guard_editor(_tr_style_change)).classes("w-full")
                        ui.button(
                            "Open Vertical Profile (P / ω / Wind)",
                            icon="stacked_line_chart",
                            on_click=_open_active_traj_profile,
                            color="#0284c7",
                        ).props("dense").classes("w-full mt-1")

                    scalar_editor_col.set_visibility(False)
                    wind_editor_col.set_visibility(False)
                    traj_editor_col.set_visibility(False)

                with ui.tab_panel(tab_labels).style("padding: 8px 2px;"):
                    ui.label("MAP PROJECTION (60 FPS GPU)").style("font-size: 10px; font-weight: 700; color: #f87171;")

                    async def _on_proj_change(e):
                        if ps.syncing_proj or not e.value:
                            return
                        _set_primary_projection(e.value, reset=True)

                    def _on_proj_opts_change(_=None):
                        if ps.syncing_proj:
                            return
                        ps.proj_cfg = normalize_projection_config({
                            "mode": ps.proj_cfg.get("mode", "mercator"),
                            "centerLon": float(clon_slider.value or 0.0),
                            "polarMinLat": float(minlat_slider.value or 0.0),
                            "showGraticule": bool(grat_sw.value),
                            "showGratLabels": bool(grat_lbl_sw.value),
                            "gratSpacing": grat_sp_sel.value or "auto",
                            "rimStyle": rim_sel.value or "crisp",
                            "discBackdrop": backdrop_sel.value or "auto",
                        })
                        clon_lbl.set_text(_format_meridian_text(ps.proj_cfg["centerLon"]))
                        minlat_lbl.set_text(_format_polar_cutoff_text(ps.proj_cfg["polarMinLat"], ps.proj_cfg["mode"]))
                        _push_projection_cfg(view_idx=None, reset=False)
                        _save_session_snapshot(persist_disk=False)

                    def _set_meridian_preset(lon_val: float) -> None:
                        clon_slider.set_value(float(lon_val))
                        _on_proj_opts_change()

                    def _set_cutoff_preset(lat_val: float) -> None:
                        minlat_slider.set_value(float(lat_val))
                        _on_proj_opts_change()

                    with ui.row().classes("w-full gap-1 items-center mb-1"):
                        proj_sel = ui.select(
                            label="Projection",
                            options=PROJECTION_OPTIONS,
                            value="mercator",
                            on_change=_guard_proj(_on_proj_change),
                        ).props("dense outlined").classes("flex-1")
                        ui.button(
                            icon="restart_alt",
                            on_click=lambda: _set_primary_projection(proj_sel.value or "mercator", reset=True),
                            color="#27272a",
                        ).props("dense").tooltip("Reset Projection View (Left-drag: Rotate, Right-drag: Pan, Wheel: Zoom)")

                    with ui.column().classes("w-full gap-1 mb-2").style(
                        "background: rgba(15, 23, 42, 0.45); border: 1px solid #27272a; "
                        "border-radius: 8px; padding: 8px;"
                    ) as non_merc_box:
                        with ui.row().classes("w-full justify-between items-center"):
                            ui.label("Central Meridian").style("font-size: 11px; color: #cbd5e1; font-weight: 600;")
                            clon_lbl = ui.label("0°").style("font-size: 11px; color: #38bdf8; font-weight: 700;")
                        clon_slider = ui.slider(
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

                        with ui.column().classes("w-full gap-1 mt-1") as polar_only_box:
                            with ui.row().classes("w-full justify-between items-center"):
                                ui.label("Bounding Latitude").style("font-size: 11px; color: #cbd5e1; font-weight: 600;")
                                minlat_lbl = ui.label("0° (Full Hemisphere)").style("font-size: 11px; color: #38bdf8; font-weight: 700;")
                            minlat_slider = ui.slider(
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
                            grat_sw = ui.switch("Graticule", value=True, on_change=_on_proj_opts_change).props("dense")
                            grat_lbl_sw = ui.switch("Degree Labels", value=True, on_change=_on_proj_opts_change).props("dense")

                        with ui.row().classes("w-full gap-1 mt-1"):
                            grat_sp_sel = ui.select(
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
                            rim_sel = ui.select(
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
                            backdrop_sel = ui.select(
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

                    non_merc_box.set_visibility(False)
                    polar_only_box.set_visibility(False)
                    proj_ui.update({
                        "proj_sel": proj_sel,
                        "non_merc_box": non_merc_box,
                        "polar_only_box": polar_only_box,
                        "clon_slider": clon_slider,
                        "clon_lbl": clon_lbl,
                        "minlat_slider": minlat_slider,
                        "minlat_lbl": minlat_lbl,
                        "grat_sw": grat_sw,
                        "grat_lbl_sw": grat_lbl_sw,
                        "grat_sp_sel": grat_sp_sel,
                        "rim_sel": rim_sel,
                        "backdrop_sel": backdrop_sel,
                    })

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

                    with ui.row().classes("w-full gap-2 mb-2 items-center"):
                        ui.button("Fit Data", on_click=lambda: _run_js(f"window._metplotCallAll({_mv_count()}, 'fitDataBounds')"), color="#27272a").props("dense").classes("flex-1")
                        ui.button("Clear Box", on_click=lambda: _run_js(f"window._metplotCallAll({_mv_count()}, 'clearRegionBox')"), color="#27272a").props("dense").classes("flex-1")
                    ui.switch(
                        "Data Box Only (Hide outside map)",
                        value=False,
                        on_change=lambda e: _run_js(f"window._metplotCallAll({_mv_count()}, 'setDataBoxOnly', {json.dumps(bool(e.value))})"),
                    ).props("dense").tooltip("Mask everything outside the data's bounding box and crop exports tightly to data")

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

                    _hud_change_guarded = _guard_flag(lambda: hud_syncing["busy"], _on_hud_change)
                    hud_title_in = ui.input(label="Custom Title (blank = auto)", on_change=_hud_change_guarded).props("dense outlined").classes("w-full")
                    hud_sub_in = ui.input(label="Custom Subtitle / Note", on_change=_hud_change_guarded).props("dense outlined").classes("w-full")
                    hud_wm_in = ui.input(label="Watermark / Credit Text", placeholder="e.g. MetPlot • @yourhandle", on_change=_hud_change_guarded).props("dense outlined").classes("w-full")
                    cb_pos_sel = ui.select(
                        label="Colorbar Position",
                        options={
                            "bottom-right": "Bottom Right (Inside)",
                            "bottom-center": "Bottom Center (Inside)",
                            "top-right": "Top Right (Inside)",
                            "dock-bottom": "Outside Map (Docked Below)",
                        },
                        value="bottom-right",
                        on_change=_hud_change_guarded,
                    ).props("dense outlined").classes("w-full")
                    with ui.row().classes("w-full justify-between"):
                        show_title_sw = ui.switch("Show Title", value=True, on_change=_hud_change_guarded).props("dense")
                        show_cb_sw = ui.switch("Show Colorbar", value=True, on_change=_hud_change_guarded).props("dense")
                    with ui.row().classes("w-full justify-between"):
                        show_zoom_sw = ui.switch("Show Zoom Buttons", value=ps.show_zoom, on_change=_hud_change_guarded).props("dense")
                        show_hover_sw = ui.switch("Show Lat/Lon Readout", value=ps.show_hover, on_change=_hud_change_guarded).props("dense")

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
                                _push_projection_cfg(view_idx=vi, reset=True)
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
                        views_grid.style(f"background: {bg};")
                        _run_js(f"window._metplotCallAll({_mv_count()}, 'setCanvasTheme', {json.dumps(mv_ui_state.theme)})")

                    theme_sel = ui.select(
                        options={"dark": "Dark Canvas", "light": "Light Paper"},
                        value="dark",
                        on_change=_on_theme_change,
                    ).props("dense outlined").style("width: 122px;").tooltip("Background theme for Globe / Polar / Flat projections")

                    def _on_toolbar_proj_change(e):
                        if ps.syncing_proj or not e.value:
                            return
                        _set_primary_projection(e.value, reset=True)

                    toolbar_proj_sel = ui.select(
                        options={
                            "mercator": "Map (Mercator)",
                            "orthographic": "3D Globe",
                            "polar_north": "North Polar",
                            "polar_south": "South Polar",
                            "equirectangular": "Global Flat",
                        },
                        value=ps.proj_cfg.get("mode", "mercator"),
                        on_change=_on_toolbar_proj_change,
                    ).props("dense outlined").style("width: 142px;").tooltip("Switch primary map projection (60 FPS WebGL2)")
                    proj_ui["toolbar_proj_sel"] = toolbar_proj_sel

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

                with ui.row().style("align-items: center; gap: 8px; flex-wrap: nowrap;"):
                    with ui.row().style("align-items: center; gap: 6px; padding: 2px 10px; border-radius: 999px; background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.35);") as _busy_row:
                        ui.spinner("dots", size="xs", color="red-4")
                        _busy_lbl = ui.label("Working...").style("font-size: 11px; color: #fca5a5; font-weight: 600;")
                        _busy_bar = ui.linear_progress(value=0.0, show_value=False, color="cyan-4").props("instant-feedback rounded").style("width: 72px; height: 5px;")
                        _busy_bar.set_visibility(False)
                    _busy_row.set_visibility(False)
                    busy_ui["row"] = _busy_row
                    busy_ui["lbl"] = _busy_lbl
                    busy_ui["bar"] = _busy_bar

                    def _toggle_figure_studio():
                        ctrl = studio_ref.get("ctrl")
                        if ctrl is None:
                            return
                        is_on = ctrl.toggle_studio()
                        if is_on:
                            empty_state_overlay.set_visibility(False)
                        studio_btn.props(f"dense size=sm color={'cyan-7' if is_on else 'grey-9'}")
                        _save_session_snapshot()

                    studio_btn = ui.button(
                        "Figure Studio",
                        icon="design_services",
                        on_click=_toggle_figure_studio,
                        color="#27272a",
                    ).props("dense size=sm").tooltip(
                        "Toggle Matplotlib-style Figure Builder Studio (outer border, draggable widgets, live formula labels)"
                    )

                    mv_save_btn = ui.button("Snapshot PNG", icon="photo_camera", on_click=_export_mv_png, color="#ef4444").props("dense size=sm").tooltip(
                        "One-click PNG snapshot of the current view (or stitched Multi-View)"
                    )

            # Seamless borderless Views Grid Container (gap: 0, no dividers choking plots!)
            with ui.element("div").style("flex: 1; width: 100%; min-height: 0; position: relative; display: flex; flex-direction: column; overflow: hidden;"):
                views_grid = ui.element("div").style(
                    "flex: 1; width: 100%; min-height: 0; display: grid; grid-template-columns: 1fr; "
                    "grid-template-rows: 1fr; gap: 0; background: #060b16; overflow: hidden;"
                )

                with ui.element("div").style(
                    "position: absolute; top: 14px; left: 50%; transform: translateX(-50%); z-index: 30; "
                    "pointer-events: none; width: min(380px, calc(100% - 32px));"
                ) as _prog_overlay:
                    with ui.card().style(
                        "background: rgba(15, 23, 42, 0.92); backdrop-filter: blur(8px); "
                        "border: 1px solid rgba(34, 211, 238, 0.45); border-radius: 10px; "
                        "padding: 10px 14px; gap: 6px; box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);"
                    ).classes("w-full"):
                        with ui.row().classes("w-full items-center gap-2 no-wrap"):
                            ui.spinner("dots", size="xs", color="cyan-4")
                            _ov_lbl = ui.label("Working...").style(
                                "font-size: 12px; color: #f8fafc; font-weight: 700;"
                            )
                        _ov_bar = ui.linear_progress(
                            value=0.0, show_value=False, color="cyan-5"
                        ).props("instant-feedback rounded").classes("w-full")
                        _ov_det = ui.label("").style(
                            "font-size: 11px; color: #94a3b8; font-weight: 500;"
                        )
                _prog_overlay.set_visibility(False)
                busy_ui["overlay"] = _prog_overlay
                busy_ui["ov_lbl"] = _ov_lbl
                busy_ui["ov_bar"] = _ov_bar
                busy_ui["ov_det"] = _ov_det

                with ui.column().style(
                    "position: absolute; inset: 0; z-index: 20; align-items: center; justify-content: center; "
                    "pointer-events: none; padding: 24px;"
                ) as empty_state_overlay:
                    with ui.card().style(
                        "position: relative; pointer-events: auto; background: rgba(24, 24, 27, 0.92); backdrop-filter: blur(8px); "
                        "border: 1px solid #3f3f46; border-radius: 14px; padding: 26px 30px; max-width: 440px; "
                        "align-items: center; text-align: center; gap: 10px; box-shadow: 0 18px 40px rgba(0,0,0,0.45);"
                    ):
                        ui.button(
                            icon="close",
                            on_click=lambda: empty_state_overlay.set_visibility(False),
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
                            ui.button("Open File", icon="folder_open", on_click=lambda: pick_data_file(False), color="#ef4444").props("dense")
                            ui.button("Apply .metplot", icon="style", on_click=open_project_action, color="#27272a").props("dense")
                            ui.button("Download Data", icon="cloud_download", on_click=lambda: ui.navigate.to("/download"), color="#27272a").props("dense")
                        recent_existing = [p for p in preset_store.get_recent_files() if Path(p).exists()][:4]
                        if recent_existing:
                            ui.separator().classes("my-2")
                            ui.label("OR REOPEN A RECENT FILE").style("font-size: 10px; font-weight: 700; color: #94a3b8;")
                            with ui.row().classes("w-full justify-center gap-1 flex-wrap"):
                                for rf in recent_existing:
                                    async def _open_emp_r(fp: str = rf) -> None:
                                        rsnap = preset_store.get_recent_session(fp)
                                        if rsnap:
                                            await _load_files_and_apply_session(rsnap, fallback_file=fp)
                                        else:
                                            await load_dataset_path(fp, False)

                                    r_sum = preset_store.get_recent_session_summary(rf)
                                    r_lbl = Path(rf).name + (f" ({r_sum['n_layers']}L)" if r_sum and r_sum.get("n_layers") else "")
                                    ui.button(
                                        r_lbl,
                                        icon="restore" if r_sum else "history",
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
                        ps.mv_views[idx]["layer"] = e.value or "__all__"
                        await sync_view_to_gl(idx, fit_bounds=False)

                    async def _on_v_proj(e, idx=vi):
                        if ps.syncing_proj:
                            return
                        pr = e.value or "mercator"
                        if idx == 0:
                            _set_primary_projection(pr, reset=True)
                            return
                        ps.mv_views[idx]["proj"] = pr
                        _push_projection_cfg(view_idx=idx, reset=True)

                    l_sel = ui.select(
                        options=_mv_layer_opts(),
                        value=ps.mv_views[vi]["layer"],
                        on_change=_on_v_layer,
                    ).props("dense borderless").style("flex: 1; min-width: 110px; font-size: 11px;")
                    mv_layer_selects[vi] = l_sel

                    p_sel = ui.select(
                        options={
                            "mercator": "Map (Mercator)",
                            "orthographic": "3D Globe",
                            "polar_north": "North Polar",
                            "polar_south": "South Polar",
                            "equirectangular": "Global Flat",
                        },
                        value=ps.mv_views[vi]["proj"],
                        on_change=_guard_proj(_on_v_proj),
                    ).props("dense borderless").style("width: 125px; font-size: 11px;")
                    mv_proj_selects[vi] = p_sel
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
                for k in list(mv_proj_selects.keys()):
                    if k != 0:
                        mv_proj_selects.pop(k, None)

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
                "border-top: 1px solid #27272a; padding: 0 14px; "
                "align-items: center; gap: 10px; flex-wrap: nowrap;"
            ):
                play_btn = ui.button(icon="play_arrow", on_click=toggle_play, color="#ef4444").props("round dense")
                ui.button(icon="skip_previous", on_click=lambda: step_frame(-1), color="#27272a").props("round dense")
                ui.button(icon="skip_next", on_click=lambda: step_frame(1), color="#27272a").props("round dense")

                loop_meta = {
                    "loop": ("repeat", "Loop Mode: Repeat", "grey-9"),
                    "pingpong": ("sync_alt", "Loop Mode: Ping-Pong (Bounce)", "cyan-8"),
                    "once": ("trending_flat", "Loop Mode: Play Once", "amber-9"),
                }

                async def _cycle_loop_mode() -> None:
                    order = ("loop", "pingpong", "once")
                    ps.loop_mode = order[(order.index(ps.loop_mode) + 1) % len(order)]
                    ic, tip, col = loop_meta[ps.loop_mode]
                    loop_btn.props(f"round dense icon={ic} color={col}")
                    loop_btn.tooltip(tip)
                    await push_playback()

                loop_btn = ui.button(icon="repeat", on_click=_cycle_loop_mode, color="#27272a").props("round dense").tooltip(
                    "Loop Mode: Repeat"
                )

                trim_btn = ui.button("A–B", icon="content_cut", color="#27272a").props("dense no-caps size=sm").tooltip(
                    "Set A–B loop trim window"
                )
                with trim_btn, ui.menu().props("dark") as trim_menu:
                    with ui.column().style("padding: 12px; width: 250px; gap: 8px;"):
                        ui.label("A–B Playback Trim Range").style("font-size: 13px; font-weight: 700; color: #f8fafc;")

                        async def _apply_trim(_=None) -> None:
                            max_i = max(0, int(ps.num_times) - 1)
                            ps.trim_enabled = bool(trim_en_sw.value)
                            ps.trim_start = max(0, min(max_i, int(trim_a_in.value or 0)))
                            ps.trim_end = max(ps.trim_start, min(max_i, int(trim_b_in.value if trim_b_in.value is not None else max_i)))
                            _refresh_trim_controls()
                            await push_playback()

                        trim_en_sw = ui.switch("Enable A–B Trim", value=False, on_change=_apply_trim).props("dense color=amber-5")
                        with ui.row().classes("w-full gap-2"):
                            trim_a_in = ui.number(label="Start (A)", value=0, min=0, step=1, on_change=_apply_trim).props("dense outlined").classes("flex-1")
                            trim_b_in = ui.number(label="End (B)", value=0, min=0, step=1, on_change=_apply_trim).props("dense outlined").classes("flex-1")
                        with ui.row().classes("w-full gap-1"):
                            async def _set_trim_now(which: str) -> None:
                                cur_i = max(0, min(max(0, int(ps.num_times) - 1), int(round(ps.time_float))))
                                if which == "a":
                                    trim_a_in.set_value(cur_i)
                                else:
                                    trim_b_in.set_value(cur_i)
                                trim_en_sw.set_value(True)
                                await _apply_trim()

                            async def _reset_trim() -> None:
                                trim_en_sw.set_value(False)
                                trim_a_in.set_value(0)
                                trim_b_in.set_value(max(0, int(ps.num_times) - 1))
                                await _apply_trim()

                            ui.button("Set A", on_click=lambda: _set_trim_now("a"), color="#27272a").props("dense no-caps size=xs").classes("flex-1")
                            ui.button("Set B", on_click=lambda: _set_trim_now("b"), color="#27272a").props("dense no-caps size=xs").classes("flex-1")
                            ui.button("Reset", on_click=_reset_trim, color="#3f3f46").props("dense no-caps size=xs").classes("flex-1")

                def _refresh_trim_controls() -> None:
                    max_i = max(0, int(ps.num_times) - 1)
                    trim_a_in.props(f"max={max_i}")
                    trim_b_in.props(f"max={max_i}")
                    trim_a_in.set_value(ps.trim_start)
                    trim_b_in.set_value(ps.trim_end)
                    if ps.trim_enabled:
                        trim_btn.set_text(f"{ps.trim_start + 1}–{ps.trim_end + 1}")
                        trim_btn.props("dense no-caps size=sm color=amber-9")
                    else:
                        trim_btn.set_text("A–B")
                        trim_btn.props("dense no-caps size=sm color=grey-9")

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
                        _update_time_badges()
                        await render_current_time()

                time_slider = ui.slider(min=0, max=0, step=0.02, value=0, on_change=_guard_slider(_on_slider_change)).classes("flex-1")
                time_slider.on("mousedown", _pause_for_scrub)
                time_slider.on("touchstart", _pause_for_scrub)

                step_badge = ui.label("Step 1 / 1").style(
                    "font-size: 11px; font-weight: 700; color: #38bdf8; background: #27272a; "
                    "border: 1px solid #3f3f46; border-radius: 999px; padding: 2px 9px; "
                    "white-space: nowrap; font-variant-numeric: tabular-nums;"
                )

                async def _on_clock_driver_change(e):
                    if ps.syncing_editor:
                        return
                    new_clock = str(e.value or "auto")
                    if new_clock == ps.time_clock_id:
                        return
                    old_label = _resolve_step_time_label(max(0, int(ps.time_float)))
                    ps.time_clock_id = new_clock
                    _refresh_master_timeline()
                    if old_label and ps.master_times:
                        remapped = build_layer_time_map([old_label], ps.master_times, mode="nearest")
                        ps.time_float = float(remapped[0]) if remapped else 0.0
                    else:
                        ps.time_float = 0.0
                    await sync_layers_to_gl(fit_bounds=False)
                    await push_playback()
                    await render_current_time()

                clock_sel = ui.select(
                    options={"auto": "Clock: Auto"},
                    value="auto",
                    on_change=_guard_editor(_on_clock_driver_change),
                ).props("dense outlined options-dense").style("min-width: 140px; max-width: 210px;").tooltip(
                    "Choose which layer drives the master timeline when layers have different time steps"
                )
                clock_sel.set_visibility(False)

                def _refresh_clock_selector() -> None:
                    opts: dict[str, str] = {"auto": f"Clock: Auto ({ps.num_times})"}
                    valid_ids = {"auto"}
                    for layer in ps.layers:
                        if layer.get("type") == "trajectory":
                            continue
                        lt = _layer_times(layer)
                        if lt:
                            lid = str(layer["id"])
                            valid_ids.add(lid)
                            nm = str(layer.get("customName") or layer.get("varName") or layer.get("varKey") or lid)
                            if len(nm) > 18:
                                nm = nm[:16] + "…"
                            opts[lid] = f"{nm} ({len(lt)})"
                    if ps.time_clock_id not in valid_ids:
                        ps.time_clock_id = "auto"
                    prev_sync = ps.syncing_editor
                    ps.syncing_editor = True
                    try:
                        clock_sel.set_options(opts)
                        clock_sel.set_value(ps.time_clock_id)
                    finally:
                        ps.syncing_editor = prev_sync
                    clock_sel.set_visibility(bool(ps.has_time_mismatch))
                time_readout = ui.label("--").style(
                    "font-size: 12px; color: #e2e8f0; min-width: 145px; text-align: right; "
                    "white-space: nowrap; font-variant-numeric: tabular-nums;"
                )

                async def _on_smooth_toggle(e):
                    ps.smooth_interp = bool(e.value)
                    time_slider.props(f"step={0.02 if ps.smooth_interp else 1}")
                    await push_playback()
                    if not ps.playing:
                        await render_current_time()

                smooth_sw = ui.switch("Interpolate playback", value=True, on_change=_on_smooth_toggle).props("dense")

                def _on_follow_cam_toggle(e):
                    ps.traj_follow_cam = bool(e.value)
                    _run_js(f"window._metplotCallAll({_mv_count()}, 'setTrajFollowCam', {json.dumps(ps.traj_follow_cam)})")

                follow_cam_sw = ui.switch("Follow Parcel", value=False, on_change=_on_follow_cam_toggle).props("dense color=cyan").tooltip(
                    "Keep the map / 3D globe centered on the moving air parcel during playback & MP4/GIF export"
                )
                follow_cam_sw.set_visibility(False)

                async def _on_speed_change(e):
                    ps.steps_per_sec = float(e.value)
                    await push_playback()

                speed_sel = ui.select(
                    options={0.5: "0.5x", 1.0: "1x", 2.0: "2x", 4.0: "4x", 8.0: "8x", 12.0: "12x"},
                    value=2.0,
                    label="Speed",
                    on_change=_on_speed_change,
                ).props("dense outlined").style("width: 86px;")

        studio_ref["ctrl"] = build_studio_panel(ps, figure_layout_store, _run_js, _mv_count)

    render_layer_stack()

    plot_app_state.active_snapshot_fn = _build_plot_snapshot

    def _on_plot_disconnect() -> None:
        if ps.session_ready:
            _save_session_snapshot(persist_disk=True)
        if plot_app_state.active_snapshot_fn is _build_plot_snapshot:
            plot_app_state.active_snapshot_fn = None

    page_client.on_disconnect(_on_plot_disconnect)
    ui.timer(8.0, lambda: _save_session_snapshot(persist_disk=True))

    async def _load_files_and_apply_session(snap: dict[str, Any], fallback_file: str | None = None) -> None:
        """Load dataset file(s) recorded in snap and restore full layers, styles, timeline, and Studio."""
        files = [f for f in (snap.get("loaded_files") or []) if isinstance(f, str) and Path(f).exists()]
        if not files and fallback_file and Path(fallback_file).exists():
            files = [fallback_file]
        if not files:
            return
        await load_dataset_path(files[0], append=False)
        for extra_f in files[1:]:
            await load_dataset_path(extra_f, append=True)
        await _apply_plot_snapshot(snap, is_session_restore=True)
        await push_playback()
        ps.session_ready = True
        _save_session_snapshot(persist_disk=True)

    async def _startup_autoload():
        try:
            await asyncio.sleep(0.35)
            await push_hud_config()
            if plot_app_state.pending_file:
                target = plot_app_state.pending_file
                want_restore = bool(plot_app_state.restore_recent_session)
                plot_app_state.pending_file = None
                plot_app_state.restore_recent_session = False
                if want_restore:
                    rsnap = preset_store.get_recent_session(target)
                    if rsnap:
                        await _load_files_and_apply_session(rsnap, fallback_file=target)
                        ui.notify(f"Restored saved plot settings for {Path(target).name}.", type="positive")
                    else:
                        await load_dataset_path(target, append=False)
                        ps.session_ready = True
                        _save_session_snapshot()
                else:
                    await load_dataset_path(target, append=False)
                    ps.session_ready = True
                    _save_session_snapshot()
            elif dataset_mgr.file_path:
                empty_state_overlay.set_visibility(False)
                ps.meta = dataset_mgr.get_metadata()
                saved = plot_app_state.saved_session
                if not (isinstance(saved, dict) and (saved.get("layers") or [])):
                    saved = preset_store.get_recent_session(dataset_mgr.file_path)
                saved_files = (saved or {}).get("loaded_files") if isinstance(saved, dict) else None
                ps.loaded_files = (
                    list(saved_files)
                    if (isinstance(saved_files, list) and saved_files)
                    else [ps.meta["file_path"]]
                )
                file_path_input.set_value(ps.meta["file_path"])
                status_label.set_text(f"Loaded: {ps.meta['file_name']} ({len(ps.meta['variables'])} vars)")
                var_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
                sc_var_select.set_options(var_opts)
                w_u_select.set_options(var_opts)
                w_v_select.set_options(var_opts)
                if isinstance(saved, dict) and (saved.get("layers") or []):
                    await _apply_plot_snapshot(saved, is_session_restore=True)
                    await push_playback()
                if not ps.layers and ps.meta.get("variables"):
                    await add_scalar_layer_action(ps.meta["variables"][0]["key"], mode=0, opacity=1.0, fit=True)
                ps.session_ready = True
                _save_session_snapshot(persist_disk=False)
            if plot_app_state.pending_project:
                proj_path = plot_app_state.pending_project
                plot_app_state.pending_project = None
                if Path(proj_path).exists():
                    try:
                        proj = json.loads(Path(proj_path).read_text(encoding="utf-8"))
                        skipped = await _apply_plot_snapshot(proj, is_session_restore=False)
                        ps.session_ready = True
                        _save_session_snapshot()
                        msg = f"Applied template {Path(proj_path).name}"
                        if skipped:
                            msg += f" (unmatched: {', '.join(skipped)})"
                        ui.notify(msg, type="positive" if not skipped else "warning")
                    except Exception as exc:
                        ui.notify(f"Failed to apply template: {exc}", type="negative")
        finally:
            ps.session_ready = True

    ui.timer(0.1, _startup_autoload, once=True)

