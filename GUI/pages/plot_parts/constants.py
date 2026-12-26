"""Constants, inline head JS bridge, and initial state factory for /plot."""

from __future__ import annotations

from types import SimpleNamespace

from plotting_backend import DEFAULT_PROJECTION_CONFIG
from state import preset_store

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



PLOT_HEAD_HTML = (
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
          window._metplotScrub = function(value) {
            window._metplotScrubTarget = Number(value);
            if (window._metplotScrubFrame) return;
            window._metplotScrubFrame = requestAnimationFrame(() => {
              window._metplotScrubFrame = null;
              const time = window._metplotScrubTarget;
              for (let i = 0; i < window._metplotViewCount; i++) {
                window._metplotCallView(i, 'scrubTime', time).catch(console.error);
              }
            });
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
            const started = [];
            let frameNum = 0;
            const inFlight = [];
            const out = document.createElement('canvas');
            const ctx = out.getContext('2d');
            try {
            for (let i = 0; i < n; i++) {
              await window._metplotCallView(i, 'beginFrameExport', subframes);
              started.push(i);
              if (needsViewport) {
                await window._metplotCallView(i, 'setExportViewport', paneW, paneH, bbox);
              }
            }
            for (let t = opts.startIdx; t <= opts.endIdx; t++) {
              const kMax = (t < opts.endIdx) ? subframes : 1;
              for (let k = 0; k < kMax; k++) {
                const tf = t + (k / subframes);
                const loads = [];
                for (let i = 0; i < n; i++) {
                  loads.push(window._metplotCallView(i, 'loadTime', tf, false, true));
                }
                await Promise.all(loads);
                const blobs = await Promise.all(
                  Array.from({ length: n }, (_, i) => window._metplotCallView(
                    i,
                    'compositeFrameToBlob',
                    Boolean(opts.includeHud),
                    Boolean(opts.cropDataOnly),
                    bbox,
                    Number(opts.hudScale || 1.0),
                    'image/jpeg',
                    0.95
                  ))
                );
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
                const frameBlob = await new Promise(res => out.toBlob(res, 'image/jpeg', 0.95));
                const idxNow = frameNum++;
                const upP = fetch(
                  `/api/plot/export/frame?sid=${encodeURIComponent(opts.sessionId)}&idx=${idxNow}`,
                  { method: 'POST', body: frameBlob }
                ).then(resp => {
                  if (!resp.ok) throw new Error('Failed to upload multi-view export frame');
                });
                inFlight.push(upP);
                if (inFlight.length >= 3) {
                  await inFlight.shift();
                }
              }
            }
            await Promise.all(inFlight);
            } finally {
              await Promise.allSettled(inFlight);
              await Promise.allSettled(started.map(i => window._metplotCallView(i, 'finishFrameExport')));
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
              } else if (e.data.type === 'metplot_view_box') {
                if (viewIdx === 0 && Array.isArray(e.data.bbox) && e.data.bbox.length === 4) {
                  emitEvent('metplot_view_box', { bbox: e.data.bbox });
                }
              } else if (e.data.type === 'metplot_hotkey') {
                emitEvent('metplot_hotkey', { key: e.data.key, shiftKey: Boolean(e.data.shiftKey) });
              }
            });
            window.addEventListener('keydown', (e) => {
              const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
              if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target && e.target.isContentEditable)) return;
              if (e.ctrlKey || e.metaKey || e.altKey) return;
              if ([' ', 'ArrowLeft', 'ArrowRight', 'Home', 'End', '[', ']', 'f', 'F', 'Escape'].includes(e.key)) {
                e.preventDefault();
                emitEvent('metplot_hotkey', { key: e.key, shiftKey: Boolean(e.shiftKey) });
              }
            });
          }
        </script>
        """
)


def create_initial_plot_state() -> SimpleNamespace:
    """Create the per-client mutable state namespace for /plot."""
    return SimpleNamespace(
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
            "progressive_draw": False,
            "trail_hours": 0,
            "tracker_tab": "wind",
        },
        core_track_cfg={
            "var_key": "",
            "direction": "both",
            "dim_indices": {},
            "extremum": "max",
            "track_center": "centroid",
            "search_radius_km": 600.0,
            "threshold": None,
            "max_days": 0.0,
            "color_mode": "intensity",
            "progressive_draw": False,
            "trail_hours": 0,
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
        view_box=None,
    )
