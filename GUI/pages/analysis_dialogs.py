"""Interactive Analysis Dialogs for MetPlot:
- Point Meteogram & Ensemble Spaghetti / Plumes
- Skew-T Log-P + Hodograph + Severe Weather Indices (STP, SHIP, SCP, EHI)
- Great-Circle Vertical Cross-Sections (Distance vs. Pressure)
All rendered with fast HTML5 Canvas + native PNG save.
"""

from __future__ import annotations

import json
import uuid
from typing import Callable

from nicegui import run as run_nc, ui

from meteo_analysis import (
    extract_cross_section,
    extract_point_meteogram,
    extract_sounding,
)
from plotting_backend import BUILTIN_COLORMAPS
from state import dataset_mgr, file_select_save


def _build_point_locator_map(lat: float, lon: float, title: str = "Location") -> None:
    """Compact side OSM locator map showing the selected point (no zoom buttons or credits)."""
    with ui.column().style(
        "width: 240px; min-width: 220px; gap: 6px; background: #0f172a; "
        "border: 1px solid #334155; border-radius: 6px; padding: 8px;"
    ):
        ui.label(title).style("font-size: 11px; font-weight: 700; color: #f87171;")
        lmap = ui.leaflet(
            center=(lat, lon),
            zoom=5,
            options={"zoomControl": False, "attributionControl": False},
        ).style("width: 100%; height: 220px; border-radius: 4px;")
        lmap.marker(latlng=(lat, lon))
        ui.label(f"Lat: {lat:.3f}°  |  Lon: {lon:.3f}°").style("font-size: 11px; color: #cbd5e1;")


def _build_xsec_locator_map(lat1: float, lon1: float, lat2: float, lon2: float) -> None:
    """Compact side OSM locator map showing the A -> B cross-section line (no zoom buttons or credits)."""
    mid_lat = 0.5 * (lat1 + lat2)
    mid_lon = 0.5 * (lon1 + lon2)
    span = max(abs(lat2 - lat1), abs(lon2 - lon1), 0.5)
    zoom = 7 if span < 2 else (6 if span < 5 else (5 if span < 12 else (4 if span < 25 else 3)))
    with ui.column().style(
        "width: 250px; min-width: 230px; gap: 6px; background: #0f172a; "
        "border: 1px solid #334155; border-radius: 6px; padding: 8px;"
    ):
        ui.label("Cross-Section Path (A → B)").style("font-size: 11px; font-weight: 700; color: #f87171;")
        lmap = ui.leaflet(
            center=(mid_lat, mid_lon),
            zoom=zoom,
            options={"zoomControl": False, "attributionControl": False},
        ).style("width: 100%; height: 240px; border-radius: 4px;")
        lmap.marker(latlng=(lat1, lon1))
        lmap.marker(latlng=(lat2, lon2))
        lmap.generic_layer(
            name="polyline",
            args=[[[lat1, lon1], [lat2, lon2]], {"color": "#ef4444", "weight": 3, "dashArray": "6,4"}],
        )
        ui.label(f"A: {lat1:.2f}°, {lon1:.2f}°").style("font-size: 11px; color: #cbd5e1;")
        ui.label(f"B: {lat2:.2f}°, {lon2:.2f}°").style("font-size: 11px; color: #cbd5e1;")


async def _save_canvas_png(
    canvas_id: str,
    default_name: str,
    pending_png_saves: dict[str, str],
    run_js: Callable,
    locator_cfg: dict | None = None,
):
    out_path = await file_select_save(
        save_filename=default_name,
        file_types=("PNG Image (*.png)", "All files (*.*)"),
    )
    if not out_path:
        return
    if not out_path.lower().endswith(".png"):
        out_path += ".png"
    tok = uuid.uuid4().hex
    pending_png_saves[tok] = out_path
    js = f"""
    (async () => {{
      const cv = document.getElementById({json.dumps(canvas_id)});
      if (!cv) throw new Error('Canvas not found');
      const loc = {json.dumps(locator_cfg)};

      let exportCv = cv;
      if (loc) {{
        const sideW = 264;
        const pad = 12;
        const mapW = sideW - pad * 2;
        const mapH = Math.min(260, cv.height - 90);
        const out = document.createElement('canvas');
        out.width = cv.width + sideW;
        out.height = cv.height;
        const ctx = out.getContext('2d');
        ctx.fillStyle = '#0b1120';
        ctx.fillRect(0, 0, out.width, out.height);
        ctx.drawImage(cv, 0, 0);

        // Right-hand Locator Map Panel
        const mx = cv.width + pad;
        const my = 36;
        ctx.fillStyle = '#f87171';
        ctx.font = 'bold 12px system-ui, sans-serif';
        ctx.fillText(loc.title || 'Location', mx, 24);

        const latLonToTile = (lat, lon, z) => {{
          const n = Math.pow(2, z);
          const x = ((lon + 180) / 360) * n;
          const rad = (lat * Math.PI) / 180;
          const y = ((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * n;
          return [x, y];
        }};

        const isXsec = loc.mode === 'xsec';
        const cLat = isXsec ? 0.5 * (loc.lat1 + loc.lat2) : loc.lat;
        const cLon = isXsec ? 0.5 * (loc.lon1 + loc.lon2) : loc.lon;
        const span = isXsec ? Math.max(Math.abs(loc.lat2 - loc.lat1), Math.abs(loc.lon2 - loc.lon1), 0.5) : 5;
        const z = isXsec ? (span < 2 ? 7 : (span < 5 ? 6 : (span < 12 ? 5 : (span < 25 ? 4 : 3)))) : 5;
        const [cxTile, cyTile] = latLonToTile(cLat, cLon, z);
        const cxPx = cxTile * 256, cyPx = cyTile * 256;
        const tMinX = Math.floor((cxPx - mapW / 2) / 256);
        const tMaxX = Math.floor((cxPx + mapW / 2) / 256);
        const tMinY = Math.floor((cyPx - mapH / 2) / 256);
        const tMaxY = Math.floor((cyPx + mapH / 2) / 256);
        const nTiles = Math.pow(2, z);

        const loadTile = (tx, ty) => new Promise((resolve) => {{
          const wrapX = ((tx % nTiles) + nTiles) % nTiles;
          if (ty < 0 || ty >= nTiles) return resolve(null);
          const img = new Image();
          img.crossOrigin = 'anonymous';
          img.onload = () => resolve({{ img, tx, ty }});
          img.onerror = () => resolve(null);
          img.src = `https://tile.openstreetmap.org/${{z}}/${{wrapX}}/${{ty}}.png`;
        }});

        const jobs = [];
        for (let tx = tMinX; tx <= tMaxX; tx++) {{
          for (let ty = tMinY; ty <= tMaxY; ty++) jobs.push(loadTile(tx, ty));
        }}
        const loaded = await Promise.all(jobs);

        ctx.save();
        ctx.beginPath();
        ctx.rect(mx, my, mapW, mapH);
        ctx.clip();
        ctx.fillStyle = '#1e293b';
        ctx.fillRect(mx, my, mapW, mapH);
        for (const t of loaded) {{
          if (!t) continue;
          const dx = mx + mapW / 2 + (t.tx * 256 - cxPx);
          const dy = my + mapH / 2 + (t.ty * 256 - cyPx);
          ctx.drawImage(t.img, dx, dy, 256, 256);
        }}

        const toXY = (lat, lon) => {{
          const [tx, ty] = latLonToTile(lat, lon, z);
          return [mx + mapW / 2 + (tx * 256 - cxPx), my + mapH / 2 + (ty * 256 - cyPx)];
        }};

        if (isXsec) {{
          const [x1, y1] = toXY(loc.lat1, loc.lon1);
          const [x2, y2] = toXY(loc.lat2, loc.lon2);
          ctx.strokeStyle = '#ef4444';
          ctx.lineWidth = 3;
          ctx.setLineDash([6, 4]);
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
          ctx.setLineDash([]);
          for (const [px, py, lbl] of [[x1, y1, 'A'], [x2, y2, 'B']]) {{
            ctx.fillStyle = '#ef4444'; ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
            ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            ctx.fillStyle = '#ffffff'; ctx.font = 'bold 11px system-ui, sans-serif';
            ctx.fillText(lbl, px + 8, py - 4);
          }}
        }} else {{
          const [px, py] = toXY(loc.lat, loc.lon);
          ctx.fillStyle = '#ef4444'; ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
          ctx.beginPath(); ctx.arc(px, py, 6, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }}
        ctx.restore();

        ctx.strokeStyle = '#475569'; ctx.lineWidth = 1.2;
        ctx.strokeRect(mx, my, mapW, mapH);

        ctx.fillStyle = '#cbd5e1'; ctx.font = '11px system-ui, sans-serif';
        if (isXsec) {{
          ctx.fillText(`A: ${{loc.lat1.toFixed(2)}}°, ${{loc.lon1.toFixed(2)}}°`, mx, my + mapH + 18);
          ctx.fillText(`B: ${{loc.lat2.toFixed(2)}}°, ${{loc.lon2.toFixed(2)}}°`, mx, my + mapH + 34);
        }} else {{
          ctx.fillText(`Lat: ${{loc.lat.toFixed(3)}}°`, mx, my + mapH + 18);
          ctx.fillText(`Lon: ${{loc.lon.toFixed(3)}}°`, mx, my + mapH + 34);
        }}
        exportCv = out;
      }}

      const blob = await new Promise(r => exportCv.toBlob(r, 'image/png'));
      const resp = await fetch({json.dumps(f'/api/plot/export/png?tok={tok}')}, {{ method: 'POST', body: blob }});
      if (!resp.ok) throw new Error('Failed to write PNG');
      return true;
    }})()
    """
    try:
        await run_js(js, timeout=25.0)
        ui.notify(f"Saved PNG to: {out_path}", type="positive")
    except Exception as exc:
        pending_png_saves.pop(tok, None)
        ui.notify(f"Save PNG failed: {exc}", type="negative")


# =====================================================================
# 1. POINT METEOGRAM & ENSEMBLE SPAGHETTI / PLUME DIALOG
# =====================================================================
async def open_meteogram_dialog(
    lat: float,
    lon: float,
    active_layer: dict | None,
    meta: dict | None,
    pending_png_saves: dict[str, str],
    run_js: Callable,
):
    if not meta or not meta.get("variables"):
        ui.notify("Load a dataset first.", type="warning")
        return

    var_opts = {v["key"]: v["label"] for v in meta["variables"]}
    init_vk = (
        active_layer.get("varKey")
        if (active_layer and active_layer.get("type") == "scalar")
        else meta["variables"][0]["key"]
    )
    scale = float(active_layer.get("scale", 1.0)) if active_layer else 1.0
    offset = float(active_layer.get("offset", 0.0)) if active_layer else 0.0
    unit_override = (active_layer.get("displayUnit") or "") if active_layer else ""
    dim_indices = dict(active_layer.get("dimIndices") or {}) if active_layer else {}

    cid = f"meteo_cv_{uuid.uuid4().hex[:8]}"

    with ui.dialog() as dlg, ui.card().style("padding: 18px; width: 1140px; max-width: 97vw; background: #111827;"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"Point Meteogram — ({lat:.2f}°, {lon:.2f}°)").style("font-size: 16px; font-weight: 700;")
            with ui.row().classes("gap-2"):
                ui.button(
                    "Save PNG",
                    icon="download",
                    on_click=lambda: _save_canvas_png(
                        cid,
                        f"meteogram_{lat:.1f}_{lon:.1f}.png",
                        pending_png_saves,
                        run_js,
                        locator_cfg={"mode": "point", "lat": lat, "lon": lon, "title": "Selected Point"},
                    ),
                    color="#ef4444",
                ).props("dense size=sm")
                ui.button("Close", on_click=dlg.close, color="#3f3f46").props("dense size=sm")

        with ui.row().classes("w-full gap-2 items-center mt-1"):
            v_sel = ui.select(label="Variable", options=var_opts, value=init_vk).props("dense outlined").classes("flex-1")
            info_lbl = ui.label("").style("font-size: 11px; color: #38bdf8;")

        with ui.row().classes("w-full gap-3 items-start no-wrap"):
            ui.html(f'<canvas id="{cid}" width="880" height="440" style="width:100%; height:auto; border-radius:6px; border:1px solid #334155; background:#0b1120;"></canvas>').classes("flex-1")
            _build_point_locator_map(lat, lon, "Selected Point")

        async def _draw(_=None):
            vk = v_sel.value
            use_sc = scale if vk == init_vk else 1.0
            use_off = offset if vk == init_vk else 0.0
            try:
                res = await run_nc.io_bound(
                    extract_point_meteogram, dataset_mgr, vk, lat, lon, dim_indices, use_sc, use_off
                )
            except Exception as exc:
                ui.notify(f"Meteogram error: {exc}", type="negative")
                return
            disp_u = unit_override if (vk == init_vk and unit_override) else (res.get("units") or "")
            res["display_unit"] = disp_u
            if res["is_ensemble"]:
                info_lbl.set_text(f"Ensemble ({len(res['members'])} members) • Nearest grid: {res['lat']}°, {res['lon']}°")
            else:
                info_lbl.set_text(f"Deterministic • Nearest grid: {res['lat']}°, {res['lon']}°")

            js = f"""
            (() => {{
              const d = {json.dumps(res)};
              const cv = document.getElementById({json.dumps(cid)});
              if (!cv) return;
              const ctx = cv.getContext('2d');
              const W = cv.width, H = cv.height;
              const padL = 68, padR = 24, padT = 44, padB = 64;
              const pw = W - padL - padR, ph = H - padT - padB;

              ctx.fillStyle = '#0b1120';
              ctx.fillRect(0, 0, W, H);

              const n = Math.max(1, d.times.length);
              let ymin = d.vmin, ymax = d.vmax;
              if (Math.abs(ymax - ymin) < 1e-6) {{ ymin -= 1; ymax += 1; }}
              const yPad = (ymax - ymin) * 0.08;
              ymin -= yPad; ymax += yPad;

              const xOf = (i) => padL + (n > 1 ? (i / (n - 1)) * pw : pw * 0.5);
              const yOf = (v) => padT + ph - ((v - ymin) / (ymax - ymin)) * ph;

              // Gridlines
              ctx.strokeStyle = '#1e293b';
              ctx.lineWidth = 1;
              ctx.fillStyle = '#94a3b8';
              ctx.font = '11px system-ui, sans-serif';
              for (let k = 0; k <= 5; k++) {{
                const val = ymin + (ymax - ymin) * (k / 5);
                const y = yOf(val);
                ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
                ctx.textAlign = 'right';
                ctx.fillText(val.toFixed(Math.abs(ymax - ymin) < 10 ? 2 : 1), padL - 8, y + 4);
              }}
              const stepX = Math.max(1, Math.ceil(n / 8));
              ctx.textAlign = 'center';
              for (let i = 0; i < n; i += stepX) {{
                const x = xOf(i);
                ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
                const lbl = (d.times[i] || '').replace(' UTC', '');
                ctx.fillText(lbl.slice(-11), x, H - padB + 18);
              }}

              // Title
              ctx.textAlign = 'left';
              ctx.fillStyle = '#f8fafc';
              ctx.font = 'bold 14px system-ui, sans-serif';
              const uStr = d.display_unit ? ` (${{d.display_unit}})` : '';
              ctx.fillText(`${{d.var_name}}${{uStr}} @ (${{d.lat}}°, ${{d.lon}}°)` + (d.is_ensemble ? ` — ${{d.members.length}} Ensemble Members` : ''), padL, 26);

              if (d.is_ensemble) {{
                // 10-90th percentile shaded plume
                ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
                ctx.beginPath();
                let started = false;
                for (let i = 0; i < n; i++) {{
                  if (d.p90[i] === null) continue;
                  if (!started) {{ ctx.moveTo(xOf(i), yOf(d.p90[i])); started = true; }}
                  else ctx.lineTo(xOf(i), yOf(d.p90[i]));
                }}
                for (let i = n - 1; i >= 0; i--) {{
                  if (d.p10[i] === null) continue;
                  ctx.lineTo(xOf(i), yOf(d.p10[i]));
                }}
                ctx.closePath();
                ctx.fill();

                // Individual spaghetti members
                ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
                ctx.lineWidth = 1;
                for (const mem of d.members) {{
                  ctx.beginPath();
                  let st = false;
                  for (let i = 0; i < mem.length; i++) {{
                    if (mem[i] === null) {{ st = false; continue; }}
                    if (!st) {{ ctx.moveTo(xOf(i), yOf(mem[i])); st = true; }}
                    else ctx.lineTo(xOf(i), yOf(mem[i]));
                  }}
                  ctx.stroke();
                }}

                // Ensemble Mean (bold red)
                ctx.strokeStyle = '#ef4444';
                ctx.lineWidth = 2.6;
                ctx.beginPath();
                let st = false;
                for (let i = 0; i < n; i++) {{
                  if (d.mean[i] === null) {{ st = false; continue; }}
                  if (!st) {{ ctx.moveTo(xOf(i), yOf(d.mean[i])); st = true; }}
                  else ctx.lineTo(xOf(i), yOf(d.mean[i]));
                }}
                ctx.stroke();

                // Legend
                ctx.font = '11px system-ui, sans-serif';
                ctx.fillStyle = '#ef4444'; ctx.fillText('— Mean', W - 210, 26);
                ctx.fillStyle = '#38bdf8'; ctx.fillText('■ 10–90% Spread', W - 150, 26);
              }} else {{
                // Deterministic line + soft fill
                ctx.fillStyle = 'rgba(239, 68, 68, 0.16)';
                ctx.beginPath();
                let firstI = -1, lastI = -1;
                for (let i = 0; i < n; i++) {{
                  if (d.values[i] === null) continue;
                  if (firstI < 0) {{ firstI = i; ctx.moveTo(xOf(i), yOf(d.values[i])); }}
                  else ctx.lineTo(xOf(i), yOf(d.values[i]));
                  lastI = i;
                }}
                if (firstI >= 0) {{
                  ctx.lineTo(xOf(lastI), H - padB);
                  ctx.lineTo(xOf(firstI), H - padB);
                  ctx.closePath();
                  ctx.fill();
                }}
                ctx.strokeStyle = '#ef4444';
                ctx.lineWidth = 2.4;
                ctx.beginPath();
                let st = false;
                for (let i = 0; i < n; i++) {{
                  if (d.values[i] === null) {{ st = false; continue; }}
                  if (!st) {{ ctx.moveTo(xOf(i), yOf(d.values[i])); st = true; }}
                  else ctx.lineTo(xOf(i), yOf(d.values[i]));
                }}
                ctx.stroke();
              }}

              // Axes border
              ctx.strokeStyle = '#475569';
              ctx.lineWidth = 1.2;
              ctx.strokeRect(padL, padT, pw, ph);
            }})()
            """
            run_js(js)

        v_sel.on_value_change(_draw)
    dlg.open()
    await _draw()


# =====================================================================
# 2. SKEW-T LOG-P + HODOGRAPH + SEVERE INDICES (STP, SHIP, SCP, EHI)
# =====================================================================
async def open_skewt_dialog(
    lat: float,
    lon: float,
    init_time_idx: int,
    num_times: int,
    dim_indices: dict[str, int],
    pending_png_saves: dict[str, str],
    run_js: Callable,
):
    cid = f"skewt_cv_{uuid.uuid4().hex[:8]}"
    st = {"t": max(0, min(num_times - 1, int(init_time_idx)))}

    with ui.dialog() as dlg, ui.card().style("padding: 16px; width: 1220px; max-width: 98vw; background: #111827;"):
        with ui.row().classes("w-full items-center justify-between"):
            hdr_lbl = ui.label(f"Skew-T Log-P & Hodograph — ({lat:.2f}°, {lon:.2f}°)").style("font-size: 16px; font-weight: 700;")
            with ui.row().classes("gap-1 items-center"):
                async def _step(delta: int):
                    st["t"] = (st["t"] + delta) % max(1, num_times)
                    await _draw()

                ui.button(icon="chevron_left", on_click=lambda: _step(-1), color="#27272a").props("dense size=sm").tooltip("Previous Time Step")
                t_lbl_ui = ui.label("").style("font-size: 12px; color: #38bdf8; min-width: 130px; text-align: center;")
                ui.button(icon="chevron_right", on_click=lambda: _step(1), color="#27272a").props("dense size=sm").tooltip("Next Time Step")
                ui.button(
                    "Save PNG",
                    icon="download",
                    on_click=lambda: _save_canvas_png(
                        cid,
                        f"skewt_{lat:.1f}_{lon:.1f}.png",
                        pending_png_saves,
                        run_js,
                        locator_cfg={"mode": "point", "lat": lat, "lon": lon, "title": "Sounding Location"},
                    ),
                    color="#ef4444",
                ).props("dense size=sm")
                ui.button("Close", on_click=dlg.close, color="#3f3f46").props("dense size=sm")

        with ui.row().classes("w-full gap-3 items-start no-wrap"):
            ui.html(f'<canvas id="{cid}" width="960" height="620" style="width:100%; height:auto; border-radius:6px; border:1px solid #334155; background:#0b1120;"></canvas>').classes("flex-1")
            _build_point_locator_map(lat, lon, "Sounding Location")

        async def _draw():
            try:
                res = await run_nc.io_bound(extract_sounding, dataset_mgr, lat, lon, st["t"], dim_indices)
            except Exception as exc:
                ui.notify(f"Skew-T error: {exc}", type="negative")
                dlg.close()
                return

            t_lbl_ui.set_text(res.get("time_label") or f"Step {st['t'] + 1}")
            hdr_lbl.set_text(f"Skew-T Log-P, Hodograph & Severe Indices — ({res['lat']}°, {res['lon']}°)")

            js = f"""
            (() => {{
              const d = {json.dumps(res)};
              const cv = document.getElementById({json.dumps(cid)});
              if (!cv) return;
              const ctx = cv.getContext('2d');
              const W = cv.width, H = cv.height;
              ctx.fillStyle = '#0b1120';
              ctx.fillRect(0, 0, W, H);

              // ---- LEFT: SKEW-T LOG-P ----
              const sx0 = 56, sy0 = 36, sw = 490, sh = 540;
              const pMax = 1050, pMin = 100;
              const tMin = -40, tMax = 45;
              const skewFactor = 0.85; // classic ~45 deg skew

              const yOfP = (p) => sy0 + sh * (Math.log(p / pMin) / Math.log(pMax / pMin));
              const xOfTP = (t, p) => {{
                const yn = (yOfP(p) - sy0) / sh; // 0 at top (100hPa), 1 at bottom (1050hPa)
                const tFrac = (t - tMin) / (tMax - tMin);
                return sx0 + (tFrac + (1.0 - yn) * skewFactor) * sw;
              }};

              ctx.save();
              ctx.beginPath();
              ctx.rect(sx0, sy0, sw, sh);
              ctx.clip();

              ctx.fillStyle = '#0f172a';
              ctx.fillRect(sx0, sy0, sw, sh);

              // Isobars (horizontal)
              const isobars = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100];
              ctx.strokeStyle = '#1e293b';
              ctx.lineWidth = 1;
              for (const p of isobars) {{
                const y = yOfP(p);
                ctx.beginPath(); ctx.moveTo(sx0, y); ctx.lineTo(sx0 + sw, y); ctx.stroke();
              }}

              // Skewed Isotherms (every 10C; 0C highlighted cyan)
              for (let t = -110; t <= 50; t += 10) {{
                ctx.strokeStyle = (t === 0) ? 'rgba(34, 211, 238, 0.55)' : 'rgba(148, 163, 184, 0.22)';
                ctx.lineWidth = (t === 0) ? 1.5 : 0.9;
                ctx.beginPath();
                ctx.moveTo(xOfTP(t, pMax), yOfP(pMax));
                ctx.lineTo(xOfTP(t, pMin), yOfP(pMin));
                ctx.stroke();
              }}

              // Dry Adiabats (theta = const)
              ctx.strokeStyle = 'rgba(251, 146, 60, 0.20)';
              ctx.lineWidth = 0.8;
              for (let th = -30; th <= 150; th += 20) {{
                ctx.beginPath();
                for (let k = 0; k <= 30; k++) {{
                  const p = pMax - (pMax - pMin) * (k / 30);
                  const tk = (th + 273.15) * Math.pow(p / 1000.0, 0.28571) - 273.15;
                  const x = xOfTP(tk, p), y = yOfP(p);
                  if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
                }}
                ctx.stroke();
              }}

              // Saturation Mixing Ratio lines (green dashed)
              ctx.strokeStyle = 'rgba(74, 222, 128, 0.18)';
              ctx.setLineDash([4, 4]);
              for (const w of [1, 2, 4, 8, 12, 16, 20]) {{
                ctx.beginPath();
                for (let k = 0; k <= 20; k++) {{
                  const p = pMax - (pMax - 300) * (k / 20);
                  const e = (p * (w / 1000.0)) / (0.622 + w / 1000.0);
                  const td = (243.5 * Math.log(Math.max(e / 6.112, 1e-6))) / (17.67 - Math.log(Math.max(e / 6.112, 1e-6)));
                  const x = xOfTP(td, p), y = yOfP(p);
                  if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
                }}
                ctx.stroke();
              }}
              ctx.setLineDash([]);

              // Helper to interp env T at p
              const interpEnv = (pTarget) => {{
                const ps = d.p_hpa, ts = d.t_c;
                for (let i = 0; i < ps.length - 1; i++) {{
                  if (ps[i] >= pTarget && ps[i + 1] <= pTarget) {{
                    const f = (pTarget - ps[i]) / (ps[i + 1] - ps[i]);
                    return ts[i] + f * (ts[i + 1] - ts[i]);
                  }}
                }}
                return ts[ts.length - 1];
              }};

              // Shade CAPE (red-orange) between SB parcel and environment
              if (d.sb && d.sb.parcel_p && d.sb.parcel_p.length > 2) {{
                const pp = d.sb.parcel_p, pt = d.sb.parcel_t;
                for (let i = 0; i < pp.length - 1; i++) {{
                  const p1 = pp[i], p2 = pp[i + 1];
                  const tp1 = pt[i], tp2 = pt[i + 1];
                  const te1 = interpEnv(p1), te2 = interpEnv(p2);
                  const diff = 0.5 * ((tp1 - te1) + (tp2 - te2));
                  if (Math.abs(diff) < 0.05) continue;
                  ctx.fillStyle = diff > 0 ? 'rgba(239, 68, 68, 0.24)' : 'rgba(59, 130, 246, 0.20)';
                  ctx.beginPath();
                  ctx.moveTo(xOfTP(te1, p1), yOfP(p1));
                  ctx.lineTo(xOfTP(tp1, p1), yOfP(p1));
                  ctx.lineTo(xOfTP(tp2, p2), yOfP(p2));
                  ctx.lineTo(xOfTP(te2, p2), yOfP(p2));
                  ctx.closePath();
                  ctx.fill();
                }}

                // Parcel curve (dashed yellow)
                ctx.strokeStyle = '#facc15';
                ctx.lineWidth = 2.0;
                ctx.setLineDash([6, 4]);
                ctx.beginPath();
                for (let i = 0; i < pp.length; i++) {{
                  const x = xOfTP(pt[i], pp[i]), y = yOfP(pp[i]);
                  if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
                }}
                ctx.stroke();
                ctx.setLineDash([]);
              }}

              // Dewpoint curve (bold green, only when dataset has real moisture)
              if (d.has_moisture && Array.isArray(d.td_c)) {{
                ctx.strokeStyle = '#22c55e';
                ctx.lineWidth = 2.5;
                ctx.beginPath();
                let penDown = false;
                for (let i = 0; i < d.p_hpa.length; i++) {{
                  const tdv = d.td_c[i];
                  if (tdv === null || tdv === undefined || !Number.isFinite(tdv)) {{
                    penDown = false;
                    continue;
                  }}
                  const x = xOfTP(tdv, d.p_hpa[i]), y = yOfP(d.p_hpa[i]);
                  if (!penDown) {{ ctx.moveTo(x, y); penDown = true; }} else ctx.lineTo(x, y);
                }}
                ctx.stroke();
              }}

              // Faint Ensemble Member T Spread (if ensemble file)
              if (Array.isArray(d.ens_t_profiles)) {{
                ctx.strokeStyle = 'rgba(248, 113, 113, 0.25)';
                ctx.lineWidth = 1.0;
                for (const prof of d.ens_t_profiles) {{
                  ctx.beginPath();
                  for (let i = 0; i < Math.min(d.p_hpa.length, prof.length); i++) {{
                    const x = xOfTP(prof[i], d.p_hpa[i]), y = yOfP(d.p_hpa[i]);
                    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
                  }}
                  ctx.stroke();
                }}
              }}

              // Temperature curve (bold red)
              ctx.strokeStyle = '#ef4444';
              ctx.lineWidth = 2.8;
              ctx.beginPath();
              for (let i = 0; i < d.p_hpa.length; i++) {{
                const x = xOfTP(d.t_c[i], d.p_hpa[i]), y = yOfP(d.p_hpa[i]);
                if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
              }}
              ctx.stroke();

              // LCL / LFC / EL markers
              const markLevel = (pVal, text, col) => {{
                if (!pVal || pVal < pMin || pVal > pMax) return;
                const y = yOfP(pVal);
                ctx.strokeStyle = col;
                ctx.lineWidth = 1.3;
                ctx.beginPath(); ctx.moveTo(sx0 + sw - 54, y); ctx.lineTo(sx0 + sw, y); ctx.stroke();
                ctx.fillStyle = col;
                ctx.font = 'bold 10px system-ui, sans-serif';
                ctx.textAlign = 'right';
                ctx.fillText(text, sx0 + sw - 4, y - 3);
              }};
              if (d.sb) {{
                markLevel(d.sb.lcl_hpa, `LCL ${{Math.round(d.sb.lcl_hpa)}}`, '#38bdf8');
                markLevel(d.sb.lfc_hpa, `LFC ${{Math.round(d.sb.lfc_hpa)}}`, '#facc15');
                markLevel(d.sb.el_hpa, `EL ${{Math.round(d.sb.el_hpa)}}`, '#f87171');
              }}

              ctx.restore();

              // Border + Isobar & Temp labels
              ctx.strokeStyle = '#475569';
              ctx.lineWidth = 1.4;
              ctx.strokeRect(sx0, sy0, sw, sh);

              ctx.fillStyle = '#cbd5e1';
              ctx.font = '11px system-ui, sans-serif';
              ctx.textAlign = 'right';
              for (const p of isobars) {{
                ctx.fillText(String(p), sx0 - 6, yOfP(p) + 4);
              }}
              ctx.textAlign = 'center';
              for (let t = -30; t <= 40; t += 10) {{
                const x = xOfTP(t, pMax);
                if (x >= sx0 && x <= sx0 + sw) ctx.fillText(`${{t}}°C`, x, sy0 + sh + 18);
              }}
              ctx.textAlign = 'left';
              ctx.fillStyle = '#f8fafc';
              ctx.font = 'bold 13px system-ui, sans-serif';
              ctx.fillText(`Skew-T Log-P  •  ${{d.time_label || ''}}  •  (${{d.lat}}°, ${{d.lon}}°)` + (d.has_moisture ? '' : '  [No RH/Q in file]'), sx0, 22);

              // Wind Barbs staff on right of Skew-T
              if (d.has_wind && d.u_ms && d.v_ms) {{
                const bx = sx0 + sw + 28;
                ctx.strokeStyle = '#334155';
                ctx.beginPath(); ctx.moveTo(bx, sy0); ctx.lineTo(bx, sy0 + sh); ctx.stroke();
                const drawBarb = (x, y, u, v) => {{
                  const spdKt = Math.hypot(u, v) * 1.943844;
                  if (spdKt < 2) {{
                    ctx.strokeStyle = '#e2e8f0'; ctx.lineWidth = 1.1;
                    ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.stroke();
                    return;
                  }}
                  const len = 22;
                  const ang = Math.atan2(v, u); // math angle
                  // Staff points into wind (-u, -v)
                  const dx = -Math.cos(ang), dy = Math.sin(ang);
                  ctx.strokeStyle = '#e2e8f0'; ctx.fillStyle = '#e2e8f0'; ctx.lineWidth = 1.2;
                  ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + dx * len, y + dy * len); ctx.stroke();
                  const px = dy, py = -dx; // perpendicular for ticks
                  let rem = Math.round(spdKt / 5) * 5;
                  let pos = len;
                  while (rem >= 50 && pos > 4) {{
                    ctx.beginPath();
                    ctx.moveTo(x + dx * pos, y + dy * pos);
                    ctx.lineTo(x + dx * (pos - 4) + px * 8, y + dy * (pos - 4) + py * 8);
                    ctx.lineTo(x + dx * (pos - 5), y + dy * (pos - 5));
                    ctx.closePath(); ctx.fill();
                    pos -= 6; rem -= 50;
                  }}
                  while (rem >= 10 && pos > 3) {{
                    ctx.beginPath();
                    ctx.moveTo(x + dx * pos, y + dy * pos);
                    ctx.lineTo(x + dx * (pos + 2) + px * 8, y + dy * (pos + 2) + py * 8);
                    ctx.stroke();
                    pos -= 3.5; rem -= 10;
                  }}
                  if (rem >= 5 && pos > 2) {{
                    ctx.beginPath();
                    ctx.moveTo(x + dx * pos, y + dy * pos);
                    ctx.lineTo(x + dx * (pos + 1) + px * 4.5, y + dy * (pos + 1) + py * 4.5);
                    ctx.stroke();
                  }}
                }};
                let lastY = 9999;
                for (let i = 0; i < d.p_hpa.length; i++) {{
                  const y = yOfP(d.p_hpa[i]);
                  if (y < sy0 + 6 || y > sy0 + sh - 6) continue;
                  if (Math.abs(lastY - y) < 18) continue;
                  drawBarb(bx, y, d.u_ms[i], d.v_ms[i]);
                  lastY = y;
                }}
              }}

              // ---- TOP-RIGHT: HODOGRAPH ----
              const hx = 610, hy = 36, hw = 330, hh = 260;
              const hcx = hx + hw / 2, hcy = hy + hh / 2;
              ctx.fillStyle = '#0f172a';
              ctx.fillRect(hx, hy, hw, hh);
              ctx.strokeStyle = '#475569';
              ctx.strokeRect(hx, hy, hw, hh);

              ctx.fillStyle = '#f8fafc';
              ctx.font = 'bold 12px system-ui, sans-serif';
              ctx.textAlign = 'left';
              ctx.fillText('Hodograph (kt)', hx + 8, hy + 18);

              const ktScale = 2.0; // px per knot (60 kt radius = 120 px)
              ctx.strokeStyle = '#1e293b'; ctx.lineWidth = 1;
              ctx.beginPath(); ctx.moveTo(hx, hcy); ctx.lineTo(hx + hw, hcy); ctx.stroke();
              ctx.beginPath(); ctx.moveTo(hcx, hy); ctx.lineTo(hcx, hy + hh); ctx.stroke();
              ctx.fillStyle = '#64748b'; ctx.font = '10px system-ui, sans-serif';
              for (const rKt of [15, 30, 45, 60]) {{
                ctx.beginPath(); ctx.arc(hcx, hcy, rKt * ktScale, 0, Math.PI * 2); ctx.stroke();
                ctx.fillText(`${{rKt}}`, hcx + rKt * ktScale + 2, hcy - 2);
              }}

              if (d.has_wind && d.u_ms && d.v_ms && d.z_m) {{
                const z0 = d.z_m[0];
                const MS2KT = 1.943844;
                const hodoCol = (zkm) => zkm < 1 ? '#ef4444' : (zkm < 3 ? '#22c55e' : (zkm < 6 ? '#facc15' : '#38bdf8'));
                ctx.lineWidth = 2.4;
                for (let i = 0; i < d.u_ms.length - 1; i++) {{
                  const zkm = (d.z_m[i] - z0) / 1000.0;
                  if (zkm > 10.0) break;
                  ctx.strokeStyle = hodoCol(zkm);
                  ctx.beginPath();
                  ctx.moveTo(hcx + d.u_ms[i] * MS2KT * ktScale, hcy - d.v_ms[i] * MS2KT * ktScale);
                  ctx.lineTo(hcx + d.u_ms[i + 1] * MS2KT * ktScale, hcy - d.v_ms[i + 1] * MS2KT * ktScale);
                  ctx.stroke();
                }}
                // Bunkers Right Mover
                const rm = d.indices && d.indices.Bunkers_RM;
                if (rm) {{
                  const rx = hcx + rm[0] * MS2KT * ktScale;
                  const ry = hcy - rm[1] * MS2KT * ktScale;
                  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5;
                  ctx.beginPath(); ctx.arc(rx, ry, 4.5, 0, Math.PI * 2); ctx.stroke();
                  ctx.fillStyle = '#ffffff'; ctx.font = 'bold 10px system-ui, sans-serif';
                  ctx.fillText('RM', rx + 7, ry + 3);
                }}
                // Legend
                ctx.font = '10px system-ui, sans-serif';
                ctx.fillStyle = '#ef4444'; ctx.fillText('0-1km', hx + 8, hy + hh - 8);
                ctx.fillStyle = '#22c55e'; ctx.fillText('1-3km', hx + 48, hy + hh - 8);
                ctx.fillStyle = '#facc15'; ctx.fillText('3-6km', hx + 88, hy + hh - 8);
                ctx.fillStyle = '#38bdf8'; ctx.fillText('6-10km', hx + 128, hy + hh - 8);
              }}

              // ---- BOTTOM-RIGHT: SEVERE WEATHER INDICES ----
              const ix = 610, iy = 310, iw = 330, ih = 266;
              ctx.fillStyle = '#0f172a';
              ctx.fillRect(ix, iy, iw, ih);
              ctx.strokeStyle = '#475569';
              ctx.strokeRect(ix, iy, iw, ih);
              ctx.fillStyle = '#f87171';
              ctx.font = 'bold 12px system-ui, sans-serif';
              ctx.fillText('THERMO & SEVERE INDICES', ix + 10, iy + 20);

              const idx = d.indices || {{}};
              const fmt = (v, u='') => (v === null || v === undefined) ? '—' : `${{v}}${{u}}`;
              const rows = [
                ['STP (Tornado)', fmt(idx.STP), idx.STP >= 1 ? '#ef4444' : '#e2e8f0'],
                ['SHIP (Hail)', fmt(idx.SHIP), idx.SHIP >= 1 ? '#facc15' : '#e2e8f0'],
                ['SCP (Supercell)', fmt(idx.SCP), idx.SCP >= 1 ? '#fb923c' : '#e2e8f0'],
                ['EHI (0-1 / 0-3)', `${{fmt(idx.EHI_0_1)}} / ${{fmt(idx.EHI_0_3)}}`, '#e2e8f0'],
                ['SBCAPE / CIN', `${{fmt(idx.SBCAPE)}} / ${{fmt(idx.SBCIN)}} J/kg`, '#38bdf8'],
                ['MUCAPE / MLCAPE', `${{fmt(idx.MUCAPE)}} / ${{fmt(idx.MLCAPE)}} J/kg`, '#38bdf8'],
                ['SBLCL / MLLCL', `${{fmt(idx.SBLCL_m, 'm')}} / ${{fmt(idx.MLLCL_m, 'm')}}`, '#cbd5e1'],
                ['700–500 LR / T500', `${{fmt(idx.LR_700_500, ' °C/km')}}  (${{fmt(idx.T500_C, '°C')}})`, '#cbd5e1'],
                ['Shear 0-1 / 0-3 / 0-6', `${{fmt(idx.Shear_0_1_kt)}} / ${{fmt(idx.Shear_0_3_kt)}} / ${{fmt(idx.Shear_0_6_kt, ' kt')}}`, '#4ade80'],
                ['SRH 0-1 / 0-3 km', `${{fmt(idx.SRH_0_1)}} / ${{fmt(idx.SRH_0_3, ' m²/s²')}}`, '#4ade80'],
              ];

              let ry = iy + 42;
              for (const [k, v, col] of rows) {{
                ctx.fillStyle = '#94a3b8';
                ctx.font = '11px system-ui, sans-serif';
                ctx.textAlign = 'left';
                ctx.fillText(k, ix + 10, ry);
                ctx.fillStyle = col;
                ctx.font = 'bold 11px system-ui, sans-serif';
                ctx.textAlign = 'right';
                ctx.fillText(v, ix + iw - 10, ry);
                ry += 22;
              }}
              ctx.textAlign = 'left';
            }})()
            """
            run_js(js)

    dlg.open()
    await _draw()


# =====================================================================
# 3. VERTICAL CROSS-SECTION DIALOG (A -> B vs. LOG-PRESSURE)
# =====================================================================
async def open_cross_section_dialog(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    init_time_idx: int,
    num_times: int,
    dim_indices: dict[str, int],
    meta: dict | None,
    pending_png_saves: dict[str, str],
    run_js: Callable,
):
    if not meta or not meta.get("variables"):
        ui.notify("Load a dataset first.", type="warning")
        return

    pl_vars = {
        v["key"]: v["label"]
        for v in meta["variables"]
        if any(ed["dim"].lower() in ("isobaricinhpa", "level", "plev", "pressure", "isobaric") for ed in (v.get("extra_dims") or []))
    }
    if not pl_vars:
        ui.notify("Cross-sections require at least one multi-level pressure variable (e.g. isobaricInhPa).", type="warning")
        return

    pl_keys = list(pl_vars.keys())
    contour_opts = {"": "None", **pl_vars}
    cid = f"xsec_cv_{uuid.uuid4().hex[:8]}"
    st = {"t": max(0, min(num_times - 1, int(init_time_idx)))}

    with ui.dialog() as dlg, ui.card().style("padding: 16px; width: 1200px; max-width: 98vw; background: #111827;"):
        with ui.row().classes("w-full items-center justify-between"):
            ui.label(f"Vertical Cross-Section — A({lat1:.2f}°, {lon1:.2f}°) → B({lat2:.2f}°, {lon2:.2f}°)").style(
                "font-size: 15px; font-weight: 700;"
            )
            with ui.row().classes("gap-1 items-center"):
                async def _step(delta: int):
                    st["t"] = (st["t"] + delta) % max(1, num_times)
                    await _draw()

                ui.button(icon="chevron_left", on_click=lambda: _step(-1), color="#27272a").props("dense size=sm")
                t_lbl_ui = ui.label("").style("font-size: 12px; color: #38bdf8; min-width: 120px; text-align: center;")
                ui.button(icon="chevron_right", on_click=lambda: _step(1), color="#27272a").props("dense size=sm")
                ui.button(
                    "Save PNG",
                    icon="download",
                    on_click=lambda: _save_canvas_png(
                        cid,
                        "metplot_cross_section.png",
                        pending_png_saves,
                        run_js,
                        locator_cfg={
                            "mode": "xsec",
                            "lat1": lat1, "lon1": lon1,
                            "lat2": lat2, "lon2": lon2,
                            "title": "Cross-Section Path (A → B)",
                        },
                    ),
                    color="#ef4444",
                ).props("dense size=sm")
                ui.button("Close", on_click=dlg.close, color="#3f3f46").props("dense size=sm")

        with ui.row().classes("w-full gap-2 mt-1"):
            shade_sel = ui.select(label="Shaded Variable", options=pl_vars, value=pl_keys[0]).props("dense outlined").classes("flex-1")
            cont_sel = ui.select(label="Contour Overlay", options=contour_opts, value="").props("dense outlined").classes("flex-1")
            cmap_sel = ui.select(label="Colormap", options=list(BUILTIN_COLORMAPS.keys()), value="Turbo").props("dense outlined").style("width: 150px;")

        with ui.row().classes("w-full gap-3 items-start no-wrap"):
            ui.html(f'<canvas id="{cid}" width="920" height="480" style="width:100%; height:auto; border-radius:6px; border:1px solid #334155; background:#0b1120;"></canvas>').classes("flex-1")
            _build_xsec_locator_map(lat1, lon1, lat2, lon2)

        async def _draw(_=None):
            try:
                res = await run_nc.io_bound(
                    extract_cross_section,
                    dataset_mgr,
                    shade_sel.value,
                    lat1, lon1, lat2, lon2,
                    st["t"],
                    dim_indices,
                    100,
                    cont_sel.value or None,
                )
            except Exception as exc:
                ui.notify(f"Cross-section error: {exc}", type="negative")
                return

            t_lbl_ui.set_text(res.get("time_label") or f"Step {st['t'] + 1}")
            stops = BUILTIN_COLORMAPS.get(cmap_sel.value, BUILTIN_COLORMAPS["Turbo"])

            js = f"""
            (() => {{
              const d = {json.dumps(res)};
              const stops = {json.dumps(stops)};
              const cv = document.getElementById({json.dumps(cid)});
              if (!cv) return;
              const ctx = cv.getContext('2d');
              const W = cv.width, H = cv.height;
              const padL = 62, padR = 82, padT = 36, padB = 48;
              const pw = W - padL - padR, ph = H - padT - padB;

              ctx.fillStyle = '#0b1120';
              ctx.fillRect(0, 0, W, H);

              const ps = d.pressures;
              const nP = ps.length;
              const nX = d.grid[0].length;
              const pMax = Math.max(...ps), pMin = Math.min(...ps);
              const logMax = Math.log(pMax), logMin = Math.log(pMin);
              const yOfP = (p) => padT + ph * ((Math.log(p) - logMin) / Math.max(1e-6, logMax - logMin));

              const sampleColor = (t) => {{
                t = Math.max(0, Math.min(1, t));
                for (let i = 0; i < stops.length - 1; i++) {{
                  if (t >= stops[i][0] && t <= stops[i + 1][0]) {{
                    const f = (t - stops[i][0]) / Math.max(1e-6, stops[i + 1][0] - stops[i][0]);
                    return [
                      Math.round(stops[i][1] + f * (stops[i + 1][1] - stops[i][1])),
                      Math.round(stops[i][2] + f * (stops[i + 1][2] - stops[i][2])),
                      Math.round(stops[i][3] + f * (stops[i + 1][3] - stops[i][3])),
                    ];
                  }}
                }}
                const last = stops[stops.length - 1];
                return [last[1], last[2], last[3]];
              }};

              // Render shaded image with smooth log-P vertical & horizontal bilinear interpolation
              const imgData = ctx.createImageData(pw, ph);
              const buf = imgData.data;
              const span = Math.max(1e-9, d.vmax - d.vmin);
              const logPs = ps.map(p => Math.log(p)); // descending

              for (let py = 0; py < ph; py++) {{
                const lp = logMin + (py / Math.max(1, ph - 1)) * (logMax - logMin);
                // Find bracketing pressure rows (logPs is descending: logPs[0] >= logPs[nP-1])
                let r0 = 0, r1 = 0, fy = 0;
                for (let r = 0; r < nP - 1; r++) {{
                  if (lp <= logPs[r] && lp >= logPs[r + 1]) {{
                    r0 = r; r1 = r + 1;
                    fy = (logPs[r] - lp) / Math.max(1e-6, logPs[r] - logPs[r + 1]);
                    break;
                  }}
                }}
                if (lp < logPs[nP - 1]) {{ r0 = r1 = nP - 1; fy = 0; }}
                for (let px = 0; px < pw; px++) {{
                  const fxFull = (px / Math.max(1, pw - 1)) * (nX - 1);
                  const c0 = Math.floor(fxFull), c1 = Math.min(nX - 1, c0 + 1);
                  const fx = fxFull - c0;
                  const v00 = d.grid[r0][c0], v10 = d.grid[r0][c1];
                  const v01 = d.grid[r1][c0], v11 = d.grid[r1][c1];
                  const off = (py * pw + px) * 4;
                  if (v00 === null || v10 === null || v01 === null || v11 === null) {{
                    buf[off] = 15; buf[off+1] = 23; buf[off+2] = 42; buf[off+3] = 255;
                    continue;
                  }}
                  const v0 = v00 + fx * (v10 - v00);
                  const v1 = v01 + fx * (v11 - v01);
                  const val = v0 + fy * (v1 - v0);
                  const [R, G, B] = sampleColor((val - d.vmin) / span);
                  buf[off] = R; buf[off+1] = G; buf[off+2] = B; buf[off+3] = 255;
                }}
              }}
              ctx.putImageData(imgData, padL, padT);

              // Optional Contour Overlay (simple marching segments)
              if (d.contour_grid && d.contour_meta) {{
                const cg = d.contour_grid;
                const cmin = d.contour_meta.min, cmax = d.contour_meta.max;
                const nLvls = 10;
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.85)';
                ctx.lineWidth = 1.1;
                for (let li = 1; li < nLvls; li++) {{
                  const thr = cmin + (cmax - cmin) * (li / nLvls);
                  ctx.beginPath();
                  for (let r = 0; r < nP - 1; r++) {{
                    const y0 = yOfP(ps[r]), y1 = yOfP(ps[r + 1]);
                    for (let c = 0; c < nX - 1; c++) {{
                      const a = cg[r][c], b = cg[r][c+1], cc = cg[r+1][c+1], dd = cg[r+1][c];
                      if (a === null || b === null || cc === null || dd === null) continue;
                      const x0 = padL + (c / (nX - 1)) * pw;
                      const x1 = padL + ((c + 1) / (nX - 1)) * pw;
                      const pts = [];
                      if ((a < thr) !== (b < thr)) pts.push([x0 + (thr - a) / (b - a) * (x1 - x0), y0]);
                      if ((b < thr) !== (cc < thr)) pts.push([x1, y0 + (thr - b) / (cc - b) * (y1 - y0)]);
                      if ((cc < thr) !== (dd < thr)) pts.push([x0 + (thr - dd) / (cc - dd) * (x1 - x0), y1]);
                      if ((dd < thr) !== (a < thr)) pts.push([x0, y0 + (thr - a) / (dd - a) * (y1 - y0)]);
                      if (pts.length >= 2) {{
                        ctx.moveTo(pts[0][0], pts[0][1]);
                        ctx.lineTo(pts[1][0], pts[1][1]);
                      }}
                    }}
                  }}
                  ctx.stroke();
                }}
              }}

              // Optional Surface Terrain Silhouette (from orog / sp)
              if (Array.isArray(d.terrain_p) && d.terrain_p.length === nX) {{
                ctx.fillStyle = '#1f2937';
                ctx.strokeStyle = '#9ca3af';
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.moveTo(padL, padT + ph);
                for (let c = 0; c < nX; c++) {{
                  const tp = d.terrain_p[c];
                  const px = padL + (c / Math.max(1, nX - 1)) * pw;
                  const py = (tp !== null && tp >= pMin && tp <= pMax) ? yOfP(tp) : (padT + ph);
                  ctx.lineTo(px, py);
                }}
                ctx.lineTo(padL + pw, padT + ph);
                ctx.closePath();
                ctx.fill();
                ctx.stroke();
              }}

              // Axes & Labels
              ctx.strokeStyle = '#64748b'; ctx.lineWidth = 1.2;
              ctx.strokeRect(padL, padT, pw, ph);

              ctx.fillStyle = '#cbd5e1'; ctx.font = '11px system-ui, sans-serif';
              ctx.textAlign = 'right';
              for (const p of ps) {{
                const y = yOfP(p);
                ctx.fillText(`${{Math.round(p)}}`, padL - 6, y + 4);
              }}
              ctx.textAlign = 'center';
              for (let k = 0; k <= 4; k++) {{
                const x = padL + pw * (k / 4);
                const km = Math.round(d.total_km * (k / 4));
                const tag = k === 0 ? `A (0 km)` : (k === 4 ? `B (${{km}} km)` : `${{km}} km`);
                ctx.fillText(tag, x, padT + ph + 20);
              }}

              // Title
              ctx.textAlign = 'left'; ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 13px system-ui, sans-serif';
              const uStr = d.units ? ` (${{d.units}})` : '';
              const cStr = d.contour_meta ? `  +  Contours: ${{d.contour_meta.name}}` : '';
              ctx.fillText(`${{d.var_name}}${{uStr}}${{cStr}}  •  ${{d.time_label || ''}}  •  ${{d.total_km}} km`, padL, 22);

              // Vertical Colorbar on right
              const cbX = W - padR + 14, cbW = 14;
              const grad = ctx.createLinearGradient(0, padT + ph, 0, padT);
              for (const s of stops) grad.addColorStop(s[0], `rgb(${{s[1]}},${{s[2]}},${{s[3]}})`);
              ctx.fillStyle = grad;
              ctx.fillRect(cbX, padT, cbW, ph);
              ctx.strokeStyle = '#475569';
              ctx.strokeRect(cbX, padT, cbW, ph);
              ctx.fillStyle = '#cbd5e1'; ctx.font = '10px system-ui, sans-serif'; ctx.textAlign = 'left';
              for (let k = 0; k <= 4; k++) {{
                const val = d.vmin + span * (k / 4);
                const y = padT + ph - ph * (k / 4);
                ctx.fillText(val.toFixed(Math.abs(span) < 10 ? 2 : 1), cbX + cbW + 5, y + 3);
              }}
            }})()
            """
            run_js(js)

        shade_sel.on_value_change(_draw)
        cont_sel.on_value_change(_draw)
        cmap_sel.on_value_change(_draw)
    dlg.open()
    await _draw()


async def open_trajectory_profile_dialog(
    traj_data: dict,
    title: str,
    pending_png_saves: dict[str, str],
    run_js: Callable,
):
    """Render an interactive 3D Air Trajectory Vertical Profile (Pressure/Altitude, Omega & Wind Speed vs Time)."""
    tracks = traj_data.get("tracks") or []
    if not tracks:
        ui.notify("Trajectory has no track points to plot.", type="warning")
        return

    is_3d = bool(traj_data.get("is3D"))
    is_core = bool(traj_data.get("isCoreTrack"))
    cid = f"traj_prof_{uuid.uuid4().hex[:8]}"
    lat0 = float(traj_data.get("startLat", 0.0))
    lon0 = float(traj_data.get("startLon", 0.0))

    summary_parts: list[str] = [f"Origin: {lat0:.2f}°, {lon0:.2f}°"]
    if is_core:
        unit_s = f" {traj_data.get('units')}" if traj_data.get("units") else ""
        extr_lbl = "Min" if traj_data.get("extremum") == "min" else "Peak"
        st_int = traj_data.get("startIntensity")
        pk_int = traj_data.get("peakIntensity")
        lo_int = traj_data.get("minIntensity")
        hi_int = traj_data.get("maxIntensity")
        m_spd = traj_data.get("meanSpeed")
        if isinstance(st_int, (int, float)):
            summary_parts.append(f"Start: {st_int:.1f}{unit_s}")
        if isinstance(pk_int, (int, float)):
            summary_parts.append(f"{extr_lbl}: {pk_int:.1f}{unit_s}")
        if isinstance(lo_int, (int, float)) and isinstance(hi_int, (int, float)):
            summary_parts.append(f"Range: {lo_int:.1f} → {hi_int:.1f}{unit_s}")
        if isinstance(m_spd, (int, float)):
            summary_parts.append(f"Mean Speed: {m_spd:.1f} m/s")
    elif is_3d:
        p0 = traj_data.get("startPressure")
        p_min = traj_data.get("minPressure")
        p_max = traj_data.get("maxPressure")
        dp = traj_data.get("deltaPressure")
        w_up = traj_data.get("maxAscentOmega")
        w_dn = traj_data.get("maxDescentOmega")
        if p0 is not None:
            summary_parts.append(f"Start: {p0:.0f} hPa")
        if p_min is not None and p_max is not None:
            summary_parts.append(f"Range: {p_max:.0f} → {p_min:.0f} hPa")
        if dp is not None:
            summary_parts.append(f"ΔP: {dp:+.0f} hPa")
        if w_up is not None:
            summary_parts.append(f"Peak Ascent ω: {w_up:.2f} Pa/s")
        if w_dn is not None:
            summary_parts.append(f"Peak Descent ω: {w_dn:+.2f} Pa/s")

    with ui.dialog() as dlg, ui.card().style(
        "padding: 18px; width: 1020px; max-width: 97vw; background: #111827;"
    ):
        with ui.row().classes("w-full items-center justify-between"):
            hdr_lbl = f"Core Track Profile — {title}" if is_core else f"Trajectory Vertical Profile — {title}"
            ui.label(hdr_lbl).style("font-size: 16px; font-weight: 700;")
            with ui.row().classes("gap-2"):
                ui.button(
                    "Save PNG",
                    icon="download",
                    on_click=lambda: _save_canvas_png(
                        cid,
                        "core_track_profile.png" if is_core else "trajectory_profile.png",
                        pending_png_saves,
                        run_js,
                        locator_cfg=None,
                    ),
                    color="#ef4444",
                ).props("dense")
                ui.button(icon="close", on_click=dlg.close, color="#27272a").props("dense flat")

        ui.label("  •  ".join(summary_parts)).style("font-size: 11.5px; color: #94a3b8; margin-bottom: 6px;")

        ui.html(
            f'<canvas id="{cid}" width="960" height="520" '
            f'style="width:100%; max-width:960px; height:auto; background:#0b1120; '
            f'border:1px solid #334155; border-radius:6px; display:block;"></canvas>'
        )

    dlg.open()

    js = f"""
    (() => {{
      const cv = document.getElementById({json.dumps(cid)});
      if (!cv) return;
      const ctx = cv.getContext('2d');
      const W = cv.width, H = cv.height;
      const data = {json.dumps(traj_data)};
      const tracks = data.tracks || [];
      const is3D = Boolean(data.is3D);
      const isCore = Boolean(data.isCoreTrack);

      ctx.fillStyle = '#0b1120';
      ctx.fillRect(0, 0, W, H);

      let minHr = Infinity, maxHr = -Infinity;
      let maxSpd = 10;
      let maxAbsOmega = 0.2;
      for (const tr of tracks) {{
        for (const pt of (tr.points || [])) {{
          if (pt.hours < minHr) minHr = pt.hours;
          if (pt.hours > maxHr) maxHr = pt.hours;
          if (pt.speed > maxSpd) maxSpd = pt.speed;
          if (typeof pt.omega === 'number') maxAbsOmega = Math.max(maxAbsOmega, Math.abs(pt.omega));
        }}
      }}
      if (!Number.isFinite(minHr) || !Number.isFinite(maxHr)) return;
      if (maxHr <= minHr) maxHr = minHr + 6;
      maxSpd = Math.ceil(maxSpd / 10) * 10;
      maxAbsOmega = Math.ceil(maxAbsOmega * 5) / 5;

      const padL = 68, padR = 72;
      const topT = 36, topH = (is3D || isCore) ? 250 : 120;
      const botT = topT + topH + 44, botH = H - botT - 44;
      const pw = W - padL - padR;

      const xOfHr = (hr) => padL + ((hr - minHr) / (maxHr - minHr)) * pw;
      const pTop = Math.max(100, Math.floor(((data.pMin || 150) - 25) / 50) * 50);
      const pBot = Math.min(1050, Math.ceil(((data.pMax || 1000) + 25) / 50) * 50);
      const yOfP = (p) => topT + ((p - pTop) / Math.max(1, pBot - pTop)) * topH;
      const pToAltKm = (p) => 44.3308 * (1 - Math.pow(Math.max(1, p) / 1013.25, 0.190263));

      const pressureColor = (p) => {{
        const frac = Math.max(0, Math.min(1, (p - 150) / 850));
        const hue = Math.round(235 - frac * 225);
        return `hsl(${{hue}}, 90%, 58%)`;
      }};

      ctx.fillStyle = '#0f172a';
      ctx.fillRect(padL, topT, pw, topH);
      ctx.fillRect(padL, botT, pw, botH);

      if (is3D) {{
        const pTicks = [100, 150, 200, 300, 400, 500, 700, 850, 1000].filter(p => p >= pTop && p <= pBot);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
        ctx.lineWidth = 1;
        ctx.font = '11px system-ui, sans-serif';
        for (const p of pTicks) {{
          const y = yOfP(p);
          ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
          ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'right';
          ctx.fillText(`${{p}} hPa`, padL - 8, y + 4);
          ctx.fillStyle = '#94a3b8'; ctx.textAlign = 'left';
          ctx.fillText(`${{pToAltKm(p).toFixed(1)}} km`, padL + pw + 8, y + 4);
        }}

        for (const tr of tracks) {{
          const pts = (tr.points || []).filter(pt => typeof pt.pressure === 'number');
          if (pts.length < 2) continue;
          if (!tr.isPrimary) {{
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            pts.forEach((pt, idx) => {{
              const x = xOfHr(pt.hours), y = yOfP(pt.pressure);
              if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }});
            ctx.stroke();
          }}
        }}
        for (const tr of tracks) {{
          if (!tr.isPrimary) continue;
          const pts = (tr.points || []).filter(pt => typeof pt.pressure === 'number');
          if (pts.length < 2) continue;
          ctx.lineCap = 'round';
          for (let i = 0; i < pts.length - 1; i++) {{
            ctx.strokeStyle = pressureColor(0.5 * (pts[i].pressure + pts[i + 1].pressure));
            ctx.lineWidth = 3.2;
            ctx.beginPath();
            ctx.moveTo(xOfHr(pts[i].hours), yOfP(pts[i].pressure));
            ctx.lineTo(xOfHr(pts[i + 1].hours), yOfP(pts[i + 1].pressure));
            ctx.stroke();
          }}
          for (let i = 0; i < pts.length; i++) {{
            const pt = pts[i];
            if (!pt.isDayMark && i !== 0 && i !== pts.length - 1) continue;
            const x = xOfHr(pt.hours), y = yOfP(pt.pressure);
            ctx.beginPath();
            ctx.arc(x, y, i === 0 ? 5.5 : 4, 0, Math.PI * 2);
            ctx.fillStyle = i === 0 ? '#ffffff' : pressureColor(pt.pressure);
            ctx.fill();
            ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1.6;
            ctx.stroke();
          }}
        }}
      }} else if (isCore) {{
        const iMinRaw = typeof data.minIntensity === 'number' ? data.minIntensity : 0;
        const iMaxRaw = typeof data.maxIntensity === 'number' ? data.maxIntensity : (iMinRaw + 1);
        const iSpan = Math.max(1e-6, iMaxRaw - iMinRaw);
        const iLo = iMinRaw - iSpan * 0.1;
        const iHi = iMaxRaw + iSpan * 0.1;
        const isMinExtr = data.extremum === 'min';
        const yOfI = (val) => isMinExtr
          ? (topT + ((val - iLo) / Math.max(1e-6, iHi - iLo)) * topH)
          : (topT + topH - ((val - iLo) / Math.max(1e-6, iHi - iLo)) * topH);
        const intensityColor = (val) => {{
          let norm = Math.max(0, Math.min(1, (val - iMinRaw) / iSpan));
          if (isMinExtr) norm = 1 - norm;
          const hue = Math.round(195 - norm * 190);
          return `hsl(${{hue}}, 90%, 58%)`;
        }};
        const fmtI = (v) => Math.abs(v) >= 100 ? String(Math.round(v)) : (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.18)';
        ctx.lineWidth = 1;
        ctx.font = '11px system-ui, sans-serif';
        for (let k = 0; k <= 4; k++) {{
          const vTick = iLo + (iHi - iLo) * (k / 4);
          const y = yOfI(vTick);
          ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
          ctx.fillStyle = '#cbd5e1'; ctx.textAlign = 'right';
          ctx.fillText(fmtI(vTick), padL - 8, y + 4);
        }}
        for (const tr of tracks) {{
          if (!tr.isPrimary) continue;
          const pts = (tr.points || []).filter(pt => typeof pt.intensity === 'number');
          if (pts.length < 2) continue;
          ctx.lineCap = 'round';
          for (let i = 0; i < pts.length - 1; i++) {{
            ctx.strokeStyle = intensityColor(0.5 * (pts[i].intensity + pts[i + 1].intensity));
            ctx.lineWidth = 3.2;
            ctx.beginPath();
            ctx.moveTo(xOfHr(pts[i].hours), yOfI(pts[i].intensity));
            ctx.lineTo(xOfHr(pts[i + 1].hours), yOfI(pts[i + 1].intensity));
            ctx.stroke();
          }}
          for (let i = 0; i < pts.length; i++) {{
            const pt = pts[i];
            if (!pt.isDayMark && i !== 0 && i !== pts.length - 1) continue;
            const x = xOfHr(pt.hours), y = yOfI(pt.intensity);
            ctx.beginPath();
            ctx.arc(x, y, i === 0 ? 5.5 : 4, 0, Math.PI * 2);
            ctx.fillStyle = i === 0 ? '#ffffff' : intensityColor(pt.intensity);
            ctx.fill();
            ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 1.6;
            ctx.stroke();
          }}
        }}
      }} else {{
        ctx.fillStyle = '#94a3b8';
        ctx.font = '13px system-ui, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText('2D Isobaric Trajectory (no Omega vertical motion enabled)', padL + pw / 2, topT + topH / 2);
      }}

      const yOfOmega = (w) => botT + botH * 0.5 + (w / maxAbsOmega) * (botH * 0.44);
      const yOfSpd = (s) => botT + botH - (s / maxSpd) * (botH * 0.90) - botH * 0.05;

      const yZero = yOfOmega(0);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(padL, yZero); ctx.lineTo(padL + pw, yZero); ctx.stroke();
      ctx.setLineDash([]);

      for (const tr of tracks) {{
        if (!tr.isPrimary) continue;
        const pts = tr.points || [];
        if (pts.length < 2) continue;
        if (is3D) {{
          for (let i = 0; i < pts.length - 1; i++) {{
            const x0 = xOfHr(pts[i].hours), x1 = xOfHr(pts[i + 1].hours);
            const w0 = Number(pts[i].omega || 0), w1 = Number(pts[i + 1].omega || 0);
            const y0 = yOfOmega(w0), y1 = yOfOmega(w1);
            const rising = (w0 + w1) * 0.5 < 0;
            ctx.fillStyle = rising ? 'rgba(56, 189, 248, 0.25)' : 'rgba(251, 146, 60, 0.25)';
            ctx.beginPath();
            ctx.moveTo(x0, yZero); ctx.lineTo(x0, y0); ctx.lineTo(x1, y1); ctx.lineTo(x1, yZero);
            ctx.closePath(); ctx.fill();
            ctx.strokeStyle = rising ? '#38bdf8' : '#fb923c';
            ctx.lineWidth = 2.2;
            ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
          }}
        }}
        ctx.strokeStyle = '#facc15';
        ctx.lineWidth = 2.0;
        ctx.setLineDash([5, 3]);
        ctx.beginPath();
        pts.forEach((pt, idx) => {{
          const x = xOfHr(pt.hours), y = yOfSpd(pt.speed || 0);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
        ctx.setLineDash([]);
      }}

      ctx.strokeStyle = '#475569'; ctx.lineWidth = 1.2;
      ctx.strokeRect(padL, topT, pw, topH);
      ctx.strokeRect(padL, botT, pw, botH);

      const nTicksX = Math.min(8, Math.max(4, Math.round((maxHr - minHr) / 12)));
      ctx.fillStyle = '#cbd5e1'; ctx.font = '11px system-ui, sans-serif'; ctx.textAlign = 'center';
      for (let k = 0; k <= nTicksX; k++) {{
        const hr = minHr + (maxHr - minHr) * (k / nTicksX);
        const x = xOfHr(hr);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
        ctx.beginPath(); ctx.moveTo(x, topT); ctx.lineTo(x, topT + topH); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(x, botT); ctx.lineTo(x, botT + botH); ctx.stroke();
        const tag = hr >= 0 ? `+${{Math.round(hr)}}h` : `${{Math.round(hr)}}h`;
        ctx.fillText(tag, x, botT + botH + 18);
      }}

      ctx.font = '10.5px system-ui, sans-serif';
      if (is3D) {{
        ctx.fillStyle = '#38bdf8'; ctx.textAlign = 'right';
        ctx.fillText(`-${{maxAbsOmega.toFixed(1)}} (Ascent)`, padL - 6, yOfOmega(-maxAbsOmega) + 4);
        ctx.fillStyle = '#cbd5e1';
        ctx.fillText('0.0', padL - 6, yZero + 4);
        ctx.fillStyle = '#fb923c';
        ctx.fillText(`+${{maxAbsOmega.toFixed(1)}} (Sink)`, padL - 6, yOfOmega(maxAbsOmega) + 4);
      }}
      ctx.fillStyle = '#facc15'; ctx.textAlign = 'left';
      for (let k = 0; k <= 3; k++) {{
        const sv = maxSpd * (k / 3);
        ctx.fillText(`${{Math.round(sv)}} m/s`, padL + pw + 8, yOfSpd(sv) + 4);
      }}

      ctx.textAlign = 'left'; ctx.fillStyle = '#f8fafc'; ctx.font = 'bold 12.5px system-ui, sans-serif';
      const coreUnits = data.units ? ` (${{data.units}})` : '';
      ctx.fillText(
        is3D ? 'Parcel Vertical Path — Pressure (hPa) & Altitude (km)' : (isCore ? `Core Intensity vs. Time${{coreUnits}}` : 'Parcel Path Summary'),
        padL,
        topT - 10
      );
      ctx.fillText(
        is3D
          ? 'Vertical Velocity ω (Pa/s, cyan=ascent / orange=subsidence)  &  Wind Speed (m/s, dashed yellow)'
          : (isCore ? 'Core Translation Speed (m/s, dashed yellow)' : 'Horizontal Wind Speed (m/s, dashed yellow)'),
        padL,
        botT - 10
      );
    }})()
    """
    run_js(js)
