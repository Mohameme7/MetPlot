"""Miscellaneous pages: Visual Colormap & CPT Gallery (/colormaptest) and Settings (/settings)."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from nicegui import run as run_nc, ui

from components.navbar import global_navbar
from playback_cache import DEFAULT_DISK_GB, PROFILES, disk_limit_gb
from plotting_backend import (
    BUILTIN_COLORMAPS,
    build_stops_from_editor,
    cmap_stops_to_css_gradient,
    generate_cpt_text,
    parse_cpt_text,
    reverse_cmap_stops,
    stops_to_editor_points,
)
from state import configure_plot_playback, custom_colormaps, dataset_mgr, file_select_open, file_select_save, preset_store
from components.theme_editor import build_theme_panel


def _render_cmap_preview_js(
    canvas_id: str,
    cb_canvas_id: str,
    stops: list[list[float]],
    discrete_steps: int,
    show_contours: bool,
) -> str:
    """Build JavaScript that renders a smooth synthetic meteorological field using normalized RGB stops."""
    payload = json.dumps(
        {
            "stops": stops,
            "discrete": int(discrete_steps),
            "contours": bool(show_contours),
        }
    )
    return f"""
    (() => {{
      const cfg = {payload};
      const stops = cfg.stops || [];
      const cv = document.getElementById({json.dumps(canvas_id)});
      const cb = document.getElementById({json.dumps(cb_canvas_id)});
      if (!cv || stops.length < 2) return;

      const sampleColor = (u) => {{
        let t = Math.max(0, Math.min(1, u));
        if (cfg.discrete > 1) {{
          t = Math.floor(t * cfg.discrete) / Math.max(1, cfg.discrete - 1);
          t = Math.max(0, Math.min(1, t));
        }}
        for (let i = 0; i < stops.length - 1; i++) {{
          const s0 = stops[i], s1 = stops[i + 1];
          if (t >= s0[0] && t <= s1[0]) {{
            const span = Math.max(1e-6, s1[0] - s0[0]);
            const f = (t - s0[0]) / span;
            return [
              Math.round(s0[1] + f * (s1[1] - s0[1])),
              Math.round(s0[2] + f * (s1[2] - s0[2])),
              Math.round(s0[3] + f * (s1[3] - s0[3])),
            ];
          }}
        }}
        const last = stops[stops.length - 1];
        return [Math.round(last[1]), Math.round(last[2]), Math.round(last[3])];
      }};

      const lut = new Uint8ClampedArray(256 * 3);
      for (let i = 0; i < 256; i++) {{
        const c = sampleColor(i / 255);
        lut[i * 3] = c[0];
        lut[i * 3 + 1] = c[1];
        lut[i * 3 + 2] = c[2];
      }}

      const W = cv.width, H = cv.height;
      const ctx = cv.getContext('2d');
      const img = ctx.createImageData(W, H);
      const data = img.data;
      const nCont = cfg.discrete > 1 ? cfg.discrete : 12;

      for (let y = 0; y < H; y++) {{
        const yn = (y / H) * 2 - 1;
        for (let x = 0; x < W; x++) {{
          const xn = (x / W) * 2 - 1;
          const d1 = (xn + 0.42) * (xn + 0.42) + (yn + 0.15) * (yn + 0.15);
          const d2 = (xn - 0.38) * (xn - 0.38) + (yn - 0.18) * (yn - 0.18);
          const wave = 0.52
            + 0.42 * Math.exp(-d1 * 3.8)
            - 0.38 * Math.exp(-d2 * 3.4)
            + 0.14 * Math.sin(xn * 4.2 + yn * 2.1) * Math.cos(yn * 3.0);
          const val = Math.max(0, Math.min(1, wave));
          const li = Math.min(255, Math.max(0, Math.round(val * 255))) * 3;
          let r = lut[li], g = lut[li + 1], b = lut[li + 2];
          if (cfg.contours) {{
            const phase = (val * nCont) % 1;
            if (phase < 0.045 || phase > 0.955) {{
              r = Math.round(r * 0.25);
              g = Math.round(g * 0.25);
              b = Math.round(b * 0.25);
            }}
          }}
          const idx = (y * W + x) * 4;
          data[idx] = r;
          data[idx + 1] = g;
          data[idx + 2] = b;
          data[idx + 3] = 255;
        }}
      }}
      ctx.putImageData(img, 0, 0);

      if (cb) {{
        const cctx = cb.getContext('2d');
        const cw = cb.width, ch = cb.height;
        const cimg = cctx.createImageData(cw, ch);
        for (let x = 0; x < cw; x++) {{
          const li = Math.min(255, Math.max(0, Math.round((x / Math.max(1, cw - 1)) * 255))) * 3;
          for (let y = 0; y < ch; y++) {{
            const p = (y * cw + x) * 4;
            cimg.data[p] = lut[li];
            cimg.data[p + 1] = lut[li + 1];
            cimg.data[p + 2] = lut[li + 2];
            cimg.data[p + 3] = 255;
          }}
        }}
        cctx.putImageData(cimg, 0, 0);
      }}
    }})();
    """


def _render_editor_bar_js(
    bar_canvas_id: str,
    points: list[dict],
    mode: str,
) -> str:
    """Build JavaScript for the interactive draggable color-stop gradient bar."""
    payload = json.dumps({"points": points, "mode": mode})
    return f"""
    (() => {{
      const cfg = {payload};
      const cv = document.getElementById({json.dumps(bar_canvas_id)});
      if (!cv) return;
      const ctx = cv.getContext('2d');
      const W = cv.width, H = cv.height;
      const padX = 16, barY = 8, barH = 32;
      const barW = W - padX * 2;

      let pts = (cfg.points || []).map((p, i) => ({{
        idx: i,
        value: Number(p.value),
        color: String(p.color || '#ffffff'),
      }})).sort((a, b) => a.value - b.value);

      if (pts.length < 2) return;
      const vmin = pts[0].value;
      const vmax = pts[pts.length - 1].value;
      const span = vmax > vmin ? (vmax - vmin) : 1.0;
      const xOfVal = (v) => padX + barW * Math.max(0, Math.min(1, (v - vmin) / span));
      const valOfX = (x) => vmin + Math.max(0, Math.min(1, (x - padX) / barW)) * span;

      const hexToRgb = (hex) => {{
        const c = String(hex || '#ffffff').replace('#', '');
        const f = c.length === 3 ? c.split('').map(ch => ch + ch).join('') : c;
        return [
          parseInt(f.slice(0, 2), 16) || 0,
          parseInt(f.slice(2, 4), 16) || 0,
          parseInt(f.slice(4, 6), 16) || 0,
        ];
      }};
      const rgbToHex = (r, g, b) => '#' + [r, g, b].map(v => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, '0')).join('');

      const sampleColorAt = (val) => {{
        if (val <= pts[0].value) return pts[0].color;
        if (val >= pts[pts.length - 1].value) return pts[pts.length - 1].color;
        for (let i = 0; i < pts.length - 1; i++) {{
          if (val >= pts[i].value && val <= pts[i + 1].value) {{
            if (cfg.mode === 'discrete') return pts[i].color;
            const f = (val - pts[i].value) / Math.max(1e-9, pts[i + 1].value - pts[i].value);
            const c0 = hexToRgb(pts[i].color), c1 = hexToRgb(pts[i + 1].color);
            return rgbToHex(c0[0] + f * (c1[0] - c0[0]), c0[1] + f * (c1[1] - c0[1]), c0[2] + f * (c1[2] - c0[2]));
          }}
        }}
        return '#ffffff';
      }};

      let dragIdx = -1;
      let moved = false;

      const drawBar = () => {{
        ctx.clearRect(0, 0, W, H);
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, W, H);

        if (cfg.mode === 'discrete') {{
          for (let i = 0; i < pts.length - 1; i++) {{
            const x0 = xOfVal(pts[i].value);
            const x1 = xOfVal(pts[i + 1].value);
            ctx.fillStyle = pts[i].color;
            ctx.fillRect(x0, barY, Math.max(1, x1 - x0), barH);
          }}
        }} else {{
          const grad = ctx.createLinearGradient(padX, 0, padX + barW, 0);
          for (const p of pts) {{
            const t = Math.max(0, Math.min(1, (p.value - vmin) / span));
            grad.addColorStop(t, p.color);
          }}
          ctx.fillStyle = grad;
          ctx.fillRect(padX, barY, barW, barH);
        }}

        ctx.strokeStyle = 'rgba(255,255,255,0.28)';
        ctx.lineWidth = 1.2;
        ctx.strokeRect(padX, barY, barW, barH);

        const cy = barY + barH + 11;
        for (let i = 0; i < pts.length; i++) {{
          const px = xOfVal(pts[i].value);
          ctx.strokeStyle = 'rgba(248, 250, 252, 0.5)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(px, barY + barH);
          ctx.lineTo(px, cy - 6);
          ctx.stroke();

          ctx.fillStyle = pts[i].color;
          ctx.strokeStyle = (i === dragIdx) ? '#ef4444' : '#ffffff';
          ctx.lineWidth = (i === dragIdx) ? 2.5 : 1.8;
          ctx.beginPath();
          ctx.arc(px, cy, 7, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }}
      }};

      const getCanvasPos = (ev) => {{
        const r = cv.getBoundingClientRect();
        return [
          (ev.clientX - r.left) * (W / Math.max(1, r.width)),
          (ev.clientY - r.top) * (H / Math.max(1, r.height)),
        ];
      }};

      cv.onmousedown = (ev) => {{
        const [mx, my] = getCanvasPos(ev);
        const cy = barY + barH + 11;
        dragIdx = -1;
        moved = false;
        let bestDist = 14;
        for (let i = 0; i < pts.length; i++) {{
          const d = Math.hypot(mx - xOfVal(pts[i].value), my - cy);
          if (d < bestDist) {{
            bestDist = d;
            dragIdx = i;
          }}
        }}
        if (dragIdx === -1 && mx >= padX && mx <= padX + barW && my >= barY && my <= barY + barH) {{
          const newVal = Number(valOfX(mx).toFixed(2));
          const newCol = sampleColorAt(newVal);
          if (typeof emitEvent === 'function') {{
            emitEvent('metplot_cmap_bar_event', {{ action: 'add', value: newVal, color: newCol }});
          }}
        }}
      }};

      cv.onmousemove = (ev) => {{
        if (dragIdx < 0) return;
        const [mx] = getCanvasPos(ev);
        moved = true;
        pts[dragIdx].value = Number(valOfX(mx).toFixed(2));
        drawBar();
      }};

      const finishDrag = () => {{
        if (dragIdx < 0) return;
        const origIdx = pts[dragIdx].idx;
        const newVal = pts[dragIdx].value;
        dragIdx = -1;
        if (moved && typeof emitEvent === 'function') {{
          emitEvent('metplot_cmap_bar_event', {{ action: 'move', index: origIdx, value: newVal }});
        }}
        moved = false;
      }};

      cv.onmouseup = finishDrag;
      cv.onmouseleave = finishDrag;

      drawBar();
    }})();
    """


@ui.page("/colormaptest")
def color_map_test() -> None:
    """Render the interactive Visual Colormap Gallery and Smooth/Discrete CPT Studio."""
    global_navbar("/colormaptest")

    uid = uuid.uuid4().hex[:8]
    field_canvas_id = f"cmap-field-{uid}"
    cb_canvas_id = f"cmap-bar-{uid}"
    editor_bar_id = f"cmap-editor-bar-{uid}"

    init_pts, init_mode = stops_to_editor_points(BUILTIN_COLORMAPS["Turbo"], 0.0, 100.0)
    gal = SimpleNamespace(
        selected="Turbo",
        reverse=False,
        contours=True,
        editor_name="Turbo Custom",
        editor_mode=init_mode,
        editor_points=init_pts,
        syncing_inputs=False,
    )

    def _current_editor_stops() -> tuple[list[list[float]], float, float]:
        stops, vmin, vmax = build_stops_from_editor(gal.editor_points, mode=gal.editor_mode)
        if gal.reverse:
            stops = reverse_cmap_stops(stops)
        return stops, vmin, vmax

    async def _redraw_editor_and_preview() -> None:
        try:
            stops, vmin, vmax = _current_editor_stops()
        except ValueError:
            return
        mode_lbl = "Discrete" if gal.editor_mode == "discrete" else "Smooth"
        prev_title.set_text(
            f"{gal.editor_name or gal.selected} [{mode_lbl}]{' (Reversed)' if gal.reverse else ''}"
        )
        prev_meta.set_text(
            f"{len(gal.editor_points)} control stops • Range: {vmin:g} .. {vmax:g}"
        )
        await ui.run_javascript(_render_editor_bar_js(editor_bar_id, gal.editor_points, gal.editor_mode))
        await ui.run_javascript(
            _render_cmap_preview_js(field_canvas_id, cb_canvas_id, stops, 0, gal.contours)
        )

    def _load_into_editor(cname: str) -> None:
        if cname in custom_colormaps:
            info = custom_colormaps[cname]
            pts, detected_mode = stops_to_editor_points(
                info["stops"],
                float(info.get("vmin", 0.0)),
                float(info.get("vmax", 100.0)),
            )
            mode_val = info.get("mode") or detected_mode
            edit_name = cname
        else:
            pts, mode_val = stops_to_editor_points(BUILTIN_COLORMAPS.get(cname, BUILTIN_COLORMAPS["Turbo"]), 0.0, 100.0)
            edit_name = f"{cname} Custom"

        gal.selected = cname
        gal.editor_name = edit_name
        gal.editor_mode = "discrete" if mode_val == "discrete" else "smooth"
        gal.editor_points = pts
        gal.syncing_inputs = True
        try:
            ed_name_in.set_value(gal.editor_name)
            ed_mode_toggle.set_value(gal.editor_mode)
            vals = [float(p["value"]) for p in gal.editor_points]
            ed_min_in.set_value(min(vals))
            ed_max_in.set_value(max(vals))
        finally:
            gal.syncing_inputs = False
        _render_stop_rows()

    def _render_stop_rows() -> None:
        gal.editor_points.sort(key=lambda p: float(p["value"]))
        stops_col.clear()
        can_delete = len(gal.editor_points) > 2
        with stops_col:
            for idx, pt in enumerate(gal.editor_points):
                with ui.row().classes("w-full items-center gap-2 no-wrap").style(
                    "padding: 4px 8px; border-radius: 6px; background: #1f1f23; border: 1px solid #27272a;"
                ):
                    ui.label(f"#{idx + 1}").style("font-size: 11px; color: #94a3b8; width: 24px;")

                    async def _on_col_change(e, i: int = idx) -> None:
                        if gal.syncing_inputs or i >= len(gal.editor_points):
                            return
                        if e.value:
                            gal.editor_points[i]["color"] = str(e.value)
                            await _redraw_editor_and_preview()

                    async def _on_val_change(e, i: int = idx) -> None:
                        if gal.syncing_inputs or i >= len(gal.editor_points) or e.value is None:
                            return
                        gal.editor_points[i]["value"] = float(e.value)
                        vals = [float(p["value"]) for p in gal.editor_points]
                        gal.syncing_inputs = True
                        try:
                            ed_min_in.set_value(min(vals))
                            ed_max_in.set_value(max(vals))
                        finally:
                            gal.syncing_inputs = False
                        await _redraw_editor_and_preview()

                    async def _remove_stop(i: int = idx) -> None:
                        if len(gal.editor_points) <= 2:
                            return
                        gal.editor_points.pop(i)
                        _render_stop_rows()
                        await _redraw_editor_and_preview()

                    ui.color_input(value=str(pt["color"]), on_change=_on_col_change).props("dense outlined").style("width: 120px;")
                    ui.number(
                        label="Value",
                        value=float(pt["value"]),
                        format="%.4g",
                        on_change=_on_val_change,
                    ).props("dense outlined").classes("flex-1")
                    rem_btn = ui.button(icon="delete", on_click=_remove_stop).props("flat round dense size=sm color=red-4")
                    if not can_delete:
                        rem_btn.disable()

    async def _on_bar_event(e) -> None:
        data = e.args or {}
        action = data.get("action")
        if action == "add":
            gal.editor_points.append({"value": float(data.get("value", 50.0)), "color": str(data.get("color", "#ffffff"))})
            _render_stop_rows()
            await _redraw_editor_and_preview()
        elif action == "move":
            idx = int(data.get("index", -1))
            if 0 <= idx < len(gal.editor_points):
                gal.editor_points[idx]["value"] = float(data.get("value", gal.editor_points[idx]["value"]))
                _render_stop_rows()
                await _redraw_editor_and_preview()

    ui.on("metplot_cmap_bar_event", _on_bar_event)

    async def _new_colormap() -> None:
        gal.selected = ""
        gal.editor_name = "My Colormap"
        gal.editor_mode = "smooth"
        gal.editor_points = [
            {"value": 0.0, "color": "#1d4ed8"},
            {"value": 50.0, "color": "#22c55e"},
            {"value": 100.0, "color": "#ef4444"},
        ]
        gal.syncing_inputs = True
        try:
            ed_name_in.set_value(gal.editor_name)
            ed_mode_toggle.set_value(gal.editor_mode)
            ed_min_in.set_value(0.0)
            ed_max_in.set_value(100.0)
        finally:
            gal.syncing_inputs = False
        _render_stop_rows()
        _render_gallery()
        await _redraw_editor_and_preview()

    async def _upload_cpt() -> None:
        res = await file_select_open(file_types=("CPT Colormap (*.cpt)", "All files (*.*)"))
        if not res:
            return
        fpath = res[0] if isinstance(res, (tuple, list)) else res
        try:
            text = await run_nc.io_bound(lambda p: Path(p).read_text(encoding="utf-8", errors="ignore"), fpath)
            parsed = parse_cpt_text(text, name=f"CPT: {Path(fpath).stem}")
            _, det_mode = stops_to_editor_points(parsed["stops"], parsed["vmin"], parsed["vmax"])
            parsed["mode"] = det_mode
            custom_colormaps[parsed["name"]] = parsed
            preset_store.upsert_custom_colormap(
                parsed["name"], parsed["stops"], parsed["vmin"], parsed["vmax"], mode=det_mode
            )
            _load_into_editor(parsed["name"])
            _render_gallery()
            await _redraw_editor_and_preview()
            ui.notify(f"Imported {parsed['name']} ({det_mode}) — saved & available in /plot!", type="positive")
        except Exception as exc:
            ui.notify(f"Invalid CPT file: {exc}", type="negative")

    async def _save_to_metplot() -> None:
        nm = (ed_name_in.value or "").strip()
        if not nm:
            ui.notify("Enter a colormap name first.", type="warning")
            return
        if nm in BUILTIN_COLORMAPS:
            ui.notify("Use a custom name so built-in colormaps stay intact.", type="warning")
            return
        try:
            stops, vmin, vmax = build_stops_from_editor(gal.editor_points, mode=gal.editor_mode)
        except ValueError as exc:
            ui.notify(str(exc), type="warning")
            return
        custom_colormaps[nm] = {
            "name": nm,
            "stops": stops,
            "vmin": vmin,
            "vmax": vmax,
            "mode": gal.editor_mode,
        }
        preset_store.upsert_custom_colormap(nm, stops, vmin, vmax, mode=gal.editor_mode)
        gal.selected = nm
        gal.editor_name = nm
        _render_gallery()
        await _redraw_editor_and_preview()
        ui.notify(f"Saved '{nm}' ({gal.editor_mode}) — now available in /plot!", type="positive")

    async def _export_cpt_file() -> None:
        slug = "".join(ch if ch.isalnum() else "_" for ch in (ed_name_in.value or "custom_cmap").lower()).strip("_")
        out_path = await file_select_save(
            save_filename=f"{slug or 'custom'}.cpt",
            file_types=("CPT Colormap (*.cpt)", "All files (*.*)"),
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".cpt"):
            out_path += ".cpt"
        try:
            cpt_txt = generate_cpt_text(gal.editor_points, mode=gal.editor_mode)
            await run_nc.io_bound(lambda p, t: Path(p).write_text(t, encoding="utf-8"), out_path, cpt_txt)
            ui.notify(f"Exported CPT to: {Path(out_path).name}", type="positive")
        except Exception as exc:
            ui.notify(f"Failed to export CPT: {exc}", type="negative")

    async def _save_preview_png() -> None:
        slug = "".join(ch if ch.isalnum() else "_" for ch in (gal.editor_name or gal.selected or "cmap").lower()).strip("_")
        out_path = await file_select_save(
            save_filename=f"colormap_{slug}.png",
            file_types=("PNG Image (*.png)", "All files (*.*)"),
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".png"):
            out_path += ".png"
        try:
            data_url = await ui.run_javascript(
                f"(() => {{ const c = document.getElementById({json.dumps(field_canvas_id)}); return c ? c.toDataURL('image/png') : ''; }})()",
                timeout=10.0,
            )
            if not data_url or "," not in data_url:
                raise ValueError("Preview canvas is empty.")
            raw = base64.b64decode(data_url.split(",", 1)[1])
            await run_nc.io_bound(lambda p, b: Path(p).write_bytes(b), out_path, raw)
            ui.notify(f"Saved preview PNG to: {Path(out_path).name}", type="positive")
        except Exception as exc:
            ui.notify(f"Failed to save PNG: {exc}", type="negative")

    with ui.column().style(
        "margin-top: 56px; padding: 20px 26px 44px 26px; width: 100%; "
        "max-width: 1460px; margin-left: auto; margin-right: auto; gap: 14px;"
    ):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
            with ui.column().style("gap: 2px;"):
                ui.label("Colormap Gallery & Interactive CPT Studio").style("font-size: 22px; font-weight: 700; color: #f8fafc;")
                ui.label(
                    "Browse, create, and edit Smooth or Discrete colormaps with draggable stops — save directly to /plot or export .CPT."
                ).style("font-size: 13px; color: #94a3b8;")
            with ui.row().classes("gap-2 flex-wrap"):
                ui.button("+ New Colormap", icon="add", on_click=_new_colormap, color="#27272a").props("dense no-caps")
                ui.button("Import .CPT", icon="upload_file", on_click=_upload_cpt, color="#ef4444").props("dense no-caps")

        with ui.row().classes("w-full gap-4 flex-wrap items-start"):
            with ui.card().style(
                "flex: 1.05 1 430px; padding: 16px; background: #18181b; border: 1px solid #27272a; border-radius: 10px; gap: 10px;"
            ):
                with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                    gal_search = ui.input(placeholder="Filter colormaps...").props("dense outlined clearable").style("flex: 1; min-width: 180px;")
                    with gal_search.add_slot("prepend"):
                        ui.icon("search").props("size=xs color=grey-5")
                    gal_rev_sw = ui.switch("Reverse", value=False).props("dense color=red-5")
                    gal_count = ui.label("").style("font-size: 11px; color: #94a3b8;")

                gallery_grid = ui.row().classes("w-full flex-wrap").style("gap: 8px; max-height: 74vh; overflow-y: auto; padding-right: 4px;")

            with ui.column().style("flex: 1.25 1 540px; gap: 14px;"):
                with ui.card().style(
                    "width: 100%; padding: 16px; background: #18181b; border: 1px solid #27272a; border-radius: 10px; gap: 10px;"
                ):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        ui.label("INTERACTIVE COLORMAP & CPT EDITOR").style(
                            "font-size: 11px; font-weight: 700; color: #f87171; letter-spacing: 0.6px;"
                        )

                        async def _on_mode_change(e) -> None:
                            if gal.syncing_inputs or not e.value:
                                return
                            gal.editor_mode = str(e.value)
                            await _redraw_editor_and_preview()

                        ed_mode_toggle = ui.toggle(
                            {"smooth": "Smooth", "discrete": "Discrete"},
                            value=gal.editor_mode,
                            on_change=_on_mode_change,
                        ).props("dense no-caps toggle-color=red-6 color=grey-9")

                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        ed_name_in = ui.input(
                            label="Colormap Name",
                            value=gal.editor_name,
                            on_change=lambda e: setattr(gal, "editor_name", str(e.value or "")),
                        ).props("dense outlined").style("flex: 1.6 1 180px;")

                        async def _rescale_range(_=None) -> None:
                            if gal.syncing_inputs or ed_min_in.value is None or ed_max_in.value is None:
                                return
                            new_lo, new_hi = float(ed_min_in.value), float(ed_max_in.value)
                            if new_hi <= new_lo or len(gal.editor_points) < 2:
                                return
                            vals = [float(p["value"]) for p in gal.editor_points]
                            old_lo, old_hi = min(vals), max(vals)
                            old_span = (old_hi - old_lo) if old_hi > old_lo else 1.0
                            for pt in gal.editor_points:
                                frac = (float(pt["value"]) - old_lo) / old_span
                                pt["value"] = round(new_lo + frac * (new_hi - new_lo), 4)
                            _render_stop_rows()
                            await _redraw_editor_and_preview()

                        ed_min_in = ui.number(label="Min", value=0.0, format="%.5g", on_change=_rescale_range).props("dense outlined").style("width: 92px;")
                        ed_max_in = ui.number(label="Max", value=100.0, format="%.5g", on_change=_rescale_range).props("dense outlined").style("width: 92px;")

                    ui.label("Click the gradient bar to add a stop, or drag any circle handle to reposition it:").style(
                        "font-size: 11px; color: #94a3b8;"
                    )
                    ui.html(
                        f'<canvas id="{editor_bar_id}" width="640" height="64" '
                        'style="width: 100%; height: 64px; border-radius: 8px; border: 1px solid #334155; cursor: pointer; display: block;"></canvas>'
                    )

                    async def _add_mid_stop() -> None:
                        gal.editor_points.sort(key=lambda p: float(p["value"]))
                        mid_v = round(0.5 * (float(gal.editor_points[0]["value"]) + float(gal.editor_points[-1]["value"])), 2)
                        gal.editor_points.append({"value": mid_v, "color": "#facc15"})
                        _render_stop_rows()
                        await _redraw_editor_and_preview()

                    async def _equalize_stops() -> None:
                        n = len(gal.editor_points)
                        if n < 2:
                            return
                        gal.editor_points.sort(key=lambda p: float(p["value"]))
                        lo, hi = float(gal.editor_points[0]["value"]), float(gal.editor_points[-1]["value"])
                        span = (hi - lo) if hi > lo else 100.0
                        for idx, pt in enumerate(gal.editor_points):
                            pt["value"] = round(lo + (span * idx) / (n - 1), 4)
                        _render_stop_rows()
                        await _redraw_editor_and_preview()

                    async def _reverse_editor_stops() -> None:
                        gal.editor_points.sort(key=lambda p: float(p["value"]))
                        cols = [p["color"] for p in reversed(gal.editor_points)]
                        for pt, col in zip(gal.editor_points, cols):
                            pt["color"] = col
                        _render_stop_rows()
                        await _redraw_editor_and_preview()

                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        with ui.row().classes("gap-1 flex-wrap"):
                            ui.button("+ Add Stop", on_click=_add_mid_stop, color="#27272a").props("dense no-caps size=sm")
                            ui.button("Equalize", icon="linear_scale", on_click=_equalize_stops, color="#27272a").props("dense no-caps size=sm")
                            ui.button("Flip Colors", icon="swap_horiz", on_click=_reverse_editor_stops, color="#27272a").props("dense no-caps size=sm")
                        with ui.row().classes("gap-2 flex-wrap"):
                            ui.button("Export .CPT...", icon="download", on_click=_export_cpt_file, color="#27272a").props("dense no-caps size=sm")
                            ui.button("Save to MetPlot", icon="save", on_click=_save_to_metplot, color="#ef4444").props("dense no-caps size=sm")

                    stops_col = ui.column().classes("w-full gap-1").style("max-height: 205px; overflow-y: auto; padding-right: 4px;")

                with ui.card().style(
                    "width: 100%; padding: 16px; background: #18181b; border: 1px solid #27272a; border-radius: 10px; gap: 8px;"
                ):
                    with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                        with ui.column().style("gap: 1px;"):
                            prev_title = ui.label("Turbo").style("font-size: 15px; font-weight: 700; color: #f8fafc;")
                            prev_meta = ui.label("").style("font-size: 11px; color: #94a3b8;")
                        with ui.row().classes("items-center gap-2"):
                            async def _on_cont_toggle(e) -> None:
                                gal.contours = bool(e.value)
                                await _redraw_editor_and_preview()

                            ui.switch("Contours", value=True, on_change=_on_cont_toggle).props("dense color=red-5")
                            ui.button("Save PNG", icon="photo_camera", on_click=_save_preview_png, color="#27272a").props("dense no-caps size=sm")

                    ui.html(
                        f'<canvas id="{field_canvas_id}" width="560" height="270" '
                        'style="width: 100%; height: auto; border-radius: 8px; border: 1px solid #334155; display: block;"></canvas>'
                    )
                    ui.html(
                        f'<canvas id="{cb_canvas_id}" width="560" height="16" '
                        'style="width: 100%; height: 16px; border-radius: 4px; border: 1px solid #334155; display: block;"></canvas>'
                    )

    def _delete_custom_cmap(cname: str) -> None:
        with ui.dialog() as cdlg, ui.card().style("padding: 18px; width: 380px; gap: 10px;"):
            ui.label(f"Delete '{cname}'?").style("font-size: 16px; font-weight: 700;")
            ui.label("This removes the custom colormap from MetPlot.").style("font-size: 12px; color: #cbd5e1;")

            async def _do_del() -> None:
                custom_colormaps.pop(cname, None)
                preset_store.delete_custom_colormap(cname)
                cdlg.close()
                if gal.selected == cname:
                    _load_into_editor("Turbo")
                    await _redraw_editor_and_preview()
                _render_gallery()
                ui.notify(f"Deleted colormap '{cname}'.", type="info")

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=cdlg.close, color="#3f3f46").props("dense no-caps")
                ui.button("Delete", icon="delete", on_click=_do_del, color="#ef4444").props("dense no-caps")
        cdlg.open()

    def _render_gallery(_=None) -> None:
        q = (gal_search.value or "").strip().lower()
        all_names = list(custom_colormaps.keys()) + list(BUILTIN_COLORMAPS.keys())
        gallery_grid.clear()
        shown = 0
        with gallery_grid:
            for cname in all_names:
                if q and q not in cname.lower():
                    continue
                shown += 1
                is_custom = cname in custom_colormaps
                is_sel = (cname == gal.selected)
                base_stops = custom_colormaps[cname]["stops"] if is_custom else BUILTIN_COLORMAPS[cname]
                grad = cmap_stops_to_css_gradient(base_stops, reverse=gal.reverse)
                mode_tag = ""
                if is_custom:
                    cm_mode = custom_colormaps[cname].get("mode", "smooth")
                    mode_tag = f"Custom • {cm_mode.title()}"
                else:
                    mode_tag = "Built-in"

                async def _select_card(nm: str = cname) -> None:
                    _load_into_editor(nm)
                    _render_gallery()
                    await _redraw_editor_and_preview()

                with ui.column().style(
                    "flex: 1 1 190px; min-width: 185px; padding: 9px; border-radius: 8px; cursor: pointer; gap: 5px; "
                    + (
                        "background: rgba(239, 68, 68, 0.14); border: 1.5px solid #ef4444;"
                        if is_sel
                        else "background: #1f1f23; border: 1px solid #27272a;"
                    )
                ):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        ui.label(cname).style(
                            "font-size: 12px; font-weight: 700; color: #f4f4f5; flex: 1; min-width: 0; "
                            "white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                        ).on("click", _select_card)
                        with ui.row().classes("items-center gap-1 no-wrap"):
                            ui.label(mode_tag).style("font-size: 10px; color: #94a3b8;")
                            if is_custom:
                                ui.button(
                                    icon="delete",
                                    on_click=lambda nm=cname: _delete_custom_cmap(nm),
                                ).props("flat round dense size=xs color=red-4").tooltip("Delete Custom Colormap")
                    ui.element("div").style(
                        f"width: 100%; height: 24px; border-radius: 5px; background: {grad}; "
                        "border: 1px solid rgba(255,255,255,0.18);"
                    ).on("click", _select_card)
        gal_count.set_text(f"Showing {shown} / {len(all_names)}")

    async def _on_rev_toggle(e) -> None:
        gal.reverse = bool(e.value)
        _render_gallery()
        await _redraw_editor_and_preview()

    gal_search.on_value_change(_render_gallery)
    gal_rev_sw.on_value_change(_on_rev_toggle)
    _render_stop_rows()
    _render_gallery()
    ui.timer(0.12, _redraw_editor_and_preview, once=True)


async def set_panoply_path(lbl_ref: Any = None) -> None:
    """Prompt the user to locate the Panoply executable and store it cross-platform in preset_store."""
    file = await file_select_open()
    if file:
        fpath = file[0] if isinstance(file, (tuple, list)) else file
        os.environ["PANOPLY_PATH"] = str(fpath)
        await run_nc.io_bound(preset_store.set_setting, "panoply_path", str(fpath))
        if lbl_ref is not None:
            lbl_ref.set_text(f"Panoply Path: {fpath}")
        ui.notify("Set Panoply Path", type="positive")


@ui.page("/settings")
def settings_page() -> None:
    """Render Settings & Preset Manager with confirmation prompts, per-tab search, and backup export/import."""
    global_navbar("/settings")

    def _confirm_delete(kind_label: str, item_name: str, on_confirm: Callable[[], None]) -> None:
        with ui.dialog() as cdlg, ui.card().style("padding: 20px; width: 400px; max-width: 92vw; gap: 10px;"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("warning", size="22px", color="red-4")
                ui.label(f"Delete {kind_label}?").style("font-size: 16px; font-weight: 700; color: #f8fafc;")
            ui.label(
                f"Are you sure you want to permanently delete '{item_name}'? This action cannot be undone."
            ).style("font-size: 12px; color: #cbd5e1;")

            def _do_delete() -> None:
                on_confirm()
                cdlg.close()

            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                ui.button("Cancel", on_click=cdlg.close, color="#3f3f46").props("dense no-caps")
                ui.button("Delete", icon="delete", on_click=_do_delete, color="#ef4444").props("dense no-caps")
        cdlg.open()

    with ui.column().style(
        "margin-top: 56px; padding: 22px 28px 44px 28px; width: 100%; "
        "max-width: 1140px; margin-left: auto; margin-right: auto; gap: 16px;"
    ):
        ui.label("Settings & Preset Manager").style("font-size: 22px; font-weight: 700; color: #f8fafc;")

        with ui.card().style(
            "width: 100%; padding: 16px 18px; background: #18181b; border: 1px solid #27272a; border-radius: 10px; gap: 10px;"
        ):
            ui.label("GENERAL, STORAGE & BACKUP").style("font-size: 11px; font-weight: 700; color: #f87171;")
            with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                panoply_txt = preset_store.get_setting("panoply_path") or os.getenv("PANOPLY_PATH") or "Not set"
                panoply_lbl = ui.label(f"Panoply Path: {panoply_txt}").style("font-size: 12px; color: #cbd5e1;")
                ui.button(
                    "Set Panoply Path",
                    icon="folder_open",
                    on_click=lambda: set_panoply_path(panoply_lbl),
                    color="#27272a",
                ).props("dense no-caps")

            with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                ui.label(f"Presets File: {preset_store.path}").style(
                    "font-size: 12px; color: #94a3b8; word-break: break-all; flex: 1; min-width: 220px;"
                )

                async def _reload_presets() -> None:
                    await run_nc.io_bound(preset_store.load)
                    custom_colormaps.clear()
                    custom_colormaps.update(preset_store.custom_colormaps)
                    await run_nc.io_bound(configure_plot_playback)
                    render_all_tabs()
                    await refresh_themes()
                    ui.notify("Reloaded presets from disk.", type="positive")

                def _open_presets_folder() -> None:
                    folder = str(preset_store.path.parent)
                    if os.name == "nt":
                        os.startfile(folder)

                async def _export_backup_action() -> None:
                    dest = await file_select_save(
                        save_filename="metplot_presets_backup.json",
                        file_types=("JSON Backup (*.json)", "All files (*.*)"),
                    )
                    if not dest:
                        return
                    if not dest.lower().endswith(".json"):
                        dest += ".json"
                    try:
                        saved = await run_nc.io_bound(preset_store.export_backup, dest)
                        ui.notify(f"Exported full presets backup to {saved.name}.", type="positive")
                    except Exception as exc:
                        ui.notify(f"Backup export failed: {exc}", type="negative")

                async def _import_backup_action() -> None:
                    picked = await file_select_open(file_types=("JSON Backup (*.json)", "All files (*.*)"))
                    if not picked:
                        return
                    src = picked[0] if isinstance(picked, (tuple, list)) else picked
                    with ui.dialog() as idlg, ui.card().style("padding: 20px; width: 420px; gap: 10px;"):
                        ui.label("Import Presets Backup").style("font-size: 16px; font-weight: 700;")
                        ui.label(f"Source: {Path(src).name}").style("font-size: 12px; color: #94a3b8;")
                        mode_sel = ui.radio(
                            options={
                                "merge": "Merge into existing presets (Recommended)",
                                "replace": "Replace all current presets & settings",
                            },
                            value="merge",
                        ).props("dense")

                        async def _do_import() -> None:
                            try:
                                counts = await run_nc.io_bound(
                                    preset_store.import_backup, src, mode_sel.value == "merge"
                                )
                                custom_colormaps.clear()
                                custom_colormaps.update(preset_store.custom_colormaps)
                                await run_nc.io_bound(configure_plot_playback)
                                idlg.close()
                                render_all_tabs()
                                await refresh_themes()
                                total = sum(counts.values())
                                ui.notify(f"Imported backup ({total} entries across {len(counts)} sections).", type="positive")
                            except Exception as exc:
                                ui.notify(f"Import failed: {exc}", type="negative")

                        with ui.row().classes("w-full justify-end gap-2 mt-2"):
                            ui.button("Cancel", on_click=idlg.close, color="#3f3f46").props("dense no-caps")
                            ui.button("Import", icon="upload", on_click=_do_import, color="#ef4444").props("dense no-caps")
                    idlg.open()

                ui.button("Reload", icon="refresh", on_click=_reload_presets, color="#27272a").props("dense no-caps size=sm")
                ui.button("Export Backup", icon="download", on_click=_export_backup_action, color="#27272a").props("dense no-caps size=sm")
                ui.button("Import Backup", icon="upload", on_click=_import_backup_action, color="#27272a").props("dense no-caps size=sm")
                if os.name == "nt":
                    ui.button("Open Folder", icon="folder", on_click=_open_presets_folder, color="#27272a").props("dense no-caps size=sm")

            ui.switch(
                "Estimate download size before downloading (disable to avoid extra HEAD requests / rate limits)",
                value=bool(preset_store.get_setting("estimate_download_size", True)),
                on_change=lambda e: (
                    preset_store.set_setting("estimate_download_size", bool(e.value)),
                    ui.notify("Size estimation " + ("enabled." if e.value else "disabled."), type="info"),
                ),
            ).props("dense")

            with ui.row().classes("w-full gap-6 flex-wrap"):
                ui.switch(
                    "Show Map Zoom Buttons (+ / −)",
                    value=bool(preset_store.get_setting("show_zoom_buttons", True)),
                    on_change=lambda e: (
                        preset_store.set_setting("show_zoom_buttons", bool(e.value)),
                        ui.notify("Map zoom buttons " + ("shown." if e.value else "hidden."), type="info"),
                    ),
                ).props("dense")
                ui.switch(
                    "Show Bottom Lat/Lon/Value Readout",
                    value=bool(preset_store.get_setting("show_hover_hud", True)),
                    on_change=lambda e: (
                        preset_store.set_setting("show_hover_hud", bool(e.value)),
                        ui.notify("Bottom Lat/Lon readout " + ("shown." if e.value else "hidden."), type="info"),
                    ),
                ).props("dense")

        with ui.card().classes("w-full").style(
            "padding: 16px 18px; background: #18181b; border: 1px solid #27272a; border-radius: 10px;"
        ):
            ui.label("PLOT PLAYBACK").style("font-size: 11px; font-weight: 700; color: #f87171;")

            def save_playback_settings(
                profile_name: str,
                enabled: bool,
                limit: int,
                stats: bool,
                prewarm: bool,
            ) -> None:
                preset_store.set_setting("playback_profile", profile_name)
                preset_store.set_setting("playback_disk_enabled", enabled)
                preset_store.set_setting("playback_disk_gb", limit)
                preset_store.set_setting("playback_stats", stats)
                preset_store.set_setting("playback_prewarm_enabled", prewarm)
                configure_plot_playback()

            async def apply_playback_settings() -> None:
                await run_nc.io_bound(
                    save_playback_settings,
                    profile.value,
                    disk_enabled.value,
                    disk_limit_gb(disk_size.value),
                    playback_stats.value,
                    prewarm_enabled.value,
                )
                ui.notify("Playback settings saved. Reopen the plot for the new display profile.", type="positive")

            async def clear_playback_cache() -> None:
                try:
                    await run_nc.io_bound(dataset_mgr.playback_disk_cache.clear)
                    ui.notify("Playback disk cache cleared.", type="positive")
                except OSError as exc:
                    ui.notify(str(exc), type="negative")

            chosen_profile = str(preset_store.get_setting("playback_profile", "balanced"))
            with ui.row().classes("items-center gap-4 flex-wrap"):
                profile = ui.select(
                    {name: f"{name.title()} ({options['ramGB']:g} GB RAM target)" for name, options in PROFILES.items()},
                    value=chosen_profile if chosen_profile in PROFILES else "balanced",
                    label="Performance profile",
                ).props("outlined dense").classes("min-w-64")
                disk_enabled = ui.switch("Cache decoded frames on disk", value=bool(
                    preset_store.get_setting("playback_disk_enabled", True)
                )).props("dense")
                disk_size = ui.number("Disk limit (GB)", min=1, max=100, step=1, precision=0, value=disk_limit_gb(
                    preset_store.get_setting("playback_disk_gb", DEFAULT_DISK_GB)
                )).props("outlined dense").classes("w-32")
                ui.button("Apply", on_click=apply_playback_settings).props("dense no-caps")
                ui.button("Clear playback cache", icon="delete_outline", on_click=clear_playback_cache).props("dense no-caps flat")
            with ui.row().classes("items-center gap-6 flex-wrap"):
                prewarm_enabled = ui.switch(
                    "Background pre-warm slow timelines",
                    value=bool(preset_store.get_setting("playback_prewarm_enabled", True)),
                ).props("dense")
                playback_stats = ui.switch("Show playback statistics", value=bool(
                    preset_store.get_setting("playback_stats", False)
                )).props("dense")
            ui.label(f"Decoded frames are cached on demand in {dataset_mgr.playback_disk_cache.directory}.").classes("text-xs opacity-75")

        with ui.card().style(
            "width: 100%; padding: 16px 18px; background: #18181b; border: 1px solid #27272a; border-radius: 10px;"
        ):
            with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as stabs:
                t_themes = ui.tab("Themes", icon="palette")
                t_formulas = ui.tab("Formulas")
                t_plots = ui.tab("Plot Presets")
                t_uids = ui.tab("Unified IDs")
                t_bundles = ui.tab("Download Bundles")
                t_maps = ui.tab("Map Layers")

            with ui.tab_panels(stabs, value=t_formulas).classes("w-full").style("background: transparent;"):
                with ui.tab_panel(t_themes).style("padding: 12px 2px;"):
                    refresh_themes = build_theme_panel(preset_store)

                with ui.tab_panel(t_formulas).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center gap-2 mb-2 flex-wrap"):
                        f_search = ui.input(placeholder="Search formulas...").props("dense outlined clearable").style("flex: 1; min-width: 200px;")
                        with f_search.add_slot("prepend"):
                            ui.icon("search").props("size=xs color=grey-5")
                        f_count = ui.label("").style("font-size: 11px; color: #94a3b8;")
                        ui.button("+ New Formula", icon="add", on_click=lambda: _open_formula_edit_dialog(None), color="#ef4444").props("dense no-caps size=sm")
                    formulas_col = ui.column().classes("w-full gap-2")

                with ui.tab_panel(t_plots).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center gap-2 mb-2 flex-wrap"):
                        p_search = ui.input(placeholder="Search plot presets...").props("dense outlined clearable").style("flex: 1; min-width: 200px;")
                        with p_search.add_slot("prepend"):
                            ui.icon("search").props("size=xs color=grey-5")
                        p_count = ui.label("").style("font-size: 11px; color: #94a3b8;")
                    plots_col = ui.column().classes("w-full gap-2")

                with ui.tab_panel(t_uids).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center gap-2 mb-2 flex-wrap"):
                        u_search = ui.input(placeholder="Search Unified IDs or model vars...").props("dense outlined clearable").style("flex: 1; min-width: 200px;")
                        with u_search.add_slot("prepend"):
                            ui.icon("search").props("size=xs color=grey-5")
                        u_count = ui.label("").style("font-size: 11px; color: #94a3b8;")
                    uids_col = ui.column().classes("w-full gap-2 flex-nowrap").style(
                        "max-height: 55dvh; overflow-y: auto; padding-right: 4px;"
                    ).props('tabindex="0" aria-label="Unified IDs"')

                with ui.tab_panel(t_bundles).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center gap-2 mb-2 flex-wrap"):
                        b_search = ui.input(placeholder="Search download bundles...").props("dense outlined clearable").style("flex: 1; min-width: 200px;")
                        with b_search.add_slot("prepend"):
                            ui.icon("search").props("size=xs color=grey-5")
                        b_count = ui.label("").style("font-size: 11px; color: #94a3b8;")
                        ui.button("+ New Bundle", icon="add", on_click=lambda: _open_bundle_edit_dialog(None), color="#ef4444").props("dense no-caps size=sm")
                    bundles_col = ui.column().classes("w-full gap-2 flex-nowrap").style(
                        "max-height: 55dvh; overflow-y: auto; padding-right: 4px;"
                    ).props('tabindex="0" aria-label="Download bundles"')

                with ui.tab_panel(t_maps).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center gap-2 mb-2 flex-wrap"):
                        m_search = ui.input(placeholder="Search map layers or tile URLs...").props("dense outlined clearable").style("flex: 1; min-width: 200px;")
                        with m_search.add_slot("prepend"):
                            ui.icon("search").props("size=xs color=grey-5")
                        m_count = ui.label("").style("font-size: 11px; color: #94a3b8;")
                        ui.button("+ Add Map Layer", icon="add", on_click=lambda: _open_map_edit_dialog(None), color="#ef4444").props("dense no-caps size=sm")
                    maps_col = ui.column().classes("w-full gap-2")

    def _open_formula_edit_dialog(orig_name: str | None) -> None:
        cur = preset_store.formulas.get(orig_name, {}) if orig_name else {}
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 540px; max-width: 95vw;"):
            ui.label("Edit Formula" if orig_name else "New Formula Preset").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Name", value=orig_name or "").props("dense outlined").classes("w-full")
            ex_in = ui.textarea(label="Expression", value=cur.get("expression", "")).props("dense outlined rows=3").classes("w-full").style("font-family: monospace;")
            un_in = ui.input(label="Units", value=cur.get("units", "")).props("dense outlined").classes("w-full")
            ds_in = ui.input(label="Description", value=cur.get("description", "")).props("dense outlined").classes("w-full")

            def _save() -> None:
                nm = (nm_in.value or "").strip()
                ex = (ex_in.value or "").strip()
                if not nm or not ex:
                    ui.notify("Name and Expression are required.", type="warning")
                    return
                if orig_name and orig_name != nm:
                    preset_store.delete_formula(orig_name)
                preset_store.upsert_formula(nm, ex, un_in.value or "", ds_in.value or "")
                dlg.close()
                render_formulas()
                ui.notify(f"Saved formula '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def _open_plot_preset_edit_dialog(orig_name: str) -> None:
        layers = preset_store.plot_presets.get(orig_name, [])
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 580px; max-width: 95vw;"):
            ui.label(f"Edit Plot Preset — {orig_name}").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Preset Name", value=orig_name).props("dense outlined").classes("w-full")
            js_in = ui.textarea(
                label="Layers JSON",
                value=json.dumps(layers, indent=2),
            ).props("dense outlined rows=12").classes("w-full").style("font-family: monospace; font-size: 12px;")

            def _save() -> None:
                nm = (nm_in.value or "").strip()
                if not nm:
                    ui.notify("Preset name cannot be empty.", type="warning")
                    return
                try:
                    parsed = json.loads(js_in.value or "[]")
                    if not isinstance(parsed, list):
                        raise ValueError("Layers JSON must be a list.")
                except Exception as exc:
                    ui.notify(f"Invalid JSON: {exc}", type="negative")
                    return
                if nm != orig_name:
                    preset_store.delete_plot_preset(orig_name)
                preset_store.upsert_plot_preset(nm, parsed)
                dlg.close()
                render_plot_presets()
                ui.notify(f"Updated plot preset '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def _open_uid_edit_dialog(orig_uid: str) -> None:
        info = preset_store.unified_ids.get(orig_uid, {})
        with ui.dialog() as dlg, ui.card().style(
            "padding: 20px; width: 580px; max-width: 95vw; max-height: 90dvh; overflow-y: auto;"
        ):
            ui.label(f"Edit Unified ID — {orig_uid}").style("font-size: 17px; font-weight: 700;")
            uid_in = ui.input(label="Unified ID", value=orig_uid).props("dense outlined").classes("w-full")
            lbl_in = ui.input(label="Label", value=info.get("label", orig_uid)).props("dense outlined").classes("w-full")
            json_in = ui.textarea(
                label="Models & Plot Match JSON (including scale / offset / levels)",
                value=json.dumps({"models": info.get("models", {}), "plot_match": info.get("plot_match", {})}, indent=2),
            ).props("dense outlined rows=12").classes("w-full").style("font-family: monospace; font-size: 12px;")

            def _save() -> None:
                uid = (uid_in.value or "").strip()
                if not uid:
                    ui.notify("Unified ID cannot be empty.", type="warning")
                    return
                try:
                    parsed = json.loads(json_in.value or "{}")
                    models = parsed.get("models", {})
                    pm = parsed.get("plot_match", {})
                    if not isinstance(models, dict) or not isinstance(pm, dict):
                        raise ValueError("'models' and 'plot_match' must be JSON objects.")
                except Exception as exc:
                    ui.notify(f"Invalid JSON: {exc}", type="negative")
                    return
                if uid != orig_uid:
                    preset_store.delete_unified_id(orig_uid)
                preset_store.upsert_unified_id(uid, lbl_in.value or uid, models, pm)
                dlg.close()
                render_uids()
                render_bundles()
                ui.notify(f"Saved Unified ID '{uid}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def _open_bundle_edit_dialog(orig_name: str | None) -> None:
        cur_uids = list(preset_store.download_bundles.get(orig_name, [])) if orig_name else []
        uid_opts = {u: f"{u} — {v.get('label', u)}" for u, v in preset_store.unified_ids.items()}
        with ui.dialog() as dlg, ui.card().style(
            "padding: 20px; width: 500px; max-width: 95vw; max-height: 90dvh; overflow-y: auto;"
        ):
            ui.label("Edit Download Bundle" if orig_name else "New Download Bundle").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Bundle Name", value=orig_name or "").props("dense outlined").classes("w-full")
            sel_in = ui.select(
                label="Unified IDs", options=uid_opts, multiple=True, with_input=True, value=cur_uids,
            ).props("dense outlined use-chips").classes("w-full")

            def _save() -> None:
                nm = (nm_in.value or "").strip()
                uids = list(sel_in.value or [])
                if not nm or not uids:
                    ui.notify("Bundle name and at least one Unified ID are required.", type="warning")
                    return
                if orig_name and orig_name != nm:
                    preset_store.delete_download_bundle(orig_name)
                preset_store.upsert_download_bundle(nm, uids)
                dlg.close()
                render_bundles()
                ui.notify(f"Saved bundle '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def _open_map_edit_dialog(orig_name: str | None) -> None:
        cur = preset_store.map_layers.get(orig_name, {}) if orig_name else {}
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 540px; max-width: 95vw;"):
            ui.label("Edit Map Tile Layer" if orig_name else "Add Custom Map Tile Layer").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Layer Name", value=orig_name or "", placeholder="e.g. Custom Dark Map").props("dense outlined").classes("w-full")
            url_in = ui.input(
                label="XYZ Tile URL ({z}/{x}/{y})",
                value=cur.get("url", ""),
                placeholder="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            ).props("dense outlined").classes("w-full")
            with ui.row().classes("w-full gap-2"):
                mz_in = ui.number(label="Max Zoom", value=cur.get("maxZoom", 18), min=1, max=22, step=1).props("dense outlined").classes("flex-1")
                op_in = ui.number(label="Opacity (0.1–1.0)", value=cur.get("opacity", 1.0), min=0.1, max=1.0, step=0.05).props("dense outlined").classes("flex-1")
            att_in = ui.input(label="Attribution (optional)", value=cur.get("attribution", "")).props("dense outlined").classes("w-full")
            ov_sw = ui.switch("Overlay layer (stack on top of basemap, e.g. borders/labels/radar)", value=bool(cur.get("isOverlay", False))).props("dense")

            def _save() -> None:
                nm = (nm_in.value or "").strip()
                u = (url_in.value or "").strip()
                if not nm or not u:
                    ui.notify("Name and Tile URL are required.", type="warning")
                    return
                if orig_name and orig_name != nm:
                    preset_store.delete_map_layer(orig_name)
                preset_store.upsert_map_layer(
                    nm, u, att_in.value or "", int(mz_in.value or 18), float(op_in.value or 1.0), bool(ov_sw.value)
                )
                dlg.close()
                render_maps()
                ui.notify(f"Saved map layer '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def render_formulas(_=None) -> None:
        q = (f_search.value or "").strip().lower()
        formulas_col.clear()
        total = len(preset_store.formulas)
        shown = 0
        with formulas_col:
            for name, info in preset_store.formulas.items():
                hay = f"{name} {info.get('expression', '')} {info.get('description', '')} {info.get('units', '')}".lower()
                if q and q not in hay:
                    continue
                shown += 1
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        u_s = f" [{info['units']}]" if info.get("units") else ""
                        ui.label(f"{name}{u_s}").style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(info.get("expression", "")).style(
                            "font-size: 11px; color: #38bdf8; font-family: monospace; word-break: break-all;"
                        )
                        if info.get("description"):
                            ui.label(info["description"]).style("font-size: 11px; color: #94a3b8;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_formula_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: _confirm_delete(
                                "Formula",
                                n,
                                lambda nm=n: (preset_store.delete_formula(nm), render_formulas(), ui.notify(f"Deleted '{nm}'.", type="info")),
                            ),
                        ).props("flat round dense size=sm color=red-4")
            if shown == 0:
                ui.label("No matching formulas." if total else "No saved formulas yet.").style("font-size: 12px; color: #71717a;")
        f_count.set_text(f"Showing {shown} / {total}")

    def render_plot_presets(_=None) -> None:
        q = (p_search.value or "").strip().lower()
        plots_col.clear()
        total = len(preset_store.plot_presets)
        shown = 0
        with plots_col:
            for name, layers in preset_store.plot_presets.items():
                summary = "  •  ".join(
                    (f"{l.get('customName') or l.get('varSpec', 'Layer')} ({'WIND' if l.get('type') == 'wind' else 'SCALAR'})")
                    for l in layers
                )
                if q and q not in f"{name} {summary}".lower():
                    continue
                shown += 1
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(f"{name} ({len(layers)} layers)").style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(summary).style("font-size: 11px; color: #94a3b8;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_plot_preset_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: _confirm_delete(
                                "Plot Preset",
                                n,
                                lambda nm=n: (preset_store.delete_plot_preset(nm), render_plot_presets(), ui.notify(f"Deleted '{nm}'.", type="info")),
                            ),
                        ).props("flat round dense size=sm color=red-4")
            if shown == 0:
                ui.label("No matching plot presets." if total else "No saved multi-layer plot presets yet.").style(
                    "font-size: 12px; color: #71717a;"
                )
        p_count.set_text(f"Showing {shown} / {total}")

    def render_uids(_=None) -> None:
        q = (u_search.value or "").strip().lower()
        uids_col.clear()
        total = len(preset_store.unified_ids)
        shown = 0
        with uids_col:
            for uid, info in sorted(preset_store.unified_ids.items()):
                m_map = info.get("models") or {}
                m_parts = []
                for mname, cfg in m_map.items():
                    ex_bits = []
                    if cfg.get("scale") is not None:
                        ex_bits.append(f"×{cfg['scale']}")
                    if cfg.get("offset") is not None:
                        ex_bits.append(f"+{cfg['offset']}")
                    if cfg.get("levels"):
                        ex_bits.append(f"{len(cfg['levels'])} lvls")
                    ex_s = f" ({', '.join(ex_bits)})" if ex_bits else ""
                    m_parts.append(f"{mname}: {cfg.get('variable', '?')}{ex_s}")
                joined = " | ".join(m_parts)
                if q and q not in f"{uid} {info.get('label', '')} {joined}".lower():
                    continue
                shown += 1
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(f"{uid} — {info.get('label', uid)}").style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(joined).style("font-size: 11px; color: #94a3b8; word-break: break-word;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda u=uid: _open_uid_edit_dialog(u)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda u=uid: _confirm_delete(
                                "Unified ID",
                                u,
                                lambda key=u: (preset_store.delete_unified_id(key), render_uids(), ui.notify(f"Deleted '{key}'.", type="info")),
                            ),
                        ).props("flat round dense size=sm color=red-4")
            if shown == 0:
                ui.label("No matching Unified IDs." if total else "No Unified Parameter IDs defined.").style(
                    "font-size: 12px; color: #71717a;"
                )
        u_count.set_text(f"Showing {shown} / {total}")

    def render_bundles(_=None) -> None:
        q = (b_search.value or "").strip().lower()
        bundles_col.clear()
        total = len(preset_store.download_bundles)
        shown = 0
        with bundles_col:
            for name, uids in preset_store.download_bundles.items():
                joined = ", ".join(uids)
                if q and q not in f"{name} {joined}".lower():
                    continue
                shown += 1
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(name).style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(joined).style("font-size: 11px; color: #38bdf8;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_bundle_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: _confirm_delete(
                                "Download Bundle",
                                n,
                                lambda nm=n: (preset_store.delete_download_bundle(nm), render_bundles(), ui.notify(f"Deleted '{nm}'.", type="info")),
                            ),
                        ).props("flat round dense size=sm color=red-4")
            if shown == 0:
                ui.label("No matching bundles." if total else "No Download Bundles defined.").style("font-size: 12px; color: #71717a;")
        b_count.set_text(f"Showing {shown} / {total}")

    def render_maps(_=None) -> None:
        q = (m_search.value or "").strip().lower()
        maps_col.clear()
        total = len(preset_store.map_layers)
        shown = 0
        with maps_col:
            for name, cfg in preset_store.map_layers.items():
                kind = "OVERLAY" if cfg.get("isOverlay") else "BASEMAP"
                url_str = cfg.get("url", "")
                if q and q not in f"{name} {kind} {url_str}".lower():
                    continue
                shown += 1
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(f"{name}  [{kind} • z≤{cfg.get('maxZoom', 18)} • {int(round(cfg.get('opacity', 1.0)*100))}%]").style(
                            "font-size: 13px; font-weight: 600; color: #f4f4f5;"
                        )
                        ui.label(url_str).style("font-size: 11px; color: #38bdf8; font-family: monospace; word-break: break-all;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_map_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: _confirm_delete(
                                "Map Layer",
                                n,
                                lambda nm=n: (preset_store.delete_map_layer(nm), render_maps(), ui.notify(f"Deleted '{nm}'.", type="info")),
                            ),
                        ).props("flat round dense size=sm color=red-4")
            if shown == 0:
                ui.label("No matching map layers." if total else "No map tile layers configured.").style("font-size: 12px; color: #71717a;")
        m_count.set_text(f"Showing {shown} / {total}")

    def render_all_tabs() -> None:
        render_formulas()
        render_plot_presets()
        render_uids()
        render_bundles()
        render_maps()

    f_search.on_value_change(render_formulas)
    p_search.on_value_change(render_plot_presets)
    u_search.on_value_change(render_uids)
    b_search.on_value_change(render_bundles)
    m_search.on_value_change(render_maps)
    render_all_tabs()
