"""FastAPI data, border, label, upload, and export routes for the /plot page."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import Request, Response
from fastapi.responses import HTMLResponse
from nicegui import app, run as run_nc

from state import (
    dataset_mgr,
    export_mgr,
    grid_ws_server,
    label_formula_engine,
    plot_template_path,
    preset_store,
)
from theme import theme_css


@app.get("/plot_canvas")
def serve_plot_canvas():
    ws_port = grid_ws_server.start()
    html = Path(plot_template_path).read_text(encoding="utf-8")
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


_STATIC_CACHE_HEADERS = {"Cache-Control": "public, max-age=3600"}


@app.get("/static/figure_builder.js")
def serve_figure_builder_js():
    fpath = Path(plot_template_path).parent / "figure_builder.js"
    return Response(content=fpath.read_bytes(), media_type="application/javascript", headers=_STATIC_CACHE_HEADERS)


@app.get("/static/wind_glyphs.js")
def serve_wind_glyphs_js():
    fpath = Path(plot_template_path).parent / "wind_glyphs.js"
    return Response(content=fpath.read_bytes(), media_type="application/javascript", headers=_STATIC_CACHE_HEADERS)


@app.get("/static/vendor/{asset_name}")
def serve_vendor_asset(asset_name: str):
    if "/" in asset_name or "\\" in asset_name or ".." in asset_name:
        return Response(status_code=400)
    fpath = Path(plot_template_path).parent / "vendor" / asset_name
    if not fpath.is_file():
        return Response(status_code=404)
    if asset_name.endswith(".css"):
        media_type = "text/css"
    elif asset_name.endswith(".png"):
        media_type = "image/png"
    else:
        media_type = "application/javascript"
    return Response(content=fpath.read_bytes(), media_type=media_type, headers=_STATIC_CACHE_HEADERS)


@app.get("/static/plotmap/{asset_name}")
def serve_plotmap_asset(asset_name: str):
    if "/" in asset_name or "\\" in asset_name or ".." in asset_name:
        return Response(status_code=400)
    fpath = Path(plot_template_path).parent / "plotmap" / asset_name
    if not fpath.is_file():
        return Response(status_code=404)
    media_type = "text/css" if asset_name.endswith(".css") else "application/javascript"
    return Response(content=fpath.read_bytes(), media_type=media_type, headers=_STATIC_CACHE_HEADERS)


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
    generation: int | None = None,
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
            expected_generation=generation,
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
        count = await run_nc.io_bound(export_mgr.add_frame, sid, idx, body)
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
        await run_nc.io_bound(_write_export_png, Path(out_path), body)
        return {"ok": True, "path": out_path}
    except Exception as exc:
        return Response(content=str(exc), status_code=400)


def _write_export_png(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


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

