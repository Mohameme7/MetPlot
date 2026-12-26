"""End-to-end runtime regression tests for the Tier 1 modular splits."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent
GUI_DIR = ROOT_DIR / "GUI"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))


PLOTMAP_JS_ORDER = (
    "basemap_interactions.js",
    "webgl_engine.js",
    "projections.js",
    "overlays.js",
    "renderer_frames.js",
    "export_compositor.js",
    "public_api.js",
)


def test_plot_canvas_and_plotmap_static_routes() -> None:
    """Verify /plot_canvas links modular CSS/JS in order and /static/plotmap/* validates paths."""
    from pages.plot_parts.routes import serve_plot_canvas, serve_plotmap_asset

    canvas_resp = serve_plot_canvas()
    assert canvas_resp.status_code == 200
    html = canvas_resp.body.decode("utf-8")
    assert "window.__METPLOT_WS_PORT__" in html
    assert "/static/plotmap/plotmap.css" in html

    positions = [html.index(f"/static/plotmap/{name}") for name in PLOTMAP_JS_ORDER]
    assert positions == sorted(positions)

    css_resp = serve_plotmap_asset("plotmap.css")
    assert css_resp.status_code == 200
    assert css_resp.media_type == "text/css"
    assert len(css_resp.body) > 1000

    for name in PLOTMAP_JS_ORDER:
        js_resp = serve_plotmap_asset(name)
        assert js_resp.status_code == 200
        assert js_resp.media_type == "application/javascript"
        assert len(js_resp.body) > 1000

    assert serve_plotmap_asset("does_not_exist.js").status_code == 404
    for bad_path in ("../PlotMAP.html", "foo/bar.js", "foo\\bar.js"):
        assert serve_plotmap_asset(bad_path).status_code == 400


def test_plot_page_controller_end_to_end_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify PlotPageController builds /plot and runs dataset, layer, projection, dialog, session, and disconnect flows."""
    from nicegui import ui
    from nicegui.testing import user_simulation

    import state
    from pages.plot_parts.controller import PlotPageController

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(state.preset_store, "persist_plot_session", lambda snap: None)

    nc_path = tmp_path / "tier1_smoke.nc"
    ds = xr.Dataset(
        {
            "t2m": (
                ("time", "isobaricInhPa", "latitude", "longitude"),
                (np.random.default_rng(0).random((3, 2, 10, 12)).astype("f4") * 30.0 + 270.0),
            ),
            "u10": (
                ("time", "isobaricInhPa", "latitude", "longitude"),
                (np.random.default_rng(1).random((3, 2, 10, 12)).astype("f4") * 10.0),
            ),
            "v10": (
                ("time", "isobaricInhPa", "latitude", "longitude"),
                (np.random.default_rng(2).random((3, 2, 10, 12)).astype("f4") * 10.0),
            ),
        },
        coords={
            "time": np.array(["2026-01-01T00:00", "2026-01-01T06:00", "2026-01-01T12:00"], dtype="datetime64[m]"),
            "isobaricInhPa": np.array([850.0, 500.0]),
            "latitude": np.linspace(50.0, 20.0, 10),
            "longitude": np.linspace(-10.0, 30.0, 12),
        },
    )
    ds.to_netcdf(nc_path)

    captured: list[PlotPageController] = []

    async def plot_root() -> None:
        ctrl = PlotPageController(ui.context.client)
        captured.append(ctrl)
        await ctrl.build()

    class _ImmediateAwaitable:
        def __await__(self):
            if False:
                yield None
            return None

    async def _run() -> None:
        try:
            async with user_simulation(plot_root) as user:
                await user.open("/")
                assert len(captured) == 1
                ctrl = captured[0]

                assert isinstance(ctrl.busy_ui, dict)
                assert ctrl.busy_ui["row"] is not None
                assert ctrl.busy_ui["overlay"] is not None
                assert ctrl.pending_sessions == {}

                ctrl.page_client.run_javascript = lambda code, timeout=None: _ImmediateAwaitable()

                with ctrl.page_client:
                    ctrl.set_busy("Working...", progress=0.4, detail="40%")
                    assert ctrl.busy_ui["row"].visible is True
                    assert ctrl.busy_ui["overlay"].visible is True
                    ctrl.set_busy(None)
                    assert ctrl.busy_ui["row"].visible is False
                    assert ctrl.busy_ui["overlay"].visible is False

                    await ctrl.load_dataset_path(str(nc_path), append=False)
                    assert len(ctrl.ps.layers) == 1

                    await ctrl.add_scalar_layer_action(mode=2, opacity=0.8)
                    wl = ctrl._make_wind_layer(
                        ctrl.ps.meta["variables"][1]["key"],
                        ctrl.ps.meta["variables"][2]["key"],
                    )
                    ctrl.ps.layers.append(wl)
                    ctrl.ps.active_id = wl["id"]
                    ctrl.render_layer_stack()
                    ctrl.populate_style_editor()

                    ctrl.ps.active_id = ctrl.ps.layers[0]["id"]
                    ctrl.populate_style_editor()
                    await ctrl._autoscale_layer_all(ctrl.ps.layers[0])

                    ctrl._set_primary_projection("polar_north", reset=True, persist=False)
                    ctrl._set_primary_projection("mercator", reset=True, persist=False)
                    ctrl.ps.mv_layout = "2x2"
                    ctrl._rebuild_extra_views()
                    ctrl._refresh_mv_layer_dropdowns()
                    ctrl._refresh_clock_selector()
                    ctrl._refresh_trim_controls()

                    await ctrl.step_frame(1)
                    await ctrl.toggle_play()
                    await ctrl.toggle_play()
                    ctrl.ps.map_labels.append(
                        {"id": "p1", "lat": 30.0, "lon": 10.0, "text": "Pin", "color": "#ffffff", "fontSize": 13}
                    )
                    ctrl.render_labels_list()

                    await ctrl.open_add_wind_dialog()
                    await ctrl.open_formula_dialog()
                    await ctrl.open_script_dialog()
                    await ctrl.open_save_plot_preset_dialog()
                    await ctrl.open_export_dialog()
                    await ctrl.open_panel_grid_dialog()

                    snap = ctrl._build_plot_snapshot()
                    assert snap["version"] == 4
                    assert len(snap["layers"]) == 3

                    ctrl.ps.session_ready = True
                    ctrl._save_session_snapshot(persist_disk=True)
                    if ctrl.session_writer is not None:
                        await ctrl.session_writer
                    assert ctrl.pending_sessions == {}

                    await ctrl._apply_plot_snapshot(snap, is_session_restore=True)
                    await ctrl._startup_autoload()

                    assert state.plot_app_state.active_snapshot_fn == ctrl._build_plot_snapshot
                    ctrl._on_plot_disconnect()
                    assert state.plot_app_state.active_snapshot_fn is None
        finally:
            state.dataset_mgr.close()

    asyncio.run(_run())


def test_plotmap_split_js_renders_in_chromium() -> None:
    """Verify PlotMAP.html and all 7 modular JS files render WebGL2 layers cleanly in Chromium."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        pytest.skip(f"Playwright unavailable: {exc}")

    templates_dir = GUI_DIR / "templates"
    maplibre_stub = """
window.maplibregl = {
  NavigationControl: class { constructor() {} },
  Map: class {
    constructor(opts) {
      this._container = typeof opts.container === 'string' ? document.getElementById(opts.container) : opts.container;
      this._center = {lng: (opts.center && opts.center[0]) || 0, lat: (opts.center && opts.center[1]) || 0};
      this._zoom = opts.zoom || 2;
      this._handlers = {};
      this._canvas = document.createElement('canvas');
      this._canvas.width = 1024; this._canvas.height = 640;
      if (this._container) this._container.appendChild(this._canvas);
      setTimeout(() => (this._handlers['load'] || []).forEach(fn => fn()), 0);
    }
    addControl() { return this; }
    getContainer() { return this._container; }
    getCanvasContainer() { return this._container; }
    on(ev, fn) { (this._handlers[ev] = this._handlers[ev] || []).push(fn); return this; }
    off() { return this; }
    once(ev, fn) { setTimeout(fn, 0); return this; }
    getCenter() { return this._center; }
    getZoom() { return this._zoom; }
    setCenter(c) { this._center = Array.isArray(c) ? {lng: c[0], lat: c[1]} : c; }
    setZoom(z) { this._zoom = z; }
    jumpTo(o) { if (o.center) this.setCenter(o.center); if (o.zoom !== undefined) this._zoom = o.zoom; }
    easeTo(o) { this.jumpTo(o); }
    flyTo(o) { this.jumpTo(o); }
    fitBounds() {}
    resize() {}
    loaded() { return true; }
    areTilesLoaded() { return true; }
    isMoving() { return false; }
    getCanvas() { return this._canvas; }
    getStyle() { return {layers: [], sources: {}}; }
    getSource() { return null; }
    getLayer() { return null; }
    addSource() {}
    addLayer() {}
    removeLayer() {}
    removeSource() {}
    setLayoutProperty() {}
    setPaintProperty() {}
    triggerRepaint() {}
    dragPan = { enable() {}, disable() {}, isEnabled() { return true; } };
    scrollZoom = { enable() {}, disable() {} };
    boxZoom = { enable() {}, disable() {} };
    doubleClickZoom = { enable() {}, disable() {} };
    keyboard = { enable() {}, disable() {} };
    touchZoomRotate = { enable() {}, disable() {} };
    project(ll) { const lng = Array.isArray(ll)?ll[0]:ll.lng; const lat = Array.isArray(ll)?ll[1]:ll.lat; return {x: 512 + lng * 2, y: 320 - lat * 2}; }
    unproject(pt) { const x = Array.isArray(pt)?pt[0]:pt.x; const y = Array.isArray(pt)?pt[1]:pt.y; return {lng: (x - 512) / 2, lat: (320 - y) / 2}; }
    getBounds() { return {getWest:()=>-180, getEast:()=>180, getSouth:()=>-85, getNorth:()=>85}; }
  }
};
"""

    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(headless=True)
        except Exception as exc:
            pytest.skip(f"Chromium browser unavailable: {exc}")

        try:
            page = browser.new_page(viewport={"width": 1024, "height": 640})
            errors: list[str] = []
            page.on("pageerror", lambda exc: errors.append(f"PAGEERROR: {exc}"))
            page.on(
                "console",
                lambda msg: errors.append(f"CONSOLE_ERR: {msg.text}") if msg.type == "error" else None,
            )

            def handle_route(route) -> None:
                url = urlsplit(route.request.url)
                name = Path(url.path).name
                if url.path == "/plot_canvas":
                    route.fulfill(path=templates_dir / "PlotMAP.html", content_type="text/html")
                elif name == "maplibre-gl.js":
                    route.fulfill(body=maplibre_stub, content_type="application/javascript")
                elif name == "maplibre-gl.css":
                    route.fulfill(body="", content_type="text/css")
                elif name in {"figure_builder.js", "wind_glyphs.js", "figure_builder.css"}:
                    ct = "text/css" if name.endswith(".css") else "application/javascript"
                    route.fulfill(path=templates_dir / name, content_type=ct)
                elif url.path.startswith("/static/plotmap/"):
                    ct = "text/css" if name.endswith(".css") else "application/javascript"
                    route.fulfill(path=templates_dir / "plotmap" / name, content_type=ct)
                elif url.path == "/api/plot/borders":
                    route.fulfill(path=templates_dir / "borders_50m.json", content_type="application/json")
                elif url.path == "/api/plot/grid":
                    y, x = np.mgrid[90:-91:-1, -180:180]
                    values = (10 * np.sin(np.deg2rad(x * 4)) + 6 * np.cos(np.deg2rad(y * 5))).astype("<f4")
                    meta = {
                        "width": 360,
                        "height": 181,
                        "origWidth": 360,
                        "origHeight": 181,
                        "dtype": "float32",
                        "latMin": -90,
                        "latMax": 90,
                        "lonMin": -180,
                        "lonMax": 179,
                        "varName": "t2m",
                        "units": "K",
                        "frameMin": -16,
                        "frameMax": 16,
                        "timeIdx": 0,
                        "timeLabel": "2026-01-01 00:00 UTC",
                    }
                    route.fulfill(body=values.tobytes(), headers={"X-Grid-Meta": json.dumps(meta)})
                elif url.path == "/api/plot/playback-memory":
                    route.fulfill(body=json.dumps({"rss": 0, "pressure": 0}), content_type="application/json")
                else:
                    route.fulfill(status=204, body="")

            page.route("**/*", handle_route)
            page.goto("http://127.0.0.1:18999/plot_canvas")

            api_keys = page.evaluate(
                '() => typeof window.MetPlotGL === "object" ? Object.keys(window.MetPlotGL) : []'
            )
            assert len(api_keys) >= 45

            stops = [[0.0, 48, 18, 59], [0.5, 164, 252, 60], [1.0, 122, 4, 3]]
            blob_size = page.evaluate(
                """async (stops) => {
                await window.MetPlotGL.syncLayers([
                    {
                        id: 'L1', type: 'scalar', visible: true, varKey: 't2m', levelIdx: 0, dimIndices: {},
                        mode: 2, opacity: 1.0, vmin: -16, vmax: 16, cmapStops: stops, contourCount: 10,
                        showContourLabels: true, showExtrema: true
                    },
                    {
                        id: 'W1', type: 'wind', visible: true, uVarKey: 't2m', vVarKey: 't2m',
                        dimIndices: {}, vectorStyle: 'barbs', spacing: 40, vectorScale: 1.0, colorMode: 'white', opacity: 0.9
                    }
                ], 'L1', 1, true, 1);
                for (const mode of ['polar_north', 'polar_south', 'orthographic', 'equirectangular', 'mercator']) {
                    window.MetPlotGL.setProjection({mode, reset: true});
                }
                const blob = await window.MetPlotGL.compositeFrameToBlob(true);
                return blob ? blob.size : 0;
            }""",
                stops,
            )
            assert blob_size > 1000
            assert errors == []
        finally:
            browser.close()
