"""Unit tests for 2D/3D Omega air parcel trajectories and the 4D baroclinic demo."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

GUI_DIR = Path(__file__).resolve().parent.parent / "GUI"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from plotting_backend import DatasetManager


def _make_uniform_4d_manager(
    u_val: float = 10.0,
    v_val: float = 0.0,
    w_val: float = -1.0,
    w_units: str = "Pa s**-1",
    p_in_pa: bool = False,
    global_lon: bool = False,
) -> DatasetManager:
    """Create a DatasetManager holding a uniform 4D (time, p, lat, lon) wind + omega field."""
    times = np.array(
        [np.datetime64("2026-01-01T00:00", "m") + np.timedelta64(3 * i, "h") for i in range(5)]
    )
    plevs = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 200.0], dtype=np.float64)
    p_units = "Pa" if p_in_pa else "hPa"
    if p_in_pa:
        plevs = plevs * 100.0
    lats = np.linspace(-60.0, 60.0, 25, dtype=np.float64)
    lons = np.arange(0.0, 360.0, 5.0, dtype=np.float64) if global_lon else np.linspace(-80.0, 40.0, 25, dtype=np.float64)

    shape = (len(times), len(plevs), len(lats), len(lons))
    dims = ("time", "isobaricInhPa", "latitude", "longitude")
    ds = xr.Dataset(
        data_vars={
            "u": (dims, np.full(shape, u_val, dtype=np.float32), {"units": "m s**-1"}),
            "v": (dims, np.full(shape, v_val, dtype=np.float32), {"units": "m s**-1"}),
            "w": (dims, np.full(shape, w_val, dtype=np.float32), {"units": w_units}),
        },
        coords={
            "time": times,
            "isobaricInhPa": ("isobaricInhPa", plevs, {"units": p_units}),
            "latitude": lats,
            "longitude": lons,
        },
    )
    mgr = DatasetManager()
    mgr.datasets = [ds]
    for vn in ("u", "v", "w"):
        mgr._register_dataarray(0, "test", vn, ds[vn], multi_group=False, key_override=vn)
    return mgr


def test_3d_omega_forward_and_backward_symmetry():
    """Constant omega=-1.0 Pa/s (-36 hPa/h) over 12h lifts 850 hPa -> 418 hPa and reverses cleanly."""
    mgr = _make_uniform_4d_manager(u_val=10.0, v_val=5.0, w_val=-1.0)
    fwd = mgr.compute_air_trajectory(
        "u",
        "v",
        start_lat=20.0,
        start_lon=-40.0,
        start_time_idx=0,
        direction="forward",
        w_key="w",
        start_pressure_hpa=850.0,
    )
    assert fwd["is3D"] is True
    pts_f = fwd["tracks"][0]["points"]
    assert pts_f[0]["pressure"] == pytest.approx(850.0, abs=0.2)
    assert pts_f[-1]["pressure"] == pytest.approx(850.0 - 36.0 * 12.0, abs=1.5)
    assert fwd["deltaPressure"] < -400.0

    bwd = mgr.compute_air_trajectory(
        "u",
        "v",
        start_lat=pts_f[-1]["lat"],
        start_lon=pts_f[-1]["lon"],
        start_time_idx=4,
        direction="backward",
        w_key="w",
        start_pressure_hpa=pts_f[-1]["pressure"],
    )
    pts_b = bwd["tracks"][0]["points"]
    assert pts_b[-1]["pressure"] == pytest.approx(850.0, abs=2.0)
    assert pts_b[-1]["lat"] == pytest.approx(20.0, abs=0.2)
    assert pts_b[-1]["lon"] == pytest.approx(-40.0, abs=0.2)


def test_3d_omega_units_and_pa_pressure_coord():
    """Omega in hPa/h and pressure coordinate in Pa produce the same 3D ascent as Pa/s & hPa."""
    mgr_pa = _make_uniform_4d_manager(u_val=8.0, v_val=0.0, w_val=-36.0, w_units="hPa/h", p_in_pa=True)
    res = mgr_pa.compute_air_trajectory(
        "u",
        "v",
        start_lat=10.0,
        start_lon=-30.0,
        start_time_idx=0,
        direction="forward",
        w_key="w",
        start_pressure_hpa=800.0,
    )
    pts = res["tracks"][0]["points"]
    assert pts[-1]["pressure"] == pytest.approx(800.0 - 36.0 * 12.0, abs=1.5)
    assert pts[-1]["omega"] == pytest.approx(-1.0, abs=0.02)


def test_3d_omega_boundary_clamping_continues_advection():
    """Parcel pushed past the top pressure boundary clamps to p_min and keeps advecting horizontally."""
    mgr = _make_uniform_4d_manager(u_val=15.0, v_val=0.0, w_val=-2.5)
    res = mgr.compute_air_trajectory(
        "u",
        "v",
        start_lat=0.0,
        start_lon=-40.0,
        start_time_idx=0,
        direction="forward",
        w_key="w",
        start_pressure_hpa=300.0,
    )
    pts = res["tracks"][0]["points"]
    assert pts[-1]["t"] == pytest.approx(4.0, abs=0.01)
    assert pts[-1]["pressure"] == pytest.approx(200.0, abs=0.1)
    assert pts[-1]["lon"] > -35.0


def test_global_dateline_seam_wrapping():
    """Eastward parcel crossing +180/-180 on a 0..355 global grid wraps smoothly without stopping."""
    mgr = _make_uniform_4d_manager(u_val=20.0, v_val=0.0, w_val=0.0, global_lon=True)
    res = mgr.compute_air_trajectory(
        "u",
        "v",
        start_lat=0.0,
        start_lon=178.0,
        start_time_idx=0,
        direction="forward",
        dim_indices={"isobaricInhPa": 1},
    )
    pts = res["tracks"][0]["points"]
    assert res["is3D"] is False
    assert pts[-1]["t"] == pytest.approx(4.0, abs=0.01)
    assert -180.0 <= pts[-1]["lon"] <= -170.0


def test_parse_time_step_seconds_relative_and_utc():
    """Time parser handles UTC strings and relative +Nh labels without timezone shifts."""
    dt_utc = DatasetManager._parse_time_step_seconds(
        ["2026-03-08 00:00 UTC", "2026-03-08 06:00 UTC", "2026-03-08 12:00 UTC"]
    )
    assert dt_utc == [21600.0, 21600.0]

    dt_rel = DatasetManager._parse_time_step_seconds(["+0h", "+3h", "+6h"])
    assert dt_rel == [10800.0, 10800.0]


class _Strict2DSlabBackend(xr.backends.BackendArray):
    """Lazy 4D array wrapper that fails on any >2D bulk read and records accessed (t, p) slabs."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = data
        self.dtype = data.dtype
        self.shape = data.shape
        self.reads: list[tuple[int, int]] = []

    def __getitem__(self, key: xr.core.indexing.ExplicitIndexer) -> np.ndarray:
        return xr.core.indexing.explicit_indexing_adapter(
            key,
            self.shape,
            xr.core.indexing.IndexingSupport.BASIC,
            self._raw_indexing_method,
        )

    def _raw_indexing_method(self, raw_key: tuple[object, ...]) -> np.ndarray:
        if len(raw_key) != 4:
            raise AssertionError(f"Expected 4D key, got {raw_key!r}")
        t_sel, p_sel, _, _ = raw_key
        if not (isinstance(t_sel, (int, np.integer)) and isinstance(p_sel, (int, np.integer))):
            raise AssertionError(f"Bulk 3D/4D read forbidden; got index {raw_key!r}")
        self.reads.append((int(t_sel), int(p_sel)))
        return np.asarray(self._data[raw_key])


def test_3d_trajectory_streams_2d_slabs_without_loading_4d_array():
    """3D trajectory reads only needed (time, level) 2D slabs once each, never loading the 4D array."""
    times = np.array(
        [np.datetime64("2026-01-01T00:00", "m") + np.timedelta64(3 * i, "h") for i in range(8)]
    )
    plevs = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 200.0], dtype=np.float64)
    lats = np.linspace(-30.0, 30.0, 15, dtype=np.float64)
    lons = np.linspace(-60.0, 20.0, 17, dtype=np.float64)
    shape = (len(times), len(plevs), len(lats), len(lons))
    dims = ("time", "isobaricInhPa", "latitude", "longitude")

    u_backend = _Strict2DSlabBackend(np.full(shape, 10.0, dtype=np.float32))
    v_backend = _Strict2DSlabBackend(np.full(shape, 0.0, dtype=np.float32))
    w_backend = _Strict2DSlabBackend(np.full(shape, 0.0, dtype=np.float32))

    ds = xr.Dataset(
        data_vars={
            "u": xr.Variable(dims, xr.core.indexing.LazilyIndexedArray(u_backend), {"units": "m s**-1"}),
            "v": xr.Variable(dims, xr.core.indexing.LazilyIndexedArray(v_backend), {"units": "m s**-1"}),
            "w": xr.Variable(dims, xr.core.indexing.LazilyIndexedArray(w_backend), {"units": "Pa s**-1"}),
        },
        coords={
            "time": times,
            "isobaricInhPa": ("isobaricInhPa", plevs, {"units": "hPa"}),
            "latitude": lats,
            "longitude": lons,
        },
    )
    mgr = DatasetManager()
    mgr.datasets = [ds]
    for vn in ("u", "v", "w"):
        mgr._register_dataarray(0, "test", vn, ds[vn], multi_group=False, key_override=vn)

    res = mgr.compute_air_trajectory(
        "u",
        "v",
        start_lat=0.0,
        start_lon=-30.0,
        start_time_idx=0,
        direction="forward",
        cluster=True,
        max_days=0.25,
        w_key="w",
        start_pressure_hpa=850.0,
    )
    assert res["is3D"] is True
    assert len(res["tracks"]) == 5

    for backend in (u_backend, v_backend, w_backend):
        accessed_times = {t for t, _ in backend.reads}
        accessed_levels = {p for _, p in backend.reads}
        assert accessed_times == {0, 1, 2}
        assert accessed_levels == {1}
        assert len(backend.reads) == len(set(backend.reads))


def test_trajectory_progress_callback_both_directions():
    """progress_cb reports monotonic step counts from 0 to total across forward and backward runs."""
    mgr = _make_uniform_4d_manager(u_val=10.0, v_val=2.0, w_val=-0.5)
    events: list[tuple[int, int, str]] = []

    res = mgr.compute_air_trajectory(
        "u",
        "v",
        start_lat=10.0,
        start_lon=-20.0,
        start_time_idx=2,
        direction="both",
        w_key="w",
        start_pressure_hpa=700.0,
        progress_cb=lambda done, total, detail: events.append((done, total, detail)),
    )
    assert len(res["tracks"]) == 2
    assert events[0][0] == 0
    assert events[-1][0] == events[-1][1]
    assert events[-1][1] == 4
    dones = [e[0] for e in events]
    assert dones == sorted(dones)
    assert any("Forward" in e[2] for e in events)
    assert any("Backward" in e[2] for e in events)


def test_core_tracker_moving_maximum_and_threshold():
    """Core tracker snaps to an IVT maximum, tracks forward/backward accurately, and stops below threshold."""
    times = np.array(
        [np.datetime64("2026-01-10T00:00", "m") + np.timedelta64(6 * i, "h") for i in range(7)]
    )
    lats = np.linspace(20.0, 55.0, 71, dtype=np.float64)
    lons = np.linspace(-70.0, -10.0, 121, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")

    true_lats = [30.0 + 1.5 * i for i in range(7)]
    true_lons = [-55.0 + 3.0 * i for i in range(7)]
    amps = [260.0, 380.0, 500.0, 620.0, 460.0, 310.0, 160.0]

    ivt = np.empty((7, len(lats), len(lons)), dtype=np.float32)
    for ti in range(7):
        r2 = ((lat2d - true_lats[ti]) / 3.0) ** 2 + ((lon2d - true_lons[ti]) / 4.0) ** 2
        ivt[ti] = (amps[ti] * np.exp(-0.5 * r2)).astype(np.float32)

    ds = xr.Dataset(
        data_vars={"IVT": (("time", "latitude", "longitude"), ivt, {"units": "kg m-1 s-1"})},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    mgr = DatasetManager()
    mgr.datasets = [ds]
    mgr._register_dataarray(0, "test", "IVT", ds["IVT"], multi_group=False, key_override="IVT")

    res = mgr.compute_core_track(
        "IVT",
        start_lat=true_lats[3] + 0.8,
        start_lon=true_lons[3] - 1.0,
        start_time_idx=3,
        direction="both",
        extremum="max",
        track_center="centroid",
        search_radius_km=600.0,
        threshold=220.0,
    )

    assert res["isCoreTrack"] is True
    assert res["is3D"] is False
    assert res["extremum"] == "max"
    assert res["startLat"] == pytest.approx(true_lats[3], abs=0.25)
    assert res["startLon"] == pytest.approx(true_lons[3], abs=0.25)
    assert res["peakIntensity"] == pytest.approx(620.0, abs=15.0)

    fwd_pts = next(tr["points"] for tr in res["tracks"] if tr["direction"] == "forward")
    bwd_pts = next(tr["points"] for tr in res["tracks"] if tr["direction"] == "backward")

    assert [int(round(pt["t"])) for pt in fwd_pts] == [3, 4, 5]
    assert [int(round(pt["t"])) for pt in bwd_pts] == [3, 2, 1, 0]
    for pt in fwd_pts + bwd_pts:
        ti = int(round(pt["t"]))
        assert pt["lat"] == pytest.approx(true_lats[ti], abs=0.25)
        assert pt["lon"] == pytest.approx(true_lons[ti], abs=0.25)
        assert pt["speed"] > 5.0


def test_core_tracker_cyclone_minimum_across_antimeridian():
    """Minimum-core tracker follows a cyclone smoothly across +/-180 deg on a 0..360 global grid."""
    times = np.array(
        [np.datetime64("2026-02-01T00:00", "m") + np.timedelta64(6 * i, "h") for i in range(5)]
    )
    lats = np.linspace(20.0, 60.0, 41, dtype=np.float64)
    lons = np.arange(0.0, 360.0, 1.0, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")

    true_lats = [40.0, 41.0, 42.0, 43.0, 44.0]
    true_lons_360 = [174.0, 177.0, 180.0, 183.0, 186.0]
    expected_lons_180 = [174.0, 177.0, -180.0, -177.0, -174.0]

    msl = np.empty((5, len(lats), len(lons)), dtype=np.float32)
    for ti in range(5):
        dlon = ((lon2d - true_lons_360[ti] + 180.0) % 360.0) - 180.0
        r2 = ((lat2d - true_lats[ti]) / 3.5) ** 2 + (dlon / 4.5) ** 2
        msl[ti] = (1013.0 - 38.0 * np.exp(-0.5 * r2)).astype(np.float32)

    ds = xr.Dataset(
        data_vars={"msl": (("time", "latitude", "longitude"), msl, {"units": "hPa"})},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    mgr = DatasetManager()
    mgr.datasets = [ds]
    mgr._register_dataarray(0, "test", "msl", ds["msl"], multi_group=False, key_override="msl")

    for center_mode in ("centroid", "peak"):
        res = mgr.compute_core_track(
            "msl",
            start_lat=40.3,
            start_lon=173.6,
            start_time_idx=0,
            direction="forward",
            extremum="min",
            track_center=center_mode,
            search_radius_km=600.0,
        )
        pts = res["tracks"][0]["points"]
        assert len(pts) == 5
        assert res["peakIntensity"] == pytest.approx(975.0, abs=2.5)
        for ti, pt in enumerate(pts):
            assert pt["lat"] == pytest.approx(true_lats[ti], abs=0.3)
            dlon_err = abs(((pt["lon"] - expected_lons_180[ti] + 180.0) % 360.0) - 180.0)
            assert dlon_err < 0.35


def test_core_tracker_streams_2d_slabs_only():
    """4D core tracking reads strictly 2D slabs at the selected level without bulk-loading the 4D array."""
    times = np.array(
        [np.datetime64("2026-03-01T00:00", "m") + np.timedelta64(6 * i, "h") for i in range(4)]
    )
    plevs = np.array([1000.0, 850.0, 500.0], dtype=np.float64)
    lats = np.linspace(20.0, 50.0, 31, dtype=np.float64)
    lons = np.linspace(-60.0, -20.0, 41, dtype=np.float64)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")

    raw = np.zeros((4, 3, len(lats), len(lons)), dtype=np.float32)
    for ti in range(4):
        r2 = ((lat2d - (32.0 + ti)) / 3.0) ** 2 + ((lon2d - (-48.0 + 2.5 * ti)) / 4.0) ** 2
        raw[ti, 1] = (400.0 * np.exp(-0.5 * r2)).astype(np.float32)

    backend = _Strict2DSlabBackend(raw)
    da = xr.DataArray(
        xr.core.indexing.LazilyIndexedArray(backend),
        dims=("time", "isobaricInhPa", "latitude", "longitude"),
        coords={"time": times, "isobaricInhPa": plevs, "latitude": lats, "longitude": lons},
        name="vo",
    )
    ds = xr.Dataset({"vo": da})
    mgr = DatasetManager()
    mgr.datasets = [ds]
    mgr._register_dataarray(0, "test", "vo", ds["vo"], multi_group=False, key_override="vo")

    res = mgr.compute_core_track(
        "vo",
        start_lat=32.0,
        start_lon=-48.0,
        start_time_idx=0,
        direction="forward",
        dim_indices={"isobaricInhPa": 1},
        extremum="max",
        search_radius_km=600.0,
    )
    assert len(res["tracks"][0]["points"]) == 4
    assert {t for t, _ in backend.reads} == {0, 1, 2, 3}
    assert {p for _, p in backend.reads} == {1}


def test_progressive_trajectory_state_defaults_and_js_rendering():
    """Verify progressive trajectory defaults in plot state and time-clipped JS rendering."""
    import shutil
    import subprocess

    from pages.plot_parts.constants import create_initial_plot_state

    ps = create_initial_plot_state()
    assert ps.traj_cfg["progressive_draw"] is False
    assert ps.traj_cfg["trail_hours"] == 0
    assert ps.core_track_cfg["progressive_draw"] is False
    assert ps.core_track_cfg["trail_hours"] == 0

    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not installed")

    js_path = Path(__file__).resolve().parent.parent / "GUI" / "templates" / "plotmap" / "basemap_interactions.js"
    harness = r"""
const fs = require('fs');
const vm = require('vm');
const code = fs.readFileSync(process.argv[1], 'utf8');
const startIdx = code.indexOf('let trajectories = [];');
const endIdx = code.indexOf('function setVectorBorders(cfg)');
const slice = code.slice(startIdx, endIdx);
const sandbox = {
  console, Math, Number, Boolean, Array, Set, Map, String, Infinity, Object,
  layers: [],
  currentT: 0,
  projState: { mode: 'mercator', theme: 'dark', scale: 1 },
  _isPolarMode: () => false,
  _getDiscGeometry: () => ({ isDisc: false }),
  projectLatLon: (lat, lon) => [lon + 180, 90 - lat],
  render: () => {},
  renderOverlay: () => {},
  updateHUD: () => {},
  map: { setView: () => {}, getZoom: () => 4 },
  glMap: { getLayer: () => null, getSource: () => null },
  _mapStyleReady: false,
  vectorBorders: {},
  syncingCamera: false,
};
vm.runInNewContext(slice, sandbox);
function makeCtx() {
  const segs = [], arcs = [], texts = [];
  let lastMove = null;
  return {
    segs, arcs, texts,
    globalAlpha: 1, strokeStyle: '', fillStyle: '', lineWidth: 1, lineCap: '', font: '', textAlign: '', textBaseline: '',
    save() {}, restore() {},
    beginPath() { lastMove = null; },
    moveTo(x, y) { lastMove = [x, y]; },
    lineTo(x, y) { if (lastMove) segs.push({ from: lastMove, to: [x, y], style: this.strokeStyle, w: this.lineWidth }); },
    stroke() {}, fill() {}, closePath() {},
    arc(x, y, r) { arcs.push({ x, y, r }); },
    roundRect() {}, fillRect() {},
    measureText(s) { return { width: s.length * 6 }; },
    fillText(s, x, y) { texts.push({ s, x, y }); },
    createLinearGradient() { return { addColorStop() {} }; },
  };
}
const layer = {
  id: 'traj_1',
  type: 'trajectory',
  visible: true,
  opacity: 1,
  colorMode: 'time',
  showLabels: true,
  labelFormat: 'relative',
  markerIntervalHours: 12,
  progressiveDraw: true,
  trailHours: 0,
  trajData: {
    isCoreTrack: true,
    tracks: [
      {
        direction: 'forward',
        isPrimary: true,
        points: [
          { lat: 20, lon: 0, t: 2, hours: 0, timeLabel: '2026-01-01 12:00 UTC', speed: 10, intensity: 100 },
          { lat: 20, lon: 10, t: 3, hours: 6, timeLabel: '2026-01-01 18:00 UTC', speed: 10, intensity: 110 },
          { lat: 20, lon: 20, t: 4, hours: 12, timeLabel: '2026-01-02 00:00 UTC', speed: 10, intensity: 120 },
        ],
      },
      {
        direction: 'backward',
        isPrimary: true,
        points: [
          { lat: 20, lon: 0, t: 2, hours: 0, timeLabel: '2026-01-01 12:00 UTC', speed: 10, intensity: 100 },
          { lat: 20, lon: -10, t: 1, hours: -6, timeLabel: '2026-01-01 06:00 UTC', speed: 10, intensity: 90 },
          { lat: 20, lon: -20, t: 0, hours: -12, timeLabel: '2026-01-01 00:00 UTC', speed: 10, intensity: 80 },
        ],
      },
    ],
  },
};
sandbox.layers = [layer];
sandbox.currentT = 0;
let c = makeCtx();
sandbox.drawTrajectories(c, 800, 600);
if (c.segs.length !== 0) throw new Error('Expected 0 segs at t=0, got ' + c.segs.length);

sandbox.currentT = 1.5;
c = makeCtx();
sandbox.drawTrajectories(c, 800, 600);
if (c.segs.length !== 6) throw new Error('Expected 6 segs at t=1.5, got ' + c.segs.length);
const mid15 = c.segs.filter(s => s.from[0] >= 150 && s.from[0] <= 210);
if (Math.abs(Math.max(...mid15.map(s => s.to[0] - 180)) - (-5)) > 1e-4) throw new Error('Wrong tip at t=1.5');

sandbox.currentT = 3.25;
c = makeCtx();
sandbox.drawTrajectories(c, 800, 600);
if (c.segs.length !== 12) throw new Error('Expected 12 segs at t=3.25, got ' + c.segs.length);
const mid325 = c.segs.filter(s => s.from[0] >= 150 && s.from[0] <= 220);
if (Math.abs(Math.max(...mid325.map(s => s.to[0] - 180)) - 12.5) > 1e-4) throw new Error('Wrong tip at t=3.25');

layer.trailHours = 6;
c = makeCtx();
sandbox.drawTrajectories(c, 800, 600);
if (c.segs.length !== 6) throw new Error('Expected 6 trail segs, got ' + c.segs.length);
const midTrail = c.segs.filter(s => s.from[0] >= 150 && s.from[0] <= 220);
if (Math.abs(Math.min(...midTrail.map(s => s.from[0] - 180)) - 2.5) > 1e-4) throw new Error('Wrong trail tail');
if (Math.abs(Math.max(...midTrail.map(s => s.to[0] - 180)) - 12.5) > 1e-4) throw new Error('Wrong trail tip');

layer.progressiveDraw = false;
sandbox.currentT = 0;
c = makeCtx();
sandbox.drawTrajectories(c, 800, 600);
if (c.segs.length !== 12) throw new Error('Expected 12 static segs when disabled, got ' + c.segs.length);

const pWrap = sandbox._interpSegmentPoint(
  { lat: 10, lon: 179, t: 0, hours: 0, speed: 5 },
  { lat: 10, lon: -179, t: 1, hours: 6, speed: 15 },
  0.25,
  't'
);
if (Math.abs(pWrap.lon - 179.5) > 1e-4 || Math.abs(pWrap.speed - 7.5) > 1e-4) {
  throw new Error('Antimeridian interpolation failed');
}
"""
    proc = subprocess.run([node_exe, "-e", harness, str(js_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"JS progressive trajectory test failed:\n{proc.stderr}\n{proc.stdout}"
