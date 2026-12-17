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


def test_load_trajectory_demo_and_wcb_ascent():
    """Synthetic 4D baroclinic demo loads cleanly and produces strong Warm Conveyor Belt ascent."""
    mgr = DatasetManager()
    meta, cfg = mgr.load_trajectory_demo()
    var_names = {v["var_name"] for v in meta["variables"]}
    assert {"u", "v", "w", "t", "gh"}.issubset(var_names)

    res = mgr.compute_air_trajectory(
        cfg["u_key"],
        cfg["v_key"],
        cfg["start_lat"],
        cfg["start_lon"],
        start_time_idx=cfg["start_time_idx"],
        direction=cfg["direction"],
        cluster=cfg["cluster"],
        max_days=cfg["max_days"],
        w_key=cfg["w_key"],
        start_pressure_hpa=cfg["start_pressure_hpa"],
        level_dim="isobaricInhPa",
        vertical_cluster=cfg["vertical_cluster"],
    )
    assert res["is3D"] is True
    assert len(res["tracks"]) == 7
    assert res["deltaPressure"] < -150.0
    assert res["maxAscentOmega"] < -0.2
    primary_pts = res["tracks"][0]["points"]
    assert all("pressure" in pt and "omega" in pt and "altKm" in pt for pt in primary_pts)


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
