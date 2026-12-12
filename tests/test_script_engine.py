"""End-to-end tests for MetPlot's isolated Python scripting system."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

GUI_DIR = str(Path(__file__).resolve().parents[1] / "GUI")
if GUI_DIR not in sys.path:
    sys.path.insert(0, GUI_DIR)

from plotting_backend import DatasetManager  # noqa: E402
from presets_and_formulas import PresetStore  # noqa: E402
from script_engine import (  # noqa: E402
    BUILTIN_SCRIPT_TEMPLATES,
    ScriptLibrary,
    ScriptRunner,
    coerce_param_values,
    discover_python_interpreters,
    parse_script_metadata,
)


def _make_global_test_nc(path: Path) -> Path:
    """Create a synthetic global NetCDF with known k=2 and k=7 waves on 500 hPa geopotential height."""
    lats = np.linspace(-90.0, 90.0, 37)
    lons = np.arange(0.0, 360.0, 5.0)
    times = np.array(["2026-12-11T00:00:00", "2026-12-11T06:00:00"], dtype="datetime64[ns]")
    levels = np.array([500.0, 850.0], dtype=np.float32)

    lon_rad = np.deg2rad(lons)[None, None, None, :]
    lat_rad = np.deg2rad(lats)[None, None, :, None]
    env = np.cos(lat_rad)
    bg = 5500.0 + 300.0 * env
    wave2 = 120.0 * env * np.cos(2.0 * lon_rad)
    wave7 = 45.0 * env * np.sin(7.0 * lon_rad)
    gh_vals = np.broadcast_to(bg + wave2 + wave7, (len(times), len(levels), len(lats), len(lons))).astype(np.float32)

    u_vals = (20.0 * env * np.ones_like(gh_vals)).astype(np.float32)
    v_vals = (10.0 * env * np.cos(6.0 * lon_rad) * np.ones_like(gh_vals)).astype(np.float32)

    ds = xr.Dataset(
        {
            "gh": (("time", "isobaricInhPa", "latitude", "longitude"), gh_vals, {"units": "m", "long_name": "Geopotential Height"}),
            "u": (("time", "isobaricInhPa", "latitude", "longitude"), u_vals, {"units": "m s**-1"}),
            "v": (("time", "isobaricInhPa", "latitude", "longitude"), v_vals, {"units": "m s**-1"}),
        },
        coords={
            "time": times,
            "isobaricInhPa": levels,
            "latitude": lats,
            "longitude": lons,
        },
    )
    ds.to_netcdf(str(path))
    return path


def test_parse_script_metadata_safe_ast():
    """AST metadata parser extracts META and PARAMS without executing code."""
    code = '''
raise RuntimeError("must never execute during metadata parsing")
META = {"name": "Test Tool", "description": "Demo"}
PARAMS = {
    "k_min": {"type": "int", "default": 6, "min": 1, "max": 12},
    "flag": {"type": "bool", "default": True},
}
'''
    meta, params = parse_script_metadata(code)
    assert meta["name"] == "Test Tool"
    assert params["k_min"]["default"] == 6
    coerced = coerce_param_values(params, {"k_min": "8", "flag": 0})
    assert coerced == {"k_min": 8, "flag": False}


def test_script_library_crud(tmp_path: Path):
    """ScriptLibrary lists built-ins and saves/loads/deletes user .py scripts."""
    lib = ScriptLibrary(scripts_dir=tmp_path / "scripts")
    assert "Relative Vorticity (Spherical)" in lib.list_builtin_names()
    assert "Zonal Wavenumber Bandpass (Rossby k=6-8)" not in lib.list_builtin_names()

    sid, saved_path = lib.save_user_script("My Rossby Script", 'META = {"name": "My Rossby"}\nresult = None\n')
    assert sid.startswith("user:")
    assert saved_path.is_file()

    users = lib.list_user_scripts()
    assert len(users) == 1
    assert users[0]["name"] == "My Rossby"

    dname, code, is_builtin = lib.load_script(sid)
    assert dname == "My Rossby"
    assert not is_builtin
    assert "META" in code

    assert lib.delete_user_script(sid) is True
    assert lib.list_user_scripts() == []


def test_builtin_zonal_bandpass_end_to_end(tmp_path: Path):
    """Built-in Zonal Bandpass script recovers exact k=7 amplitude and registers into DatasetManager."""
    nc_path = _make_global_test_nc(tmp_path / "synthetic_global.nc")
    preset_store = PresetStore(path=tmp_path / "presets.json")
    dm = DatasetManager()
    runner = ScriptRunner(jobs_dir=tmp_path / "jobs")

    try:
        dm.load_file(nc_path)
        progress_events: list[tuple[float, str]] = []
        logs: list[str] = []

        code = '''
import numpy as np
import xarray as xr

PARAMS = {
    "var": {"type": "var", "default": "gh500"},
    "k_min": {"type": "int", "default": 6},
    "k_max": {"type": "int", "default": 8},
}

def compute(ctx):
    da = ctx.get(ctx.params["var"]).sortby("longitude")
    ctx.progress(0.4, "Filtering...")
    anom = da - da.mean(dim="longitude")
    spec = np.fft.rfft(anom.values, axis=-1)
    k = np.arange(spec.shape[-1])
    mask = (k >= ctx.params["k_min"]) & (k <= ctx.params["k_max"])
    filt = np.fft.irfft(np.where(mask, spec, 0.0), n=anom.shape[-1], axis=-1)
    return {
        "gh500_k6_8": xr.DataArray(filt.astype(np.float32), dims=anom.dims, coords=anom.coords, attrs={"units": "m"}),
        "gh500_raw_anom": anom.astype(np.float32),
    }
'''
        res = runner.run_script(
            code=code,
            dataset_mgr=dm,
            preset_store=preset_store,
            params={"var": "gh500", "k_min": 6, "k_max": 8},
            default_name="rossby_test",
            interpreter="builtin",
            on_log=logs.append,
            on_progress=lambda f, m: progress_events.append((f, m)),
        )

        assert res.ok, f"Script failed: {res.error}\n{res.traceback_text}"
        assert res.output_nc and Path(res.output_nc).is_file()
        assert len(res.variables) == 2
        assert any(f >= 0.99 for f, _ in progress_events)

        keys, meta = dm.register_script_outputs(res.output_nc, res.variables)
        assert len(keys) == 2
        filt_key = keys[0]
        assert any(v["key"] == filt_key for v in meta["variables"])

        payload, hdr = dm.get_frame(filt_key, time_idx=0)
        assert len(payload) > 0
        arr = np.frombuffer(payload, dtype=np.float32).reshape((hdr["height"], hdr["width"]))
        eq_idx = arr.shape[0] // 2
        assert np.isclose(np.nanmax(np.abs(arr[eq_idx])), 45.0, atol=0.35)
        assert np.isclose(float(np.nanmax(arr)), 45.0, atol=0.35)
        assert np.isclose(float(np.nanmin(arr)), -45.0, atol=0.35)
    finally:
        dm.close()


def test_builtin_vorticity_and_gaussian_templates(tmp_path: Path):
    """Built-in Relative Vorticity and Gaussian Smoothing templates execute cleanly end-to-end."""
    nc_path = _make_global_test_nc(tmp_path / "synthetic_global.nc")
    preset_store = PresetStore(path=tmp_path / "presets.json")
    dm = DatasetManager()
    runner = ScriptRunner(jobs_dir=tmp_path / "jobs")
    try:
        dm.load_file(nc_path)

        vort_res = runner.run_script(
            code=BUILTIN_SCRIPT_TEMPLATES["Relative Vorticity (Spherical)"],
            dataset_mgr=dm,
            preset_store=preset_store,
            params={"u_var": "u500", "v_var": "v500"},
        )
        assert vort_res.ok, f"Vorticity failed: {vort_res.error}\n{vort_res.traceback_text}"
        assert vort_res.variables[0]["name"] == "rel_vorticity_1e5"

        gauss_res = runner.run_script(
            code=BUILTIN_SCRIPT_TEMPLATES["Spatial Gaussian Smoothing & Anomaly"],
            dataset_mgr=dm,
            preset_store=preset_store,
            params={"var": "gh500", "sigma": 2.0},
        )
        assert gauss_res.ok, f"Gaussian failed: {gauss_res.error}\n{gauss_res.traceback_text}"
        assert len(gauss_res.variables) == 2
    finally:
        dm.close()


def test_top_level_result_script_and_logs(tmp_path: Path):
    """Top-level scratchpad scripts assigning `result = ...` execute and stream print() logs."""
    nc_path = _make_global_test_nc(tmp_path / "synthetic_global.nc")
    dm = DatasetManager()
    runner = ScriptRunner(jobs_dir=tmp_path / "jobs")
    try:
        dm.load_file(nc_path)
        logs: list[str] = []
        code = (
            'print("hello from worker")\n'
            'gh = ctx.get("gh")\n'
            'result = (gh - gh.mean(dim="longitude")).rename("quick_anom")\n'
        )
        res = runner.run_script(
            code=code,
            dataset_mgr=dm,
            on_log=logs.append,
        )
        assert res.ok, res.traceback_text
        assert any("hello from worker" in line for line in logs)
        assert res.variables[0]["name"] == "quick_anom"
    finally:
        dm.close()


def test_script_error_returns_traceback(tmp_path: Path):
    """Runtime errors inside user scripts return a clean error & traceback without crashing."""
    nc_path = _make_global_test_nc(tmp_path / "synthetic_global.nc")
    dm = DatasetManager()
    runner = ScriptRunner(jobs_dir=tmp_path / "jobs")
    try:
        dm.load_file(nc_path)
        code = "def compute(ctx):\n    return 1 / 0\n"
        res = runner.run_script(code=code, dataset_mgr=dm)
        assert not res.ok
        assert "ZeroDivisionError" in res.error
        assert "ZeroDivisionError" in res.traceback_text
    finally:
        dm.close()


def test_script_cancel_kills_infinite_loop(tmp_path: Path):
    """Calling ScriptRunner.cancel() terminates a hung/infinite-loop worker cleanly."""
    nc_path = _make_global_test_nc(tmp_path / "synthetic_global.nc")
    dm = DatasetManager()
    runner = ScriptRunner(jobs_dir=tmp_path / "jobs")
    try:
        dm.load_file(nc_path)
        code = "import time\ndef compute(ctx):\n    while True:\n        time.sleep(0.1)\n"

        def _stopper():
            time.sleep(0.8)
            runner.cancel()

        t = threading.Thread(target=_stopper, daemon=True)
        t.start()
        res = runner.run_script(code=code, dataset_mgr=dm)
        t.join(timeout=5.0)

        assert not res.ok
        assert res.cancelled
        assert res.duration_sec < 8.0
    finally:
        dm.close()


def test_discover_python_interpreters_includes_builtin():
    """Interpreter discovery always lists Built-in MetPlot Python first."""
    interps = discover_python_interpreters()
    assert len(interps) >= 1
    assert interps[0]["id"] == "builtin"
