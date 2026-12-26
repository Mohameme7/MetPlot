"""Regression tests for the 4-wave MetPlot stabilization and scientific overhaul."""

from __future__ import annotations

import datetime
import math
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

ROOT_DIR = Path(__file__).resolve().parent.parent
GUI_DIR = ROOT_DIR / "GUI"
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

from meteo_analysis import (  # noqa: E402
    KAPPA,
    compute_hodograph_and_severe,
    extract_cross_section,
    extract_sounding,
)
from MetPlot.Downloader.FileHandler import _crop_xarray_dataset  # noqa: E402
from MetPlot.Downloader.MemoryDownload import Downloader  # noqa: E402
from MetPlot.Downloader.Parsers.ModelAbstract import Selection  # noqa: E402
from MetPlot.Downloader.Parsers.ukmo import UKMOUSE  # noqa: E402
from MetPlot.Downloader.RequestHandler import RequestInfo  # noqa: E402
from MetPlot.Interpolation import GribInterpolator  # noqa: E402
from MetPlot.utils.coordinates import bbox_percent  # noqa: E402
from MetPlot.utils.parsecpt import parse_cpt_string  # noqa: E402
from MetPlot.validators import is_cpt_format  # noqa: E402
from MetPlot.verification import (  # noqa: E402
    SoundingProfile,
    compute_sounding_skill,
    fetch_wyoming_sounding,
    parse_iem_json,
    parse_wyoming_csv,
    parse_wyoming_text,
)
from plotting_backend import DatasetManager  # noqa: E402
from presets_and_formulas import evaluate_formula  # noqa: E402


def test_mlcape_uses_potential_temperature_mixing_in_adiabatic_bl() -> None:
    """In a well-mixed dry-adiabatic 1000-900 hPa boundary layer, MLCAPE must closely match SBCAPE."""
    p = np.array([1000.0, 975.0, 950.0, 925.0, 900.0, 850.0, 700.0, 500.0, 300.0, 200.0, 100.0])
    theta0 = 30.0 + 273.15
    t_bl = theta0 * ((p[:5] / 1000.0) ** KAPPA) - 273.15
    t_aloft = np.array([17.0, 4.0, -14.0, -40.0, -56.0, -68.0])
    t_c = np.concatenate([t_bl, t_aloft])
    td_c = np.array([22.0, 21.5, 21.0, 20.5, 20.0, 12.0, -2.0, -22.0, -48.0, -64.0, -76.0])
    z_m = np.array([100.0, 320.0, 550.0, 780.0, 1020.0, 1520.0, 3150.0, 5850.0, 9600.0, 12400.0, 16600.0])

    res = compute_hodograph_and_severe(p, t_c, td_c, z_m, None, None)
    sb_cape = res["indices"]["SBCAPE"]
    ml_cape = res["indices"]["MLCAPE"]
    assert sb_cape > 2000.0
    assert ml_cape > 1800.0
    assert abs(sb_cape - ml_cape) < 350.0


def test_extract_sounding_without_moisture_does_not_fabricate_rh() -> None:
    """Sounding extraction without RH/q/Td must set has_moisture=False and None for CAPE/STP."""
    p = np.array([1000.0, 850.0, 700.0, 500.0, 300.0])
    lats = np.array([30.0, 35.0, 40.0])
    lons = np.array([-100.0, -95.0, -90.0])
    t_vals = np.broadcast_to(np.array([298.0, 288.0, 276.0, 258.0, 232.0])[:, None, None], (5, 3, 3)).copy()
    u_vals = np.broadcast_to(np.array([5.0, 10.0, 18.0, 28.0, 40.0])[:, None, None], (5, 3, 3)).copy()
    v_vals = np.broadcast_to(np.array([5.0, 6.0, 8.0, 10.0, 12.0])[:, None, None], (5, 3, 3)).copy()
    gh_vals = np.broadcast_to(np.array([100.0, 1500.0, 3100.0, 5800.0, 9500.0])[:, None, None], (5, 3, 3)).copy()
    ds = xr.Dataset(
        {
            "t": (("isobaricInhPa", "latitude", "longitude"), t_vals),
            "u": (("isobaricInhPa", "latitude", "longitude"), u_vals),
            "v": (("isobaricInhPa", "latitude", "longitude"), v_vals),
            "gh": (("isobaricInhPa", "latitude", "longitude"), gh_vals),
        },
        coords={"isobaricInhPa": p, "latitude": lats, "longitude": lons},
    )
    dm = DatasetManager(enable_disk_cache=False, register_atexit=False)
    try:
        dm.datasets = [ds]
        for vn in ("t", "u", "v", "gh"):
            dm._register_dataarray(0, "pl", vn, ds[vn], multi_group=False)
        res = extract_sounding(dm, 35.0, -95.0)
        assert res["has_moisture"] is False
        assert res["td_c"] is None
        assert res["sb"] is None
        assert res["indices"]["SBCAPE"] is None
        assert res["indices"]["STP"] is None
        assert res["indices"]["LR_700_500"] is not None
        assert res["indices"]["Shear_0_6_kt"] is not None
    finally:
        dm.close()


def test_cross_section_great_circle_crosses_dateline_cleanly() -> None:
    """Great-circle cross-section from 170E to 170W must stay in the Pacific instead of wrapping across 0E."""
    p = np.array([1000.0, 850.0, 500.0])
    lats = np.linspace(0.0, 40.0, 9)
    lons = np.linspace(0.0, 355.0, 72)
    data = np.ones((3, 9, 72), dtype=np.float32) * 280.0
    ds = xr.Dataset(
        {"t": (("isobaricInhPa", "latitude", "longitude"), data)},
        coords={"isobaricInhPa": p, "latitude": lats, "longitude": lons},
    )
    dm = DatasetManager(enable_disk_cache=False, register_atexit=False)
    try:
        dm.datasets = [ds]
        key = dm._register_dataarray(0, "pl", "t", ds["t"], multi_group=False)
        sec = extract_cross_section(dm, key, 20.0, 170.0, 20.0, -170.0, n_pts=25)
        assert all(abs(x) >= 165.0 for x in sec["lons"])
        assert 1900.0 < sec["total_km"] < 2300.0
    finally:
        dm.close()


def test_wyoming_and_iem_preserve_nan_and_bufr_fallback(tmp_path: Path) -> None:
    """Missing dewpoint/height must remain NaN (never T-15 or 0m), and FM35 empty 200 falls back to BUFR."""
    csv_missing = """time,longitude,latitude,pressure_hPa,geopotential height_m,temperature_C,dew point temperature_C,wind direction_degree,wind speed_m/s
2026-12-05 00:00:00,0.0,0.0,1000.0,100,25.0,20.0,180,5.0
2026-12-05 00:00:00,0.0,0.0,700.0,,5.0,,250,15.0
2026-12-05 00:00:00,0.0,0.0,300.0,9600,-40.0,,270,35.0
"""
    prof = parse_wyoming_csv(csv_missing, station_id="00001", valid_time="2026-12-05T00:00Z")
    assert math.isnan(prof.z_m[1])
    assert math.isnan(prof.td_c[1])
    assert math.isnan(prof.td_c[2])

    iem_payload = {
        "profiles": [{
            "station": "KOUN",
            "valid": "2026-12-05T00:00:00Z",
            "profile": [
                {"pres": 1000.0, "hght": 100.0, "tmpc": 25.0, "dwpc": 20.0, "drct": 180, "sknt": 10},
                {"pres": 700.0, "hght": None, "tmpc": 5.0, "dwpc": None, "drct": 250, "sknt": 30},
                {"pres": 300.0, "hght": 9600.0, "tmpc": -40.0, "dwpc": None, "drct": 270, "sknt": 70},
            ],
        }]
    }
    iem_prof = parse_iem_json(iem_payload)
    assert math.isnan(iem_prof.z_m[1])
    assert math.isnan(iem_prof.td_c[1])

    fcst = SoundingProfile(
        source="Model",
        station_id="00001",
        station_name="Test",
        lat=0.0,
        lon=0.0,
        valid_time="2026-12-05 00:00",
        init_time="2026-12-04T00:00Z",
        p_hpa=[1000.0, 700.0, 300.0],
        t_c=[25.0, 5.0, -40.0],
        td_c=[20.0, -5.0, -55.0],
        z_m=[100.0, 3100.0, 9600.0],
        u_ms=[0.0, 14.0, 35.0],
        v_ms=[5.0, 5.0, 0.0],
    )
    skill = compute_sounding_skill(prof, fcst)
    assert skill["lead_hours"] == 24.0
    assert skill["time_mismatch_hours"] == 0.0
    assert skill["temperature"]["rmse"] == 0.0

    calls: list[str] = []

    class _FakeResp:
        def __init__(self, status_code: int, text: str):
            self.status_code = status_code
            self.text = text

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get(self, url, params=None):
            calls.append(params.get("src", ""))
            if params.get("src") == "FM35":
                return _FakeResp(200, "No data available for FM35")
            return _FakeResp(200, csv_missing)

    with mock.patch("MetPlot.verification.wyoming.httpx.Client", _FakeClient):
        fetched = fetch_wyoming_sounding(
            "00001",
            datetime.datetime(2026, 12, 5, 0, 0, tzinfo=datetime.timezone.utc),
            cache_dir=tmp_path,
            use_cache=False,
        )
    assert calls == ["FM35", "BUFR"]
    assert fetched.p_hpa == [1000.0, 700.0, 300.0]


def test_step_type_interpolation_and_dim_none_formula_streaming() -> None:
    """Accumulated precip debuckets monotonically, categorical uses nearest, and dim=None mean is 3D."""
    times = pd.date_range("2026-01-01", periods=4, freq="3h")
    tp_vals = np.array([0.0, 4.0, 10.0, 2.0], dtype=np.float32)[:, None, None] * np.ones((1, 2, 2), dtype=np.float32)
    ptype_vals = np.array([0, 1, 2, 3], dtype=np.int32)[:, None, None] * np.ones((1, 2, 2), dtype=np.int32)
    ds = xr.Dataset(
        {
            "tp": (("valid_time", "latitude", "longitude"), tp_vals, {"GRIB_stepType": "accum"}),
            "ptype": (("valid_time", "latitude", "longitude"), ptype_vals),
        },
        coords={"valid_time": times, "latitude": [10.0, 20.0], "longitude": [30.0, 40.0]},
    )
    gi = GribInterpolator("dummy.grib2", freq="1h")
    gi.datasets = [ds]
    out = gi.run()[0]
    tp_series = out["tp"].isel(latitude=0, longitude=0).values
    assert np.all(np.diff(tp_series) >= -1e-5)
    assert float(tp_series[-1]) == pytest.approx(12.0, abs=1e-4)
    assert set(np.unique(out["ptype"].values)).issubset({0, 1, 2, 3})

    # dim=None reduction must not stream slice-by-slice along time
    arr = np.broadcast_to(np.array([10.0, 20.0, 30.0], dtype=np.float32)[:, None, None], (3, 4, 4)).copy()
    da = xr.DataArray(arr, dims=("time", "latitude", "longitude"))
    res = evaluate_formula("x - mean(x)", {"x": da})
    assert float(res.isel(time=0, latitude=0, longitude=0)) == pytest.approx(-10.0)
    assert float(res.isel(time=2, latitude=0, longitude=0)) == pytest.approx(10.0)


def test_derived_slot_reuse_and_frame_cache_eviction() -> None:
    """Overwriting a derived variable reuses its dataset slot and evicts packed frame cache entries."""
    lats = np.array([10.0, 20.0])
    lons = np.array([30.0, 40.0])
    ds = xr.Dataset(
        {"t2m": (("latitude", "longitude"), np.full((2, 2), 280.0, dtype=np.float32))},
        coords={"latitude": lats, "longitude": lons},
    )
    dm = DatasetManager(enable_disk_cache=False, register_atexit=False)
    try:
        dm.datasets = [ds]
        dm._register_dataarray(0, "sfc", "t2m", ds["t2m"], multi_group=False)
        key1, _ = dm.add_formula_variable("temp_c", "t2m - 273.15")
        n_ds_after_first = len(dm.datasets)
        dm.get_frame(key1, time_idx=0)
        assert any(k[1] == key1 for k in dm._frame_cache)

        key2, _ = dm.add_formula_variable("temp_c", "t2m - 270.0")
        assert key2 == key1
        assert len(dm.datasets) == n_ds_after_first
        assert not any(k[1] == key1 for k in dm._frame_cache)
    finally:
        dm.close()


def test_webgl_premultiplied_alpha_and_vendor_routes() -> None:
    """WebGL shaders use premultiplied alpha and /static/vendor/* serves bundled MapLibre & Leaflet."""
    from pages.plot_parts.routes import serve_vendor_asset

    webgl_js = (GUI_DIR / "templates" / "plotmap" / "webgl_engine.js").read_text(encoding="utf-8")
    wind_js = (GUI_DIR / "templates" / "wind_glyphs.js").read_text(encoding="utf-8")
    assert "premultipliedAlpha: true" in webgl_js
    assert "gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)" in webgl_js
    assert "outColor = vec4(col.rgb * outA, outA);" in webgl_js
    assert "outColor = vec4(rgb * outA, outA);" in wind_js

    for asset in ("maplibre-gl.js", "maplibre-gl.css", "leaflet.js", "leaflet.css"):
        resp = serve_vendor_asset(asset)
        assert resp.status_code == 200
        assert len(resp.body) > 5000
    assert serve_vendor_asset("../PlotMAP.html").status_code == 400


def test_downloader_html_rejection_ukmo_multirun_and_prime_meridian_crop(tmp_path: Path) -> None:
    """HTTP-200 HTML errors fail cleanly, UKMO preserves per-selection var names, and 0..360 crop stays continuous."""
    d = Downloader(["https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"])
    html_err = RequestInfo(200, b"<html><body>Data file is not present</body></html>", True, None)
    with mock.patch.object(d, "SendRequest", return_value=html_err):
        assert d.retrieve_data(d.links[0]) == b""

    assert bbox_percent(90, -90, -180, 180) == pytest.approx(1.0)
    assert is_cpt_format("") is False
    assert parse_cpt_string("10 255 0 0 10 0 0 255\n")[0][0] == 0.0

    # Prime Meridian crop on 0..360 grid
    lons_360 = np.arange(0.0, 360.0, 5.0)
    lats = np.arange(-90.0, 91.0, 10.0)
    ds360 = xr.Dataset(
        {"t2m": (("latitude", "longitude"), np.ones((lats.size, lons_360.size), dtype=np.float32))},
        coords={"latitude": lats, "longitude": lons_360},
    )
    cropped = _crop_xarray_dataset(ds360, top=60.0, bottom=30.0, left=-10.0, right=20.0)
    out_lons = cropped["longitude"].values
    assert np.all(np.diff(out_lons) > 0)
    assert float(out_lons[0]) >= -10.0 and float(out_lons[-1]) <= 20.0

    # UKMO per-selection variable mapping survives interleaved build_urls calls
    uk = UKMOUSE()
    fake_keys = {
        (0, "temperature_at_screen_level"): "global/20261205T0000Z/20261205T0000Z-PT0000H00M-temperature_at_screen_level.nc",
        (0, "pressure_at_mean_sea_level"): "global/20261205T0000Z/20261205T0000Z-PT0000H00M-pressure_at_mean_sea_level.nc",
    }
    with mock.patch.object(uk, "_list_run_keys", return_value=fake_keys):
        sel_a = Selection(hours=[0], variables=["temperature_at_screen_level"], levels=[], run="00", run_date="20261205")
        sel_b = Selection(hours=[0], variables=["pressure_at_mean_sea_level"], levels=[], run="00", run_date="20261205")
        uk.build_urls(sel_a)
        uk.build_urls(sel_b)
        assert uk._sel_url_vars[id(sel_a)] == ["temperature_at_screen_level"]
        assert uk._sel_url_vars[id(sel_b)] == ["pressure_at_mean_sea_level"]
