"""Tests for MetPlot's Flexible N-Dimensional Plot Studio backend."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

GUI_DIR = str(Path(__file__).resolve().parents[1] / "GUI")
if GUI_DIR not in sys.path:
    sys.path.insert(0, GUI_DIR)

from nd_plotter import (  # noqa: E402
    export_nd_slice_to_csv,
    export_nd_slices_to_netcdf,
    extract_nd_slice,
    inspect_variable_dims,
    list_all_nd_colormaps,
    render_nd_figure,
    resolve_matplotlib_cmap,
    suggest_presets,
)
from plotting_backend import DatasetManager  # noqa: E402


def _make_4d_nc(path: Path) -> Path:
    """Create a synthetic 4D (time, isobaricInhPa, latitude, longitude) dataset."""
    times = np.array(
        [
            "2026-12-11T00:00:00",
            "2026-12-11T06:00:00",
            "2026-12-11T12:00:00",
            "2026-12-11T18:00:00",
            "2026-12-12T00:00:00",
        ],
        dtype="datetime64[ns]",
    )
    levels = np.array([1000.0, 850.0, 700.0, 500.0, 300.0, 200.0], dtype=np.float32)
    lats = np.linspace(-90.0, 90.0, 19)
    lons = np.arange(0.0, 360.0, 10.0)

    t_idx = np.arange(len(times), dtype=np.float64)[:, None, None, None]
    p_b = levels[None, :, None, None]
    lat_r = np.deg2rad(lats)[None, None, :, None]
    lon_r = np.deg2rad(lons)[None, None, None, :]

    wave = (50.0 * np.cos(lat_r) * np.sin(6.0 * lon_r - 0.5 * t_idx) * (500.0 / p_b)).astype(np.float32)
    gh = (5500.0 + (1000.0 - p_b) * 8.0 + 200.0 * np.cos(lat_r) + wave).astype(np.float32)
    temp = (280.0 - (1000.0 - p_b) * 0.08 + 15.0 * np.cos(lat_r) + 2.0 * np.cos(4.0 * lon_r) + 0.4 * t_idx).astype(np.float32)

    ds = xr.Dataset(
        {
            "gh_anom": (("time", "isobaricInhPa", "latitude", "longitude"), wave, {"units": "m", "long_name": "GH Anomaly"}),
            "gh": (("time", "isobaricInhPa", "latitude", "longitude"), gh, {"units": "m", "long_name": "Geopotential Height"}),
            "t": (("time", "isobaricInhPa", "latitude", "longitude"), temp, {"units": "K", "long_name": "Temperature"}),
        },
        coords={
            "time": times,
            "isobaricInhPa": ("isobaricInhPa", levels, {"units": "hPa"}),
            "latitude": lats,
            "longitude": lons,
        },
    )
    ds.to_netcdf(str(path))
    return path


def _make_multirun_nc(path: Path) -> Path:
    """Create a multi-run (time, step, latitude, longitude) NetCDF with 2D valid_time."""
    init_times = np.array(["2026-12-11T00:00:00", "2026-12-11T06:00:00"], dtype="datetime64[ns]")
    steps = np.array([np.timedelta64(h, "h") for h in (0, 6, 12, 18)], dtype="timedelta64[ns]")
    valid_2d = init_times[:, None] + steps[None, :]
    lats = np.linspace(0.0, 90.0, 10)
    lons = np.arange(0.0, 360.0, 20.0)
    vals = np.random.default_rng(42).normal(0.0, 25.0, size=(2, 4, len(lats), len(lons))).astype(np.float32)

    ds = xr.Dataset(
        {"gh500_k6_8": (("time", "step", "latitude", "longitude"), vals, {"units": "m"})},
        coords={
            "time": init_times,
            "step": steps,
            "valid_time": (("time", "step"), valid_2d),
            "latitude": lats,
            "longitude": lons,
        },
    )
    ds.to_netcdf(str(path))
    return path


def test_inspect_dims_and_presets_4d_and_multirun(tmp_path: Path):
    """inspect_variable_dims and suggest_presets detect 4D and multi-run dimensions cleanly."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    dm = DatasetManager()
    try:
        dm.load_file(nc4)
        info = inspect_variable_dims(dm, "0:gh_anom")
        names = [d["name"] for d in info["dims"]]
        assert names == ["time", "isobaricInhPa", "latitude", "longitude"]

        presets = suggest_presets(info)
        ids = {p["id"] for p in presets}
        assert {"hovmoller", "time_lat", "time_height", "lat_pres", "lon_pres", "line_time", "profile_pres"}.issubset(ids)
    finally:
        dm.close()

    nc_mr = _make_multirun_nc(tmp_path / "multirun.nc")
    dm2 = DatasetManager()
    try:
        dm2.load_file(nc_mr)
        info2 = inspect_variable_dims(dm2, "0:gh500_k6_8")
        assert [d["name"] for d in info2["dims"]] == ["time", "step", "latitude", "longitude"]
        sl = extract_nd_slice(
            dm2,
            var_key="0:gh500_k6_8",
            x_dim="longitude",
            y_dim="step",
            dim_controls={
                "time": {"mode": "slice", "index": 1, "start": 0, "end": 1},
                "latitude": {"mode": "mean", "index": 0, "start": 2, "end": 6},
            },
        )
        assert sl["mode"] == "2d"
        assert sl["y_is_dt"] is True
        assert sl["data"].shape == (4, 18)
    finally:
        dm2.close()


def test_2d_hovmoller_contourf_plus_contour_overlay(tmp_path: Path):
    """2D Hovmoller (Lon x Time, Lat band mean 30..60N) combines contourf + dashed/solid contour overlay."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    dm = DatasetManager()
    try:
        dm.load_file(nc4)
        spec = {
            "mode": "2d",
            "x_dim": "longitude",
            "y_dim": "time",
            "dim_controls": {
                "isobaricInhPa": {"mode": "slice", "index": 3, "start": 0, "end": 5},
                "latitude": {"mode": "mean", "index": 9, "start": 12, "end": 15},
            },
            "layers": [
                {
                    "var_key": "0:gh_anom",
                    "visible": True,
                    "plot_type": "contourf",
                    "cmap": "RdBu_r",
                    "symmetric": True,
                    "levels": 14,
                    "show_colorbar": True,
                },
                {
                    "var_key": "0:gh",
                    "visible": True,
                    "plot_type": "contour",
                    "color": "#ffffff",
                    "line_style": "solid_pos_dashed_neg",
                    "levels": 8,
                    "contour_labels": True,
                },
            ],
        }
        res = render_nd_figure(spec, dm, dpi=100, dark_mode=True)
        assert res["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert len(res["summary"]) == 2
        assert res["summary"][0]["shape"] == [5, 36]
    finally:
        dm.close()


def test_2d_time_lat_pcolormesh_and_metplot_colormaps(tmp_path: Path):
    """2D Time x Lat with pcolormesh works with MetPlot BUILTIN_COLORMAPS and custom colormap dicts."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    custom_cmaps = {
        "MyCustomDiverging": {
            "stops": [[0.0, 30, 80, 220], [0.5, 0, 0, 0], [1.0, 230, 60, 40]],
        }
    }
    assert "Turbo" in list_all_nd_colormaps(custom_cmaps)
    assert "MyCustomDiverging" in list_all_nd_colormaps(custom_cmaps)
    cm_builtin = resolve_matplotlib_cmap("Turbo", custom_cmaps, reverse=True)
    cm_custom = resolve_matplotlib_cmap("MyCustomDiverging", custom_cmaps, reverse=False)
    assert cm_builtin is not None and cm_custom is not None

    dm = DatasetManager()
    try:
        dm.load_file(nc4)
        spec = {
            "mode": "2d",
            "x_dim": "time",
            "y_dim": "latitude",
            "dim_controls": {
                "isobaricInhPa": {"mode": "slice", "index": 3, "start": 0, "end": 5},
                "longitude": {"mode": "mean", "index": 0, "start": 0, "end": 35},
            },
            "layers": [
                {
                    "var_key": "0:t",
                    "visible": True,
                    "plot_type": "pcolormesh",
                    "cmap": "Turbo",
                    "cmap_reverse": True,
                    "show_colorbar": True,
                },
                {
                    "var_key": "0:gh_anom",
                    "visible": True,
                    "plot_type": "contourf",
                    "cmap": "MyCustomDiverging",
                    "opacity": 0.4,
                    "show_colorbar": False,
                },
            ],
        }
        res = render_nd_figure(spec, dm, custom_colormaps=custom_cmaps, dpi=100, dark_mode=False)
        assert res["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert res["summary"][0]["shape"] == [19, 5]
    finally:
        dm.close()


def test_2d_meridional_cross_section_log_pressure(tmp_path: Path):
    """2D Lat x Pressure cross-section renders with invert_y and log_y."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    dm = DatasetManager()
    try:
        dm.load_file(nc4)
        spec = {
            "mode": "2d",
            "x_dim": "latitude",
            "y_dim": "isobaricInhPa",
            "invert_y": True,
            "log_y": True,
            "dim_controls": {
                "time": {"mode": "slice", "index": 0, "start": 0, "end": 4},
                "longitude": {"mode": "mean", "index": 0, "start": 0, "end": 35},
            },
            "layers": [
                {"var_key": "0:t", "visible": True, "plot_type": "contourf", "cmap": "plasma", "levels": 12},
                {"var_key": "0:gh", "visible": True, "plot_type": "contour", "color": "#ffffff", "levels": 10},
            ],
        }
        res = render_nd_figure(spec, dm, dpi=100, dark_mode=True)
        assert res["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert res["summary"][0]["shape"] == [6, 19]
    finally:
        dm.close()


def test_1d_combinations_twinx_anomaly_series_and_vertical_profile(tmp_path: Path):
    """1D mode supports bar + right-axis line, anomaly_fill, multi-line series, and swapped vertical profile."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    dm = DatasetManager()
    try:
        dm.load_file(nc4)

        spec_combo = {
            "mode": "1d",
            "x_dim": "longitude",
            "dim_controls": {
                "time": {"mode": "slice", "index": 0, "start": 0, "end": 4},
                "isobaricInhPa": {"mode": "slice", "index": 3, "start": 0, "end": 5},
                "latitude": {"mode": "slice", "index": 12, "start": 0, "end": 18},
            },
            "layers": [
                {"var_key": "0:gh_anom", "visible": True, "plot_type": "anomaly_fill", "color": "#38bdf8"},
                {"var_key": "0:t", "visible": True, "plot_type": "line_markers", "color": "#f97316", "right_axis": True},
                {"var_key": "0:gh_anom", "visible": True, "plot_type": "bar", "color": "#22c55e", "opacity": 0.4},
            ],
        }
        res_combo = render_nd_figure(spec_combo, dm, dpi=100)
        assert res_combo["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert len(res_combo["summary"]) == 3

        spec_series = {
            "mode": "1d",
            "x_dim": "time",
            "dim_controls": {
                "isobaricInhPa": {"mode": "series", "index": 0, "start": 0, "end": 5},
                "latitude": {"mode": "slice", "index": 12, "start": 0, "end": 18},
                "longitude": {"mode": "slice", "index": 5, "start": 0, "end": 35},
            },
            "layers": [{"var_key": "0:t", "visible": True, "plot_type": "line"}],
        }
        res_ser = render_nd_figure(spec_series, dm, dpi=100)
        assert res_ser["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert res_ser["summary"][0]["shape"] == [6, 5]

        spec_vert = {
            "mode": "1d",
            "x_dim": "isobaricInhPa",
            "swap_1d": True,
            "invert_y": True,
            "log_y": True,
            "dim_controls": {
                "time": {"mode": "slice", "index": 0, "start": 0, "end": 4},
                "latitude": {"mode": "mean", "index": 0, "start": 0, "end": 18},
                "longitude": {"mode": "mean", "index": 0, "start": 0, "end": 35},
            },
            "layers": [{"var_key": "0:t", "visible": True, "plot_type": "line_markers"}],
        }
        res_vert = render_nd_figure(spec_vert, dm, dpi=100)
        assert res_vert["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert res_vert["summary"][0]["shape"] == [6]
    finally:
        dm.close()


def test_export_netcdf_and_csv(tmp_path: Path):
    """export_nd_slices_to_netcdf and export_nd_slice_to_csv write valid files."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    dm = DatasetManager()
    try:
        dm.load_file(nc4)
        sl = extract_nd_slice(
            dm,
            var_key="0:gh_anom",
            x_dim="longitude",
            y_dim="time",
            dim_controls={
                "isobaricInhPa": {"mode": "slice", "index": 3, "start": 0, "end": 5},
                "latitude": {"mode": "mean", "index": 0, "start": 10, "end": 14},
            },
        )
        out_nc = export_nd_slices_to_netcdf([sl], tmp_path / "slice.nc")
        assert out_nc.is_file()
        with xr.open_dataset(str(out_nc)) as ds_check:
            assert "gh_anom" in ds_check.data_vars
            assert ds_check["gh_anom"].shape == (5, 36)

        out_csv = export_nd_slice_to_csv(sl, tmp_path / "slice.csv")
        assert out_csv.is_file()
        with open(out_csv, encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert len(rows) == 6
        assert len(rows[0]) == 37
    finally:
        dm.close()


def test_nd_plotter_validation_errors(tmp_path: Path):
    """Invalid axes or empty visible layers raise clear ValueErrors."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    dm = DatasetManager()
    try:
        dm.load_file(nc4)
        with pytest.raises(ValueError, match="different"):
            extract_nd_slice(dm, "0:gh", "latitude", "latitude", {})
        with pytest.raises(ValueError, match="no dimension"):
            extract_nd_slice(dm, "0:gh", "nonexistent_dim", None, {})
        with pytest.raises(ValueError, match="visible"):
            render_nd_figure(
                {"mode": "1d", "x_dim": "time", "layers": [{"var_key": "0:gh", "visible": False}]},
                dm,
            )
    finally:
        dm.close()


def test_contourf_plus_contour_and_axis_range_step_slicing(tmp_path: Path):
    """Single-layer contourf_contour and X/Y/remaining start..end..step slicing work cleanly."""
    nc4 = _make_4d_nc(tmp_path / "data4d.nc")
    dm = DatasetManager()
    try:
        dm.load_file(nc4)
        spec = {
            "mode": "2d",
            "x_dim": "longitude",
            "y_dim": "latitude",
            "axis_slices": {
                "x": {"start": 2, "end": 20, "step": 2},
                "y": {"start": 9, "end": 17, "step": 2},
            },
            "dim_controls": {
                "time": {"mode": "mean", "index": 0, "start": 0, "end": 4, "step": 2},
                "isobaricInhPa": {"mode": "slice", "index": 3, "start": 0, "end": 5, "step": 1},
            },
            "layers": [
                {
                    "var_key": "0:gh_anom",
                    "visible": True,
                    "plot_type": "contourf_contour",
                    "cmap": "RdBu_r",
                    "symmetric": True,
                    "levels": 14,
                    "contour_levels": 8,
                    "color": "#ffffff",
                    "line_style": "solid_pos_dashed_neg",
                    "contour_labels": True,
                }
            ],
        }
        res = render_nd_figure(spec, dm, dpi=100, dark_mode=True)
        assert res["png_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert res["summary"][0]["shape"] == [5, 10]
        assert "::2" in res["title"]
    finally:
        dm.close()
