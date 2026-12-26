"""Unit and round-trip tests for MetPlot's universal lazy special-grid regridder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyproj
import pytest
import xarray as xr

from GUI.playback_cache import PlaybackDiskCache
from GUI.plotting_backend import DatasetManager
from MetPlot.grids import (
    PyProjBilinearRegridder,
    Rectilinear1DRegridder,
    SpectralGridError,
    SphericalTreeRegridder,
    normalize_dataset_grid,
)


def _make_hrrr_lambert_dataset(with_times: int = 2) -> xr.Dataset:
    """Create a synthetic HRRR-like Lambert Conformal Conic dataset with grid-relative winds."""
    crs = pyproj.CRS.from_cf(
        {
            "grid_mapping_name": "lambert_conformal_conic",
            "standard_parallel": [38.5, 38.5],
            "longitude_of_central_meridian": -97.5,
            "latitude_of_projection_origin": 38.5,
            "earth_radius": 6371229.0,
        }
    )
    inv = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)

    dx = 30_000.0
    dy = 30_000.0
    nx, ny = 80, 55
    x_axis = -1_200_000.0 + np.arange(nx, dtype=np.float64) * dx
    y_axis = -800_000.0 + np.arange(ny, dtype=np.float64) * dy
    gx, gy = np.meshgrid(x_axis, y_axis)
    lon_2d, lat_2d = inv.transform(gx, gy)

    lat0 = float(lat_2d[0, 0])
    lon0 = float(lon_2d[0, 0])
    grib_attrs = {
        "GRIB_gridType": "lambert",
        "GRIB_Latin1InDegrees": 38.5,
        "GRIB_Latin2InDegrees": 38.5,
        "GRIB_LoVInDegrees": 262.5,
        "GRIB_LaDInDegrees": 38.5,
        "GRIB_DxInMetres": dx,
        "GRIB_DyInMetres": dy,
        "GRIB_latitudeOfFirstGridPointInDegrees": lat0,
        "GRIB_longitudeOfFirstGridPointInDegrees": lon0 % 360.0,
        "GRIB_iScansNegatively": 0,
        "GRIB_jScansPositively": 1,
        "GRIB_shapeOfTheEarth": 6,
    }

    t2m_base = (273.15 + 0.5 * lat_2d + 0.1 * lon_2d).astype(np.float32)
    t2m = np.stack([t2m_base + float(t) for t in range(with_times)], axis=0)

    n_cone = np.sin(np.deg2rad(38.5))
    theta = np.deg2rad(n_cone * (lon_2d - (-97.5)))
    u_earth = 10.0
    v_earth = 0.0
    u_grid = np.broadcast_to((u_earth * np.cos(theta) - v_earth * np.sin(theta)).astype(np.float32), (with_times, ny, nx)).copy()
    v_grid = np.broadcast_to((u_earth * np.sin(theta) + v_earth * np.cos(theta)).astype(np.float32), (with_times, ny, nx)).copy()

    return xr.Dataset(
        {
            "t2m": (("step", "y", "x"), t2m, {**grib_attrs, "units": "K", "long_name": "2m Temp"}),
            "u10": (("step", "y", "x"), u_grid, {**grib_attrs, "GRIB_uvRelativeToGrid": 1, "units": "m s**-1"}),
            "v10": (("step", "y", "x"), v_grid, {**grib_attrs, "GRIB_uvRelativeToGrid": 1, "units": "m s**-1"}),
        },
        coords={
            "step": np.arange(with_times, dtype="timedelta64[h]"),
            "latitude": (("y", "x"), lat_2d),
            "longitude": (("y", "x"), lon_2d % 360.0),
        },
    )


def test_regular_uniform_grid_passes_through_untouched(tmp_path: Path) -> None:
    """Standard uniform 1D lat/lon grids bypass regridding completely."""
    lats = np.linspace(50.0, 20.0, 31)
    lons = np.linspace(-120.0, -70.0, 51)
    data = np.ones((2, 31, 51), dtype=np.float32)
    ds = xr.Dataset(
        {"t2m": (("time", "latitude", "longitude"), data)},
        coords={"time": [0, 1], "latitude": lats, "longitude": lons},
    )
    out_ds, was_regridded = normalize_dataset_grid(ds, cache_dir=tmp_path)
    assert not was_regridded
    assert out_ds is ds


def test_hrrr_lambert_regrid_wind_rotation_and_dataset_manager(tmp_path: Path, monkeypatch) -> None:
    """HRRR Lambert Conformal grids regrid via pyproj, mask outside cone, rotate winds, and work in DatasetManager."""
    ds = _make_hrrr_lambert_dataset(with_times=2)
    norm_ds, was_regridded = normalize_dataset_grid(ds, max_dim=256, cache_dir=tmp_path)
    assert was_regridded
    assert norm_ds["t2m"].attrs["metplot_regridded_from"] == "grib_lambert"
    assert norm_ds["u10"].attrs["GRIB_uvRelativeToGrid"] == 0
    assert norm_ds["v10"].attrs["GRIB_uvRelativeToGrid"] == 0

    t0 = norm_ds["t2m"].isel(step=0)
    assert tuple(t0.dims) == ("latitude", "longitude")
    assert float(t0.coords["latitude"].values[0]) > float(t0.coords["latitude"].values[-1])

    center_pt = t0.sel(latitude=38.5, longitude=-97.5, method="nearest")
    actual_lat = float(center_pt.coords["latitude"].values)
    actual_lon = float(center_pt.coords["longitude"].values)
    expected = 273.15 + 0.5 * actual_lat + 0.1 * actual_lon
    assert abs(float(center_pt.values) - expected) < 0.05

    vals = np.asarray(t0.values)
    assert np.isnan(vals[0, 0]) or np.isnan(vals[-1, 0]) or np.isnan(vals[-1, -1])

    east_u = float(norm_ds["u10"].isel(step=0).sel(latitude=38.5, longitude=-85.0, method="nearest").values)
    east_v = float(norm_ds["v10"].isel(step=0).sel(latitude=38.5, longitude=-85.0, method="nearest").values)
    assert abs(east_u - 10.0) < 0.15
    assert abs(east_v - 0.0) < 0.15

    nc_path = tmp_path / "hrrr_lambert.nc"
    ds.to_netcdf(nc_path, engine="netcdf4")
    mgr = DatasetManager()
    mgr.playback_disk_cache = PlaybackDiskCache(tmp_path / "playback")
    monkeypatch.setattr(mgr, "_get_decode_pool", lambda: None)
    try:
        meta = mgr.load_file(nc_path)
        t_var = next(v for v in meta["variables"] if v["var_name"] == "t2m")
        payload, fmeta = mgr.get_frame(t_var["key"], time_idx=1)
        assert fmeta["width"] > 10 and fmeta["height"] > 10
        assert fmeta["lonMin"] < -100.0 and fmeta["lonMax"] > -90.0
        assert len(payload) == fmeta["width"] * fmeta["height"] * (2 if fmeta["dtype"] == "uint16" else 4)

        _, crop_meta = mgr.get_frame(t_var["key"], time_idx=1, crop_bbox=(35.0, 42.0, -102.0, -92.0))
        assert crop_meta["latMin"] >= 34.0 and crop_meta["latMax"] <= 43.0
    finally:
        mgr.close()


def test_antimeridian_crossing_polar_stereographic_stays_contiguous(tmp_path: Path) -> None:
    """Regional grids crossing +-180 degrees (e.g. HRRR/NAM Alaska) keep contiguous bounds instead of 360-deg wrap."""
    crs = pyproj.CRS.from_cf(
        {
            "grid_mapping_name": "polar_stereographic",
            "straight_vertical_longitude_from_pole": -175.0,
            "latitude_of_projection_origin": 90.0,
            "standard_parallel": 60.0,
            "earth_radius": 6371229.0,
        }
    )
    fwd = pyproj.Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
    inv = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
    cx, cy = fwd.transform(-175.0, 62.0)
    x_axis = np.linspace(cx - 900_000.0, cx + 900_000.0, 45)
    y_axis = np.linspace(cy - 600_000.0, cy + 600_000.0, 35)
    gx, gy = np.meshgrid(x_axis, y_axis)
    lon_2d, lat_2d = inv.transform(gx, gy)
    field = lat_2d.astype(np.float32)

    proj = xr.DataArray(
        np.int32(0),
        attrs={
            "grid_mapping_name": "polar_stereographic",
            "straight_vertical_longitude_from_pole": -175.0,
            "latitude_of_projection_origin": 90.0,
            "standard_parallel": 60.0,
            "earth_radius": 6371229.0,
        },
    )
    ds = xr.Dataset(
        {
            "temp": (("y", "x"), field, {"grid_mapping": "crs"}),
            "crs": proj,
        },
        coords={"x": ("x", x_axis, {"units": "m"}), "y": ("y", y_axis, {"units": "m"})},
    )

    norm_ds, was_regridded = normalize_dataset_grid(ds, max_dim=180, cache_dir=tmp_path)
    assert was_regridded
    lons = norm_ds.coords["longitude"].values
    assert (float(lons[-1]) - float(lons[0])) < 90.0

    pt_west = norm_ds["temp"].sel(latitude=62.0, longitude=178.0, method="nearest")
    pt_east = norm_ds["temp"].sel(latitude=62.0, longitude=182.0, method="nearest")
    assert abs(float(pt_west.values) - float(pt_west.coords["latitude"].values)) < 0.25
    assert abs(float(pt_east.values) - float(pt_east.coords["latitude"].values)) < 0.25


def test_raw_goes_geostationary_loads_directly_in_dataset_manager(tmp_path: Path, monkeypatch) -> None:
    """Raw GOES ABI NetCDF with only 1D radian x/y + goes_imager_projection loads and masks space corners."""
    sat_h = 35786023.0
    x_rad = np.linspace(-0.15, 0.15, 65, dtype=np.float64)
    y_rad = np.linspace(0.15, -0.15, 65, dtype=np.float64)
    cmi = np.full((len(y_rad), len(x_rad)), 245.0, dtype=np.float32)
    proj = xr.DataArray(
        np.int32(0),
        attrs={
            "grid_mapping_name": "geostationary",
            "perspective_point_height": sat_h,
            "semi_major_axis": 6378137.0,
            "semi_minor_axis": 6356752.31414,
            "longitude_of_projection_origin": -75.0,
            "latitude_of_projection_origin": 0.0,
            "sweep_angle_axis": "x",
        },
    )
    ds = xr.Dataset(
        {
            "CMI": (("y", "x"), cmi, {"units": "K", "grid_mapping": "goes_imager_projection"}),
            "goes_imager_projection": proj,
        },
        coords={"x": ("x", x_rad, {"units": "rad"}), "y": ("y", y_rad, {"units": "rad"})},
    )
    nc_path = tmp_path / "raw_goes.nc"
    ds.to_netcdf(nc_path, engine="netcdf4")

    mgr = DatasetManager()
    mgr.playback_disk_cache = PlaybackDiskCache(tmp_path / "playback")
    monkeypatch.setattr(mgr, "_get_decode_pool", lambda: None)
    try:
        meta = mgr.load_file(nc_path)
        assert len(meta["variables"]) == 1
        assert meta["variables"][0]["var_name"] == "CMI"
        center_val = float(mgr.datasets[0]["CMI"].sel(latitude=0.0, longitude=-75.0, method="nearest").values)
        assert abs(center_val - 245.0) < 0.5
        arr = np.asarray(mgr.datasets[0]["CMI"].values)
        assert np.isnan(arr[0, 0])
    finally:
        mgr.close()


def test_rotated_latlon_and_gaussian_1d_grids(tmp_path: Path) -> None:
    """CF rotated_latitude_longitude and non-uniform 1D Gaussian grids regrid accurately."""
    rot_cf = {
        "grid_mapping_name": "rotated_latitude_longitude",
        "grid_north_pole_latitude": 39.25,
        "grid_north_pole_longitude": -162.0,
    }
    crs = pyproj.CRS.from_cf(rot_cf)
    inv = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
    rlon = np.linspace(-10.0, 10.0, 41)
    rlat = np.linspace(-8.0, 8.0, 33)
    rx, ry = np.meshgrid(rlon, rlat)
    glon, glat = inv.transform(rx, ry)
    ds_rot = xr.Dataset(
        {
            "msl": (("rlat", "rlon"), (1000.0 + glat).astype(np.float32), {"grid_mapping": "rot_pole"}),
            "rot_pole": xr.DataArray(np.int32(0), attrs=rot_cf),
        },
        coords={"rlon": rlon, "rlat": rlat},
    )
    out_rot, regridded_rot = normalize_dataset_grid(ds_rot, max_dim=160, cache_dir=tmp_path)
    assert regridded_rot
    mid_lon = float(glon[16, 20])
    mid_lat = float(glat[16, 20])
    pt = out_rot["msl"].sel(latitude=mid_lat, longitude=mid_lon, method="nearest")
    assert abs(float(pt.values) - (1000.0 + float(pt.coords["latitude"].values))) < 0.15

    gauss_lats, _ = np.polynomial.legendre.leggauss(48)
    gauss_lats_deg = np.rad2deg(np.arcsin(gauss_lats))[::-1]
    gauss_lons = np.linspace(0.0, 355.0, 72)
    gfield = np.broadcast_to(gauss_lats_deg[:, None].astype(np.float32), (48, 72)).copy()
    ds_gauss = xr.Dataset(
        {"t": (("latitude", "longitude"), gfield, {"GRIB_gridType": "regular_gg"})},
        coords={"latitude": gauss_lats_deg, "longitude": gauss_lons},
    )
    out_g, regridded_g = normalize_dataset_grid(ds_gauss, max_dim=180, cache_dir=tmp_path)
    assert regridded_g
    out_lats = out_g.coords["latitude"].values
    assert np.allclose(np.diff(out_lats), out_lats[1] - out_lats[0], atol=1e-5)
    sample = out_g["t"].sel(latitude=45.0, longitude=10.0, method="nearest")
    assert abs(float(sample.values) - float(sample.coords["latitude"].values)) < 0.25


def test_wrf_curvilinear_3d_xlat_and_staggered_c_grid(tmp_path: Path) -> None:
    """WRF-style 3D XLAT(Time, y, x) and staggered U(Time, south_north, west_east_stag) align cleanly."""
    ny, nx = 24, 30
    j, i = np.meshgrid(np.arange(ny, dtype=np.float64), np.arange(nx, dtype=np.float64), indexing="ij")
    lat2d = 30.0 + 0.25 * j + 0.04 * i
    lon2d = -105.0 + 0.30 * i - 0.03 * j
    xlat_3d = np.stack([lat2d, lat2d], axis=0)
    xlong_3d = np.stack([lon2d, lon2d], axis=0)
    t_data = np.stack([(lat2d * 2.0).astype(np.float32), (lat2d * 2.0 + 5.0).astype(np.float32)], axis=0)
    u_stag = np.full((2, ny, nx + 1), 12.5, dtype=np.float32)

    ds = xr.Dataset(
        {
            "T2": (("Time", "south_north", "west_east"), t_data),
            "U": (("Time", "south_north", "west_east_stag"), u_stag),
        },
        coords={
            "Time": [0, 1],
            "XLAT": (("Time", "south_north", "west_east"), xlat_3d),
            "XLONG": (("Time", "south_north", "west_east"), xlong_3d),
        },
    )
    out_ds, was_regridded = normalize_dataset_grid(ds, max_dim=128, cache_dir=tmp_path)
    assert was_regridded
    assert "T2" in out_ds.data_vars and "U" in out_ds.data_vars
    assert out_ds["T2"].shape == out_ds["U"].shape
    u_center = float(out_ds["U"].isel(Time=0).sel(latitude=33.5, longitude=-100.5, method="nearest").values)
    assert abs(u_center - 12.5) < 0.01
    t_center = out_ds["T2"].isel(Time=1).sel(latitude=33.5, longitude=-100.5, method="nearest")
    assert abs(float(t_center.values) - (2.0 * float(t_center.coords["latitude"].values) + 5.0)) < 0.3


def test_unstructured_1d_and_multitile_cubed_sphere_and_spectral(tmp_path: Path) -> None:
    """1D unstructured/reduced-Gaussian/HEALPix, 3D multi-tile grids regrid; spectral grids raise SpectralGridError."""
    n_pts = 2400
    golden = (1.0 + np.sqrt(5.0)) * 0.5
    idx = np.arange(n_pts, dtype=np.float64) + 0.5
    lat_1d = np.rad2deg(np.arcsin(1.0 - 2.0 * idx / n_pts))
    lon_1d = ((360.0 * idx / golden) % 360.0) - 180.0
    vals_1d = np.cos(np.deg2rad(lat_1d)).astype(np.float32)

    ds_1d = xr.Dataset(
        {"v": (("values",), vals_1d, {"GRIB_gridType": "healpix"})},
        coords={"latitude": (("values",), lat_1d), "longitude": (("values",), lon_1d)},
    )
    out_1d, regridded_1d = normalize_dataset_grid(ds_1d, max_dim=90, cache_dir=tmp_path)
    assert regridded_1d
    eq_pt = float(out_1d["v"].sel(latitude=0.0, longitude=0.0, method="nearest").values)
    pole_pt = float(out_1d["v"].sel(latitude=80.0, longitude=0.0, method="nearest").values)
    assert abs(eq_pt - 1.0) < 0.1
    assert abs(pole_pt - np.cos(np.deg2rad(80.0))) < 0.1

    t_lats = np.stack([
        np.broadcast_to(np.linspace(10.0, 30.0, 12)[:, None], (12, 12)),
        np.broadcast_to(np.linspace(10.0, 30.0, 12)[:, None], (12, 12)),
    ])
    t_lons = np.stack([
        np.broadcast_to(np.linspace(0.0, 20.0, 12)[None, :], (12, 12)),
        np.broadcast_to(np.linspace(20.0, 40.0, 12)[None, :], (12, 12)),
    ])
    ds_tiles = xr.Dataset(
        {"q": (("tile", "grid_yt", "grid_xt"), (t_lats + t_lons).astype(np.float32))},
        coords={
            "grid_latt": (("tile", "grid_yt", "grid_xt"), t_lats),
            "grid_lont": (("tile", "grid_yt", "grid_xt"), t_lons),
        },
    )
    out_tiles, regridded_tiles = normalize_dataset_grid(ds_tiles, max_dim=80, cache_dir=tmp_path)
    assert regridded_tiles
    pt_t = out_tiles["q"].sel(latitude=20.0, longitude=30.0, method="nearest")
    assert abs(float(pt_t.values) - (float(pt_t.coords["latitude"].values) + float(pt_t.coords["longitude"].values))) < 0.5

    ds_sh = xr.Dataset(
        {"vo": (("values",), np.zeros(100, dtype=np.float32), {"GRIB_gridType": "sh"})},
    )
    with pytest.raises(SpectralGridError):
        normalize_dataset_grid(ds_sh, cache_dir=tmp_path)


def test_regridding_stays_strictly_lazy_across_timesteps(tmp_path: Path) -> None:
    """Slicing a single timestep on a normalized dataset only reads that timestep from the source array."""
    ds = _make_hrrr_lambert_dataset(with_times=4)
    read_steps: list[object] = []

    class _SpyArray(xr.backends.BackendArray):
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype

        def _raw(self, key: tuple[int | slice, ...]) -> np.ndarray:
            read_steps.append(key[0])
            return np.asarray(self._arr[key])

        def __getitem__(self, key):
            return xr.core.indexing.explicit_indexing_adapter(
                key, self.shape, xr.core.indexing.IndexingSupport.BASIC, self._raw
            )

    raw_vals = np.asarray(ds["t2m"].values)
    spy_var = xr.Variable(
        ds["t2m"].dims,
        xr.core.indexing.LazilyIndexedArray(_SpyArray(raw_vals)),
        attrs=ds["t2m"].attrs,
    )
    lazy_ds = ds.copy()
    lazy_ds["t2m"] = spy_var

    norm_ds, was_regridded = normalize_dataset_grid(lazy_ds, max_dim=120, cache_dir=tmp_path)
    assert was_regridded
    assert read_steps == []

    _ = np.asarray(norm_ds["t2m"].isel(step=2).values)
    assert read_steps == [2]
