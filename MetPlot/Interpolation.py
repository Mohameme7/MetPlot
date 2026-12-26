from __future__ import annotations

from collections import OrderedDict, defaultdict
from pathlib import Path

import cfgrib
import numpy as np
import pandas as pd
import xarray as xr

# Target regular lon-lat grid definitions matching CDO ICON grid descriptions
ICON_GRIDS: dict[float, dict[str, float | int]] = {
    0.125: {"xsize": 2880, "ysize": 1441, "xfirst": -180.0, "xinc": 0.125, "yfirst": -90.0, "yinc": 0.125},
    0.25: {"xsize": 1440, "ysize": 721, "xfirst": -180.0, "xinc": 0.25, "yfirst": -90.0, "yinc": 0.25},
}
_ICON_KDTREE_CACHE_LIMIT = 4
_ICON_KDTREE_CACHE: OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_ICON_CACHE_DIR = Path.home() / ".metplot_cache" / "icon_grids"

_CATEGORICAL_VARS = frozenset({"ptype", "crain", "cfrzr", "cicep", "csnow", "ww", "wawa", "clct_mod"})
_ANGULAR_VARS = frozenset({"wdir", "dirpw", "mwd", "wind_dir", "dwi"})
_ACCUM_VARS = frozenset({"tp", "apcp", "acpcp", "ncpcp", "lsp", "cp", "ssr", "str", "ssrd", "strd"})


def _latlon_to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat_r = np.deg2rad(lat_deg.astype(np.float32, copy=False))
    lon_r = np.deg2rad(lon_deg.astype(np.float32, copy=False))
    cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def _is_unstructured_dataset(ds: xr.Dataset) -> str | None:
    """Return the 1D unstructured spatial dim name (e.g. 'values' or 'ncells') if present."""
    for cand in ("values", "ncells", "cell"):
        if cand in ds.dims and ds.sizes[cand] > 100:
            return cand
    return None


def _fetch_dwd_icon_global_latlon(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Download (once) and disk-cache DWD ICON Global CLAT/CLON cell coordinates."""
    import bz2
    import re
    import tempfile
    import httpx

    _ICON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = _ICON_CACHE_DIR / f"icon_global_{n_points}_latlon.npz"
    if cache_file.exists():
        npz = np.load(cache_file)
        return npz["lat"], npz["lon"]

    if n_points != 2949120:
        raise ValueError(
            f"Unstructured grid has {n_points} points with no embedded lat/lon coordinates "
            f"(only ICON Global R03B07 with 2,949,120 points can be auto-fetched from DWD)."
        )

    def _download_coord(var_name: str) -> np.ndarray:
        runs_url = f"https://opendata.dwd.de/weather/nwp/v1/m/icon/p/{var_name.upper()}/r/"
        resp = httpx.get(runs_url, follow_redirects=True, timeout=30)
        if resp.is_success:
            run_dirs = re.findall(
                r'href="(\d{4}-\d{2}-\d{2}T\d{2}(?:%3A|:)00/)"',
                resp.text,
            )
            for run_dir in reversed(run_dirs):
                file_url = f"{runs_url}{run_dir}s/PT000H00M.grib2"
                file_resp = httpx.get(file_url, follow_redirects=True, timeout=120)
                if not file_resp.is_success:
                    continue
                raw_grib = (
                    bz2.decompress(file_resp.content)
                    if file_resp.content.startswith(b"BZh")
                    else file_resp.content
                )
                with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tf:
                    tf.write(raw_grib)
                    tmp_path = tf.name
                try:
                    dsets = cfgrib.open_datasets(tmp_path, backend_kwargs={"indexpath": ""})
                    arr = np.asarray(next(iter(dsets[0].data_vars.values())).values, dtype=np.float32).ravel()
                    for d in dsets:
                        d.close()
                    return arr
                finally:
                    try:
                        Path(tmp_path).unlink(missing_ok=True)
                    except Exception:
                        pass
        raise RuntimeError(f"Could not download DWD ICON {var_name.upper()} grid coordinates.")

    lat = _download_coord("clat")
    lon = _download_coord("clon")
    np.savez_compressed(cache_file, lat=lat, lon=lon)
    return lat, lon


def regrid_unstructured_dataset(ds: xr.Dataset, resolution: float = 0.25) -> xr.Dataset:
    """Regrid an unstructured ICON icosahedral dataset onto a regular lon-lat grid (0.125° or 0.25°)."""
    spatial_dim = _is_unstructured_dataset(ds)
    if spatial_dim is None:
        return ds

    from scipy.spatial import cKDTree

    n_pts = int(ds.sizes[spatial_dim])
    has_embedded = (
        "latitude" in ds.coords
        and "longitude" in ds.coords
        and ds.coords["latitude"].dims == (spatial_dim,)
        and ds.coords["longitude"].dims == (spatial_dim,)
    )

    res_key = 0.125 if resolution <= 0.18 else 0.25
    grid = ICON_GRIDS[res_key]
    full_lons = grid["xfirst"] + np.arange(grid["xsize"], dtype=np.float64) * grid["xinc"]
    full_lats = grid["yfirst"] + np.arange(grid["ysize"], dtype=np.float64) * grid["yinc"]

    if has_embedded:
        src_lat = np.asarray(ds.coords["latitude"].values, dtype=np.float64)
        src_lon = np.asarray(ds.coords["longitude"].values, dtype=np.float64)
        src_lon_norm = ((src_lon + 180.0) % 360.0) - 180.0
        lat_min, lat_max = float(np.nanmin(src_lat)), float(np.nanmax(src_lat))
        lon_min, lon_max = float(np.nanmin(src_lon_norm)), float(np.nanmax(src_lon_norm))
        tgt_lats = full_lats[(full_lats >= lat_min - res_key) & (full_lats <= lat_max + res_key)] if (lat_max - lat_min) < 170.0 else full_lats
        tgt_lons = full_lons[(full_lons >= lon_min - res_key) & (full_lons <= lon_max + res_key)] if (lon_max - lon_min) < 350.0 else full_lons
        cache_key = (n_pts, round(float(src_lat[0]), 4), round(float(src_lat[-1]), 4), round(float(src_lon_norm[0]), 4), res_key, tgt_lats.size, tgt_lons.size)
        disk_idx_path = None
    else:
        tgt_lats = full_lats
        tgt_lons = full_lons
        cache_key = ("dwd_global", n_pts, res_key)
        _ICON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tag = "0p125" if res_key == 0.125 else "0p25"
        disk_idx_path = _ICON_CACHE_DIR / f"icon_idx_{n_pts}_{tag}.npy"

    if cache_key in _ICON_KDTREE_CACHE:
        _ICON_KDTREE_CACHE.move_to_end(cache_key)
        idx_map, tgt_lats, tgt_lons = _ICON_KDTREE_CACHE[cache_key]
    elif disk_idx_path is not None and disk_idx_path.exists():
        idx_map = np.load(disk_idx_path)
        _ICON_KDTREE_CACHE[cache_key] = (idx_map, tgt_lats, tgt_lons)
        while len(_ICON_KDTREE_CACHE) > _ICON_KDTREE_CACHE_LIMIT:
            _ICON_KDTREE_CACHE.popitem(last=False)
    else:
        if not has_embedded:
            src_lat, src_lon = _fetch_dwd_icon_global_latlon(n_pts)
            src_lon_norm = ((src_lon.astype(np.float64) + 180.0) % 360.0) - 180.0
        src_xyz = _latlon_to_xyz(src_lat, src_lon_norm)
        lon_2d, lat_2d = np.meshgrid(tgt_lons, tgt_lats)
        tgt_xyz = _latlon_to_xyz(lat_2d.ravel(), lon_2d.ravel())
        tree = cKDTree(src_xyz)
        _, idx = tree.query(tgt_xyz, workers=-1)
        idx_map = idx.astype(np.int32).reshape(tgt_lats.size, tgt_lons.size)
        if disk_idx_path is not None:
            np.save(disk_idx_path, idx_map)
        _ICON_KDTREE_CACHE[cache_key] = (idx_map, tgt_lats, tgt_lons)
        while len(_ICON_KDTREE_CACHE) > _ICON_KDTREE_CACHE_LIMIT:
            _ICON_KDTREE_CACHE.popitem(last=False)

    new_vars = {}
    for vname, da in ds.data_vars.items():
        if spatial_dim not in da.dims:
            new_vars[vname] = da
            continue
        other_dims = [d for d in da.dims if d != spatial_dim]
        da_ordered = da.transpose(*other_dims, spatial_dim)
        if other_dims and int(da_ordered.size) > 4_000_000:
            out_dtype = np.float32 if np.issubdtype(da_ordered.dtype, np.floating) else da_ordered.dtype
            outer_dim = other_dims[0]
            outer_n = int(da_ordered.sizes[outer_dim])
            inner_shape = tuple(int(da_ordered.sizes[d]) for d in other_dims[1:])
            regridded = np.empty((outer_n, *inner_shape, tgt_lats.size, tgt_lons.size), dtype=out_dtype)
            for i in range(outer_n):
                slab = np.asarray(da_ordered.isel({outer_dim: i}).values, dtype=out_dtype)
                regridded[i] = slab[..., idx_map]
        else:
            arr = np.asarray(da_ordered.values)
            regridded = arr[..., idx_map]
        new_vars[vname] = (tuple(other_dims) + ("latitude", "longitude"), regridded, dict(da.attrs))

    new_coords = {
        k: v for k, v in ds.coords.items()
        if spatial_dim not in v.dims and k not in ("latitude", "longitude")
    }
    new_coords["latitude"] = ("latitude", tgt_lats, {"units": "degrees_north", "standard_name": "latitude"})
    new_coords["longitude"] = ("longitude", tgt_lons, {"units": "degrees_east", "standard_name": "longitude"})
    return xr.Dataset(new_vars, coords=new_coords, attrs=dict(ds.attrs))


def _promote_to_valid_time(ds: xr.Dataset) -> xr.Dataset:
    """Ensure a dataset has a 1D `valid_time` dimension"""
    if "valid_time" in ds.dims:
        return ds

    if "step" in ds.dims:
        if "valid_time" in ds.coords and "step" in ds.coords["valid_time"].dims:
            return ds.swap_dims({"step": "valid_time"})
        if "time" in ds.coords:
            vt = ds.coords["time"] + ds.coords["step"]
            return ds.assign_coords(valid_time=vt).swap_dims({"step": "valid_time"})
        return ds

    # Scalar valid_time or scalar time + step (common when cfgrib splits mixed-interval precip)
    vt_val = None
    if "valid_time" in ds.coords and ds.coords["valid_time"].ndim == 0:
        vt_val = ds.coords["valid_time"].values
    elif "time" in ds.coords and ds.coords["time"].ndim == 0:
        if "step" in ds.coords and ds.coords["step"].ndim == 0:
            vt_val = ds.coords["time"].values + ds.coords["step"].values
        else:
            vt_val = ds.coords["time"].values

    if vt_val is not None:
        ds = ds.drop_vars(["valid_time", "step"], errors="ignore")
        return ds.expand_dims(valid_time=[vt_val])
    return ds


def consolidate_grib_datasets(datasets: list[xr.Dataset]) -> list[xr.Dataset]:
    """Re-combine datasets that cfgrib split due to mixed accumulation intervals (e.g., tp/apcp).

    When a GRIB2 file has mixed stepTypes or accumulation intervals (like 0h instant + 3h/6h accum),
    cfgrib.open_datasets splits the same variable into multiple datasets (some with no time dim).
    This groups matching (vars, level_type) datasets, promotes scalar times to `valid_time`,
    concatenates, sorts, and deduplicates timestamps so the time dimension is never lost.
    """
    if len(datasets) <= 1:
        return list(datasets)

    groups: dict[tuple[tuple[str, ...], str, str], list[xr.Dataset]] = defaultdict(list)
    order: list[tuple[tuple[str, ...], str, str]] = []

    for i, ds in enumerate(datasets):
        var_key = tuple(sorted(str(k) for k in ds.data_vars))
        lvl_type = GribInterpolator._level_name(ds, i)
        data_type = ""
        for v in ds.data_vars.values():
            dt = v.attrs.get("GRIB_dataType")
            if dt in ("cf", "pf"):
                data_type = str(dt)
                break
        gkey = (var_key, lvl_type, data_type)
        if gkey not in groups:
            order.append(gkey)
        groups[gkey].append(ds)

    consolidated: list[xr.Dataset] = []
    for gkey in order:
        parts = groups[gkey]
        if len(parts) == 1:
            consolidated.append(parts[0])
            continue

        promoted = [_promote_to_valid_time(p) for p in parts]
        with_vt = [p for p in promoted if "valid_time" in p.dims]
        if len(with_vt) != len(promoted):
            consolidated.extend(parts)
            continue

        # Drop scalar step/stepRange coords that clash across mixed intervals before concat
        cleaned = [p.drop_vars("step", errors="ignore") for p in with_vt]
        combined = xr.concat(cleaned, dim="valid_time", coords="minimal", compat="override")
        combined = combined.sortby("valid_time")
        _, unique_idx = np.unique(combined["valid_time"].values, return_index=True)
        combined = combined.isel(valid_time=np.sort(unique_idx))
        consolidated.append(combined)

    return consolidated


class GribInterpolator:
    """Fill missing forecast steps (default: hourly) by linear interpolation. Writes NetCDF."""

    def __init__(self, file_path: str | Path, freq: str = "1h", icon_res: float = 0.125):
        self.file_path = Path(file_path)
        self.freq = freq
        self.icon_res = icon_res
        self.datasets: list[xr.Dataset] = []

    def __enter__(self):
        from MetPlot.utils.grib64 import patch_cfgrib_64bit_offsets

        patch_cfgrib_64bit_offsets()
        # One dataset per incompatible group (surface / isobaric / heightAboveGround / ...)
        raw = cfgrib.open_datasets(
            str(self.file_path),
            backend_kwargs={"indexpath": ""},
        )
        from MetPlot.grids import normalize_dataset_grid

        regridded = []
        for ds in raw:
            if _is_unstructured_dataset(ds) is not None:
                regridded.append(regrid_unstructured_dataset(ds, resolution=self.icon_res))
            else:
                regridded.append(normalize_dataset_grid(ds)[0])
        self.datasets = consolidate_grib_datasets(regridded)
        return self

    def __exit__(self, *exc):
        for ds in self.datasets:
            try:
                ds.close()
            except Exception:
                pass
        self.datasets = []

    @staticmethod
    def _is_interpolatable(ds: xr.Dataset) -> bool:
        if "step" in ds.dims and ds.sizes["step"] > 1:
            return True
        if "valid_time" in ds.dims and ds.sizes["valid_time"] > 1:
            return True
        return False

    @staticmethod
    def _debucket_accumulated(da: xr.DataArray, time_dim: str) -> xr.DataArray:
        """Convert bucket-resetting accumulations along time_dim into monotonic cumulative totals."""
        vals = np.asarray(da.values, dtype=np.float64)
        axis = da.dims.index(time_dim)
        if vals.shape[axis] < 2:
            return da
        moved = np.moveaxis(vals, axis, 0)
        diffs = np.diff(moved, axis=0)
        if not np.any(np.isfinite(diffs) & (diffs < -1e-4)):
            return da
        cum = np.empty_like(moved)
        cum[0] = np.where(np.isfinite(moved[0]), np.maximum(moved[0], 0.0), moved[0])
        for i in range(1, moved.shape[0]):
            cur = moved[i]
            prev = moved[i - 1]
            delta = cur - prev
            reset = np.isfinite(delta) & (delta < -1e-4)
            inc = np.where(reset, np.maximum(cur, 0.0), np.maximum(delta, 0.0))
            cum[i] = np.where(np.isfinite(cur), cum[i - 1] + inc, np.nan)
        out = np.moveaxis(cum, 0, axis)
        return xr.DataArray(out, dims=da.dims, coords=da.coords, attrs=dict(da.attrs), name=da.name)

    def _interp_variable(self, vname: str, da: xr.DataArray, time_dim: str, target_coords: Any) -> xr.DataArray:
        """Interpolate a single DataArray using step-type-aware semantics (accum, categorical, angular, linear)."""
        vlow = str(vname).lower()
        step_type = str(da.attrs.get("GRIB_stepType", "")).strip().lower()
        units = str(da.attrs.get("units", "")).strip().lower()

        if vlow in _CATEGORICAL_VARS or np.issubdtype(da.dtype, np.integer):
            out = da.interp({time_dim: target_coords}, method="nearest")
            return out.astype(da.dtype) if np.issubdtype(da.dtype, np.integer) else out

        if vlow in _ANGULAR_VARS and units in ("", "degree", "degrees", "deg", "degree true"):
            rad = np.deg2rad(da.astype(np.float64))
            sin_i = np.sin(rad).interp({time_dim: target_coords}, method="linear")
            cos_i = np.cos(rad).interp({time_dim: target_coords}, method="linear")
            ang = (np.rad2deg(np.arctan2(sin_i, cos_i)) + 360.0) % 360.0
            ang.attrs = dict(da.attrs)
            return ang.astype(np.float32)

        if step_type == "accum" or vlow in _ACCUM_VARS:
            mono = self._debucket_accumulated(da, time_dim)
            out = mono.interp({time_dim: target_coords}, method="linear")
            out = xr.where(out < 0.0, 0.0, out)
            out.attrs = dict(da.attrs)
            return out.astype(np.float32)

        out = da.interp({time_dim: target_coords}, method="linear")
        if np.issubdtype(out.dtype, np.floating):
            out = out.astype(np.float32)
        return out

    def _interpolate(self, ds: xr.Dataset) -> xr.Dataset:
        if not self._is_interpolatable(ds):
            return ds
        if "step" in ds.dims:
            new_steps = pd.timedelta_range(ds.step.min().values, ds.step.max().values, freq=self.freq)
            ds = ds.drop_vars("valid_time", errors="ignore")
            interp_vars = {
                v: self._interp_variable(str(v), ds[v], "step", new_steps)
                for v in ds.data_vars
            }
            out_ds = xr.Dataset(interp_vars, attrs=dict(ds.attrs))
            for cname, cval in ds.coords.items():
                if cname not in out_ds.coords and "step" not in cval.dims:
                    out_ds = out_ds.assign_coords({cname: cval})
            out_ds = out_ds.assign_coords(valid_time=out_ds.time + out_ds.step)
            return out_ds.swap_dims({"step": "valid_time"})

        new_times = pd.date_range(ds.valid_time.min().values, ds.valid_time.max().values, freq=self.freq)
        interp_vars = {
            v: self._interp_variable(str(v), ds[v], "valid_time", new_times)
            for v in ds.data_vars
        }
        out_ds = xr.Dataset(interp_vars, attrs=dict(ds.attrs))
        for cname, cval in ds.coords.items():
            if cname not in out_ds.coords and "valid_time" not in cval.dims:
                out_ds = out_ds.assign_coords({cname: cval})
        return out_ds

    def run(self) -> list[xr.Dataset]:
        consolidated = consolidate_grib_datasets(self.datasets)
        return [self._interpolate(ds) for ds in consolidated]

    def to_netcdf(self, output_file: str | Path, grouped: bool = False) -> Path:
        """
        grouped=False: merge everything into one flat file (may fail if coords clash).
        grouped=True : one NetCDF group per level type (always safe).
        """
        output_file = Path(output_file)
        results = self.run()

        if grouped:
            for i, ds in enumerate(results):
                level_type = self._level_name(ds, i)
                ds.to_netcdf(output_file, mode="w" if i == 0 else "a", group=level_type)
        else:
            merged = xr.merge(results, compat="override", join="outer")
            merged.to_netcdf(output_file)
        return output_file

    @staticmethod
    def _level_name(ds: xr.Dataset, fallback: int) -> str:
        for v in ds.data_vars.values():
            t = v.attrs.get("GRIB_typeOfLevel")
            if t:
                return t
        return f"group_{fallback}"


def regrid_to_netcdf(
    src_path: str | Path,
    dst_nc: str | Path,
    resolution: float = 0.125,
    interp_freq: str | None = None,
    grouped: bool = False,
) -> Path:
    """Regrid an unstructured ICON GRIB/NetCDF file to a regular lon-lat NetCDF (and optionally time-interpolate)."""
    src = Path(src_path)
    dst = Path(dst_nc)
    ext = src.suffix.lower()

    if ext in (".grib", ".grib2", ".grb", ".grb2"):
        from MetPlot.utils.grib64 import patch_cfgrib_64bit_offsets

        patch_cfgrib_64bit_offsets()
        raw = cfgrib.open_datasets(str(src), backend_kwargs={"indexpath": ""})
    else:
        raw = [xr.open_dataset(str(src))]

    try:
        from MetPlot.grids import normalize_dataset_grid

        regridded = []
        for ds in raw:
            if _is_unstructured_dataset(ds) is not None:
                regridded.append(regrid_unstructured_dataset(ds, resolution=resolution))
            else:
                regridded.append(normalize_dataset_grid(ds)[0])
        datasets = consolidate_grib_datasets(regridded)
        if interp_freq:
            gi = GribInterpolator(src, freq=interp_freq, icon_res=resolution)
            gi.datasets = datasets
            datasets = gi.run()

        if grouped:
            for i, ds in enumerate(datasets):
                level_type = GribInterpolator._level_name(ds, i)
                ds.to_netcdf(dst, mode="w" if i == 0 else "a", group=level_type)
        else:
            try:
                merged = xr.merge(datasets, compat="override", join="outer")
                merged.to_netcdf(dst)
            except Exception:
                for i, ds in enumerate(datasets):
                    level_type = GribInterpolator._level_name(ds, i)
                    ds.to_netcdf(dst, mode="w" if i == 0 else "a", group=level_type)
    finally:
        for ds in raw:
            try:
                ds.close()
            except Exception:
                pass
    return dst
