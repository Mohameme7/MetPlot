"""Universal lazy spatial grid normalization and regridding for non-regular NWP/satellite datasets."""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from xarray.core import indexing

try:
    import pyproj
except ImportError:
    pyproj = None

logger = logging.getLogger(__name__)

GRID_CACHE_DIR = Path.home() / ".metplot_cache" / "grids"
DEFAULT_MAX_DIM = 2048
_MEMORY_CACHE_LIMIT = 16
_MEMORY_CACHE: OrderedDict[str, _BaseRegridder] = OrderedDict()
_MEMORY_CACHE_LOCK = threading.Lock()

_REGULAR_GRIB_TYPES = frozenset({"", "regular_ll"})
_NON_REGULAR_GRIB_TYPES = frozenset({
    "lambert",
    "lambert_az_eq_area",
    "polar_stereographic",
    "rotated_ll",
    "rotated_gg",
    "mercator",
    "space_view",
    "albers",
    "transverse_mercator",
    "regular_gg",
    "reduced_gg",
    "reduced_ll",
    "healpix",
    "unstructured_grid",
    "lambert_lam",
})
_LAT_COORD_NAMES = (
    "latitude",
    "lat",
    "xlat",
    "xlat_m",
    "xlat_u",
    "xlat_v",
    "nav_lat",
    "gclat",
    "lat2d",
    "tlat",
    "ulat",
    "geolat",
    "grid_latt",
    "clat",
    "latcell",
    "y_lat",
)
_LON_COORD_NAMES = (
    "longitude",
    "lon",
    "xlong",
    "xlong_m",
    "xlong_u",
    "xlong_v",
    "nav_lon",
    "gclon",
    "lon2d",
    "tlon",
    "ulon",
    "geolon",
    "grid_lont",
    "clon",
    "loncell",
    "x_lon",
)
_UNSTRUCTURED_DIM_NAMES = frozenset({"values", "ncells", "cell", "rgrid", "npts", "node", "ncol", "grid_size"})
_WIND_PAIR_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("u", "v"),
    ("u10", "v10"),
    ("u80", "v80"),
    ("u100", "v100"),
    ("u200", "v200"),
    ("ustm", "vstm"),
    ("vucsh", "vvcsh"),
    ("ugrd", "vgrd"),
    ("u_10m", "v_10m"),
    ("U", "V"),
    ("U10", "V10"),
    ("UGRD", "VGRD"),
)


class SpectralGridError(ValueError):
    """Raised when a dataset contains spectral/spherical harmonic fields rather than spatial grids."""


def _latlon_to_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Convert geographic degrees into 3D Cartesian coordinates on the unit sphere."""
    lat_r = np.deg2rad(np.asarray(lat_deg, dtype=np.float32))
    lon_r = np.deg2rad(np.asarray(lon_deg, dtype=np.float32))
    cos_lat = np.cos(lat_r)
    return np.column_stack((cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)))


def _wrap_lon_diff(diff_deg: np.ndarray) -> np.ndarray:
    """Wrap angular longitude differences into [-180, 180] degrees."""
    return ((diff_deg + 180.0) % 360.0) - 180.0


def _coord_to_degrees(coord: xr.DataArray) -> np.ndarray:
    """Read a coordinate DataArray as float64 degrees, converting radians when indicated."""
    vals = np.asarray(coord.values, dtype=np.float64)
    units = str(coord.attrs.get("units", "")).strip().lower()
    if units in ("rad", "radian", "radians") or units.startswith("radian"):
        vals = np.rad2deg(vals)
    return vals


def _is_geographic_1d_axis(coord: xr.DataArray, is_lat: bool) -> bool:
    """Return True when a 1D coordinate array represents geographic degrees rather than projection meters/radians."""
    if coord.ndim != 1 or coord.size < 2:
        return False
    if not np.issubdtype(coord.dtype, np.number):
        return False
    units = str(coord.attrs.get("units", "")).strip().lower()
    if units in ("m", "meter", "meters", "metre", "metres", "km", "kilometer", "kilometers", "rad", "radian", "radians"):
        return False
    vals = np.asarray(coord.values, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size < 2:
        return False
    vmin, vmax = float(np.min(finite)), float(np.max(finite))
    if is_lat:
        return vmin >= -90.5 and vmax <= 90.5
    return vmin >= -360.5 and vmax <= 360.5


def _is_uniform_lat_axis(lats: np.ndarray) -> bool:
    """Return True if a 1D latitude axis has uniform spacing within tolerance (distinguishing Gaussian grids)."""
    if lats.size < 4:
        return True
    ordered = np.sort(np.asarray(lats, dtype=np.float64))
    diffs = np.diff(ordered)
    pos = diffs[diffs > 1e-9]
    if pos.size == 0:
        return True
    med_step = float(np.median(pos))
    ideal = np.linspace(ordered[0], ordered[-1], ordered.size)
    max_dev = float(np.max(np.abs(ordered - ideal)))
    return max_dev <= max(1e-3, 0.20 * med_step)


def _is_uniform_lon_axis(lons: np.ndarray) -> bool:
    """Return True if a 1D longitude axis is uniformly spaced after unwrapping across its largest circular gap."""
    if lons.size < 4:
        return True
    arr = np.asarray(lons, dtype=np.float64)
    lons_mod = np.mod(arr, 360.0)
    sorted_mod = np.sort(lons_mod)
    gaps = np.empty(sorted_mod.size, dtype=np.float64)
    gaps[:-1] = np.diff(sorted_mod)
    gaps[-1] = (sorted_mod[0] + 360.0) - sorted_mod[-1]
    pos_gaps = gaps[gaps > 1e-9]
    if pos_gaps.size == 0:
        return True
    med_step = float(np.median(pos_gaps))
    max_idx = int(np.argmax(gaps))
    max_gap = float(gaps[max_idx])
    is_global = (360.0 - max_gap) >= 359.0 or max_gap <= max(1.0, 2.5 * med_step)
    if is_global:
        unwrapped = sorted_mod
    else:
        cut = (float(sorted_mod[max_idx]) + 0.5 * max_gap) % 360.0
        unwrapped = np.sort(cut + np.mod(arr - cut, 360.0))
    ideal = np.linspace(unwrapped[0], unwrapped[-1], unwrapped.size)
    max_dev = float(np.max(np.abs(unwrapped - ideal)))
    return max_dev <= max(1e-3, 0.20 * med_step)


def _compute_antimeridian_safe_bounds(
    src_lat: np.ndarray,
    src_lon: np.ndarray,
) -> tuple[float, float, float, float, bool]:
    """Compute (lat_min, lat_max, lon_min, lon_max, is_global) without false 360-degree wrap across +-180."""
    arr_lat = np.asarray(src_lat, dtype=np.float64)
    arr_lon = np.asarray(src_lon, dtype=np.float64)
    if arr_lat.shape != arr_lon.shape:
        arr_lat, arr_lon = np.broadcast_arrays(arr_lat, arr_lon)
    flat_lat = arr_lat.ravel()
    flat_lon = arr_lon.ravel()
    mask = np.isfinite(flat_lat) & np.isfinite(flat_lon) & (np.abs(flat_lat) <= 90.001)
    if not np.any(mask):
        raise ValueError("Grid contains no finite geographic coordinates.")

    lats = np.clip(flat_lat[mask], -90.0, 90.0)
    lons_mod = np.mod(flat_lon[mask], 360.0)
    lat_min = float(np.min(lats))
    lat_max = float(np.max(lats))

    bins = np.zeros(360, dtype=np.bool_)
    bin_idx = np.clip(np.floor(lons_mod).astype(np.int32), 0, 359)
    bins[bin_idx] = True

    empty = ~bins
    if not np.any(empty):
        return lat_min, lat_max, -180.0, 180.0, True

    doubled = np.concatenate([empty, empty])
    best_len = 0
    best_start = 0
    cur_len = 0
    cur_start = 0
    for i, is_empty in enumerate(doubled):
        if is_empty:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len and cur_start < 360:
                best_len = min(cur_len, 360)
                best_start = cur_start
        else:
            cur_len = 0

    if best_len <= 2:
        return lat_min, lat_max, -180.0, 180.0, True

    cut = (best_start + 0.5 * best_len) % 360.0
    unwrapped = cut + np.mod(lons_mod - cut, 360.0)
    lon_min = float(np.min(unwrapped))
    lon_max = float(np.max(unwrapped))

    if lon_min >= 180.0 - 1e-6 or (lon_max > 180.0 + 1e-6 and (lon_min - 360.0) >= -180.0 - 1e-6):
        lon_min -= 360.0
        lon_max -= 360.0

    if (lon_max - lon_min) >= 358.0:
        return lat_min, lat_max, -180.0, 180.0, True
    return lat_min, lat_max, lon_min, lon_max, False


def _build_target_axes(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    is_global: bool,
    step_deg: float,
    max_dim: int = DEFAULT_MAX_DIM,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Construct uniform North-to-South latitude and West-to-East longitude axes capped at max_dim."""
    step = max(1e-4, float(step_deg))
    lat_span = max(step, lat_max - lat_min)
    lon_span = 360.0 if is_global else max(step, lon_max - lon_min)

    cap = max(16, int(max_dim))
    min_step = max(lat_span / max(1, cap - 1), lon_span / max(1, cap - 1))
    eff_step = max(step, min_step)

    n_lat = max(2, min(cap, int(round(lat_span / eff_step)) + 1))
    tgt_lats = np.linspace(lat_max, lat_min, n_lat, dtype=np.float64)

    if is_global:
        n_lon = max(4, min(cap, int(round(360.0 / eff_step))))
        lon_step = 360.0 / n_lon
        tgt_lons = -180.0 + np.arange(n_lon, dtype=np.float64) * lon_step
        eff_step = max(eff_step, lon_step)
    else:
        n_lon = max(2, min(cap, int(round(lon_span / eff_step)) + 1))
        tgt_lons = np.linspace(lon_min, lon_max, n_lon, dtype=np.float64)

    return np.ascontiguousarray(tgt_lats, dtype=np.float64), np.ascontiguousarray(tgt_lons, dtype=np.float64), eff_step


def _estimate_spacing_2d(
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
    row_stride: int = 1,
    col_stride: int = 1,
) -> float:
    """Estimate native angular grid spacing in degrees from a 2D coordinate mesh."""
    h, w = lat_2d.shape
    sr = max(1, h // 96)
    sc = max(1, w // 96)
    sub_lat = np.asarray(lat_2d[::sr, ::sc], dtype=np.float64)
    sub_lon = np.asarray(lon_2d[::sr, ::sc], dtype=np.float64)
    eff_sr = sr * max(1, int(row_stride))
    eff_sc = sc * max(1, int(col_stride))

    steps: list[float] = []
    with np.errstate(invalid="ignore"):
        sub_lat = np.where(np.isfinite(sub_lat), sub_lat, np.nan)
        sub_lon = np.where(np.isfinite(sub_lon), sub_lon, np.nan)
        if sub_lat.shape[0] > 1:
            dlat_y = np.diff(sub_lat, axis=0) / eff_sr
            dlon_y = _wrap_lon_diff(np.diff(sub_lon, axis=0)) / eff_sr
            cos_y = np.cos(np.deg2rad(0.5 * (sub_lat[:-1, :] + sub_lat[1:, :])))
            dist_y = np.hypot(dlat_y, dlon_y * np.maximum(cos_y, 0.1))
            valid_y = dist_y[np.isfinite(dist_y) & (dist_y > 1e-6)]
            if valid_y.size > 0:
                steps.append(float(np.median(valid_y)))

        if sub_lat.shape[1] > 1:
            dlat_x = np.diff(sub_lat, axis=1) / eff_sc
            dlon_x = _wrap_lon_diff(np.diff(sub_lon, axis=1)) / eff_sc
            cos_x = np.cos(np.deg2rad(0.5 * (sub_lat[:, :-1] + sub_lat[:, 1:])))
            dist_x = np.hypot(dlat_x, dlon_x * np.maximum(cos_x, 0.1))
            valid_x = dist_x[np.isfinite(dist_x) & (dist_x > 1e-6)]
            if valid_x.size > 0:
                steps.append(float(np.median(valid_x)))

    if not steps:
        return 0.25
    return max(0.005, min(steps))


def _estimate_spacing_point_cloud(src_xyz: np.ndarray, tree: cKDTree | None = None) -> float:
    """Estimate native point-cloud spacing in degrees via median nearest-neighbor chord distance."""
    n_pts = int(src_xyz.shape[0])
    if n_pts < 2:
        return 0.25
    sample_n = min(n_pts, 1024)
    idx = np.linspace(0, n_pts - 1, sample_n, dtype=np.int64)
    active_tree = tree if tree is not None else cKDTree(src_xyz)
    dists, _ = active_tree.query(src_xyz[idx], k=2)
    nn_chord = dists[:, 1]
    valid = nn_chord[np.isfinite(nn_chord) & (nn_chord > 1e-7)]
    if valid.size == 0:
        return 0.25
    med_chord = float(np.median(valid))
    angle_rad = 2.0 * math.asin(min(1.0, 0.5 * med_chord))
    return max(0.005, math.degrees(angle_rad))


def _compute_wind_rotation_basis(
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute local Earth-relative (East, North) unit vectors along a 2D grid's +x and +y axes."""
    lat = np.asarray(lat_2d, dtype=np.float64)
    lon = np.asarray(lon_2d, dtype=np.float64)
    ny, nx = lat.shape

    dlat_x = np.empty_like(lat)
    dlon_x = np.empty_like(lon)
    if nx >= 3:
        dlat_x[:, 1:-1] = 0.5 * (lat[:, 2:] - lat[:, :-2])
        dlon_x[:, 1:-1] = 0.5 * _wrap_lon_diff(lon[:, 2:] - lon[:, :-2])
    if nx >= 2:
        dlat_x[:, 0] = lat[:, 1] - lat[:, 0]
        dlon_x[:, 0] = _wrap_lon_diff(lon[:, 1] - lon[:, 0])
        dlat_x[:, -1] = lat[:, -1] - lat[:, -2]
        dlon_x[:, -1] = _wrap_lon_diff(lon[:, -1] - lon[:, -2])
    else:
        dlat_x.fill(0.0)
        dlon_x.fill(1.0)

    dlat_y = np.empty_like(lat)
    dlon_y = np.empty_like(lon)
    if ny >= 3:
        dlat_y[1:-1, :] = 0.5 * (lat[2:, :] - lat[:-2, :])
        dlon_y[1:-1, :] = 0.5 * _wrap_lon_diff(lon[2:, :] - lon[:-2, :])
    if ny >= 2:
        dlat_y[0, :] = lat[1, :] - lat[0, :]
        dlon_y[0, :] = _wrap_lon_diff(lon[1, :] - lon[0, :])
        dlat_y[-1, :] = lat[-1, :] - lat[-2, :]
        dlon_y[-1, :] = _wrap_lon_diff(lon[-1, :] - lon[-2, :])
    else:
        dlat_y.fill(1.0)
        dlon_y.fill(0.0)

    cos_lat = np.maximum(np.cos(np.deg2rad(lat)), 1e-4)
    dx_e = cos_lat * dlon_x
    dx_n = dlat_x
    norm_x = np.hypot(dx_e, dx_n)
    safe_x = np.where(norm_x > 1e-12, norm_x, 1.0)
    ex_e = np.where(norm_x > 1e-12, dx_e / safe_x, 1.0)
    ex_n = np.where(norm_x > 1e-12, dx_n / safe_x, 0.0)

    dy_e = cos_lat * dlon_y
    dy_n = dlat_y
    norm_y = np.hypot(dy_e, dy_n)
    safe_y = np.where(norm_y > 1e-12, norm_y, 1.0)
    ey_e = np.where(norm_y > 1e-12, dy_e / safe_y, -ex_n)
    ey_n = np.where(norm_y > 1e-12, dy_n / safe_y, ex_e)

    det = ex_e * ey_n - ex_n * ey_e
    flip_y = det < 0.0
    ey_e = np.where(flip_y, -ey_e, ey_e)
    ey_n = np.where(flip_y, -ey_n, ey_n)

    return (
        ex_e.astype(np.float32),
        ex_n.astype(np.float32),
        ey_e.astype(np.float32),
        ey_n.astype(np.float32),
    )


def _is_geostationary_visible(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    lon0_deg: float,
    sat_h: float,
    a: float,
    b: float,
) -> np.ndarray:
    """Return a boolean mask of Earth locations visible on the near hemisphere of a geostationary satellite."""
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)
    lon0_r = math.radians(lon0_deg)
    ecc2 = 1.0 - (b * b) / (a * a)
    phi_c = np.arctan((1.0 - ecc2) * np.tan(lat_r))
    rc = b / np.sqrt(np.maximum(1.0 - ecc2 * np.cos(phi_c) ** 2, 1e-12))
    h_total = a + sat_h
    sx = h_total - rc * np.cos(phi_c) * np.cos(lon_r - lon0_r)
    sy = -rc * np.cos(phi_c) * np.sin(lon_r - lon0_r)
    sz = rc * np.sin(phi_c)
    return (h_total * (h_total - sx)) >= (sy * sy + (a * a / (b * b)) * sz * sz)


class _BaseRegridder:
    """Common interface for cached spatial regridders mapping arbitrary grids to uniform 1D lat/lon."""

    tgt_lats: np.ndarray
    tgt_lons: np.ndarray
    grid_kind: str

    def apply(
        self,
        raw: np.ndarray,
        lat_key: int | slice,
        lon_key: int | slice,
        is_discrete: bool = False,
        has_channel: bool = False,
    ) -> np.ndarray:
        """Remap raw source data into the requested target (lat_key, lon_key) slice."""
        raise NotImplementedError


def _bilinear_sample_2d(
    plane: np.ndarray,
    iy: np.ndarray,
    ix: np.ndarray,
    mask: np.ndarray,
    is_discrete: bool,
) -> np.ndarray:
    """Sample a 2D source plane at fractional (iy, ix) coordinates with NaN-aware bilinear weighting."""
    out_shape = iy.shape
    iy_flat = np.asarray(iy, dtype=np.float64).ravel()
    ix_flat = np.asarray(ix, dtype=np.float64).ravel()
    m_flat = np.asarray(mask, dtype=np.bool_).ravel()

    if is_discrete or not np.issubdtype(plane.dtype, np.floating):
        h, w = plane.shape
        ri = np.clip(np.rint(iy_flat).astype(np.intp), 0, h - 1)
        ci = np.clip(np.rint(ix_flat).astype(np.intp), 0, w - 1)
        out = plane[ri, ci]
        if not np.all(m_flat):
            fill_val = np.nan if np.issubdtype(plane.dtype, np.floating) else 0
            out = np.where(m_flat, out, fill_val).astype(plane.dtype, copy=False)
        return out.reshape(out_shape)

    arr = np.asarray(plane, dtype=np.float32)
    iy_safe = np.where(m_flat, iy_flat, -10.0)
    ix_safe = np.where(m_flat, ix_flat, -10.0)
    finite_src = np.isfinite(arr)
    if np.all(finite_src):
        sampled = map_coordinates(arr, [iy_safe, ix_safe], order=1, mode="constant", cval=np.nan)
        out = np.where(m_flat, sampled, np.nan).astype(np.float32, copy=False)
        return out.reshape(out_shape)

    filled = np.where(finite_src, arr, 0.0)
    sampled = map_coordinates(filled, [iy_safe, ix_safe], order=1, mode="constant", cval=0.0)
    weights = map_coordinates(finite_src.astype(np.float32), [iy_safe, ix_safe], order=1, mode="constant", cval=0.0)
    valid = m_flat & (weights > 0.25)
    out = np.where(valid, sampled / np.maximum(weights, 1e-6), np.nan).astype(np.float32, copy=False)
    return out.reshape(out_shape)


class Rectilinear1DRegridder(_BaseRegridder):
    """Fast 1D separable regridder for non-uniform rectilinear grids such as Regular Gaussian grids."""

    def __init__(
        self,
        src_lats: np.ndarray,
        src_lons: np.ndarray,
        tgt_lats: np.ndarray,
        tgt_lons: np.ndarray,
        grid_kind: str = "non_uniform_rectilinear",
    ) -> None:
        self.tgt_lats = np.ascontiguousarray(tgt_lats, dtype=np.float64)
        self.tgt_lons = np.ascontiguousarray(tgt_lons, dtype=np.float64)
        self.grid_kind = grid_kind

        lat_order = np.argsort(src_lats)
        lat_sorted = src_lats[lat_order]
        iy_sorted = np.interp(self.tgt_lats, lat_sorted, np.arange(lat_sorted.size, dtype=np.float64))
        self._lat_order = lat_order.astype(np.intp)
        self._iy_1d = iy_sorted.astype(np.float32)
        self._lat_valid = (self.tgt_lats >= lat_sorted[0] - 1e-5) & (self.tgt_lats <= lat_sorted[-1] + 1e-5)

        lon_mid = 0.5 * (float(self.tgt_lons[0]) + float(self.tgt_lons[-1]))
        lon_ref = lon_mid + _wrap_lon_diff(np.asarray(src_lons, dtype=np.float64) - lon_mid)
        lon_order = np.argsort(lon_ref)
        lon_sorted = lon_ref[lon_order]
        ix_sorted = np.interp(self.tgt_lons, lon_sorted, np.arange(lon_sorted.size, dtype=np.float64))
        self._lon_order = lon_order.astype(np.intp)
        self._ix_1d = ix_sorted.astype(np.float32)
        self._lon_valid = (self.tgt_lons >= lon_sorted[0] - 1e-5) & (self.tgt_lons <= lon_sorted[-1] + 1e-5)

        self._iy_grid = np.broadcast_to(self._iy_1d[:, None], (self.tgt_lats.size, self.tgt_lons.size))
        self._ix_grid = np.broadcast_to(self._ix_1d[None, :], (self.tgt_lats.size, self.tgt_lons.size))
        self._mask_grid = np.outer(self._lat_valid, self._lon_valid)

    def apply(
        self,
        raw: np.ndarray,
        lat_key: int | slice,
        lon_key: int | slice,
        is_discrete: bool = False,
        has_channel: bool = False,
    ) -> np.ndarray:
        """Remap (..., src_lat, src_lon[, ch]) data onto the requested uniform target slice."""
        sub_iy = np.asarray(self._iy_grid[lat_key, lon_key])
        sub_ix = np.asarray(self._ix_grid[lat_key, lon_key])
        sub_mask = np.asarray(self._mask_grid[lat_key, lon_key])

        if has_channel:
            n_ch = raw.shape[-1]
            lead_shape = raw.shape[:-3]
            flat_lead = raw.reshape((-1, raw.shape[-3], raw.shape[-2], n_ch))
            out_dtype = raw.dtype if (is_discrete or not np.issubdtype(raw.dtype, np.floating)) else np.float32
            out = np.empty((flat_lead.shape[0], *sub_iy.shape, n_ch), dtype=out_dtype)
            for b in range(flat_lead.shape[0]):
                for ch in range(n_ch):
                    plane = flat_lead[b, :, :, ch][self._lat_order, :][:, self._lon_order]
                    out[b, ..., ch] = _bilinear_sample_2d(plane, sub_iy, sub_ix, sub_mask, is_discrete)
            return out.reshape((*lead_shape, *sub_iy.shape, n_ch))

        lead_shape = raw.shape[:-2]
        flat_lead = raw.reshape((-1, raw.shape[-2], raw.shape[-1]))
        out_dtype = raw.dtype if (is_discrete or not np.issubdtype(raw.dtype, np.floating)) else np.float32
        out = np.empty((flat_lead.shape[0], *sub_iy.shape), dtype=out_dtype)
        for b in range(flat_lead.shape[0]):
            plane = flat_lead[b][self._lat_order, :][:, self._lon_order]
            out[b] = _bilinear_sample_2d(plane, sub_iy, sub_ix, sub_mask, is_discrete)
        return out.reshape((*lead_shape, *sub_iy.shape))


class PyProjBilinearRegridder(_BaseRegridder):
    """Exact analytic CRS regridder using pyproj inverse lookup and NaN-aware bilinear interpolation."""

    def __init__(
        self,
        iy: np.ndarray,
        ix: np.ndarray,
        in_bounds: np.ndarray,
        tgt_lats: np.ndarray,
        tgt_lons: np.ndarray,
        grid_kind: str,
    ) -> None:
        self._iy = np.ascontiguousarray(iy, dtype=np.float32)
        self._ix = np.ascontiguousarray(ix, dtype=np.float32)
        self._in_bounds = np.ascontiguousarray(in_bounds, dtype=np.bool_)
        self.tgt_lats = np.ascontiguousarray(tgt_lats, dtype=np.float64)
        self.tgt_lons = np.ascontiguousarray(tgt_lons, dtype=np.float64)
        self.grid_kind = grid_kind

    def apply(
        self,
        raw: np.ndarray,
        lat_key: int | slice,
        lon_key: int | slice,
        is_discrete: bool = False,
        has_channel: bool = False,
    ) -> np.ndarray:
        """Remap (..., ny, nx[, ch]) projected grid slices to uniform lat/lon."""
        sub_iy = np.asarray(self._iy[lat_key, lon_key])
        sub_ix = np.asarray(self._ix[lat_key, lon_key])
        sub_mask = np.asarray(self._in_bounds[lat_key, lon_key])

        if has_channel:
            n_ch = raw.shape[-1]
            lead_shape = raw.shape[:-3]
            flat_lead = raw.reshape((-1, raw.shape[-3], raw.shape[-2], n_ch))
            out_dtype = raw.dtype if (is_discrete or not np.issubdtype(raw.dtype, np.floating)) else np.float32
            out = np.empty((flat_lead.shape[0], *sub_iy.shape, n_ch), dtype=out_dtype)
            for b in range(flat_lead.shape[0]):
                for ch in range(n_ch):
                    out[b, ..., ch] = _bilinear_sample_2d(
                        flat_lead[b, :, :, ch], sub_iy, sub_ix, sub_mask, is_discrete
                    )
            return out.reshape((*lead_shape, *sub_iy.shape, n_ch))

        lead_shape = raw.shape[:-2]
        flat_lead = raw.reshape((-1, raw.shape[-2], raw.shape[-1]))
        out_dtype = raw.dtype if (is_discrete or not np.issubdtype(raw.dtype, np.floating)) else np.float32
        out = np.empty((flat_lead.shape[0], *sub_iy.shape), dtype=out_dtype)
        for b in range(flat_lead.shape[0]):
            out[b] = _bilinear_sample_2d(flat_lead[b], sub_iy, sub_ix, sub_mask, is_discrete)
        return out.reshape((*lead_shape, *sub_iy.shape))


class SphericalTreeRegridder(_BaseRegridder):
    """Universal 3D unit-sphere cKDTree regridder supporting arbitrary 1D/2D/3D spatial grids."""

    def __init__(
        self,
        idx_map: np.ndarray,
        weights: np.ndarray | None,
        valid_mask: np.ndarray,
        tgt_lats: np.ndarray,
        tgt_lons: np.ndarray,
        grid_kind: str,
        n_spatial_dims: int,
    ) -> None:
        self._idx_map = np.ascontiguousarray(idx_map, dtype=np.int32)
        self._weights = None if weights is None else np.ascontiguousarray(weights, dtype=np.float32)
        self._valid_mask = np.ascontiguousarray(valid_mask, dtype=np.bool_)
        self.tgt_lats = np.ascontiguousarray(tgt_lats, dtype=np.float64)
        self.tgt_lons = np.ascontiguousarray(tgt_lons, dtype=np.float64)
        self.grid_kind = grid_kind
        self.n_spatial_dims = int(n_spatial_dims)

    def _apply_plane(
        self,
        flat_src: np.ndarray,
        sub_idx: np.ndarray,
        sub_w: np.ndarray | None,
        sub_mask: np.ndarray,
        is_discrete: bool,
    ) -> np.ndarray:
        """Gather nearest or IDW-weighted target pixels from a 1D flattened spatial plane."""
        if sub_w is None or is_discrete or not np.issubdtype(flat_src.dtype, np.floating):
            nn_idx = sub_idx[..., 0] if sub_idx.ndim > sub_mask.ndim else sub_idx
            safe_idx = np.where(sub_mask, nn_idx, 0)
            gathered = flat_src[safe_idx]
            if not np.all(sub_mask):
                fill_val = np.nan if np.issubdtype(flat_src.dtype, np.floating) else 0
                gathered = np.where(sub_mask, gathered, fill_val).astype(flat_src.dtype, copy=False)
            return gathered

        src_f = np.asarray(flat_src, dtype=np.float32)
        safe_idx = np.where(sub_idx >= 0, sub_idx, 0)
        vals = src_f[safe_idx]
        w = np.where((sub_idx >= 0) & np.isfinite(vals), sub_w, 0.0)
        w_sum = np.sum(w, axis=-1)
        num = np.sum(np.where(w > 0.0, vals * w, 0.0), axis=-1)
        valid = sub_mask & (w_sum > 1e-12)
        return np.where(valid, num / np.maximum(w_sum, 1e-12), np.nan).astype(np.float32, copy=False)

    def apply(
        self,
        raw: np.ndarray,
        lat_key: int | slice,
        lon_key: int | slice,
        is_discrete: bool = False,
        has_channel: bool = False,
    ) -> np.ndarray:
        """Remap flattened spatial dimensions of raw onto the requested target (lat_key, lon_key) slice."""
        sub_mask = np.asarray(self._valid_mask[lat_key, lon_key])
        if self._idx_map.ndim == 3:
            sub_idx = np.asarray(self._idx_map[lat_key, lon_key, :])
        else:
            sub_idx = np.asarray(self._idx_map[lat_key, lon_key])
        sub_w = None if self._weights is None else np.asarray(self._weights[lat_key, lon_key, :])

        n_sp = self.n_spatial_dims
        if has_channel:
            n_ch = raw.shape[-1]
            lead_shape = raw.shape[: -(n_sp + 1)]
            n_src = int(np.prod(raw.shape[-(n_sp + 1) : -1]))
            flat_lead = raw.reshape((-1, n_src, n_ch))
            out_dtype = raw.dtype if (is_discrete or not np.issubdtype(raw.dtype, np.floating)) else np.float32
            out = np.empty((flat_lead.shape[0], *sub_mask.shape, n_ch), dtype=out_dtype)
            for b in range(flat_lead.shape[0]):
                for ch in range(n_ch):
                    out[b, ..., ch] = self._apply_plane(
                        flat_lead[b, :, ch], sub_idx, sub_w, sub_mask, is_discrete
                    )
            return out.reshape((*lead_shape, *sub_mask.shape, n_ch))

        lead_shape = raw.shape[:-n_sp]
        n_src = int(np.prod(raw.shape[-n_sp:]))
        flat_lead = raw.reshape((-1, n_src))
        out_dtype = raw.dtype if (is_discrete or not np.issubdtype(raw.dtype, np.floating)) else np.float32
        out = np.empty((flat_lead.shape[0], *sub_mask.shape), dtype=out_dtype)
        for b in range(flat_lead.shape[0]):
            out[b] = self._apply_plane(flat_lead[b], sub_idx, sub_w, sub_mask, is_discrete)
        return out.reshape((*lead_shape, *sub_mask.shape))


class RegriddedBackendArray(xr.backends.BackendArray):
    """Lazy xarray array adapter that slices source data on demand and applies a cached GridRegridder."""

    def __init__(
        self,
        src_da: xr.DataArray,
        spatial_dims: tuple[str, ...],
        other_dims: tuple[str, ...],
        channel_dim: str | None,
        regridder: _BaseRegridder,
        destagger_axes: tuple[int, ...] = (),
        wind_rotation: tuple[xr.DataArray, bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self._src_da = src_da
        self._spatial_dims = spatial_dims
        self._other_dims = other_dims
        self._channel_dim = channel_dim
        self._regridder = regridder
        self._destagger_axes = destagger_axes
        self._wind_rotation = wind_rotation

        is_int_or_bool = np.issubdtype(src_da.dtype, np.integer) or np.issubdtype(src_da.dtype, np.bool_)
        self._is_discrete = bool(channel_dim is not None or is_int_or_bool)
        self.dtype = src_da.dtype if self._is_discrete else np.dtype(np.float32)

        shape_parts = [int(src_da.sizes[d]) for d in other_dims]
        shape_parts.extend([int(regridder.tgt_lats.size), int(regridder.tgt_lons.size)])
        if channel_dim is not None:
            shape_parts.append(int(src_da.sizes[channel_dim]))
        self.shape = tuple(shape_parts)

    def _apply_destagger(self, arr: np.ndarray, n_lead: int) -> np.ndarray:
        """Apply half-cell averaging along any staggered spatial axes."""
        for sp_ax in self._destagger_axes:
            axis = n_lead + sp_ax
            s_lo = [slice(None)] * arr.ndim
            s_hi = [slice(None)] * arr.ndim
            s_lo[axis] = slice(None, -1)
            s_hi[axis] = slice(1, None)
            arr = 0.5 * (arr[tuple(s_lo)] + arr[tuple(s_hi)])
        return arr

    def _load_source_slice(self, da: xr.DataArray, isel_map: dict[str, Any]) -> np.ndarray:
        """Slice non-spatial dims lazily from da and transpose spatial dims to the trailing position."""
        sliced = da.isel(isel_map) if isel_map else da
        rem_other = [d for d in self._other_dims if d in sliced.dims]
        target_order = [*rem_other, *self._spatial_dims]
        if self._channel_dim is not None and self._channel_dim in sliced.dims:
            target_order.append(self._channel_dim)
        if tuple(sliced.dims) != tuple(target_order):
            sliced = sliced.transpose(*target_order)
        arr = np.asarray(sliced.values)
        if not self._is_discrete and arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)
        return self._apply_destagger(arr, len(rem_other))

    def read_2d_slice(
        self,
        isel_map: dict[str, int],
        lat_key: slice = slice(None),
        lon_key: slice = slice(None),
        source_loader: Any = None,
    ) -> np.ndarray:
        """Load one 2D source slice via an optional parallel loader and apply regridding lock-free."""
        def _load_one(da: xr.DataArray) -> np.ndarray:
            if source_loader is not None and len(self._spatial_dims) == 2 and self._channel_dim is None:
                arr = source_loader(da, isel_map, self._spatial_dims)
                if arr is not None:
                    if not self._is_discrete and arr.dtype != np.float32:
                        arr = arr.astype(np.float32, copy=False)
                    return self._apply_destagger(arr, 0)
            return self._load_source_slice(da, isel_map)

        raw = _load_one(self._src_da)
        if self._wind_rotation is not None:
            partner_da, is_u, ex_e, ex_n, ey_e, ey_n = self._wind_rotation
            partner_raw = _load_one(partner_da)
            u_grid, v_grid = (raw, partner_raw) if is_u else (partner_raw, raw)
            if is_u:
                raw = (u_grid * ex_e + v_grid * ey_e).astype(np.float32, copy=False)
            else:
                raw = (u_grid * ex_n + v_grid * ey_n).astype(np.float32, copy=False)

        out = self._regridder.apply(
            raw,
            lat_key=lat_key,
            lon_key=lon_key,
            is_discrete=self._is_discrete,
            has_channel=(self._channel_dim is not None),
        )
        return np.asarray(out, dtype=self.dtype)

    def _raw_getitem(self, key: tuple[int | slice, ...]) -> np.ndarray:
        """Execute a basic (int/slice) indexing request lazily against the source variable."""
        n_other = len(self._other_dims)
        other_keys = key[:n_other]
        lat_key = key[n_other]
        lon_key = key[n_other + 1]
        ch_key = key[n_other + 2] if self._channel_dim is not None else None

        isel_map: dict[str, Any] = {}
        for d, k in zip(self._other_dims, other_keys):
            if not (isinstance(k, slice) and k == slice(None)):
                isel_map[d] = k

        raw = self._load_source_slice(self._src_da, isel_map)

        if self._wind_rotation is not None:
            partner_da, is_u, ex_e, ex_n, ey_e, ey_n = self._wind_rotation
            partner_raw = self._load_source_slice(partner_da, isel_map)
            u_grid, v_grid = (raw, partner_raw) if is_u else (partner_raw, raw)
            if is_u:
                raw = (u_grid * ex_e + v_grid * ey_e).astype(np.float32, copy=False)
            else:
                raw = (u_grid * ex_n + v_grid * ey_n).astype(np.float32, copy=False)

        out = self._regridder.apply(
            raw,
            lat_key=lat_key,
            lon_key=lon_key,
            is_discrete=self._is_discrete,
            has_channel=(self._channel_dim is not None),
        )
        if ch_key is not None and not (isinstance(ch_key, slice) and ch_key == slice(None)):
            out = out[..., ch_key]
        return np.asarray(out, dtype=self.dtype)

    def __getitem__(self, key: indexing.ExplicitIndexer) -> Any:
        return indexing.explicit_indexing_adapter(
            key,
            self.shape,
            indexing.IndexingSupport.BASIC,
            self._raw_getitem,
        )


def _extract_cf_crs(
    ds: xr.Dataset,
    da: xr.DataArray,
) -> tuple[Any, dict[str, Any], str] | None:
    """Extract a pyproj CRS and CF grid_mapping attributes from a DataArray or Dataset if present."""
    if pyproj is None:
        return None
    gm_name = da.attrs.get("grid_mapping")
    gm_var: xr.DataArray | None = None
    if gm_name:
        gm_key = str(gm_name).split(":")[0].strip()
        if gm_key in ds.variables:
            gm_var = ds[gm_key]
    if gm_var is None:
        for vname, var in ds.variables.items():
            if "grid_mapping_name" in var.attrs:
                gm_var = ds[vname]
                break
    if gm_var is None:
        return None
    gm_attrs = dict(gm_var.attrs)
    gtype = str(gm_attrs.get("grid_mapping_name", "")).strip().lower()
    if not gtype or gtype == "latitude_longitude":
        return None
    try:
        crs = pyproj.CRS.from_cf(gm_attrs)
        return crs, gm_attrs, gtype
    except Exception as exc:
        logger.debug("Could not build pyproj CRS from CF grid_mapping (%s): %s", gtype, exc)
        return None


def _extract_grib_crs_and_axes(
    da: xr.DataArray,
    ny: int,
    nx: int,
) -> tuple[Any, np.ndarray, np.ndarray, str] | None:
    """Construct a pyproj CRS and 1D projection (x, y) axes from GRIB2 projection attributes."""
    if pyproj is None:
        return None
    attrs = da.attrs
    gtype = str(attrs.get("GRIB_gridType", "")).strip().lower()
    if gtype not in ("lambert", "polar_stereographic", "mercator", "rotated_ll", "albers"):
        return None

    lat0 = attrs.get("GRIB_latitudeOfFirstGridPointInDegrees")
    lon0 = attrs.get("GRIB_longitudeOfFirstGridPointInDegrees")
    if lat0 is None or lon0 is None:
        return None
    lat0_f = float(lat0)
    lon0_f = ((float(lon0) + 180.0) % 360.0) - 180.0

    i_neg = bool(attrs.get("GRIB_iScansNegatively", 0))
    j_pos = bool(attrs.get("GRIB_jScansPositively", 1))

    shape_earth = attrs.get("GRIB_shapeOfTheEarth")
    earth_kw: dict[str, Any] = {}
    if shape_earth in (2, 4, 5):
        earth_kw = {"semi_major_axis": 6378137.0, "inverse_flattening": 298.257223563}
    elif shape_earth == 0:
        earth_kw = {"earth_radius": 6367470.0}
    else:
        earth_kw = {"earth_radius": 6371229.0}

    try:
        if gtype == "lambert":
            latin1 = float(attrs.get("GRIB_Latin1InDegrees", attrs.get("GRIB_LaDInDegrees", 38.5)))
            latin2 = float(attrs.get("GRIB_Latin2InDegrees", latin1))
            lov = ((float(attrs["GRIB_LoVInDegrees"]) + 180.0) % 360.0) - 180.0
            lad = float(attrs.get("GRIB_LaDInDegrees", latin1))
            dx = float(attrs["GRIB_DxInMetres"])
            dy = float(attrs["GRIB_DyInMetres"])
            cf = {
                "grid_mapping_name": "lambert_conformal_conic",
                "standard_parallel": [latin1, latin2],
                "longitude_of_central_meridian": lov,
                "latitude_of_projection_origin": lad,
                **earth_kw,
            }
            crs = pyproj.CRS.from_cf(cf)
        elif gtype == "polar_stereographic":
            lov = ((float(attrs.get("GRIB_orientationOfTheGridInDegrees", attrs.get("GRIB_LoVInDegrees", 0.0))) + 180.0) % 360.0) - 180.0
            lad = float(attrs.get("GRIB_LaDInDegrees", 60.0 if lat0_f >= 0.0 else -60.0))
            lat_pole = 90.0 if lad >= 0.0 else -90.0
            dx = float(attrs["GRIB_DxInMetres"])
            dy = float(attrs["GRIB_DyInMetres"])
            cf = {
                "grid_mapping_name": "polar_stereographic",
                "straight_vertical_longitude_from_pole": lov,
                "latitude_of_projection_origin": lat_pole,
                "standard_parallel": lad,
                **earth_kw,
            }
            crs = pyproj.CRS.from_cf(cf)
        elif gtype == "mercator":
            lad = float(attrs.get("GRIB_LaDInDegrees", 0.0))
            dx = float(attrs.get("GRIB_DiInMetres", attrs["GRIB_DxInMetres"]))
            dy = float(attrs.get("GRIB_DjInMetres", attrs["GRIB_DyInMetres"]))
            cf = {
                "grid_mapping_name": "mercator",
                "standard_parallel": lad,
                "longitude_of_projection_origin": 0.0,
                **earth_kw,
            }
            crs = pyproj.CRS.from_cf(cf)
        elif gtype == "albers":
            latin1 = float(attrs["GRIB_Latin1InDegrees"])
            latin2 = float(attrs.get("GRIB_Latin2InDegrees", latin1))
            lov = ((float(attrs["GRIB_LoVInDegrees"]) + 180.0) % 360.0) - 180.0
            lad = float(attrs.get("GRIB_LaDInDegrees", latin1))
            dx = float(attrs["GRIB_DxInMetres"])
            dy = float(attrs["GRIB_DyInMetres"])
            cf = {
                "grid_mapping_name": "albers_conical_equal_area",
                "standard_parallel": [latin1, latin2],
                "longitude_of_central_meridian": lov,
                "latitude_of_projection_origin": lad,
                **earth_kw,
            }
            crs = pyproj.CRS.from_cf(cf)
        elif gtype == "rotated_ll":
            sp_lat = float(attrs["GRIB_latitudeOfSouthernPoleInDegrees"])
            sp_lon = float(attrs["GRIB_longitudeOfSouthernPoleInDegrees"])
            dx = float(attrs["GRIB_iDirectionIncrementInDegrees"])
            dy = float(attrs["GRIB_jDirectionIncrementInDegrees"])
            np_lat = -sp_lat
            np_lon = ((sp_lon + 180.0 + 180.0) % 360.0) - 180.0
            cf = {
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_latitude": np_lat,
                "grid_north_pole_longitude": np_lon,
            }
            crs = pyproj.CRS.from_cf(cf)
            x_axis = lon0_f + np.arange(nx, dtype=np.float64) * (-dx if i_neg else dx)
            y_axis = lat0_f + np.arange(ny, dtype=np.float64) * (dy if j_pos else -dy)
            return crs, x_axis, y_axis, f"grib_{gtype}"
        else:
            return None

        fwd = pyproj.Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
        x0, y0 = fwd.transform(lon0_f, lat0_f)
        if not (math.isfinite(x0) and math.isfinite(y0)):
            return None
        x_axis = x0 + np.arange(nx, dtype=np.float64) * (-dx if i_neg else dx)
        y_axis = y0 + np.arange(ny, dtype=np.float64) * (dy if j_pos else -dy)
        return crs, x_axis, y_axis, f"grib_{gtype}"
    except Exception as exc:
        logger.debug("Could not construct GRIB %s CRS: %s", gtype, exc)
        return None


def _spot_check_crs_against_latlon(
    crs: Any,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    lat_2d: np.ndarray,
    lon_2d: np.ndarray,
    step_deg: float,
) -> bool:
    """Verify that a pyproj CRS inverse transform matches embedded 2D lat/lon at corners and center."""
    ny, nx = lat_2d.shape
    if ny != y_axis.size or nx != x_axis.size:
        return False
    inv = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
    pts = [(0, 0), (0, nx - 1), (ny - 1, 0), (ny - 1, nx - 1), (ny // 2, nx // 2)]
    tol = max(0.02, 0.5 * step_deg)
    checked = 0
    for r, c in pts:
        ref_lat = float(lat_2d[r, c])
        ref_lon = float(lon_2d[r, c])
        if not (math.isfinite(ref_lat) and math.isfinite(ref_lon)):
            continue
        est_lon, est_lat = inv.transform(float(x_axis[c]), float(y_axis[r]))
        if not (math.isfinite(est_lat) and math.isfinite(est_lon)):
            return False
        dlat = abs(est_lat - ref_lat)
        dlon = abs(float(_wrap_lon_diff(np.array([est_lon - ref_lon]))[0])) * max(math.cos(math.radians(ref_lat)), 0.1)
        if math.hypot(dlat, dlon) > tol:
            return False
        checked += 1
    return checked >= 3


def _build_pyproj_regridder(
    crs: Any,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    grid_kind: str,
    gm_attrs: dict[str, Any] | None = None,
    embedded_latlon: tuple[np.ndarray, np.ndarray] | None = None,
    target_grid: tuple[np.ndarray, np.ndarray] | None = None,
    max_dim: int = DEFAULT_MAX_DIM,
    cache_dir: Path | None = None,
) -> PyProjBilinearRegridder:
    """Build or load a cached PyProjBilinearRegridder for a 2D projected grid."""
    ny = int(y_axis.size)
    nx = int(x_axis.size)
    is_geo = (gm_attrs is not None and str(gm_attrs.get("grid_mapping_name", "")).lower() == "geostationary")

    if target_grid is not None:
        tgt_lats, tgt_lons = target_grid
    else:
        if embedded_latlon is not None:
            sample_lat, sample_lon = embedded_latlon
            step_deg = _estimate_spacing_2d(sample_lat, sample_lon)
            lat_min, lat_max, lon_min, lon_max, is_global = _compute_antimeridian_safe_bounds(sample_lat, sample_lon)
        else:
            inv = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
            sr = max(1, ny // 64)
            sc = max(1, nx // 64)
            gx_sub, gy_sub = np.meshgrid(x_axis[::sc], y_axis[::sr])
            sub_lon, sub_lat = inv.transform(gx_sub, gy_sub)
            step_deg = _estimate_spacing_2d(
                np.asarray(sub_lat, dtype=np.float64),
                np.asarray(sub_lon, dtype=np.float64),
                row_stride=sr,
                col_stride=sc,
            )
            lat_min, lat_max, lon_min, lon_max, is_global = _compute_antimeridian_safe_bounds(sub_lat, sub_lon)
        tgt_lats, tgt_lons, _ = _build_target_axes(
            lat_min, lat_max, lon_min, lon_max, is_global, step_deg, max_dim=max_dim
        )

    sig_payload = (
        f"pyproj_v1|{crs.to_wkt()}|{nx}x{ny}|"
        f"{x_axis[0]:.6g},{x_axis[-1]:.6g}|{y_axis[0]:.6g},{y_axis[-1]:.6g}|"
        f"{tgt_lats.size}x{tgt_lons.size}|{tgt_lats[0]:.5f},{tgt_lats[-1]:.5f}|"
        f"{tgt_lons[0]:.5f},{tgt_lons[-1]:.5f}"
    )
    cache_key = hashlib.md5(sig_payload.encode("utf-8")).hexdigest()

    with _MEMORY_CACHE_LOCK:
        hit = _MEMORY_CACHE.get(cache_key)
        if isinstance(hit, PyProjBilinearRegridder):
            _MEMORY_CACHE.move_to_end(cache_key)
            return hit

    disk_path: Path | None = None
    if tgt_lats.size * tgt_lons.size >= 250_000:
        cdir = cache_dir if cache_dir is not None else GRID_CACHE_DIR
        disk_path = cdir / f"proj_{cache_key}.npz"
        if disk_path.exists():
            try:
                with np.load(disk_path) as npz:
                    reg = PyProjBilinearRegridder(
                        npz["iy"], npz["ix"], npz["in_bounds"], tgt_lats, tgt_lons, grid_kind
                    )
                _remember_regridder(cache_key, reg)
                return reg
            except Exception:
                pass

    fwd = pyproj.Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
    lon_2d, lat_2d = np.meshgrid(tgt_lons, tgt_lats)
    gx, gy = fwd.transform(lon_2d, lat_2d)
    gx = np.asarray(gx, dtype=np.float64)
    gy = np.asarray(gy, dtype=np.float64)

    x_asc = x_axis[-1] >= x_axis[0]
    y_asc = y_axis[-1] >= y_axis[0]
    x_sorted = x_axis if x_asc else x_axis[::-1]
    y_sorted = y_axis if y_asc else y_axis[::-1]

    x_uniform = np.allclose(np.diff(x_sorted), x_sorted[1] - x_sorted[0], rtol=1e-3, atol=1e-3) if nx > 2 else True
    y_uniform = np.allclose(np.diff(y_sorted), y_sorted[1] - y_sorted[0], rtol=1e-3, atol=1e-3) if ny > 2 else True

    if x_uniform:
        dx_step = (x_axis[-1] - x_axis[0]) / max(1, nx - 1)
        ix = (gx - x_axis[0]) / dx_step
    else:
        ix_s = np.interp(gx, x_sorted, np.arange(nx, dtype=np.float64), left=-10.0, right=-10.0)
        ix = ix_s if x_asc else (nx - 1.0 - ix_s)

    if y_uniform:
        dy_step = (y_axis[-1] - y_axis[0]) / max(1, ny - 1)
        iy = (gy - y_axis[0]) / dy_step
    else:
        iy_s = np.interp(gy, y_sorted, np.arange(ny, dtype=np.float64), left=-10.0, right=-10.0)
        iy = iy_s if y_asc else (ny - 1.0 - iy_s)

    in_bounds = (
        np.isfinite(ix)
        & np.isfinite(iy)
        & (ix >= -1e-4)
        & (ix <= (nx - 1.0) + 1e-4)
        & (iy >= -1e-4)
        & (iy <= (ny - 1.0) + 1e-4)
    )
    if is_geo and gm_attrs is not None:
        sat_h = float(gm_attrs.get("perspective_point_height", 35786023.0))
        a = float(gm_attrs.get("semi_major_axis", 6378137.0))
        b = float(gm_attrs.get("semi_minor_axis", 6356752.31414))
        lon0 = float(gm_attrs.get("longitude_of_projection_origin", 0.0))
        in_bounds &= _is_geostationary_visible(lat_2d, lon_2d, lon0, sat_h, a, b)

    ix = np.clip(np.where(in_bounds, ix, -10.0), -10.0, nx - 1.0).astype(np.float32)
    iy = np.clip(np.where(in_bounds, iy, -10.0), -10.0, ny - 1.0).astype(np.float32)

    if disk_path is not None:
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(disk_path, iy=iy, ix=ix, in_bounds=in_bounds)
        except Exception as exc:
            logger.debug("Could not write projection grid cache %s: %s", disk_path, exc)

    reg = PyProjBilinearRegridder(iy, ix, in_bounds, tgt_lats, tgt_lons, grid_kind)
    _remember_regridder(cache_key, reg)
    return reg


def _build_spherical_tree_regridder(
    src_lat: np.ndarray,
    src_lon: np.ndarray,
    grid_kind: str,
    n_spatial_dims: int,
    target_grid: tuple[np.ndarray, np.ndarray] | None = None,
    max_dim: int = DEFAULT_MAX_DIM,
    cache_dir: Path | None = None,
) -> SphericalTreeRegridder:
    """Build or load a cached 3D unit-sphere cKDTree regridder for arbitrary curvilinear/unstructured grids."""
    lat_arr = np.asarray(src_lat, dtype=np.float64)
    lon_arr = np.asarray(src_lon, dtype=np.float64)
    flat_lat = lat_arr.ravel()
    flat_lon = lon_arr.ravel()
    n_total = int(flat_lat.size)

    valid_src = np.isfinite(flat_lat) & np.isfinite(flat_lon) & (np.abs(flat_lat) <= 90.001)
    valid_indices = np.flatnonzero(valid_src)
    if valid_indices.size < 2:
        raise ValueError("Source grid has fewer than 2 finite lat/lon points.")

    v_lat = np.clip(flat_lat[valid_indices], -90.0, 90.0)
    v_lon = ((flat_lon[valid_indices] + 180.0) % 360.0) - 180.0

    src_xyz = _latlon_to_xyz(v_lat, v_lon)

    if lat_arr.ndim == 2:
        step_deg = _estimate_spacing_2d(lat_arr, lon_arr)
    else:
        step_deg = _estimate_spacing_point_cloud(src_xyz)

    if target_grid is not None:
        tgt_lats, tgt_lons = target_grid
        eff_step = max(
            abs(float(tgt_lats[1] - tgt_lats[0])) if tgt_lats.size > 1 else step_deg,
            abs(float(tgt_lons[1] - tgt_lons[0])) if tgt_lons.size > 1 else step_deg,
        )
    else:
        lat_min, lat_max, lon_min, lon_max, is_global = _compute_antimeridian_safe_bounds(v_lat, v_lon)
        tgt_lats, tgt_lons, eff_step = _build_target_axes(
            lat_min, lat_max, lon_min, lon_max, is_global, step_deg, max_dim=max_dim
        )

    n_target = int(tgt_lats.size * tgt_lons.size)
    use_idw = n_target <= 1_500_000 and valid_indices.size >= 4
    k_neighbors = 4 if use_idw else 1

    sample_pts = np.linspace(0, valid_indices.size - 1, min(32, valid_indices.size), dtype=np.int64)
    coord_fingerprint = hashlib.md5(
        np.concatenate([v_lat[sample_pts], v_lon[sample_pts]]).tobytes()
    ).hexdigest()
    sig_payload = (
        f"kdtree_v1|{lat_arr.shape}|{n_total}|{valid_indices.size}|{coord_fingerprint}|"
        f"{k_neighbors}|{tgt_lats.size}x{tgt_lons.size}|"
        f"{tgt_lats[0]:.5f},{tgt_lats[-1]:.5f}|{tgt_lons[0]:.5f},{tgt_lons[-1]:.5f}"
    )
    cache_key = hashlib.md5(sig_payload.encode("utf-8")).hexdigest()

    with _MEMORY_CACHE_LOCK:
        hit = _MEMORY_CACHE.get(cache_key)
        if isinstance(hit, SphericalTreeRegridder) and hit.n_spatial_dims == n_spatial_dims:
            _MEMORY_CACHE.move_to_end(cache_key)
            return hit

    disk_path: Path | None = None
    if n_target >= 100_000:
        cdir = cache_dir if cache_dir is not None else GRID_CACHE_DIR
        disk_path = cdir / f"tree_{cache_key}.npz"
        if disk_path.exists():
            try:
                with np.load(disk_path) as npz:
                    w_arr = npz["weights"] if "weights" in npz else None
                    reg = SphericalTreeRegridder(
                        npz["idx_map"], w_arr, npz["valid_mask"], tgt_lats, tgt_lons, grid_kind, n_spatial_dims
                    )
                _remember_regridder(cache_key, reg)
                return reg
            except Exception:
                pass

    tree = cKDTree(src_xyz)
    lon_2d, lat_2d = np.meshgrid(tgt_lons, tgt_lats)
    tgt_xyz = _latlon_to_xyz(lat_2d.ravel(), lon_2d.ravel())

    cutoff_deg = max(0.05, 1.85 * max(step_deg, eff_step))
    max_chord = 2.0 * math.sin(math.radians(min(cutoff_deg, 179.0)) * 0.5)

    dists, raw_idx = tree.query(tgt_xyz, k=k_neighbors, workers=-1)
    if k_neighbors == 1:
        dists = np.asarray(dists, dtype=np.float32).reshape(tgt_lats.size, tgt_lons.size)
        mapped = valid_indices[np.asarray(raw_idx, dtype=np.intp)].astype(np.int32).reshape(
            tgt_lats.size, tgt_lons.size
        )
        valid_mask = dists <= max_chord
        idx_map = np.where(valid_mask, mapped, -1).astype(np.int32)
        weights: np.ndarray | None = None
    else:
        dists_k = np.asarray(dists, dtype=np.float32).reshape(tgt_lats.size, tgt_lons.size, k_neighbors)
        mapped_k = valid_indices[np.asarray(raw_idx, dtype=np.intp)].astype(np.int32).reshape(
            tgt_lats.size, tgt_lons.size, k_neighbors
        )
        valid_mask = dists_k[..., 0] <= max_chord
        neighbor_ok = dists_k <= (max_chord * 1.5)
        idx_map = np.where(neighbor_ok, mapped_k, -1).astype(np.int32)
        eps = np.float32(1e-12)
        inv_d2 = np.where(neighbor_ok, 1.0 / (dists_k * dists_k + eps), 0.0).astype(np.float32)
        exact = dists_k[..., 0] < 1e-6
        if np.any(exact):
            inv_d2[exact, :] = 0.0
            inv_d2[exact, 0] = 1.0
        w_sum = np.sum(inv_d2, axis=-1, keepdims=True)
        weights = np.where(w_sum > 0.0, inv_d2 / np.maximum(w_sum, eps), 0.0).astype(np.float32)

    if disk_path is not None:
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            if weights is not None:
                np.savez(disk_path, idx_map=idx_map, weights=weights, valid_mask=valid_mask)
            else:
                np.savez(disk_path, idx_map=idx_map, valid_mask=valid_mask)
        except Exception as exc:
            logger.debug("Could not write KDTree grid cache %s: %s", disk_path, exc)

    reg = SphericalTreeRegridder(idx_map, weights, valid_mask, tgt_lats, tgt_lons, grid_kind, n_spatial_dims)
    _remember_regridder(cache_key, reg)
    return reg


def _remember_regridder(cache_key: str, reg: _BaseRegridder) -> None:
    """Insert a regridder into the bounded in-memory LRU cache."""
    with _MEMORY_CACHE_LOCK:
        _MEMORY_CACHE[cache_key] = reg
        _MEMORY_CACHE.move_to_end(cache_key)
        while len(_MEMORY_CACHE) > _MEMORY_CACHE_LIMIT:
            _MEMORY_CACHE.popitem(last=False)


def _find_matching_coord_pair(
    ds: xr.Dataset,
    da: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray, tuple[str, ...]] | None:
    """Locate matching (lat_coord, lon_coord) arrays in ds whose dims are spatial dims of da."""
    da_dims = set(str(d) for d in da.dims)

    def _collect_candidates(names: tuple[str, ...], std_name: str, unit_hint: str) -> list[xr.DataArray]:
        found: list[xr.DataArray] = []
        seen: set[str] = set()
        for cname in names:
            for k in list(da.coords.keys()) + list(ds.coords.keys()) + list(ds.data_vars.keys()):
                kl = str(k).lower()
                if kl == cname and str(k) not in seen:
                    c = ds[k] if k in ds else da.coords[k]
                    if c.ndim >= 1 and set(str(d) for d in c.dims).issubset(da_dims):
                        found.append(c)
                        seen.add(str(k))
        for k in list(da.coords.keys()) + list(ds.coords.keys()) + list(ds.data_vars.keys()):
            if str(k) in seen:
                continue
            c = ds[k] if k in ds else da.coords[k]
            if c.ndim < 1 or not set(str(d) for d in c.dims).issubset(da_dims):
                continue
            sn = str(c.attrs.get("standard_name", "")).strip().lower()
            un = str(c.attrs.get("units", "")).strip().lower()
            if sn == std_name or unit_hint in un:
                found.append(c)
                seen.add(str(k))
        return found

    lat_cands = _collect_candidates(_LAT_COORD_NAMES, "latitude", "degrees_north")
    lon_cands = _collect_candidates(_LON_COORD_NAMES, "longitude", "degrees_east")

    def _strip_time_dim(lc: xr.DataArray, rc: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
        time_like = [
            str(d) for d in lc.dims if str(d).lower() in ("time", "valid_time", "step", "forecast_time")
        ]
        if time_like and lc.ndim >= 3:
            isel = {d: 0 for d in time_like}
            return lc.isel(isel), rc.isel(isel)
        return lc, rc

    for lc in lat_cands:
        if lc.ndim >= 2:
            for rc in lon_cands:
                if rc.dims == lc.dims and rc.shape == lc.shape:
                    lc_clean, rc_clean = _strip_time_dim(lc, rc)
                    return lc_clean, rc_clean, tuple(str(d) for d in lc_clean.dims)

    for lc in lat_cands:
        if lc.ndim == 1 and str(lc.dims[0]) in _UNSTRUCTURED_DIM_NAMES:
            for rc in lon_cands:
                if rc.dims == lc.dims and rc.shape == lc.shape:
                    return lc, rc, (str(lc.dims[0]),)

    for lc in lat_cands:
        if lc.ndim == 1:
            for rc in lon_cands:
                if rc.dims == lc.dims and rc.shape == lc.shape and lc.size > 16:
                    return lc, rc, (str(lc.dims[0]),)

    return None


def _find_staggered_match(
    ds: xr.Dataset,
    da: xr.DataArray,
) -> tuple[xr.DataArray, xr.DataArray, tuple[str, ...], tuple[int, ...]] | None:
    """Detect WRF-style staggered dims (e.g. west_east_stag = west_east + 1) and match mass-grid lat/lon."""
    stagger_map: dict[str, str] = {}
    for d in da.dims:
        ds_name = str(d)
        if ds_name.endswith("_stag"):
            base = ds_name[:-5]
            if base in ds.dims and ds.sizes[ds_name] == ds.sizes[base] + 1:
                stagger_map[ds_name] = base
    if not stagger_map:
        return None

    renamed_dims = tuple(stagger_map.get(str(d), str(d)) for d in da.dims)
    renamed_set = set(renamed_dims)
    for lat_name in _LAT_COORD_NAMES:
        for k in list(ds.coords.keys()) + list(ds.data_vars.keys()):
            if str(k).lower() != lat_name:
                continue
            lc = ds[k]
            time_like = [
                str(d) for d in lc.dims if str(d).lower() in ("time", "valid_time", "step", "forecast_time")
            ]
            if time_like and lc.ndim >= 3:
                lc = lc.isel({d: 0 for d in time_like})
            if lc.ndim == 2 and set(str(d) for d in lc.dims).issubset(renamed_set):
                for lon_name in _LON_COORD_NAMES:
                    for lk in list(ds.coords.keys()) + list(ds.data_vars.keys()):
                        if str(lk).lower() != lon_name:
                            continue
                        rc = ds[lk]
                        r_time = [
                            str(d) for d in rc.dims if str(d).lower() in ("time", "valid_time", "step", "forecast_time")
                        ]
                        if r_time and rc.ndim >= 3:
                            rc = rc.isel({d: 0 for d in r_time})
                        if rc.dims == lc.dims and rc.shape == lc.shape:
                            inv_map = {v: k for k, v in stagger_map.items()}
                            orig_spatial = tuple(inv_map.get(str(d), str(d)) for d in lc.dims)
                            destag_axes = tuple(i for i, d in enumerate(orig_spatial) if d in stagger_map)
                            return lc, rc, orig_spatial, destag_axes
    return None


def _detect_channel_dim(da: xr.DataArray, exclude: set[str]) -> str | None:
    """Identify an RGB/RGBA channel dimension on a DataArray if present."""
    for d in da.dims:
        dstr = str(d)
        if dstr in exclude:
            continue
        if da.sizes[d] in (3, 4) and (
            bool(da.attrs.get("metplot_rgb"))
            or (dstr.lower() in ("channel", "band", "rgb", "rgba") and da.dtype == np.uint8)
        ):
            return dstr
    return None


def _is_regular_uniform_1d_var(ds: xr.Dataset, da: xr.DataArray) -> tuple[bool, str | None, str | None]:
    """Return (is_regular_uniform, lat_dim, lon_dim) for a DataArray."""
    grib_type = str(da.attrs.get("GRIB_gridType", "")).strip().lower()
    if grib_type and grib_type not in _REGULAR_GRIB_TYPES | {"regular_gg"}:
        return False, None, None

    if _extract_cf_crs(ds, da) is not None:
        return False, None, None

    if _find_matching_coord_pair(ds, da) is not None:
        return False, None, None

    lat_dim: str | None = None
    lon_dim: str | None = None
    for cand in ("latitude", "lat", "y"):
        for d in da.dims:
            dl = str(d).lower()
            if dl == cand or dl.startswith(cand):
                lat_dim = str(d)
                break
        if lat_dim:
            break
    for cand in ("longitude", "lon", "x"):
        for d in da.dims:
            dl = str(d).lower()
            if dl == cand or dl.startswith(cand):
                lon_dim = str(d)
                break
        if lon_dim:
            break

    if not lat_dim or not lon_dim or lat_dim == lon_dim:
        return False, None, None
    if da.sizes[lat_dim] < 2 or da.sizes[lon_dim] < 2:
        return False, None, None

    if grib_type == "regular_gg":
        return False, lat_dim, lon_dim

    if lat_dim not in da.coords or lon_dim not in da.coords:
        return False, lat_dim, lon_dim

    lat_c = da.coords[lat_dim]
    lon_c = da.coords[lon_dim]
    if not _is_geographic_1d_axis(lat_c, is_lat=True) or not _is_geographic_1d_axis(lon_c, is_lat=False):
        return False, lat_dim, lon_dim

    lats = np.asarray(lat_c.values, dtype=np.float64)
    lons = np.asarray(lon_c.values, dtype=np.float64)
    if not (_is_uniform_lat_axis(lats) and _is_uniform_lon_axis(lons)):
        return False, lat_dim, lon_dim

    return True, lat_dim, lon_dim


def _find_xy_dims(da: xr.DataArray) -> tuple[str, str] | None:
    """Locate 2D projected (y, x) dimension names on a DataArray."""
    y_dim: str | None = None
    x_dim: str | None = None
    for cand in ("y", "yc", "rlat", "south_north", "grid_yt", "ny", "j", "latitude", "lat"):
        for d in da.dims:
            if str(d).lower() == cand:
                y_dim = str(d)
                break
        if y_dim:
            break
    for cand in ("x", "xc", "rlon", "west_east", "grid_xt", "nx", "i", "longitude", "lon"):
        for d in da.dims:
            if str(d).lower() == cand:
                x_dim = str(d)
                break
        if x_dim:
            break
    if y_dim and x_dim and y_dim != x_dim and da.sizes[y_dim] >= 2 and da.sizes[x_dim] >= 2:
        return y_dim, x_dim
    return None


def _is_coordinate_helper_var(vname: str, da: xr.DataArray) -> bool:
    """Return True if a data_var is actually a projection metadata scalar or auxiliary coordinate array."""
    if da.ndim == 0 or da.size <= 1:
        return True
    if "grid_mapping_name" in da.attrs:
        return True
    vl = vname.lower()
    if vl in _LAT_COORD_NAMES or vl in _LON_COORD_NAMES:
        return True
    sn = str(da.attrs.get("standard_name", "")).strip().lower()
    if sn in ("latitude", "longitude", "projection_x_coordinate", "projection_y_coordinate"):
        return True
    return False


def _match_grid_relative_wind_pairs(
    ds: xr.Dataset,
    spatial_dims_by_var: dict[str, tuple[str, ...]],
) -> dict[str, tuple[str, bool]]:
    """Pair grid-relative U/V wind variables (GRIB_uvRelativeToGrid == 1) sharing the same 2D grid."""
    uv_vars = {
        str(k)
        for k, da in ds.data_vars.items()
        if str(k) in spatial_dims_by_var
        and len(spatial_dims_by_var[str(k)]) == 2
        and int(da.attrs.get("GRIB_uvRelativeToGrid", 0) or 0) == 1
    }
    if len(uv_vars) < 2:
        return {}

    pairs: dict[str, tuple[str, bool]] = {}
    lower_lookup = {v.lower(): v for v in uv_vars}
    for u_cand, v_cand in _WIND_PAIR_CANDIDATES:
        u_key = u_cand if u_cand in uv_vars else lower_lookup.get(u_cand.lower())
        v_key = v_cand if v_cand in uv_vars else lower_lookup.get(v_cand.lower())
        if u_key and v_key and u_key not in pairs and v_key not in pairs:
            if (
                spatial_dims_by_var[u_key] == spatial_dims_by_var[v_key]
                and ds[u_key].shape == ds[v_key].shape
            ):
                pairs[u_key] = (v_key, True)
                pairs[v_key] = (u_key, False)
    return pairs


def _resolve_unstructured_icon_latlon(n_pts: int, allow_network: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Load cached (or optionally downloaded) DWD ICON Global cell coordinates for coordinate-less grids."""
    from MetPlot.Interpolation import _ICON_CACHE_DIR, _fetch_dwd_icon_global_latlon

    cache_file = _ICON_CACHE_DIR / f"icon_global_{n_pts}_latlon.npz"
    if cache_file.exists():
        with np.load(cache_file) as npz:
            return np.asarray(npz["lat"], dtype=np.float64), np.asarray(npz["lon"], dtype=np.float64)
    if allow_network and n_pts == 2949120:
        return _fetch_dwd_icon_global_latlon(n_pts)
    return None


def normalize_dataset_grid(
    ds: xr.Dataset,
    *,
    max_dim: int = DEFAULT_MAX_DIM,
    cache_dir: Path | None = None,
    allow_network_icon_coords: bool = False,
) -> tuple[xr.Dataset, bool]:
    """Lazily normalize any non-regular spatial grid in ds onto uniform 1D (latitude, longitude).

    Regular uniform 1D lat/lon datasets are returned untouched as (ds, False) with zero overhead.
    Projected (HRRR Lambert, NAM Polar Stereo, Rotated-LL, GOES Geostationary), non-uniform 1D
    (Regular Gaussian), 2D curvilinear (WRF, ocean tripolar, swath), 3D multi-tile (FV3 cubed-sphere),
    staggered C-grid, and 1D unstructured/reduced/HEALPix datasets are wrapped lazily so frames are
    regridded on demand and cached for fast playback and analysis.
    """
    plottable_vars = [
        (str(k), da) for k, da in ds.data_vars.items() if not _is_coordinate_helper_var(str(k), da)
    ]
    if not plottable_vars:
        return ds, False

    has_spectral = any(
        str(da.attrs.get("GRIB_gridType", "")).strip().lower() == "sh" for _, da in plottable_vars
    )
    non_spectral = [
        (k, da)
        for k, da in plottable_vars
        if str(da.attrs.get("GRIB_gridType", "")).strip().lower() != "sh"
    ]
    if has_spectral and not non_spectral:
        raise SpectralGridError(
            "Spectral / spherical harmonic GRIB fields (gridType='sh') must be transformed to a spatial grid before plotting."
        )

    regular_flags = [_is_regular_uniform_1d_var(ds, da)[0] for _, da in non_spectral]
    if all(regular_flags):
        return ds, False

    regridder_by_sig: dict[tuple[Any, ...], _BaseRegridder] = {}
    latlon_2d_by_sig: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    primary_target: tuple[np.ndarray, np.ndarray] | None = None
    var_plans: dict[str, tuple[tuple[str, ...], tuple[int, ...], _BaseRegridder, tuple[Any, ...]]] = {}

    for vname, da in non_spectral:
        is_reg, reg_lat_dim, reg_lon_dim = _is_regular_uniform_1d_var(ds, da)
        if is_reg and reg_lat_dim and reg_lon_dim:
            src_lats = np.asarray(da.coords[reg_lat_dim].values, dtype=np.float64)
            src_lons = np.asarray(da.coords[reg_lon_dim].values, dtype=np.float64)
            sig = ("reg1d", reg_lat_dim, reg_lon_dim, src_lats.size, src_lons.size)
            if sig not in regridder_by_sig:
                lat_min, lat_max, lon_min, lon_max, is_global = _compute_antimeridian_safe_bounds(
                    src_lats[:, None], src_lons[None, :]
                )
                step_deg = min(
                    float(np.median(np.abs(np.diff(np.sort(src_lats))))),
                    float(np.median(np.abs(np.diff(np.sort(src_lons))))),
                )
                if primary_target is not None:
                    t_lats, t_lons = primary_target
                else:
                    t_lats, t_lons, _ = _build_target_axes(
                        lat_min, lat_max, lon_min, lon_max, is_global, max(step_deg, 1e-4), max_dim=max_dim
                    )
                    primary_target = (t_lats, t_lons)
                regridder_by_sig[sig] = Rectilinear1DRegridder(src_lats, src_lons, t_lats, t_lons, "regular_1d")
            var_plans[vname] = ((reg_lat_dim, reg_lon_dim), (), regridder_by_sig[sig], sig)
            continue

        if (
            reg_lat_dim
            and reg_lon_dim
            and reg_lat_dim in da.coords
            and reg_lon_dim in da.coords
            and _is_geographic_1d_axis(da.coords[reg_lat_dim], is_lat=True)
            and _is_geographic_1d_axis(da.coords[reg_lon_dim], is_lat=False)
            and _extract_cf_crs(ds, da) is None
            and str(da.attrs.get("GRIB_gridType", "")).strip().lower() in _REGULAR_GRIB_TYPES | {"regular_gg"}
        ):
            src_lats = np.asarray(da.coords[reg_lat_dim].values, dtype=np.float64)
            src_lons = np.asarray(da.coords[reg_lon_dim].values, dtype=np.float64)
            sig = ("nonuniform1d", reg_lat_dim, reg_lon_dim, src_lats.size, src_lons.size)
            if sig not in regridder_by_sig:
                lat_min, lat_max, lon_min, lon_max, is_global = _compute_antimeridian_safe_bounds(
                    src_lats[:, None], src_lons[None, :]
                )
                lat_diffs = np.abs(np.diff(np.sort(src_lats)))
                lon_diffs = np.abs(np.diff(np.sort(src_lons)))
                step_deg = min(
                    float(np.median(lat_diffs[lat_diffs > 1e-9])) if np.any(lat_diffs > 1e-9) else 0.25,
                    float(np.median(lon_diffs[lon_diffs > 1e-9])) if np.any(lon_diffs > 1e-9) else 0.25,
                )
                if primary_target is not None:
                    t_lats, t_lons = primary_target
                else:
                    t_lats, t_lons, _ = _build_target_axes(
                        lat_min, lat_max, lon_min, lon_max, is_global, step_deg, max_dim=max_dim
                    )
                    primary_target = (t_lats, t_lons)
                gkind = str(da.attrs.get("GRIB_gridType", "")).strip().lower() or "gaussian_1d"
                regridder_by_sig[sig] = Rectilinear1DRegridder(src_lats, src_lons, t_lats, t_lons, gkind)
            var_plans[vname] = ((reg_lat_dim, reg_lon_dim), (), regridder_by_sig[sig], sig)
            continue

        matched_coords = _find_matching_coord_pair(ds, da)
        destag_axes: tuple[int, ...] = ()
        if matched_coords is None:
            stag_match = _find_staggered_match(ds, da)
            if stag_match is not None:
                lc, rc, sp_dims, destag_axes = stag_match
                matched_coords = (lc, rc, sp_dims)

        xy_dims = _find_xy_dims(da)
        if xy_dims is not None and not destag_axes:
            y_dim, x_dim = xy_dims
            ny, nx = int(da.sizes[y_dim]), int(da.sizes[x_dim])
            cf_info = _extract_cf_crs(ds, da)
            crs_obj: Any = None
            x_axis: np.ndarray | None = None
            y_axis: np.ndarray | None = None
            gm_attrs: dict[str, Any] | None = None
            gkind = ""

            if cf_info is not None and x_dim in ds.coords and y_dim in ds.coords:
                cand_crs, cand_gm, cand_kind = cf_info
                xc = ds.coords[x_dim]
                yc = ds.coords[y_dim]
                if xc.ndim == 1 and yc.ndim == 1 and xc.size == nx and yc.size == ny:
                    xv = np.asarray(xc.values, dtype=np.float64)
                    yv = np.asarray(yc.values, dtype=np.float64)
                    xu = str(xc.attrs.get("units", "")).strip().lower()
                    yu = str(yc.attrs.get("units", "")).strip().lower()
                    if cand_kind == "geostationary":
                        sat_h = float(cand_gm.get("perspective_point_height", 35786023.0))
                        if xu in ("rad", "radian", "radians") or float(np.nanmax(np.abs(xv))) < 1.0:
                            xv = xv * sat_h
                        if yu in ("rad", "radian", "radians") or float(np.nanmax(np.abs(yv))) < 1.0:
                            yv = yv * sat_h
                    elif xu in ("km", "kilometer", "kilometers"):
                        xv = xv * 1000.0
                    if cand_kind != "geostationary" and yu in ("km", "kilometer", "kilometers"):
                        yv = yv * 1000.0
                    crs_obj, x_axis, y_axis, gm_attrs, gkind = cand_crs, xv, yv, cand_gm, f"cf_{cand_kind}"

            if crs_obj is None:
                grib_crs = _extract_grib_crs_and_axes(da, ny, nx)
                if grib_crs is not None:
                    crs_obj, x_axis, y_axis, gkind = grib_crs

            if crs_obj is not None and x_axis is not None and y_axis is not None:
                emb_latlon: tuple[np.ndarray, np.ndarray] | None = None
                crs_verified = True
                if matched_coords is not None and len(matched_coords[2]) == 2:
                    lc, rc, sp_dims = matched_coords
                    if sp_dims == (y_dim, x_dim):
                        lat_2d = _coord_to_degrees(lc)
                        lon_2d = _coord_to_degrees(rc)
                    elif sp_dims == (x_dim, y_dim):
                        lat_2d = _coord_to_degrees(lc).T
                        lon_2d = _coord_to_degrees(rc).T
                    else:
                        lat_2d = None
                        lon_2d = None
                    if lat_2d is not None and lon_2d is not None:
                        emb_latlon = (lat_2d, lon_2d)
                        step_est = _estimate_spacing_2d(lat_2d, lon_2d)
                        crs_verified = _spot_check_crs_against_latlon(
                            crs_obj, x_axis, y_axis, lat_2d, lon_2d, step_est
                        )

                if crs_verified:
                    sig = (
                        "pyproj",
                        gkind,
                        y_dim,
                        x_dim,
                        ny,
                        nx,
                        round(float(x_axis[0]), 3),
                        round(float(y_axis[0]), 3),
                    )
                    if sig not in regridder_by_sig:
                        reg = _build_pyproj_regridder(
                            crs_obj,
                            x_axis,
                            y_axis,
                            gkind,
                            gm_attrs=gm_attrs,
                            embedded_latlon=emb_latlon,
                            target_grid=primary_target,
                            max_dim=max_dim,
                            cache_dir=cache_dir,
                        )
                        if primary_target is None:
                            primary_target = (reg.tgt_lats, reg.tgt_lons)
                        regridder_by_sig[sig] = reg
                        if emb_latlon is not None:
                            latlon_2d_by_sig[sig] = emb_latlon
                        elif int(da.attrs.get("GRIB_uvRelativeToGrid", 0) or 0) == 1:
                            inv = pyproj.Transformer.from_crs(crs_obj, crs_obj.geodetic_crs, always_xy=True)
                            gx_full, gy_full = np.meshgrid(x_axis, y_axis)
                            lon_full, lat_full = inv.transform(gx_full, gy_full)
                            latlon_2d_by_sig[sig] = (
                                np.asarray(lat_full, dtype=np.float64),
                                np.asarray(lon_full, dtype=np.float64),
                            )
                    var_plans[vname] = ((y_dim, x_dim), (), regridder_by_sig[sig], sig)
                    continue

        if matched_coords is not None:
            lc, rc, sp_dims = matched_coords
            lat_vals = _coord_to_degrees(lc)
            lon_vals = _coord_to_degrees(rc)
            gkind = str(da.attrs.get("GRIB_gridType", "")).strip().lower()
            if not gkind:
                gkind = (
                    "curvilinear_2d"
                    if len(sp_dims) == 2
                    else ("multitile_3d" if len(sp_dims) >= 3 else "unstructured_1d")
                )
            sig = ("tree", sp_dims, lat_vals.shape, str(lc.name), str(rc.name))
            if sig not in regridder_by_sig:
                reg = _build_spherical_tree_regridder(
                    lat_vals,
                    lon_vals,
                    gkind,
                    n_spatial_dims=len(sp_dims),
                    target_grid=primary_target,
                    max_dim=max_dim,
                    cache_dir=cache_dir,
                )
                if primary_target is None:
                    primary_target = (reg.tgt_lats, reg.tgt_lons)
                regridder_by_sig[sig] = reg
                if lat_vals.ndim == 2:
                    latlon_2d_by_sig[sig] = (lat_vals, lon_vals)
            var_plans[vname] = (sp_dims, destag_axes, regridder_by_sig[sig], sig)
            continue

        unstruct_dim = next((str(d) for d in da.dims if str(d) in _UNSTRUCTURED_DIM_NAMES and da.sizes[d] > 100), None)
        if unstruct_dim is not None:
            n_pts = int(da.sizes[unstruct_dim])
            icon_ll = _resolve_unstructured_icon_latlon(n_pts, allow_network=allow_network_icon_coords)
            if icon_ll is not None:
                icon_lat, icon_lon = icon_ll
                sig = ("icon_unstructured", unstruct_dim, n_pts)
                if sig not in regridder_by_sig:
                    reg = _build_spherical_tree_regridder(
                        icon_lat,
                        icon_lon,
                        "unstructured_icon",
                        n_spatial_dims=1,
                        target_grid=primary_target,
                        max_dim=max_dim,
                        cache_dir=cache_dir,
                    )
                    if primary_target is None:
                        primary_target = (reg.tgt_lats, reg.tgt_lons)
                    regridder_by_sig[sig] = reg
                var_plans[vname] = ((unstruct_dim,), (), regridder_by_sig[sig], sig)

    if not var_plans or primary_target is None:
        return ds, False

    tgt_lats, tgt_lons = primary_target
    spatial_dims_by_var = {v: plan[0] for v, plan in var_plans.items()}
    wind_pairs = _match_grid_relative_wind_pairs(ds, spatial_dims_by_var)
    rotation_basis_by_sig: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    new_vars: dict[str, xr.Variable] = {}
    used_other_dims: set[str] = set()

    for vname, (sp_dims, destag_axes, reg, sig) in var_plans.items():
        da = ds[vname]
        ch_dim = _detect_channel_dim(da, set(sp_dims))
        other_dims = tuple(str(d) for d in da.dims if str(d) not in sp_dims and str(d) != ch_dim)
        used_other_dims.update(other_dims)

        wind_rot = None
        if vname in wind_pairs and sig in latlon_2d_by_sig and not destag_axes:
            partner_name, is_u = wind_pairs[vname]
            if sig not in rotation_basis_by_sig:
                lat_2d, lon_2d = latlon_2d_by_sig[sig]
                rotation_basis_by_sig[sig] = _compute_wind_rotation_basis(lat_2d, lon_2d)
            ex_e, ex_n, ey_e, ey_n = rotation_basis_by_sig[sig]
            wind_rot = (ds[partner_name], is_u, ex_e, ex_n, ey_e, ey_n)

        backend_arr = RegriddedBackendArray(
            src_da=da,
            spatial_dims=sp_dims,
            other_dims=other_dims,
            channel_dim=ch_dim,
            regridder=reg,
            destagger_axes=destag_axes,
            wind_rotation=wind_rot,
        )
        lazy_arr = indexing.LazilyIndexedArray(backend_arr)
        out_dims = (*other_dims, "latitude", "longitude", *([ch_dim] if ch_dim is not None else []))
        out_attrs = dict(da.attrs)
        out_attrs["metplot_regridded_from"] = reg.grid_kind
        if wind_rot is not None:
            out_attrs["GRIB_uvRelativeToGrid"] = 0
        new_vars[vname] = xr.Variable(out_dims, lazy_arr, attrs=out_attrs)

    new_coords: dict[str, Any] = {
        "latitude": (
            "latitude",
            tgt_lats,
            {"units": "degrees_north", "standard_name": "latitude"},
        ),
        "longitude": (
            "longitude",
            tgt_lons,
            {"units": "degrees_east", "standard_name": "longitude"},
        ),
    }
    for cname, cda in ds.coords.items():
        cstr = str(cname)
        if cstr in ("latitude", "longitude"):
            continue
        if all(str(d) in used_other_dims for d in cda.dims):
            new_coords[cstr] = cda

    out_attrs = dict(ds.attrs)
    out_attrs["metplot_regridded"] = 1
    out_ds = xr.Dataset(new_vars, coords=new_coords, attrs=out_attrs)
    out_ds.set_close(ds.close)
    return out_ds, True
