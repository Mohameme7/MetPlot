"""Coordinate/time resolution, longitude normalization, and VariableEntry metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr

def _find_coord_name(da: xr.DataArray, candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in da.dims:
            return c
    for dim in da.dims:
        dl = str(dim).lower()
        for c in candidates:
            if dl == c or dl.startswith(c):
                return str(dim)
    return None


def _format_time_label(val: Any) -> str:
    if isinstance(val, np.datetime64):
        if np.isnat(val):
            return ""
        return np.datetime_as_string(val, unit="m").replace("T", " ") + " UTC"
    if hasattr(val, "year") and hasattr(val, "month") and hasattr(val, "day") and hasattr(val, "hour"):
        return f"{int(val.year):04d}-{int(val.month):02d}-{int(val.day):02d} {int(val.hour):02d}:{int(getattr(val, 'minute', 0)):02d} UTC"
    if isinstance(val, np.timedelta64):
        hours = val / np.timedelta64(1, "h")
        return f"+{hours:g}h"
    return str(val)


def _find_base_datetime(da: xr.DataArray) -> np.datetime64 | None:
    """Try to extract an initialization/reference UTC datetime64 from coords or GRIB/NetCDF attrs."""
    for cname in ("time", "forecast_reference_time", "init_time", "reftime", "analysis_time", "reference_time"):
        if cname in da.coords:
            arr = da.coords[cname].values
            if np.issubdtype(arr.dtype, np.datetime64) and arr.size > 0:
                v = np.datetime64(arr.flat[0])
                if not np.isnat(v):
                    return np.datetime64(v, "m")
            elif arr.size > 0:
                v0 = arr.flat[0]
                if hasattr(v0, "year") and hasattr(v0, "month"):
                    try:
                        return np.datetime64(
                            f"{int(v0.year):04d}-{int(v0.month):02d}-{int(v0.day):02d}T"
                            f"{int(getattr(v0, 'hour', 0)):02d}:{int(getattr(v0, 'minute', 0)):02d}",
                            "m",
                        )
                    except Exception:
                        pass
    # Fallback: GRIB_dataDate (YYYYMMDD) + GRIB_dataTime (HHMM or H)
    d_date = da.attrs.get("GRIB_dataDate") or da.attrs.get("dataDate")
    if d_date is not None:
        try:
            ds = f"{int(d_date):08d}"
            dt_raw = int(da.attrs.get("GRIB_dataTime") or da.attrs.get("dataTime") or 0)
            hh, mm = divmod(dt_raw, 100)
            return np.datetime64(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}T{hh:02d}:{mm:02d}", "m")
        except Exception:
            pass
    return None


def _resolve_time_labels(da: xr.DataArray, time_dim: str | None) -> list[str]:
    """Resolve calendar date/time labels ('YYYY-MM-DD HH:MM UTC') from file coords/attrs wherever possible."""
    if not time_dim:
        if "valid_time" in da.coords:
            vt = da.coords["valid_time"].values
            v0 = vt.flat[0] if getattr(vt, "ndim", 0) > 0 else vt
            return [_format_time_label(v0)]
        base = _find_base_datetime(da)
        if base is not None:
            if "step" in da.coords and np.issubdtype(da.coords["step"].dtype, np.timedelta64):
                st = da.coords["step"].values
                st0 = st.flat[0] if getattr(st, "ndim", 0) > 0 else st
                return [_format_time_label(base + np.timedelta64(st0, "m"))]
            return [_format_time_label(base)]
        return ["Single Frame"]

    # 1. Prefer 1D valid_time coordinate aligned with time_dim
    if "valid_time" in da.coords:
        vt = da.coords["valid_time"]
        if vt.dims == (time_dim,):
            return [_format_time_label(v) for v in vt.values]
        if time_dim in vt.dims and vt.ndim >= 2:
            # Multi-run (e.g. time x step): default to first run slice; get_frame refines per selected run
            isel_first = {str(d): 0 for d in vt.dims if str(d) != time_dim}
            vt_1d = vt.isel(isel_first)
            return [_format_time_label(v) for v in vt_1d.values]

    if time_dim not in da.coords:
        return [str(i) for i in range(da.sizes[time_dim])]

    coord = da.coords[time_dim]
    vals = coord.values

    # 2. Already datetime64 or cftime
    if np.issubdtype(vals.dtype, np.datetime64):
        return [_format_time_label(v) for v in vals]

    # 3. Timedelta64 (e.g. GRIB 'step'): add to base init datetime if available
    if np.issubdtype(vals.dtype, np.timedelta64):
        base = _find_base_datetime(da)
        if base is not None:
            return [_format_time_label(base + np.timedelta64(v, "m")) for v in vals]
        return [_format_time_label(v) for v in vals]

    # 4. Numeric CF units ('hours since YYYY-MM-DD ...', 'days since ...', 'seconds since ...')
    units_str = str(coord.attrs.get("units", "")).strip()
    m_since = re.match(r"^(seconds?|minutes?|hours?|days?)\s+since\s+([0-9T:\- ]+)", units_str, re.IGNORECASE)
    if m_since and np.issubdtype(vals.dtype, np.number):
        unit_kw = m_since.group(1).lower().rstrip("s")
        unit_code = {"second": "s", "minute": "m", "hour": "h", "day": "D"}[unit_kw]
        try:
            origin_str = m_since.group(2).strip().split()[0] if " " in m_since.group(2).strip() and "T" not in m_since.group(2) else m_since.group(2).strip()
            # Keep date + time if present
            raw_ref = m_since.group(2).strip().replace(" ", "T")
            base_dt = np.datetime64(raw_ref[:16] if len(raw_ref) >= 16 else raw_ref, "m")
            return [_format_time_label(base_dt + np.timedelta64(int(round(float(v))), unit_code)) for v in vals]
        except Exception:
            pass

    return [_format_time_label(v) for v in vals]


def normalize_longitude_axis(
    raw_lons: np.ndarray,
) -> tuple[np.ndarray, int | None, np.ndarray | None, bool]:
    """Normalize a 1D longitude axis into a contiguous ascending array without artificial wrap gaps.

    Global grids are cut at -180 degrees ([-180, 180)) to match world-wrapping shaders.
    Regional grids are unwrapped across their largest circular gap so domains touching
    +180 degrees (such as [-40, 180] stored in 0..360) or crossing the antimeridian
    stay contiguous instead of introducing a large gap that stretches coordinates.
    """
    lons = np.asarray(raw_lons, dtype=np.float64)
    n = int(lons.size)
    if n <= 1:
        return np.ascontiguousarray(lons, dtype=np.float64), None, None, False

    diffs = np.diff(lons)
    mono_inc = bool(np.all(diffs >= 0.0))
    mono_dec = bool(np.all(diffs <= 0.0))
    min_lon = float(np.nanmin(lons))
    max_lon = float(np.nanmax(lons))

    if (mono_inc or mono_dec) and min_lon >= -180.0 - 1e-6 and max_lon <= 180.0 + 1e-6:
        abs_steps = np.abs(diffs)
        pos_steps = abs_steps[abs_steps > 1e-9]
        if pos_steps.size == 0:
            return np.ascontiguousarray(lons, dtype=np.float64), None, None, False
        med_step = float(np.median(pos_steps))
        if float(np.max(abs_steps)) <= max(1.0, 2.5 * med_step):
            if mono_dec and lons[0] > lons[-1]:
                return np.ascontiguousarray(lons[::-1], dtype=np.float64), None, None, True
            return np.ascontiguousarray(lons, dtype=np.float64), None, None, False

    lons_mod = np.mod(lons, 360.0)
    mod_order = np.argsort(lons_mod, kind="mergesort")
    sorted_mod = lons_mod[mod_order]
    circ_gaps = np.empty(n, dtype=np.float64)
    circ_gaps[:-1] = np.diff(sorted_mod)
    circ_gaps[-1] = (sorted_mod[0] + 360.0) - sorted_mod[-1]

    pos_gaps = circ_gaps[circ_gaps > 1e-9]
    med_step = float(np.median(pos_gaps)) if pos_gaps.size > 0 else 0.0
    max_gap_idx = int(np.argmax(circ_gaps))
    max_gap = float(circ_gaps[max_gap_idx])

    is_global = (360.0 - max_gap) >= 359.0 or max_gap <= max(1.0, 2.5 * med_step)
    if is_global:
        if mono_inc and min_lon >= -180.0 - 1e-6 and max_lon <= 180.0 + 1e-6:
            return np.ascontiguousarray(lons, dtype=np.float64), None, None, False
        if mono_dec and min_lon >= -180.0 - 1e-6 and max_lon <= 180.0 + 1e-6:
            return np.ascontiguousarray(lons[::-1], dtype=np.float64), None, None, True
        target = ((lons + 180.0) % 360.0) - 180.0
        order = np.argsort(target, kind="mergesort")
        norm = target[order]
    else:
        cut = (float(sorted_mod[max_gap_idx]) + 0.5 * max_gap) % 360.0
        unwrapped = cut + np.mod(lons - cut, 360.0)
        u_min = float(np.min(unwrapped))
        u_max = float(np.max(unwrapped))
        if u_min >= 180.0 - 1e-6 or (u_max > 180.0 + 1e-6 and (u_min - 360.0) >= -180.0 - 1e-6):
            unwrapped = unwrapped - 360.0
        order = np.argsort(unwrapped, kind="mergesort")
        norm = unwrapped[order]

    arange_n = np.arange(n)
    if np.array_equal(order, arange_n):
        return np.ascontiguousarray(norm, dtype=np.float64), None, None, False
    if np.array_equal(order, arange_n[::-1]):
        return np.ascontiguousarray(norm, dtype=np.float64), None, None, True
    k0 = int(order[0])
    if np.array_equal(order, (arange_n + k0) % n):
        return np.ascontiguousarray(norm, dtype=np.float64), k0, None, False
    return np.ascontiguousarray(norm, dtype=np.float64), None, order, False


@dataclass
class VariableEntry:
    key: str
    var_name: str
    ds_index: int
    group_name: str
    label: str
    units: str
    lat_dim: str
    lon_dim: str
    time_dim: str | None
    level_dim: str | None
    times: list[str]
    levels: list[str]
    level_units: str
    extra_dims: list[dict[str, Any]] = field(default_factory=list)
    is_rgb: bool = False
    channel_dim: str | None = None
