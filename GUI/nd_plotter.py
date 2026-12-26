"""Flexible N-Dimensional Slicing, Reduction, and Multi-Layer Matplotlib Rendering Engine.

Supports arbitrary 1D and 2D combinations of any dataset dimensions (time, step,
latitude, longitude, pressure/level, ensemble member, etc.) with per-dimension
slicing or range reductions (mean/min/max/sum/std/median/series) and multi-layer
plot type overlays (contourf, pcolormesh, contour, line, area, anomaly_fill, bar, scatter).
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

from plotting_backend import BUILTIN_COLORMAPS, _format_time_label  # noqa: E402

PLOT_TYPES_2D: dict[str, str] = {
    "contourf": "Filled Contours (contourf)",
    "contourf_contour": "Filled + Contour Lines (contourf + contour)",
    "pcolormesh": "Heatmap / Grid (pcolormesh)",
    "contour": "Contour Lines (contour)",
}

PLOT_TYPES_1D: dict[str, str] = {
    "line": "Line Chart",
    "line_markers": "Line + Markers",
    "area": "Filled Area",
    "anomaly_fill": "Anomaly Fill (+Red / −Blue)",
    "bar": "Bar Chart",
    "scatter": "Scatter Points",
}

REDUCER_MODES_2D: dict[str, str] = {
    "slice": "Single Value (Slice)",
    "mean": "Mean over Range",
    "min": "Min over Range",
    "max": "Max over Range",
    "sum": "Sum over Range",
    "std": "Std Dev over Range",
    "median": "Median over Range",
}

REDUCER_MODES_1D: dict[str, str] = {
    **REDUCER_MODES_2D,
    "series": "Multi-Line Series Overlay",
}

MPL_EXTRA_CMAPS: tuple[str, ...] = (
    "RdBu_r",
    "coolwarm",
    "seismic",
    "PuOr_r",
    "Spectral_r",
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "turbo",
    "cividis",
    "YlGnBu",
    "YlOrRd",
    "Blues",
    "Reds",
)

SERIES_PALETTE: tuple[str, ...] = (
    "#38bdf8",
    "#f97316",
    "#22c55e",
    "#f43f5e",
    "#a855f7",
    "#eab308",
    "#14b8a6",
    "#ec4899",
    "#60a5fa",
    "#fb923c",
)


def classify_dim_kind(dim_name: str, coord: xr.DataArray | None = None) -> str:
    """Classify a dimension name/coordinate into semantic meteorological axis kinds."""
    dl = dim_name.lower()
    if dl in ("latitude", "lat", "rlat", "y"):
        return "latitude"
    if dl in ("longitude", "lon", "rlon", "x"):
        return "longitude"
    if dl in ("isobaricinhpa", "isobaricinpa", "level", "plev", "pressure", "pl", "pres", "lev"):
        return "pressure"
    if dl in ("valid_time", "time", "step", "forecast_time"):
        return "time"
    if dl in ("number", "member", "ensemble", "realization"):
        return "ensemble"
    if coord is not None:
        if np.issubdtype(coord.dtype, np.datetime64) or np.issubdtype(coord.dtype, np.timedelta64):
            return "time"
        units_l = str(coord.attrs.get("units") or "").lower()
        if any(u in units_l for u in ("hpa", "mb", "pa")) and "since" not in units_l:
            return "pressure"
        if np.issubdtype(coord.dtype, np.number):
            return "numeric"
    return "index"


def _format_coord_label(val: Any, kind: str) -> str:
    """Format a coordinate tick/selector value into a clean human-readable label."""
    if isinstance(val, (np.datetime64, np.timedelta64)):
        return _format_time_label(val)
    if isinstance(val, (float, np.floating)):
        if kind == "latitude":
            hemi = "N" if val > 0 else ("S" if val < 0 else "")
            return f"{abs(float(val)):.2f}°{hemi}".replace(".00°", "°")
        if kind == "longitude":
            return f"{float(val):.2f}°".replace(".00°", "°")
        return f"{float(val):g}"
    if isinstance(val, (int, np.integer)):
        if kind == "latitude":
            hemi = "N" if val > 0 else ("S" if val < 0 else "")
            return f"{abs(int(val))}°{hemi}"
        if kind == "longitude":
            return f"{int(val)}°"
        return str(int(val))
    return str(val)


def _to_numeric_axis(vals: np.ndarray, kind: str) -> tuple[np.ndarray, bool]:
    """Convert coordinate values into plottable numeric values and flag if datetime64."""
    if np.issubdtype(vals.dtype, np.datetime64):
        mpl_dates = mdates.date2num(vals)
        return np.asarray(mpl_dates, dtype=np.float64), True
    if np.issubdtype(vals.dtype, np.timedelta64):
        hrs = vals.astype("timedelta64[s]").astype(np.float64) / 3600.0
        return np.asarray(hrs, dtype=np.float64), False
    if np.issubdtype(vals.dtype, np.number):
        return np.asarray(vals, dtype=np.float64), False
    return np.arange(len(vals), dtype=np.float64), False


def inspect_variable_dims(dataset_mgr: Any, var_key: str) -> dict[str, Any]:
    """Inspect all dimensions and coordinates of a loaded variable for the N-D Plot Studio."""
    with dataset_mgr._lock:
        entry = dataset_mgr.variables.get(var_key)
        if entry is None:
            raise KeyError(f"Variable not found: {var_key}")
        da = dataset_mgr.datasets[entry.ds_index][entry.var_name]
        var_name = entry.var_name
        label = entry.label
        units = entry.units
        dims_out: list[dict[str, Any]] = []

        for dim in da.dims:
            dname = str(dim)
            sz = int(da.sizes[dim])
            coord = da.coords[dname] if dname in da.coords else None
            if (
                dname.lower() == "step"
                and "valid_time" in da.coords
                and da.coords["valid_time"].dims == (dname,)
            ):
                coord = da.coords["valid_time"]
            kind = classify_dim_kind(dname, coord)
            dunits = str(coord.attrs.get("units", "")) if coord is not None else ""
            if coord is not None:
                raw_vals = np.asarray(coord.values)
                labels = [_format_coord_label(v, kind) for v in raw_vals]
                num_vals, is_dt = _to_numeric_axis(raw_vals, kind)
            else:
                raw_vals = np.arange(sz)
                labels = [str(i) for i in range(sz)]
                num_vals = raw_vals.astype(np.float64)
                is_dt = False

            dims_out.append(
                {
                    "name": dname,
                    "size": sz,
                    "kind": kind,
                    "units": dunits,
                    "labels": labels,
                    "numeric_values": num_vals.tolist(),
                    "is_datetime": is_dt,
                }
            )

        return {
            "var_key": var_key,
            "var_name": var_name,
            "label": label,
            "units": units,
            "dims": dims_out,
        }


def _nearest_index(num_vals: list[float], target: float) -> int:
    """Return index in num_vals closest to target."""
    if not num_vals:
        return 0
    arr = np.asarray(num_vals, dtype=np.float64)
    return int(np.argmin(np.abs(arr - target)))


def suggest_presets(dim_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate smart meteorological 1-click presets tailored to a variable's dimensions."""
    dims = dim_info.get("dims") or []
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for d in dims:
        if d["size"] >= 2:
            by_kind.setdefault(d["kind"], []).append(d)

    time_d = None
    for cand in by_kind.get("time", []):
        if cand["name"].lower() in ("valid_time", "step"):
            time_d = cand
            break
    if time_d is None and by_kind.get("time"):
        time_d = by_kind["time"][0]

    lat_d = by_kind.get("latitude", [None])[0]
    lon_d = by_kind.get("longitude", [None])[0]
    pres_d = by_kind.get("pressure", [None])[0]

    def _default_controls(
        exclude: set[str],
        extra_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        ctrls: dict[str, dict[str, Any]] = {}
        for d in dims:
            dn = d["name"]
            if dn in exclude:
                continue
            if extra_overrides and dn in extra_overrides:
                ctrls[dn] = dict(extra_overrides[dn])
                continue
            if d["kind"] == "pressure":
                idx = _nearest_index(d["numeric_values"], 500.0)
            elif d["kind"] == "time":
                idx = d["size"] - 1 if dn.lower() == "time" else 0
            else:
                idx = d["size"] // 2
            ctrls[dn] = {"mode": "slice", "index": idx, "start": 0, "end": max(0, d["size"] - 1)}
        return ctrls

    presets: list[dict[str, Any]] = []

    if lon_d and time_d:
        ov: dict[str, dict[str, Any]] = {}
        if lat_d:
            nvals = lat_d["numeric_values"]
            i0 = _nearest_index(nvals, 30.0)
            i1 = _nearest_index(nvals, 60.0)
            s_i, e_i = min(i0, i1), max(i0, i1)
            if s_i == e_i:
                s_i, e_i = 0, lat_d["size"] - 1
            ov[lat_d["name"]] = {"mode": "mean", "index": lat_d["size"] // 2, "start": s_i, "end": e_i}
        presets.append(
            {
                "id": "hovmoller",
                "label": "Hovmöller (Lon × Time)",
                "mode": "2d",
                "x_dim": lon_d["name"],
                "y_dim": time_d["name"],
                "invert_x": False,
                "invert_y": False,
                "log_y": False,
                "swap_1d": False,
                "plot_type": "contourf",
                "dim_controls": _default_controls({lon_d["name"], time_d["name"]}, ov),
            }
        )

    if lat_d and time_d:
        ov = {}
        if lon_d:
            ov[lon_d["name"]] = {"mode": "mean", "index": 0, "start": 0, "end": lon_d["size"] - 1}
        presets.append(
            {
                "id": "time_lat",
                "label": "Time × Lat (Zonal Mean)",
                "mode": "2d",
                "x_dim": time_d["name"],
                "y_dim": lat_d["name"],
                "invert_x": False,
                "invert_y": False,
                "log_y": False,
                "swap_1d": False,
                "plot_type": "contourf",
                "dim_controls": _default_controls({time_d["name"], lat_d["name"]}, ov),
            }
        )

    if time_d and pres_d:
        presets.append(
            {
                "id": "time_height",
                "label": "Time × Pressure",
                "mode": "2d",
                "x_dim": time_d["name"],
                "y_dim": pres_d["name"],
                "invert_x": False,
                "invert_y": True,
                "log_y": True,
                "swap_1d": False,
                "plot_type": "contourf",
                "dim_controls": _default_controls({time_d["name"], pres_d["name"]}),
            }
        )

    if lat_d and pres_d:
        ov = {}
        if lon_d:
            ov[lon_d["name"]] = {"mode": "mean", "index": 0, "start": 0, "end": lon_d["size"] - 1}
        presets.append(
            {
                "id": "lat_pres",
                "label": "Lat × Pressure (Zonal Mean)",
                "mode": "2d",
                "x_dim": lat_d["name"],
                "y_dim": pres_d["name"],
                "invert_x": False,
                "invert_y": True,
                "log_y": True,
                "swap_1d": False,
                "plot_type": "contourf",
                "dim_controls": _default_controls({lat_d["name"], pres_d["name"]}, ov),
            }
        )

    if lon_d and pres_d:
        presets.append(
            {
                "id": "lon_pres",
                "label": "Lon × Pressure",
                "mode": "2d",
                "x_dim": lon_d["name"],
                "y_dim": pres_d["name"],
                "invert_x": False,
                "invert_y": True,
                "log_y": True,
                "swap_1d": False,
                "plot_type": "contourf",
                "dim_controls": _default_controls({lon_d["name"], pres_d["name"]}),
            }
        )

    if time_d:
        presets.append(
            {
                "id": "line_time",
                "label": "1D Time Series",
                "mode": "1d",
                "x_dim": time_d["name"],
                "y_dim": None,
                "invert_x": False,
                "invert_y": False,
                "log_y": False,
                "swap_1d": False,
                "plot_type": "line_markers",
                "dim_controls": _default_controls({time_d["name"]}),
            }
        )

    if lat_d:
        ov = {}
        if lon_d:
            ov[lon_d["name"]] = {"mode": "mean", "index": 0, "start": 0, "end": lon_d["size"] - 1}
        presets.append(
            {
                "id": "line_lat",
                "label": "1D Zonal Mean vs Lat",
                "mode": "1d",
                "x_dim": lat_d["name"],
                "y_dim": None,
                "invert_x": False,
                "invert_y": False,
                "log_y": False,
                "swap_1d": False,
                "plot_type": "line",
                "dim_controls": _default_controls({lat_d["name"]}, ov),
            }
        )

    if lon_d:
        presets.append(
            {
                "id": "line_lon",
                "label": "1D Wave Profile vs Lon",
                "mode": "1d",
                "x_dim": lon_d["name"],
                "y_dim": None,
                "invert_x": False,
                "invert_y": False,
                "log_y": False,
                "swap_1d": False,
                "plot_type": "anomaly_fill",
                "dim_controls": _default_controls({lon_d["name"]}),
            }
        )

    if pres_d:
        presets.append(
            {
                "id": "profile_pres",
                "label": "1D Vertical Profile",
                "mode": "1d",
                "x_dim": pres_d["name"],
                "y_dim": None,
                "invert_x": False,
                "invert_y": True,
                "log_y": True,
                "swap_1d": True,
                "plot_type": "line_markers",
                "dim_controls": _default_controls({pres_d["name"]}),
            }
        )

    if lon_d and lat_d:
        presets.append(
            {
                "id": "geo_2d",
                "label": "Lon × Lat (2D Grid)",
                "mode": "2d",
                "x_dim": lon_d["name"],
                "y_dim": lat_d["name"],
                "invert_x": False,
                "invert_y": False,
                "log_y": False,
                "swap_1d": False,
                "plot_type": "contourf",
                "dim_controls": _default_controls({lon_d["name"], lat_d["name"]}),
            }
        )

    return presets


def _resolve_axis_dim_on_da(da: xr.DataArray, target_dim: str) -> str | None:
    """Resolve a target dimension name onto a DataArray, tolerating standard aliases."""
    if target_dim in da.dims:
        return target_dim
    tl = target_dim.lower()
    alias_groups = (
        ("latitude", "lat", "rlat", "y"),
        ("longitude", "lon", "rlon", "x"),
        ("valid_time", "step", "time", "forecast_time"),
        ("isobaricinhpa", "isobaricinpa", "level", "plev", "pressure", "pl", "pres", "lev"),
        ("number", "member", "ensemble", "realization"),
    )
    for grp in alias_groups:
        if tl in grp:
            for d in da.dims:
                if str(d).lower() in grp:
                    return str(d)
    return None


def _default_unconfigured_index(da: xr.DataArray, dim: str) -> int:
    """Pick a sensible fallback slice index for an unconfigured extra dimension on an overlay layer."""
    coord = da.coords[dim] if dim in da.coords else None
    kind = classify_dim_kind(dim, coord)
    if kind == "pressure" and coord is not None and np.issubdtype(coord.dtype, np.number):
        vals = np.asarray(coord.values, dtype=np.float64)
        return int(np.argmin(np.abs(vals - 500.0)))
    return 0


def _apply_reduction(
    da: xr.DataArray,
    dim: str,
    mode: str,
    idx: int,
    start: int,
    end: int,
    step: int = 1,
) -> tuple[xr.DataArray, str]:
    """Slice or reduce a single dimension on da and return (reduced_da, summary_tag)."""
    sz = int(da.sizes[dim])
    coord = da.coords[dim] if dim in da.coords else None
    kind = classify_dim_kind(dim, coord)

    if mode == "slice":
        ci = max(0, min(sz - 1, int(idx)))
        lbl = _format_coord_label(coord.values[ci], kind) if coord is not None else str(ci)
        return da.isel({dim: ci}), f"{dim}={lbl}"

    s_i = max(0, min(sz - 1, int(start)))
    e_i = max(0, min(sz - 1, int(end)))
    if s_i > e_i:
        s_i, e_i = e_i, s_i
    st_i = max(1, int(step))
    sub = da.isel({dim: slice(s_i, e_i + 1, st_i)})
    s_lbl = _format_coord_label(coord.values[s_i], kind) if coord is not None else str(s_i)
    e_lbl = _format_coord_label(coord.values[e_i], kind) if coord is not None else str(e_i)
    rng_str = f"{s_lbl}..{e_lbl}" if (s_i > 0 or e_i < sz - 1) else "all"
    if st_i > 1:
        rng_str += f"::{st_i}"

    if mode == "mean":
        res = sub.mean(dim=dim, skipna=True)
    elif mode == "min":
        res = sub.min(dim=dim, skipna=True)
    elif mode == "max":
        res = sub.max(dim=dim, skipna=True)
    elif mode == "sum":
        res = sub.sum(dim=dim, skipna=True)
    elif mode == "std":
        res = sub.std(dim=dim, skipna=True)
    elif mode == "median":
        res = sub.median(dim=dim, skipna=True)
    else:
        ci = max(0, min(sz - 1, int(idx)))
        res = da.isel({dim: ci})
        return res, f"{dim}={ci}"

    return res, f"{mode}({dim}:{rng_str})"


def _apply_axis_range_step(da: xr.DataArray, dim: str, spec: dict[str, Any] | None) -> xr.DataArray:
    """Apply optional start/end/step index slicing along a plotted X or Y axis dimension."""
    if not spec:
        return da
    sz = int(da.sizes[dim])
    s_i = max(0, min(sz - 1, int(spec.get("start", 0))))
    e_i = max(0, min(sz - 1, int(spec.get("end", sz - 1))))
    if s_i > e_i:
        s_i, e_i = e_i, s_i
    st_i = max(1, int(spec.get("step", 1)))
    if s_i == 0 and e_i == sz - 1 and st_i == 1:
        return da
    sliced = da.isel({dim: slice(s_i, e_i + 1, st_i)})
    if int(sliced.sizes[dim]) < 2:
        raise ValueError(f"Axis slice on '{dim}' left fewer than 2 points (start={s_i}, end={e_i}, step={st_i}).")
    return sliced


def extract_nd_slice(
    dataset_mgr: Any,
    var_key: str,
    x_dim: str,
    y_dim: str | None,
    dim_controls: dict[str, dict[str, Any]],
    axis_slices: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract a 1D or 2D slice (with optional multi-line series dim in 1D mode) from DatasetManager."""
    with dataset_mgr._lock:
        entry = dataset_mgr.variables.get(var_key)
        if entry is None:
            raise KeyError(f"Variable not found: {var_key}")
        da = dataset_mgr.datasets[entry.ds_index][entry.var_name]
        ds_locks = getattr(dataset_mgr, "_ds_locks", None)
        ds_lock = ds_locks.get(entry.ds_index) if isinstance(ds_locks, dict) else None
        var_name = entry.var_name
        units = entry.units
        long_name = str(da.attrs.get("long_name") or da.attrs.get("GRIB_name") or var_name)

    x_actual = _resolve_axis_dim_on_da(da, x_dim)
    if x_actual is None:
        raise ValueError(f"Variable '{var_name}' has no dimension matching X-axis '{x_dim}' (dims={list(da.dims)}).")
    if int(da.sizes[x_actual]) < 2:
        raise ValueError(f"X-axis dimension '{x_actual}' must have at least 2 points (has {da.sizes[x_actual]}).")

    y_actual: str | None = None
    if y_dim:
        y_actual = _resolve_axis_dim_on_da(da, y_dim)
        if y_actual is None:
            raise ValueError(f"Variable '{var_name}' has no dimension matching Y-axis '{y_dim}' (dims={list(da.dims)}).")
        if y_actual == x_actual:
            raise ValueError("X-axis and Y-axis dimensions must be different.")
        if int(da.sizes[y_actual]) < 2:
            raise ValueError(f"Y-axis dimension '{y_actual}' must have at least 2 points (has {da.sizes[y_actual]}).")

    series_dim: str | None = None
    series_ctrl: dict[str, Any] = {}
    reduction_tags: list[str] = []

    work = da
    if axis_slices:
        work = _apply_axis_range_step(work, x_actual, axis_slices.get("x") or axis_slices.get(x_actual))
        if y_actual:
            work = _apply_axis_range_step(work, y_actual, axis_slices.get("y") or axis_slices.get(y_actual))

    keep_dims = {x_actual}
    if y_actual:
        keep_dims.add(y_actual)

    for dim in list(work.dims):
        dname = str(dim)
        if dname in keep_dims:
            continue
        ctrl = dim_controls.get(dname)
        if ctrl is None:
            for ck, cv in dim_controls.items():
                if _resolve_axis_dim_on_da(work, ck) == dname:
                    ctrl = cv
                    break
        if ctrl is None:
            fallback_idx = _default_unconfigured_index(work, dname)
            ctrl = {"mode": "slice", "index": fallback_idx, "start": 0, "end": max(0, work.sizes[dname] - 1), "step": 1}
        mode = str(ctrl.get("mode") or "slice").lower()
        if mode == "series" and y_actual is None and series_dim is None:
            series_dim = dname
            series_ctrl = dict(ctrl)
            continue
        if mode == "series":
            mode = "slice"
        idx = int(ctrl.get("index", 0))
        start = int(ctrl.get("start", 0))
        end = int(ctrl.get("end", max(0, work.sizes[dname] - 1)))
        step = max(1, int(ctrl.get("step", 1)))
        work, tag = _apply_reduction(work, dname, mode, idx, start, end, step=step)
        reduction_tags.append(tag)

    if ds_lock is not None:
        with ds_lock:
            work = work.load()
    else:
        work = work.load()

    def _axis_coord(dname: str) -> tuple[np.ndarray, list[str], str, bool, str]:
        coord = work.coords[dname] if dname in work.coords else None
        if (
            dname.lower() == "step"
            and "valid_time" in work.coords
            and work.coords["valid_time"].dims == (dname,)
        ):
            coord = work.coords["valid_time"]
        kind = classify_dim_kind(dname, coord)
        c_units = str(coord.attrs.get("units", "")) if coord is not None else ""
        if coord is not None:
            raw = np.asarray(coord.values)
            if np.issubdtype(raw.dtype, np.timedelta64) and not c_units:
                c_units = "hours"
            num, is_dt = _to_numeric_axis(raw, kind)
            lbls = [_format_coord_label(v, kind) for v in raw]
            return num, lbls, kind, is_dt, c_units
        n = int(work.sizes[dname])
        return np.arange(n, dtype=np.float64), [str(i) for i in range(n)], "index", False, ""

    x_num, x_lbls, x_kind, x_is_dt, x_units = _axis_coord(x_actual)
    x_order = np.argsort(x_num)
    if not np.array_equal(x_order, np.arange(len(x_num))):
        work = work.isel({x_actual: x_order})
        x_num = x_num[x_order]
        x_lbls = [x_lbls[i] for i in x_order]

    if y_actual is not None:
        y_num, y_lbls, y_kind, y_is_dt, y_units = _axis_coord(y_actual)
        y_order = np.argsort(y_num)
        if not np.array_equal(y_order, np.arange(len(y_num))):
            work = work.isel({y_actual: y_order})
            y_num = y_num[y_order]
            y_lbls = [y_lbls[i] for i in y_order]

        grid = np.asarray(work.transpose(y_actual, x_actual).values, dtype=np.float64)
        finite = grid[np.isfinite(grid)]
        return {
            "mode": "2d",
            "var_key": var_key,
            "var_name": var_name,
            "long_name": long_name,
            "units": units,
            "x_dim": x_actual,
            "y_dim": y_actual,
            "x_vals": x_num,
            "y_vals": y_num,
            "x_labels": x_lbls,
            "y_labels": y_lbls,
            "x_kind": x_kind,
            "y_kind": y_kind,
            "x_is_dt": x_is_dt,
            "y_is_dt": y_is_dt,
            "x_units": x_units,
            "y_units": y_units,
            "data": grid,
            "dataarray": work.transpose(y_actual, x_actual),
            "reduction_tags": reduction_tags,
            "stats": {
                "min": float(np.min(finite)) if finite.size else float("nan"),
                "max": float(np.max(finite)) if finite.size else float("nan"),
                "mean": float(np.mean(finite)) if finite.size else float("nan"),
                "shape": list(grid.shape),
            },
        }

    if series_dim is not None:
        s_coord = work.coords[series_dim] if series_dim in work.coords else None
        s_kind = classify_dim_kind(series_dim, s_coord)
        n_ser = int(work.sizes[series_dim])
        s_start = max(0, min(n_ser - 1, int(series_ctrl.get("start", 0))))
        s_end = max(0, min(n_ser - 1, int(series_ctrl.get("end", n_ser - 1))))
        if s_start > s_end:
            s_start, s_end = s_end, s_start
        user_step = max(1, int(series_ctrl.get("step", 1)))
        raw_idxs = list(range(s_start, s_end + 1, user_step))
        max_lines = 24
        if len(raw_idxs) > max_lines:
            thin = max(1, (len(raw_idxs) + max_lines - 1) // max_lines)
            idxs = raw_idxs[::thin]
        else:
            idxs = raw_idxs or [0]
        work_s = work.isel({series_dim: idxs}).transpose(series_dim, x_actual)
        arr2d = np.asarray(work_s.values, dtype=np.float64)
        series_labels = [
            f"{series_dim}={_format_coord_label(s_coord.values[i], s_kind)}" if s_coord is not None else f"{series_dim}={i}"
            for i in idxs
        ]
        finite = arr2d[np.isfinite(arr2d)]
        return {
            "mode": "1d_series",
            "var_key": var_key,
            "var_name": var_name,
            "long_name": long_name,
            "units": units,
            "x_dim": x_actual,
            "series_dim": series_dim,
            "series_labels": series_labels,
            "x_vals": x_num,
            "x_labels": x_lbls,
            "x_kind": x_kind,
            "x_is_dt": x_is_dt,
            "x_units": x_units,
            "data": arr2d,
            "dataarray": work_s,
            "reduction_tags": reduction_tags,
            "stats": {
                "min": float(np.min(finite)) if finite.size else float("nan"),
                "max": float(np.max(finite)) if finite.size else float("nan"),
                "mean": float(np.mean(finite)) if finite.size else float("nan"),
                "shape": list(arr2d.shape),
            },
        }

    vec = np.asarray(work.values, dtype=np.float64).ravel()
    finite = vec[np.isfinite(vec)]
    return {
        "mode": "1d",
        "var_key": var_key,
        "var_name": var_name,
        "long_name": long_name,
        "units": units,
        "x_dim": x_actual,
        "x_vals": x_num,
        "x_labels": x_lbls,
        "x_kind": x_kind,
        "x_is_dt": x_is_dt,
        "x_units": x_units,
        "data": vec,
        "dataarray": work,
        "reduction_tags": reduction_tags,
        "stats": {
            "min": float(np.min(finite)) if finite.size else float("nan"),
            "max": float(np.max(finite)) if finite.size else float("nan"),
            "mean": float(np.mean(finite)) if finite.size else float("nan"),
            "shape": list(vec.shape),
        },
    }


def _extract_stops(entry: Any) -> list[list[float]] | None:
    """Extract normalized [t, r, g, b] stop lists from either a custom cmap dict or builtin stop list."""
    if isinstance(entry, dict):
        raw = entry.get("stops")
        return raw if isinstance(raw, list) and len(raw) >= 2 else None
    if isinstance(entry, list) and len(entry) >= 2:
        return entry
    return None


def resolve_matplotlib_cmap(
    cmap_name: str,
    custom_colormaps: dict[str, dict[str, Any]] | None = None,
    reverse: bool = False,
) -> mcolors.Colormap:
    """Resolve a MetPlot builtin/custom colormap or Matplotlib colormap into a Colormap."""
    stops: list[list[float]] | None = None
    if custom_colormaps and cmap_name in custom_colormaps:
        stops = _extract_stops(custom_colormaps[cmap_name])
    elif cmap_name in BUILTIN_COLORMAPS:
        stops = _extract_stops(BUILTIN_COLORMAPS[cmap_name])

    if stops and len(stops) >= 2:
        pts: list[tuple[float, tuple[float, float, float]]] = []
        for s in stops:
            t = max(0.0, min(1.0, float(s[0])))
            rgb = (
                max(0.0, min(1.0, float(s[1]) / 255.0)),
                max(0.0, min(1.0, float(s[2]) / 255.0)),
                max(0.0, min(1.0, float(s[3]) / 255.0)),
            )
            pts.append((t, rgb))
        pts.sort(key=lambda item: item[0])
        if pts[0][0] > 0.0:
            pts.insert(0, (0.0, pts[0][1]))
        if pts[-1][0] < 1.0:
            pts.append((1.0, pts[-1][1]))
        if reverse:
            pts = [(1.0 - t, rgb) for t, rgb in reversed(pts)]
        return mcolors.LinearSegmentedColormap.from_list(f"metplot_{cmap_name}", pts, N=256)

    try:
        cm = plt.get_cmap(cmap_name)
        return cm.reversed() if reverse else cm
    except Exception:
        cm = plt.get_cmap("RdBu_r")
        return cm.reversed() if reverse else cm


def list_all_nd_colormaps(custom_colormaps: dict[str, dict[str, Any]] | None = None) -> list[str]:
    """Return ordered list of selectable colormaps (Matplotlib classics + MetPlot builtins + custom)."""
    seen: set[str] = set()
    out: list[str] = []
    for name in list(MPL_EXTRA_CMAPS) + list(BUILTIN_COLORMAPS.keys()) + list((custom_colormaps or {}).keys()):
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _axis_title(dim_name: str, kind: str, units: str, is_dt: bool = False) -> str:
    """Format a descriptive axis title for Matplotlib."""
    if kind == "latitude":
        return "Latitude (°)"
    if kind == "longitude":
        return "Longitude (°)"
    if kind == "pressure":
        return f"Pressure ({units or 'hPa'})"
    if kind == "time":
        if is_dt:
            return "Valid Time (UTC)"
        if dim_name.lower() == "step":
            return f"Forecast Lead ({units or 'hours'})"
        return f"{dim_name} ({units})" if units else dim_name
    return f"{dim_name} ({units})" if units else dim_name


def _format_datetime_axis(axis: Any) -> None:
    """Apply clean concise datetime formatting to a Matplotlib X or Y axis."""
    locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
    formatter = mdates.ConciseDateFormatter(locator)
    axis.set_major_locator(locator)
    axis.set_major_formatter(formatter)


def _parse_optional_float(val: Any) -> float | None:
    """Parse an optional numeric field, returning None when blank or invalid."""
    if val is None or str(val).strip() == "":
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _apply_pressure_ticks(ax: Any, vals: np.ndarray) -> None:
    """Set standard meteorological hPa tick marks on a log-pressure vertical axis."""
    std_p = [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100, 50]
    ymin_p, ymax_p = float(np.nanmin(vals)), float(np.nanmax(vals))
    ticks = [p for p in std_p if ymin_p - 1 <= p <= ymax_p + 1]
    if ticks:
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(p) for p in ticks])


def render_nd_figure(
    plot_spec: dict[str, Any],
    dataset_mgr: Any,
    custom_colormaps: dict[str, dict[str, Any]] | None = None,
    dpi: int = 140,
    dark_mode: bool = True,
) -> dict[str, Any]:
    """Extract all layers and render a combined 1D or 2D Matplotlib figure to PNG bytes."""
    mode = str(plot_spec.get("mode") or "2d").lower()
    x_dim = str(plot_spec.get("x_dim") or "")
    y_dim = str(plot_spec.get("y_dim") or "") if mode == "2d" else None
    dim_controls = plot_spec.get("dim_controls") or {}
    layers_cfg = [l for l in (plot_spec.get("layers") or []) if l.get("visible", True)]
    if not layers_cfg:
        raise ValueError("Add at least one visible plot layer.")

    extracted: list[tuple[dict[str, Any], dict[str, Any]]] = []
    axis_slices = plot_spec.get("axis_slices")
    for lcfg in layers_cfg:
        sl = extract_nd_slice(
            dataset_mgr=dataset_mgr,
            var_key=str(lcfg["var_key"]),
            x_dim=x_dim,
            y_dim=y_dim,
            dim_controls=dim_controls,
            axis_slices=axis_slices,
        )
        extracted.append((lcfg, sl))

    fig_w = float(plot_spec.get("fig_w") or 10.5)
    fig_h = float(plot_spec.get("fig_h") or 6.0)
    bg_color = "#0b1120" if dark_mode else "#ffffff"
    ax_bg = "#0f172a" if dark_mode else "#f8fafc"
    fg_color = "#e2e8f0" if dark_mode else "#0f172a"
    grid_color = "#334155" if dark_mode else "#cbd5e1"

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi, facecolor=bg_color)
    try:
        ax.set_facecolor(ax_bg)
        ax.tick_params(colors=fg_color, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(grid_color)

        primary_sl = extracted[0][1]
        show_grid = bool(plot_spec.get("show_grid", True))
        invert_x = bool(plot_spec.get("invert_x", False))
        invert_y = bool(plot_spec.get("invert_y", False))
        log_y = bool(plot_spec.get("log_y", False))
        swap_1d = bool(plot_spec.get("swap_1d", False)) and mode == "1d"

        if mode == "2d":
            cbar_count = 0
            for idx, (lcfg, sl) in enumerate(extracted):
                ptype = str(lcfg.get("plot_type") or "contourf").lower()
                xv = sl["x_vals"]
                yv = sl["y_vals"]
                z = sl["data"]
                alpha = max(0.05, min(1.0, float(lcfg.get("opacity", 1.0))))
                n_levels = max(3, min(80, int(lcfg.get("levels") or 16)))

                finite = z[np.isfinite(z)]
                dmin = float(np.min(finite)) if finite.size else 0.0
                dmax = float(np.max(finite)) if finite.size else 1.0
                vmin = _parse_optional_float(lcfg.get("vmin"))
                vmax = _parse_optional_float(lcfg.get("vmax"))
                if bool(lcfg.get("symmetric", False)) and vmin is None and vmax is None:
                    lim = max(abs(dmin), abs(dmax), 1e-6)
                    vmin, vmax = -lim, lim
                else:
                    if vmin is None:
                        vmin = dmin
                    if vmax is None:
                        vmax = dmax
                if vmax <= vmin:
                    vmax = vmin + 1.0

                if ptype in ("contourf", "contourf_contour", "pcolormesh"):
                    cmap = resolve_matplotlib_cmap(
                        str(lcfg.get("cmap") or "RdBu_r"),
                        custom_colormaps=custom_colormaps,
                        reverse=bool(lcfg.get("cmap_reverse", False)),
                    )
                    if ptype in ("contourf", "contourf_contour"):
                        lvls = np.linspace(vmin, vmax, n_levels)
                        mappable = ax.contourf(xv, yv, z, levels=lvls, cmap=cmap, extend="both", alpha=alpha)
                    else:
                        mappable = ax.pcolormesh(xv, yv, z, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto", alpha=alpha)

                    if bool(lcfg.get("show_colorbar", idx == 0)):
                        pad = 0.02 + 0.09 * cbar_count
                        cb = fig.colorbar(mappable, ax=ax, pad=pad, fraction=0.04)
                        cb_lbl = sl["var_name"] + (f" [{sl['units']}]" if sl["units"] else "")
                        cb.set_label(cb_lbl, color=fg_color, fontsize=9)
                        cb.ax.tick_params(colors=fg_color, labelsize=8)
                        cb.outline.set_edgecolor(grid_color)
                        cbar_count += 1

                if ptype in ("contour", "contourf_contour"):
                    c_levels = max(3, min(80, int(lcfg.get("contour_levels") or n_levels)))
                    lvls = np.linspace(vmin, vmax, c_levels)
                    lw = float(lcfg.get("line_width") or 1.0)
                    color = str(lcfg.get("color") or ("#ffffff" if dark_mode else "#111827"))
                    lstyle = str(lcfg.get("line_style") or "solid")
                    show_labels = bool(lcfg.get("contour_labels", True))
                    line_alpha = min(1.0, alpha + 0.15) if ptype == "contourf_contour" else alpha
                    if lstyle == "solid_pos_dashed_neg":
                        pos_l = [v for v in lvls if v > 1e-9]
                        neg_l = [v for v in lvls if v < -1e-9]
                        if pos_l:
                            cs_p = ax.contour(xv, yv, z, levels=pos_l, colors=color, linewidths=lw, linestyles="solid", alpha=line_alpha)
                            if show_labels:
                                ax.clabel(cs_p, inline=True, fontsize=8, fmt="%g")
                        if neg_l:
                            cs_n = ax.contour(xv, yv, z, levels=neg_l, colors=color, linewidths=lw, linestyles="dashed", alpha=line_alpha)
                            if show_labels:
                                ax.clabel(cs_n, inline=True, fontsize=8, fmt="%g")
                    else:
                        cs = ax.contour(xv, yv, z, levels=lvls, colors=color, linewidths=lw, linestyles=lstyle, alpha=line_alpha)
                        if show_labels:
                            ax.clabel(cs, inline=True, fontsize=8, fmt="%g")

            ax.set_xlabel(_axis_title(primary_sl["x_dim"], primary_sl["x_kind"], primary_sl["x_units"], primary_sl["x_is_dt"]), color=fg_color, fontsize=10)
            ax.set_ylabel(_axis_title(primary_sl["y_dim"], primary_sl["y_kind"], primary_sl["y_units"], primary_sl["y_is_dt"]), color=fg_color, fontsize=10)
            if primary_sl["x_is_dt"]:
                _format_datetime_axis(ax.xaxis)
            if primary_sl["y_is_dt"]:
                _format_datetime_axis(ax.yaxis)
            if log_y and np.nanmin(primary_sl["y_vals"]) > 0:
                ax.set_yscale("log")
                if primary_sl["y_kind"] == "pressure":
                    _apply_pressure_ticks(ax, primary_sl["y_vals"])
            if invert_x:
                ax.invert_xaxis()
            if invert_y:
                ax.invert_yaxis()
            if show_grid:
                ax.grid(True, color=grid_color, linestyle="--", linewidth=0.5, alpha=0.45)

        else:
            ax_right: Any = None
            legend_handles: list[Any] = []
            legend_labels: list[str] = []
            color_cursor = 0

            for idx, (lcfg, sl) in enumerate(extracted):
                use_right = bool(lcfg.get("right_axis", False)) and not swap_1d and idx > 0
                target_ax = ax
                if use_right:
                    if ax_right is None:
                        ax_right = ax.twinx()
                        ax_right.tick_params(colors=fg_color, labelsize=9)
                        for sp in ax_right.spines.values():
                            sp.set_color(grid_color)
                    target_ax = ax_right

                ptype = str(lcfg.get("plot_type") or "line").lower()
                alpha = max(0.05, min(1.0, float(lcfg.get("opacity", 1.0))))
                lw = float(lcfg.get("line_width") or 2.0)
                lstyle = str(lcfg.get("line_style") or "solid")
                base_color = str(lcfg.get("color") or SERIES_PALETTE[color_cursor % len(SERIES_PALETTE)])
                xv = sl["x_vals"]

                if sl["mode"] == "1d_series":
                    for si, s_lbl in enumerate(sl["series_labels"]):
                        yv = sl["data"][si]
                        c_i = SERIES_PALETTE[(color_cursor + si) % len(SERIES_PALETTE)]
                        px, py = (yv, xv) if swap_1d else (xv, yv)
                        marker = "o" if ptype == "line_markers" else None
                        ms = 4 if marker else None
                        h = target_ax.plot(
                            px,
                            py,
                            color=c_i,
                            linewidth=lw,
                            linestyle=lstyle,
                            alpha=alpha,
                            marker=marker,
                            markersize=ms,
                            label=f"{sl['var_name']} ({s_lbl})",
                        )[0]
                        legend_handles.append(h)
                        legend_labels.append(f"{sl['var_name']} ({s_lbl})")
                    color_cursor += len(sl["series_labels"])
                    continue

                yv = sl["data"]
                lbl = sl["var_name"] + (f" [{sl['units']}]" if sl["units"] else "")
                px, py = (yv, xv) if swap_1d else (xv, yv)

                if ptype == "bar" and not swap_1d:
                    diffs = np.diff(xv)
                    width = float(np.median(diffs)) * 0.72 if diffs.size > 0 and np.median(diffs) > 0 else 0.6
                    h = target_ax.bar(xv, yv, width=width, color=base_color, alpha=alpha * 0.85, label=lbl)
                    legend_handles.append(h)
                    legend_labels.append(lbl)
                elif ptype == "scatter":
                    h = target_ax.scatter(px, py, color=base_color, alpha=alpha, s=max(12, lw * 12), label=lbl)
                    legend_handles.append(h)
                    legend_labels.append(lbl)
                elif ptype == "anomaly_fill" and not swap_1d:
                    target_ax.axhline(0.0, color=grid_color, linewidth=1.0, linestyle="--")
                    target_ax.fill_between(xv, 0.0, yv, where=(yv >= 0), interpolate=True, color="#ef4444", alpha=0.38 * alpha)
                    target_ax.fill_between(xv, 0.0, yv, where=(yv < 0), interpolate=True, color="#3b82f6", alpha=0.38 * alpha)
                    h = target_ax.plot(xv, yv, color=base_color, linewidth=lw, linestyle=lstyle, alpha=alpha, label=lbl)[0]
                    legend_handles.append(h)
                    legend_labels.append(lbl)
                elif ptype == "area" and not swap_1d:
                    baseline = float(np.nanmin(yv)) if np.any(np.isfinite(yv)) else 0.0
                    target_ax.fill_between(xv, baseline, yv, color=base_color, alpha=0.28 * alpha)
                    h = target_ax.plot(xv, yv, color=base_color, linewidth=lw, linestyle=lstyle, alpha=alpha, label=lbl)[0]
                    legend_handles.append(h)
                    legend_labels.append(lbl)
                else:
                    marker = "o" if ptype == "line_markers" else None
                    ms = 4.5 if marker else None
                    h = target_ax.plot(
                        px,
                        py,
                        color=base_color,
                        linewidth=lw,
                        linestyle=lstyle,
                        alpha=alpha,
                        marker=marker,
                        markersize=ms,
                        label=lbl,
                    )[0]
                    legend_handles.append(h)
                    legend_labels.append(lbl)

                if use_right and ax_right is not None:
                    ax_right.set_ylabel(lbl, color=base_color, fontsize=10)
                color_cursor += 1

            x_title = _axis_title(primary_sl["x_dim"], primary_sl["x_kind"], primary_sl["x_units"], primary_sl["x_is_dt"])
            v_title = primary_sl["var_name"] + (f" [{primary_sl['units']}]" if primary_sl["units"] else "")
            if swap_1d:
                ax.set_xlabel(v_title, color=fg_color, fontsize=10)
                ax.set_ylabel(x_title, color=fg_color, fontsize=10)
                if primary_sl["x_is_dt"]:
                    _format_datetime_axis(ax.yaxis)
                if log_y and np.nanmin(primary_sl["x_vals"]) > 0:
                    ax.set_yscale("log")
                    if primary_sl["x_kind"] == "pressure":
                        _apply_pressure_ticks(ax, primary_sl["x_vals"])
            else:
                ax.set_xlabel(x_title, color=fg_color, fontsize=10)
                ax.set_ylabel(v_title, color=fg_color, fontsize=10)
                if primary_sl["x_is_dt"]:
                    _format_datetime_axis(ax.xaxis)
                if log_y:
                    ax.set_yscale("log")

            if invert_x:
                ax.invert_xaxis()
            if invert_y:
                ax.invert_yaxis()
            if show_grid:
                ax.grid(True, color=grid_color, linestyle="--", linewidth=0.5, alpha=0.5)
            if legend_handles:
                leg = ax.legend(
                    legend_handles,
                    legend_labels,
                    loc="best",
                    fontsize=8,
                    facecolor=ax_bg,
                    edgecolor=grid_color,
                    labelcolor=fg_color,
                    ncol=1 if len(legend_handles) <= 8 else 2,
                )
                leg.get_frame().set_alpha(0.88)

        custom_title = str(plot_spec.get("title") or "").strip()
        if custom_title:
            title_str = custom_title
        else:
            layer_names = " + ".join(sl["var_name"] for _, sl in extracted)
            axes_desc = f"{primary_sl['x_dim']} × {primary_sl['y_dim']}" if mode == "2d" else primary_sl["x_dim"]
            tags = primary_sl.get("reduction_tags") or []
            sub_str = f"  [{', '.join(tags)}]" if tags else ""
            title_str = f"{layer_names}  ({axes_desc}){sub_str}"

        ax.set_title(title_str, color=fg_color, fontsize=11, fontweight="bold", pad=10)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor=bg_color, bbox_inches="tight")
        png_bytes = buf.getvalue()
    finally:
        plt.close(fig)

    summary_rows = [
        {
            "var_name": sl["var_name"],
            "units": sl["units"],
            "plot_type": str(lcfg.get("plot_type") or ""),
            **sl["stats"],
        }
        for lcfg, sl in extracted
    ]
    return {
        "png_bytes": png_bytes,
        "title": title_str,
        "summary": summary_rows,
        "extracted": [sl for _, sl in extracted],
    }


def export_nd_slices_to_netcdf(extracted_slices: list[dict[str, Any]], dest_path: str | Path) -> Path:
    """Save all extracted 1D/2D plot layers into a single NetCDF4 file."""
    data_vars: dict[str, xr.DataArray] = {}
    seen: set[str] = set()
    for idx, sl in enumerate(extracted_slices):
        da = sl["dataarray"]
        name = str(sl["var_name"] or f"layer_{idx + 1}")
        cand = name
        n = 2
        while cand in seen:
            cand = f"{name}_{n}"
            n += 1
        seen.add(cand)
        data_vars[cand] = da.astype(np.float32).rename(cand)
    ds = xr.Dataset(data_vars)
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(str(target))
    return target


def export_nd_slice_to_csv(extracted_slice: dict[str, Any], dest_path: str | Path) -> Path:
    """Export the primary extracted 1D or 2D slice into a tidy CSV file."""
    target = Path(dest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = extracted_slice["mode"]
    with open(target, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if mode == "2d":
            writer.writerow([f"{extracted_slice['y_dim']} \\ {extracted_slice['x_dim']}"] + list(extracted_slice["x_labels"]))
            grid = extracted_slice["data"]
            for yi, y_lbl in enumerate(extracted_slice["y_labels"]):
                writer.writerow([y_lbl] + [f"{v:.6g}" if np.isfinite(v) else "" for v in grid[yi]])
        elif mode == "1d_series":
            writer.writerow([extracted_slice["x_dim"]] + list(extracted_slice["series_labels"]))
            arr2d = extracted_slice["data"]
            for xi, x_lbl in enumerate(extracted_slice["x_labels"]):
                writer.writerow([x_lbl] + [f"{arr2d[si, xi]:.6g}" if np.isfinite(arr2d[si, xi]) else "" for si in range(arr2d.shape[0])])
        else:
            writer.writerow([extracted_slice["x_dim"], extracted_slice["var_name"]])
            vec = extracted_slice["data"]
            for xi, x_lbl in enumerate(extracted_slice["x_labels"]):
                writer.writerow([x_lbl, f"{vec[xi]:.6g}" if np.isfinite(vec[xi]) else ""])
    return target
