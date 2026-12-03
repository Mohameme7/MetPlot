"""Backend data loader (xarray/cfgrib), CPT parser, and video/GIF exporter for MetPlot."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from PIL import Image

logger = logging.getLogger(__name__)

# Built-in colormaps (pure RGB stops in 0..255, zero matplotlib dependency)
BUILTIN_COLORMAPS: dict[str, list[list[float]]] = {
    "Turbo": [
        [0.00, 48, 18, 59], [0.10, 69, 91, 205], [0.20, 62, 155, 254],
        [0.30, 24, 215, 203], [0.40, 72, 248, 130], [0.50, 164, 252, 60],
        [0.60, 226, 220, 56], [0.70, 254, 163, 49], [0.80, 239, 89, 17],
        [0.90, 194, 36, 3], [1.00, 122, 4, 3],
    ],
    "Viridis": [
        [0.00, 68, 1, 84], [0.13, 72, 40, 120], [0.25, 62, 74, 137],
        [0.38, 49, 104, 142], [0.50, 38, 130, 142], [0.63, 31, 158, 137],
        [0.75, 53, 183, 121], [0.88, 109, 205, 89], [1.00, 253, 231, 37],
    ],
    "Plasma": [
        [0.00, 13, 8, 135], [0.14, 75, 3, 161], [0.29, 125, 3, 168],
        [0.43, 168, 34, 150], [0.57, 203, 70, 121], [0.71, 229, 107, 93],
        [0.86, 248, 148, 65], [1.00, 240, 249, 33],
    ],
    "Inferno": [
        [0.00, 0, 0, 4], [0.14, 40, 11, 84], [0.29, 101, 21, 110],
        [0.43, 159, 42, 99], [0.57, 212, 72, 66], [0.71, 245, 125, 21],
        [0.86, 250, 193, 39], [1.00, 252, 255, 164],
    ],
    "Coolwarm": [
        [0.00, 59, 76, 192], [0.17, 103, 136, 238], [0.33, 154, 186, 254],
        [0.50, 221, 221, 221], [0.67, 246, 183, 156], [0.83, 226, 105, 82],
        [1.00, 180, 4, 38],
    ],
    "RdBu_r (Temp)": [
        [0.00, 5, 48, 97], [0.125, 33, 102, 172], [0.25, 67, 147, 195],
        [0.375, 146, 197, 222], [0.50, 247, 247, 247], [0.625, 244, 165, 130],
        [0.75, 214, 96, 77], [0.875, 178, 24, 43], [1.00, 103, 0, 31],
    ],
    "Rainbow / Jet": [
        [0.00, 0, 0, 128], [0.15, 0, 0, 255], [0.35, 0, 255, 255],
        [0.50, 0, 255, 0], [0.65, 255, 255, 0], [0.85, 255, 0, 0],
        [1.00, 128, 0, 0],
    ],
    "Blues (Precip)": [
        [0.00, 247, 251, 255], [0.20, 198, 219, 239], [0.40, 107, 174, 214],
        [0.60, 33, 113, 181], [0.80, 8, 69, 148], [1.00, 8, 30, 85],
    ],
    "YlGnBu": [
        [0.00, 255, 255, 217], [0.20, 199, 233, 180], [0.40, 65, 182, 196],
        [0.60, 29, 145, 192], [0.80, 34, 94, 168], [1.00, 8, 29, 88],
    ],
    "Spectral_r": [
        [0.00, 94, 79, 162], [0.14, 50, 136, 189], [0.29, 102, 194, 165],
        [0.43, 171, 221, 164], [0.57, 254, 224, 139], [0.71, 253, 174, 97],
        [0.86, 244, 109, 67], [1.00, 158, 1, 66],
    ],
    "NWS Reflectivity": [
        [0.00, 4, 233, 231], [0.12, 1, 159, 244], [0.24, 3, 0, 244],
        [0.36, 2, 253, 2], [0.48, 1, 197, 1], [0.58, 0, 142, 0],
        [0.68, 253, 248, 2], [0.76, 229, 188, 0], [0.84, 253, 149, 0],
        [0.90, 253, 0, 0], [0.95, 212, 0, 0], [1.00, 248, 0, 253],
    ],
}


def _parse_rgb_token(tokens: list[str]) -> tuple[float, float, float] | None:
    """Parse either 'r/g/b' or three separate 'r', 'g', 'b' tokens."""
    if len(tokens) == 1 and "/" in tokens[0]:
        parts = tokens[0].split("/")
        if len(parts) == 3:
            return float(parts[0]), float(parts[1]), float(parts[2])
    elif len(tokens) == 3:
        return float(tokens[0]), float(tokens[1]), float(tokens[2])
    return None


def parse_cpt_text(cpt_text: str, name: str = "Custom CPT") -> dict[str, Any]:
    """Parse a GMT/GRASS .cpt file into normalized stops + native z-bounds (no matplotlib)."""
    raw_points: list[tuple[float, float, float, float]] = []

    for raw_line in cpt_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line[0] in ("B", "F", "N", "b", "f", "n") and (len(line) == 1 or line[1].isspace()):
            continue

        parts = re.split(r"\s+", line)
        # Format A: z0 r0 g0 b0 z1 r1 g1 b1 (8 tokens)
        if len(parts) >= 8:
            try:
                z0 = float(parts[0])
                r0, g0, b0 = float(parts[1]), float(parts[2]), float(parts[3])
                z1 = float(parts[4])
                r1, g1, b1 = float(parts[5]), float(parts[6]), float(parts[7])
                raw_points.append((z0, r0, g0, b0))
                raw_points.append((z1, r1, g1, b1))
                continue
            except ValueError:
                pass

        # Format B: z0 r0/g0/b0 z1 r1/g1/b1 (4 tokens)
        if len(parts) >= 4:
            try:
                z0 = float(parts[0])
                rgb0 = _parse_rgb_token([parts[1]])
                z1 = float(parts[2])
                rgb1 = _parse_rgb_token([parts[3]])
                if rgb0 and rgb1:
                    raw_points.append((z0, *rgb0))
                    raw_points.append((z1, *rgb1))
                    continue
            except ValueError:
                pass

    if len(raw_points) < 2:
        raise ValueError("No valid color stops found in CPT file.")

    # Deduplicate consecutive identical points while preserving sharp step transitions
    z_vals = [p[0] for p in raw_points]
    zmin, zmax = min(z_vals), max(z_vals)
    span = (zmax - zmin) if zmax > zmin else 1.0

    # If RGB values are in 0..1 scale, upscale to 0..255
    max_c = max(max(p[1], p[2], p[3]) for p in raw_points)
    scale = 255.0 if max_c <= 1.0 else 1.0

    stops: list[list[float]] = []
    for z, r, g, b in sorted(raw_points, key=lambda x: x[0]):
        t = max(0.0, min(1.0, (z - zmin) / span))
        entry = [round(t, 6), round(r * scale, 2), round(g * scale, 2), round(b * scale, 2)]
        if not stops or stops[-1] != entry:
            stops.append(entry)

    return {
        "name": name,
        "stops": stops,
        "vmin": zmin,
        "vmax": zmax,
    }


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
            if np.issubdtype(arr.dtype, np.datetime64):
                v = arr.flat[0] if arr.ndim > 0 else arr.item()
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


class DatasetManager:
    """Manages loaded xarray datasets (NetCDF or GRIB via cfgrib) for WebGL plotting."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.file_path: str | None = None
        self.datasets: list[xr.Dataset] = []
        self.variables: dict[str, VariableEntry] = {}
        self._global_minmax_cache: dict[tuple, tuple[float, float]] = {}
        self._grid_geom_cache: dict[str, tuple[float, float, float, float, bool, np.ndarray | None, bool]] = {}
        self._frame_cache: OrderedDict[tuple, tuple[bytes, dict[str, Any]]] = OrderedDict()
        self._frame_cache_bytes: int = 0
        self._frame_cache_max_bytes: int = 192 * 1024 * 1024  # 192 MB LRU cap

    def close(self) -> None:
        with self._lock:
            for ds in self.datasets:
                try:
                    ds.close()
                except Exception:
                    pass
            self.datasets = []
            self.variables = {}
            self._global_minmax_cache = {}
            self._grid_geom_cache = {}
            self._frame_cache.clear()
            self._frame_cache_bytes = 0
            self.file_path = None

    def _register_dataarray(
        self,
        ds_idx: int,
        gname: str,
        vname: str,
        da: xr.DataArray,
        multi_group: bool = False,
        suffix_note: str = "",
        key_override: str | None = None,
    ) -> str | None:
        lat_dim = _find_coord_name(da, ("latitude", "lat", "y"))
        lon_dim = _find_coord_name(da, ("longitude", "lon", "x"))
        if not lat_dim or not lon_dim:
            return None
        if da.sizes[lat_dim] < 2 or da.sizes[lon_dim] < 2:
            return None

        # If both 'time' (init run) and 'step' (forecast hour) are dims, use 'step'
        # as the timeline slider so 'time' (model runs) becomes a dynamic extra_dim!
        time_dim = _find_coord_name(da, ("valid_time", "step", "time", "forecast_time"))
        other_dims = [str(d) for d in da.dims if d not in (lat_dim, lon_dim, time_dim)]

        times: list[str] = _resolve_time_labels(da, time_dim)

        # Dynamically capture ALL non-geo, non-time dimensions (ensembles, init runs, levels, depth, etc.)
        extra_dims: list[dict[str, Any]] = []
        for dim_name in other_dims:
            dcoord = da.coords[dim_name] if dim_name in da.coords else None
            dunits = ""
            if dcoord is not None:
                dunits = str(dcoord.attrs.get("units", ""))
                vals_arr = dcoord.values
                if np.issubdtype(vals_arr.dtype, np.datetime64) or np.issubdtype(vals_arr.dtype, np.timedelta64):
                    dvals = [_format_time_label(v) for v in vals_arr]
                    dunits = ""
                else:
                    dvals = [f"{v:g}" if isinstance(v, (float, np.floating)) else str(v) for v in vals_arr]
            else:
                dvals = [str(i) for i in range(da.sizes[dim_name])]
            extra_dims.append({
                "dim": dim_name,
                "units": dunits,
                "values": dvals,
            })

        level_dim = extra_dims[0]["dim"] if extra_dims else None
        levels = extra_dims[0]["values"] if extra_dims else []
        level_units = extra_dims[0]["units"] if extra_dims else ""

        long_name = str(da.attrs.get("long_name") or da.attrs.get("GRIB_name") or vname)
        units = str(da.attrs.get("units") or da.attrs.get("GRIB_units") or "")
        level_type = str(da.attrs.get("GRIB_typeOfLevel") or gname)
        key = key_override or f"{ds_idx}:{vname}"
        label = f"{vname} — {long_name}"
        if units:
            label += f" [{units}]"
        if multi_group and level_type and level_type != "root":
            label += f" ({level_type})"
        if extra_dims:
            dims_summary = ", ".join(f"{ed['dim']}({len(ed['values'])})" for ed in extra_dims)
            label += f" [{dims_summary}]"
        if suffix_note:
            label += suffix_note

        self.variables[key] = VariableEntry(
            key=key,
            var_name=str(vname),
            ds_index=ds_idx,
            group_name=gname,
            label=label,
            units=units,
            lat_dim=lat_dim,
            lon_dim=lon_dim,
            time_dim=time_dim,
            level_dim=level_dim,
            times=times,
            levels=levels,
            level_units=level_units,
            extra_dims=extra_dims,
        )
        return key

    def load_file(self, path: str | Path, append: bool = False) -> dict[str, Any]:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if not append:
            self.close()

        ext = path.suffix.lower()
        loaded: list[tuple[str, xr.Dataset]] = []

        if ext in (".grib", ".grib2", ".grb", ".grb2"):
            import hashlib
            import cfgrib
            from MetPlot.Interpolation import consolidate_grib_datasets

            # Cache the cfgrib index in ~/.metplot_cache/grib_idx so multi-hypercube
            # files (like ensembles with cf+pf) scan the GRIB once instead of N times
            # and never leave .idx files next to the user's GRIB file.
            st = path.stat()
            sig = hashlib.md5(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
            idx_dir = Path.home() / ".metplot_cache" / "grib_idx"
            idx_dir.mkdir(parents=True, exist_ok=True)
            idx_path = str(idx_dir / f"{sig}.idx")

            raw_dsets = cfgrib.open_datasets(
                str(path),
                backend_kwargs={"indexpath": idx_path},
            )
            # Only run eager consolidation if a variable is fragmented across multiple
            # 0D-step hypercubes (e.g. ECMWF tp); otherwise keep cfgrib datasets lazy (<0.5s open!).
            single_step_counts: dict[str, int] = {}
            for ds in raw_dsets:
                if "step" not in ds.dims and "valid_time" not in ds.dims and "time" not in ds.dims:
                    for vn in ds.data_vars:
                        single_step_counts[str(vn)] = single_step_counts.get(str(vn), 0) + 1
            needs_consolidation = any(c > 1 for c in single_step_counts.values())
            dsets = consolidate_grib_datasets(raw_dsets) if needs_consolidation else raw_dsets
            for i, ds in enumerate(dsets):
                gname = self._infer_group_name(ds, i)
                loaded.append((gname, ds))
        else:
            root_ds = xr.open_dataset(str(path))
            if len(root_ds.data_vars) > 0:
                loaded.append(("root", root_ds))
            else:
                root_ds.close()
                try:
                    import netCDF4

                    with netCDF4.Dataset(str(path), "r") as nc:
                        groups = list(nc.groups.keys())
                    for g in groups:
                        gds = xr.open_dataset(str(path), group=g)
                        if len(gds.data_vars) > 0:
                            loaded.append((g, gds))
                        else:
                            gds.close()
                except Exception as exc:
                    raise RuntimeError(f"Could not read NetCDF groups from {path}: {exc}") from exc

        if not loaded:
            raise ValueError(f"No gridded variables found in {path.name}")

        with self._lock:
            base_idx = len(self.datasets) if append else 0
            if not append or not self.file_path:
                self.file_path = str(path)
            else:
                self.file_path = f"{self.file_path} + {path.name}"
            self.datasets.extend([ds for _, ds in loaded])
            if not append:
                self.variables = {}
                self._global_minmax_cache = {}

            for local_idx, (gname, ds) in enumerate(loaded):
                ds_idx = base_idx + local_idx
                for vname, da in ds.data_vars.items():
                    self._register_dataarray(
                        ds_idx=ds_idx,
                        gname=gname,
                        vname=str(vname),
                        da=da,
                        multi_group=(len(loaded) > 1 or append),
                        suffix_note=(f" · {path.name}" if append else ""),
                    )

            if not self.variables:
                has_unstructured = any(
                    any(d in ds.dims for d in ("values", "ncells", "cell"))
                    for ds in self.datasets
                )
                if has_unstructured:
                    raise ValueError(
                        f"{path.name} is an unstructured ICON grid. Regrid it to 0.125° or 0.25° on the Process page first."
                    )
                raise ValueError(f"No 2D lat/lon variables found in {path.name}")

            return self.get_metadata()

    def _detect_model_hint(self) -> str | None:
        """Best-effort detection of which weather model produced the loaded dataset."""
        tokens: list[str] = []
        if self.file_path:
            tokens.append(Path(self.file_path).name.lower())
        for ds in self.datasets:
            for k in ("GRIB_centre", "centre", "institution", "source", "title", "model"):
                val = ds.attrs.get(k)
                if val:
                    tokens.append(str(val).lower())
            for v in ds.data_vars.values():
                for k in ("GRIB_centre", "GRIB_centreDescription"):
                    val = v.attrs.get(k)
                    if val:
                        tokens.append(str(val).lower())
                break
        blob = " ".join(tokens)
        if "aifs" in blob:
            return "ECMWF AIFS 0.25°"
        if "ecmwf" in blob or "ecmf" in blob or "ifs" in blob:
            if "0p1" in blob or "0.1" in blob:
                return "ECMWF IFS 0.1°"
            return "ECMWF IFS 0.25°"
        if "icon" in blob or "edzw" in blob or "dwd" in blob:
            return "ICON"
        if "geps" in blob:
            return "GEPS"
        if "gem" in blob or "cwao" in blob or "cmc" in blob:
            return "GEM"
        if "gfs" in blob or "kwbc" in blob or "ncep" in blob:
            return "GFS"
        return None

    def resolve_uid_extras(
        self,
        uid: str,
        preset_store: Any = None,
        matched_var_name: str = "",
    ) -> dict[str, Any]:
        """Return user-configured per-model extra options (scale, offset, unit) for a Unified ID."""
        if preset_store is None or uid not in preset_store.unified_ids:
            return {}
        models_map = preset_store.unified_ids[uid].get("models") or {}
        if not models_map:
            return {}

        def _extract(entry: dict) -> dict[str, Any]:
            out: dict[str, Any] = {}
            if entry.get("scale") is not None:
                out["scale"] = float(entry["scale"])
            if entry.get("offset") is not None:
                out["offset"] = float(entry["offset"])
            if entry.get("unit"):
                out["unit"] = str(entry["unit"])
            return out

        hint = self._detect_model_hint()
        if hint and hint in models_map:
            ex = _extract(models_map[hint])
            if ex:
                return ex
            # If ECMWF IFS 0.25° didn't have extras, check sibling ECMWF IFS 0.1°
            if hint.startswith("ECMWF IFS"):
                for alt in ("ECMWF IFS 0.1°", "ECMWF IFS 0.25°"):
                    if alt in models_map:
                        ex = _extract(models_map[alt])
                        if ex:
                            return ex

        # Fallback: match by model's plot_var or variable name if unique
        if matched_var_name:
            mv = matched_var_name.lower()
            for entry in models_map.values():
                pv = (entry.get("plot_var") or "").lower()
                vv = (entry.get("variable") or "").lower()
                if mv in (pv, vv):
                    ex = _extract(entry)
                    if ex:
                        return ex
        return {}

    def resolve_var_for_preset(
        self,
        var_or_uid: str,
        preset_store: Any = None,
    ) -> tuple[str | None, dict[str, int]]:
        """Resolve a variable name, key, or Unified Parameter ID into (var_key, dim_indices)."""
        with self._lock:
            if var_or_uid in self.variables:
                return var_or_uid, {}

            # Direct var_name match (case-insensitive)
            low = var_or_uid.lower()
            for key, e in self.variables.items():
                if e.var_name.lower() == low:
                    return key, {}

            # Unified ID match
            if preset_store is not None and var_or_uid in preset_store.unified_ids:
                uid_cfg = preset_store.unified_ids[var_or_uid]
                pm = uid_cfg.get("plot_match") or {}
                cand_names = [str(v).lower() for v in pm.get("vars", [])]
                for m_entry in (uid_cfg.get("models") or {}).values():
                    for fld in ("plot_var", "variable"):
                        val = (m_entry.get(fld) or "").strip().lower()
                        if val and val not in cand_names:
                            cand_names.append(val)
                target_lvl = pm.get("level_value")
                for key, e in self.variables.items():
                    if e.var_name.lower() in cand_names:
                        dim_indices: dict[str, int] = {}
                        if target_lvl is not None:
                            for ed in e.extra_dims:
                                if ed["dim"].lower() in ("isobaricinhpa", "level", "plev", "isobaric"):
                                    try:
                                        vals = [float(v) for v in ed["values"]]
                                        best_i = int(np.argmin([abs(v - float(target_lvl)) for v in vals]))
                                        dim_indices[ed["dim"]] = best_i
                                    except ValueError:
                                        pass
                        return key, dim_indices
            return None, {}

    def add_formula_variable(
        self,
        name: str,
        expression: str,
        units: str = "",
        preset_store: Any = None,
    ) -> tuple[str, dict[str, Any]]:
        """Evaluate a mathematical/xarray formula and register the result as a live variable."""
        from presets_and_formulas import evaluate_formula

        safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_") or "formula_var"
        with self._lock:
            if not self.variables:
                raise ValueError("Load a NetCDF or GRIB file before evaluating formulas.")

            env_vars: dict[str, xr.DataArray] = {}
            for key, entry in self.variables.items():
                da = self.datasets[entry.ds_index][entry.var_name]
                if entry.var_name not in env_vars:
                    env_vars[entry.var_name] = da

            # Also expose Unified Parameter IDs (e.g. u500 -> sel(u, isobaricInhPa=500))
            # and apply any user-configured per-model scale/offset automatically.
            if preset_store is not None:
                for uid, cfg in preset_store.unified_ids.items():
                    if uid in env_vars:
                        continue
                    vk, didx = self.resolve_var_for_preset(uid, preset_store)
                    if vk is not None:
                        entry = self.variables[vk]
                        da = self.datasets[entry.ds_index][entry.var_name]
                        if didx:
                            da = da.isel(didx)
                        extras = self.resolve_uid_extras(uid, preset_store, entry.var_name)
                        sc = extras.get("scale")
                        off = extras.get("offset")
                        if sc is not None and abs(sc - 1.0) > 1e-12:
                            da = da * sc
                        if off is not None and abs(off) > 1e-12:
                            da = da + off
                        env_vars[uid] = da

            result_da = evaluate_formula(expression, env_vars)
            result_da = result_da.rename(safe_name)
            result_da.attrs["long_name"] = f"{name} ({expression})"
            if units:
                result_da.attrs["units"] = units

            virt_ds = result_da.to_dataset(name=safe_name)
            ds_idx = len(self.datasets)
            self.datasets.append(virt_ds)
            key = self._register_dataarray(
                ds_idx=ds_idx,
                gname="formula",
                vname=safe_name,
                da=virt_ds[safe_name],
                multi_group=True,
                key_override=f"formula:{safe_name}",
            )
            if not key:
                raise ValueError("Formula result does not have 2D latitude/longitude dimensions.")
            # Clear cached geometry/minmax/frames if overwriting an existing formula name
            self._grid_geom_cache.pop(key, None)
            self._global_minmax_cache = {k: v for k, v in self._global_minmax_cache.items() if k[0] != key}
            for ck in [k for k in self._frame_cache if k[0] == key]:
                old_payload, _ = self._frame_cache.pop(ck)
                self._frame_cache_bytes -= len(old_payload)
            return key, self.get_metadata()

    def _register_derived(self, da: xr.DataArray, gname: str, safe_name: str, units: str = "") -> tuple[str, dict[str, Any]]:
        if units:
            da = da.assign_attrs({**da.attrs, "units": units})
        virt_ds = da.to_dataset(name=safe_name)
        ds_idx = len(self.datasets)
        self.datasets.append(virt_ds)
        key = self._register_dataarray(
            ds_idx=ds_idx,
            gname=gname,
            vname=safe_name,
            da=virt_ds[safe_name],
            multi_group=True,
            key_override=f"{gname}:{safe_name}",
        )
        if not key:
            raise ValueError("Derived result does not have 2D latitude/longitude dimensions.")
        self._grid_geom_cache.pop(key, None)
        self._global_minmax_cache = {k: v for k, v in self._global_minmax_cache.items() if k[0] != key}
        for ck in [k for k in self._frame_cache if k[0] == key]:
            old_payload, _ = self._frame_cache.pop(ck)
            self._frame_cache_bytes -= len(old_payload)
        return key, self.get_metadata()

    def add_diff_variable(
        self,
        var_key_a: str,
        var_key_b: str,
        dim_a: dict[str, int] | None = None,
        dim_b: dict[str, int] | None = None,
        custom_name: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Auto-regrid Model B onto Model A's lat/lon grid and register (A - B) as a live variable."""
        with self._lock:
            ea = self.variables.get(var_key_a)
            eb = self.variables.get(var_key_b)
            if ea is None or eb is None:
                raise ValueError("Both Variable A and Variable B must be loaded.")

            da_a = self.datasets[ea.ds_index][ea.var_name]
            da_b = self.datasets[eb.ds_index][eb.var_name]

            # Slice any non-time extra dims so 2D/3D diff works cleanly
            for d_map, entry, is_a in ((dim_a or {}, ea, True), (dim_b or {}, eb, False)):
                target = da_a if is_a else da_b
                for ed in entry.extra_dims:
                    dn = ed["dim"]
                    if dn in target.dims:
                        idx = max(0, min(target.sizes[dn] - 1, int(d_map.get(dn, 0))))
                        target = target.isel({dn: idx}, drop=True)
                if is_a:
                    da_a = target
                else:
                    da_b = target

            def _norm_geo(da: xr.DataArray, lat_d: str, lon_d: str) -> xr.DataArray:
                # Normalize longitude to [-180, 180] and sort both lat & lon ascending
                if lon_d in da.coords:
                    lons = np.asarray(da[lon_d].values, dtype=np.float64)
                    if np.nanmax(lons) > 180.001:
                        lons = ((lons + 180.0) % 360.0) - 180.0
                        da = da.assign_coords({lon_d: lons})
                    da = da.sortby(lon_d)
                if lat_d in da.coords:
                    da = da.sortby(lat_d)
                return da

            da_a = _norm_geo(da_a, ea.lat_dim, ea.lon_dim)
            da_b = _norm_geo(da_b, eb.lat_dim, eb.lon_dim)

            # Align time dimension if both have time
            if ea.time_dim and eb.time_dim and ea.time_dim in da_a.dims and eb.time_dim in da_b.dims:
                n_t = min(da_a.sizes[ea.time_dim], da_b.sizes[eb.time_dim])
                da_a = da_a.isel({ea.time_dim: slice(0, n_t)})
                da_b = da_b.isel({eb.time_dim: slice(0, n_t)})
                if eb.time_dim != ea.time_dim:
                    da_b = da_b.rename({eb.time_dim: ea.time_dim})
                da_b = da_b.assign_coords({ea.time_dim: da_a[ea.time_dim]})

            # Auto-regrid B onto A's spatial grid if dimensions or coordinates differ
            same_grid = (
                ea.lat_dim in da_a.coords and eb.lat_dim in da_b.coords
                and ea.lon_dim in da_a.coords and eb.lon_dim in da_b.coords
                and da_a.sizes[ea.lat_dim] == da_b.sizes[eb.lat_dim]
                and da_a.sizes[ea.lon_dim] == da_b.sizes[eb.lon_dim]
                and np.allclose(da_a[ea.lat_dim].values, da_b[eb.lat_dim].values, atol=1e-3)
                and np.allclose(da_a[ea.lon_dim].values, da_b[eb.lon_dim].values, atol=1e-3)
            )
            if not same_grid:
                da_b = da_b.interp(
                    {eb.lat_dim: da_a[ea.lat_dim].values, eb.lon_dim: da_a[ea.lon_dim].values},
                    method="linear",
                )
            if eb.lat_dim != ea.lat_dim:
                da_b = da_b.rename({eb.lat_dim: ea.lat_dim})
            if eb.lon_dim != ea.lon_dim:
                da_b = da_b.rename({eb.lon_dim: ea.lon_dim})
            da_b = da_b.assign_coords({ea.lat_dim: da_a[ea.lat_dim], ea.lon_dim: da_a[ea.lon_dim]})

            diff_da = (da_a.astype(np.float32) - da_b.astype(np.float32))
            diff_da.attrs = {"long_name": custom_name or f"{ea.var_name} - {eb.var_name}", "units": ea.units}
            base = custom_name or f"{ea.var_name}_minus_{eb.var_name}"
            safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", base.strip()).strip("_") or "model_diff"
            return self._register_derived(diff_da, "diff", safe_name, units=ea.units)

    def add_ensemble_stat_variable(
        self,
        var_key: str,
        stat_type: str = "mean",
        ens_dim: str | None = None,
        threshold: float = 0.0,
        op: str = ">",
        scale: float = 1.0,
        offset: float = 0.0,
        custom_name: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Compute Ensemble Mean, Spread (std), Min, Max, or Exceedance Probability (%) across an ensemble dim."""
        with self._lock:
            entry = self.variables.get(var_key)
            if entry is None:
                raise ValueError(f"Variable not found: {var_key}")
            da = self.datasets[entry.ds_index][entry.var_name]

            # Auto-detect ensemble dimension if not specified
            if not ens_dim or ens_dim not in da.dims:
                for cand in ("number", "member", "ensemble", "realization", "ens", "perturbation"):
                    for d in da.dims:
                        if d.lower() == cand:
                            ens_dim = d
                            break
                    if ens_dim:
                        break
            if not ens_dim or ens_dim not in da.dims:
                # Fallback: pick first extra_dim with size > 1
                for ed in entry.extra_dims:
                    if ed["dim"] in da.dims and da.sizes[ed["dim"]] > 1:
                        ens_dim = ed["dim"]
                        break
            if not ens_dim or ens_dim not in da.dims:
                raise ValueError("This variable has no multi-member ensemble dimension.")

            st = stat_type.lower().strip()
            units = entry.units
            if st == "mean":
                res = da.mean(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_mean"
            elif st == "std":
                res = da.std(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_spread"
            elif st == "min":
                res = da.min(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_min"
            elif st == "max":
                res = da.max(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_max"
            elif st == "prob":
                scaled = da.astype(np.float32) * float(scale) + float(offset)
                thr = float(threshold)
                if op == ">":
                    mask = scaled > thr
                elif op == ">=":
                    mask = scaled >= thr
                elif op == "<":
                    mask = scaled < thr
                else:
                    mask = scaled <= thr
                res = (mask.mean(dim=ens_dim, skipna=True) * 100.0).astype(np.float32)
                units = "%"
                default_nm = f"P_{entry.var_name}_{op}_{thr:g}"
            else:
                raise ValueError(f"Unknown ensemble statistic: {stat_type}")

            label_nm = custom_name or default_nm
            res.attrs = {"long_name": label_nm, "units": units}
            safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", label_nm.strip()).strip("_") or "ens_stat"
            return self._register_derived(res, "ens", safe_name, units=units)

    def compute_spaghetti_contours(
        self,
        var_key: str,
        iso_value: float,
        time_idx: int = 0,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
        ens_dim: str | None = None,
        scale: float = 1.0,
        offset: float = 0.0,
    ) -> dict[str, Any]:
        """Extract iso-contour polylines for every ensemble member + ensemble mean (for Spaghetti overlays)."""
        import cv2

        with self._lock:
            entry = self.variables.get(var_key)
            if entry is None:
                raise ValueError(f"Variable not found: {var_key}")
            da = self.datasets[entry.ds_index][entry.var_name]

            if not ens_dim or ens_dim not in da.dims:
                for cand in ("number", "member", "ensemble", "realization", "ens"):
                    for d in da.dims:
                        if d.lower() == cand:
                            ens_dim = d
                            break
                    if ens_dim:
                        break
            if not ens_dim or ens_dim not in da.dims:
                for ed in entry.extra_dims:
                    if ed["dim"] in da.dims and da.sizes[ed["dim"]] > 1:
                        ens_dim = ed["dim"]
                        break
            if not ens_dim or ens_dim not in da.dims:
                raise ValueError("No ensemble dimension found on this variable.")

            if entry.time_dim and entry.time_dim in da.dims:
                ti = max(0, min(da.sizes[entry.time_dim] - 1, int(time_idx)))
                da = da.isel({entry.time_dim: ti})
            dmap = dict(dim_indices or {})
            for ed in entry.extra_dims:
                dn = ed["dim"]
                if dn == ens_dim or dn not in da.dims:
                    continue
                idx = int(dmap.get(dn, level_idx if dn == entry.level_dim else 0))
                idx = max(0, min(da.sizes[dn] - 1, idx))
                da = da.isel({dn: idx})

            lats = np.asarray(da[entry.lat_dim].values, dtype=np.float64)
            lons = np.asarray(da[entry.lon_dim].values, dtype=np.float64)
            if np.nanmax(lons) > 180.001:
                lons = ((lons + 180.0) % 360.0) - 180.0
                order_lon = np.argsort(lons)
                lons = lons[order_lon]
            else:
                order_lon = None
            flip_lat = lats[0] < lats[-1]
            if flip_lat:
                lats = lats[::-1]

            arr3d = np.asarray(
                da.transpose(ens_dim, entry.lat_dim, entry.lon_dim).values, dtype=np.float32
            )
            if order_lon is not None:
                arr3d = arr3d[:, :, order_lon]
            if flip_lat:
                arr3d = arr3d[:, ::-1, :]

            arr3d = arr3d * float(scale) + float(offset)
            h, w = arr3d.shape[1], arr3d.shape[2]
            thr = float(iso_value)

            def _extract_lines(grid2d: np.ndarray) -> list[list[list[float]]]:
                mask = np.where(np.isfinite(grid2d) & (grid2d >= thr), 255, 0).astype(np.uint8)
                cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                lines = []
                for c in cnts:
                    if len(c) < 4:
                        continue
                    pts = c[:, 0, :]  # (x=lon_idx, y=lat_idx)
                    # Subsample very dense contours gently for 60 FPS rendering
                    step = max(1, len(pts) // 220)
                    poly = []
                    for px, py in pts[::step]:
                        ix = max(0, min(w - 1, int(px)))
                        iy = max(0, min(h - 1, int(py)))
                        poly.append([round(float(lons[ix]), 3), round(float(lats[iy]), 3)])
                    if len(poly) >= 3:
                        lines.append(poly)
                return lines

            n_mem = arr3d.shape[0]
            members = [_extract_lines(arr3d[m]) for m in range(n_mem)]
            mean_grid = np.nanmean(arr3d, axis=0)
            mean_lines = _extract_lines(mean_grid)
            return {
                "iso_value": thr,
                "n_members": int(n_mem),
                "members": members,
                "mean": mean_lines,
            }

    def compute_air_trajectory(
        self,
        u_key: str,
        v_key: str,
        start_lat: float,
        start_lon: float,
        start_time_idx: int = 0,
        direction: str = "forward",
        dim_indices: dict[str, int] | None = None,
        substeps_per_frame: int = 6,
        cluster: bool = False,
        max_days: float | None = None,
    ) -> dict[str, Any]:
        """Compute forward/backward 2D Lagrangian air parcel trajectories using 4th-order Runge-Kutta (RK4)."""
        from datetime import datetime

        R_EARTH = 6371000.0  # meters

        with self._lock:
            eu = self.variables.get(u_key)
            ev = self.variables.get(v_key)
            if eu is None or ev is None:
                raise ValueError("Both U-wind and V-wind variables must be selected.")

            dau = self.datasets[eu.ds_index][eu.var_name]
            dav = self.datasets[ev.ds_index][ev.var_name]

            dmap = dict(dim_indices or {})
            for entry, is_u in ((eu, True), (ev, False)):
                da = dau if is_u else dav
                for ed in entry.extra_dims:
                    dn = ed["dim"]
                    if dn in da.dims:
                        idx = max(0, min(da.sizes[dn] - 1, int(dmap.get(dn, 0))))
                        da = da.isel({dn: idx}, drop=True)
                if is_u:
                    dau = da
                else:
                    dav = da

            if not eu.time_dim or eu.time_dim not in dau.dims or dau.sizes[eu.time_dim] < 2:
                raise ValueError("Wind variables need at least 2 time steps to compute a trajectory.")

            # Normalize coordinates: ascending lat, ascending lon in [-180, 180]
            def _extract_3d(da: xr.DataArray, e: VarEntry) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                lats = np.asarray(da[e.lat_dim].values, dtype=np.float64)
                lons = np.asarray(da[e.lon_dim].values, dtype=np.float64)
                arr = np.asarray(da.transpose(e.time_dim, e.lat_dim, e.lon_dim).values, dtype=np.float32)
                if np.nanmax(lons) > 180.001:
                    lons = ((lons + 180.0) % 360.0) - 180.0
                    ord_lon = np.argsort(lons)
                    lons = lons[ord_lon]
                    arr = arr[:, :, ord_lon]
                elif lons[0] > lons[-1]:
                    lons = lons[::-1]
                    arr = arr[:, :, ::-1]
                if lats[0] > lats[-1]:
                    lats = lats[::-1]
                    arr = arr[:, ::-1, :]
                return arr, lats, lons

            u3d, lats, lons = _extract_3d(dau, eu)
            v3d, _, _ = _extract_3d(dav, ev)
            n_t = min(u3d.shape[0], v3d.shape[0])
            u3d = u3d[:n_t]
            v3d = v3d[:n_t]
            times_lbl = eu.times[:n_t]

            # Parse per-step dt in seconds from time labels (fallback 6h = 21600s)
            ts_secs: list[float] = []
            for tl in times_lbl:
                parsed = None
                s = str(tl).strip()
                for fmt in ("%Y-%m-%d %H:%M UTC", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
                    try:
                        parsed = datetime.strptime(s, fmt).timestamp()
                        break
                    except ValueError:
                        pass
                ts_secs.append(parsed if parsed is not None else float("nan"))

            dt_steps = []
            for i in range(n_t - 1):
                if np.isfinite(ts_secs[i]) and np.isfinite(ts_secs[i + 1]) and ts_secs[i + 1] > ts_secs[i]:
                    dt_steps.append(ts_secs[i + 1] - ts_secs[i])
                else:
                    dt_steps.append(21600.0)  # 6 hours default

            lat_min, lat_max = float(lats[0]), float(lats[-1])
            lon_min, lon_max = float(lons[0]), float(lons[-1])
            is_global_lon = (lon_max - lon_min) >= 350.0
            n_lat, n_lon = len(lats), len(lons)

            def _bilinear(grid2d: np.ndarray, la: float, lo: float) -> float | None:
                if la < lat_min or la > lat_max:
                    return None
                if is_global_lon:
                    lo = ((lo + 180.0) % 360.0) - 180.0
                elif lo < lon_min or lo > lon_max:
                    return None
                iy = int(np.searchsorted(lats, la)) - 1
                iy = max(0, min(n_lat - 2, iy))
                ix = int(np.searchsorted(lons, lo)) - 1
                ix = max(0, min(n_lon - 2, ix))
                fy = (la - lats[iy]) / max(1e-9, lats[iy + 1] - lats[iy])
                fx = (lo - lons[ix]) / max(1e-9, lons[ix + 1] - lons[ix])
                fy = max(0.0, min(1.0, fy))
                fx = max(0.0, min(1.0, fx))
                v00 = float(grid2d[iy, ix])
                v01 = float(grid2d[iy, ix + 1])
                v10 = float(grid2d[iy + 1, ix])
                v11 = float(grid2d[iy + 1, ix + 1])
                if not (np.isfinite(v00) and np.isfinite(v01) and np.isfinite(v10) and np.isfinite(v11)):
                    return None
                return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy

            def _sample_uv(tf: float, la: float, lo: float) -> tuple[float, float] | None:
                tf = max(0.0, min(float(n_t - 1), tf))
                i0 = int(np.floor(tf))
                i1 = min(n_t - 1, i0 + 1)
                frac = tf - i0
                u0 = _bilinear(u3d[i0], la, lo)
                v0 = _bilinear(v3d[i0], la, lo)
                if u0 is None or v0 is None:
                    return None
                if i1 == i0 or frac < 1e-6:
                    return u0, v0
                u1 = _bilinear(u3d[i1], la, lo)
                v1 = _bilinear(v3d[i1], la, lo)
                if u1 is None or v1 is None:
                    return u0, v0
                return u0 * (1.0 - frac) + u1 * frac, v0 * (1.0 - frac) + v1 * frac

            def _deriv(tf: float, la: float, lo: float, sign: float) -> tuple[float, float] | None:
                uv = _sample_uv(tf, la, lo)
                if uv is None:
                    return None
                u, v = uv[0] * sign, uv[1] * sign
                dlat = np.rad2deg(v / R_EARTH)
                cos_lat = max(0.04, float(np.cos(np.deg2rad(la))))
                dlon = np.rad2deg(u / (R_EARTH * cos_lat))
                return dlat, dlon

            def _integrate_one(la0: float, lo0: float, t0: int, dir_mode: str, is_primary: bool) -> dict[str, Any]:
                sign = 1.0 if dir_mode == "forward" else -1.0
                steps = max(2, int(substeps_per_frame))
                la, lo = float(la0), float(lo0)
                if is_global_lon:
                    lo = ((lo + 180.0) % 360.0) - 180.0
                tf = float(max(0, min(n_t - 1, int(t0))))
                uv_init = _sample_uv(tf, la, lo)
                spd0 = float(np.hypot(uv_init[0], uv_init[1])) if uv_init else 0.0

                pts = [{
                    "lat": round(la, 4),
                    "lon": round(lo, 4),
                    "t": round(tf, 4),
                    "hours": 0.0,
                    "day": 0,
                    "timeLabel": times_lbl[int(round(tf))],
                    "speed": round(spd0, 2),
                    "isDayMark": True,
                }]

                elapsed_sec = 0.0
                max_sec = float(max_days) * 86400.0 if (max_days is not None and float(max_days) > 0) else None
                last_day_bucket = 0
                cur_idx = int(round(tf))

                while True:
                    if dir_mode == "forward":
                        if cur_idx >= n_t - 1:
                            break
                        frame_dt = dt_steps[cur_idx]
                        next_idx = cur_idx + 1
                    else:
                        if cur_idx <= 0:
                            break
                        frame_dt = dt_steps[cur_idx - 1]
                        next_idx = cur_idx - 1

                    dt_sub = frame_dt / steps
                    dt_t = (1.0 / steps) * sign
                    stopped = False

                    for s in range(steps):
                        k1 = _deriv(tf, la, lo, sign)
                        if k1 is None:
                            stopped = True
                            break
                        k2 = _deriv(tf + 0.5 * dt_t, la + 0.5 * dt_sub * k1[0], lo + 0.5 * dt_sub * k1[1], sign)
                        if k2 is None:
                            stopped = True
                            break
                        k3 = _deriv(tf + 0.5 * dt_t, la + 0.5 * dt_sub * k2[0], lo + 0.5 * dt_sub * k2[1], sign)
                        if k3 is None:
                            stopped = True
                            break
                        k4 = _deriv(tf + dt_t, la + dt_sub * k3[0], lo + dt_sub * k3[1], sign)
                        if k4 is None:
                            stopped = True
                            break

                        la += (dt_sub / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                        lo += (dt_sub / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                        la = max(-89.5, min(89.5, la))
                        if is_global_lon:
                            lo = ((lo + 180.0) % 360.0) - 180.0
                        tf += dt_t
                        elapsed_sec += dt_sub * sign
                        hit_limit = (max_sec is not None and abs(elapsed_sec) >= max_sec - 1e-3)

                        hrs = elapsed_sec / 3600.0
                        day_bucket = int(hrs // 24.0) if dir_mode == "forward" else int(-((-hrs) // 24.0))
                        is_day = (day_bucket != last_day_bucket)
                        if is_day:
                            last_day_bucket = day_bucket

                        # Record at every frame boundary, day mark, limit, or every 2nd substep for smooth curves
                        if s == steps - 1 or is_day or hit_limit or (s % 2 == 1):
                            uv_now = _sample_uv(tf, la, lo)
                            spd = float(np.hypot(uv_now[0], uv_now[1])) if uv_now else 0.0
                            tl_i = max(0, min(n_t - 1, int(round(tf))))
                            pts.append({
                                "lat": round(la, 4),
                                "lon": round(lo, 4),
                                "t": round(tf, 4),
                                "hours": round(hrs, 1),
                                "day": day_bucket,
                                "timeLabel": times_lbl[tl_i],
                                "speed": round(spd, 2),
                                "isDayMark": is_day,
                            })
                        if hit_limit:
                            stopped = True
                            break

                    if stopped:
                        break
                    cur_idx = next_idx

                return {
                    "direction": dir_mode,
                    "isPrimary": is_primary,
                    "startLat": round(float(la0), 4),
                    "startLon": round(float(lo0), 4),
                    "points": pts,
                }

            seeds = [(start_lat, start_lon, True)]
            if cluster:
                d_deg = 0.6
                seeds.extend([
                    (start_lat + d_deg, start_lon, False),
                    (start_lat - d_deg, start_lon, False),
                    (start_lat, start_lon + d_deg, False),
                    (start_lat, start_lon - d_deg, False),
                ])

            dirs = ["forward", "backward"] if direction == "both" else [direction]
            tracks = []
            for d_mode in dirs:
                for la0, lo0, is_p in seeds:
                    tracks.append(_integrate_one(la0, lo0, start_time_idx, d_mode, is_p))

            return {
                "startLat": round(float(start_lat), 4),
                "startLon": round(float(start_lon), 4),
                "startTimeIdx": int(start_time_idx),
                "direction": direction,
                "tracks": tracks,
            }

    @staticmethod
    def _infer_group_name(ds: xr.Dataset, fallback: int) -> str:
        for v in ds.data_vars.values():
            t = v.attrs.get("GRIB_typeOfLevel")
            dt = v.attrs.get("GRIB_dataType")
            if t:
                return f"{t}_{dt}" if dt in ("cf", "pf") else str(t)
        return f"group_{fallback}"

    def get_metadata(self) -> dict[str, Any]:
        with self._lock:
            return {
                "file_path": self.file_path,
                "file_name": Path(self.file_path).name if self.file_path else "",
                "variables": [
                    {
                        "key": e.key,
                        "var_name": e.var_name,
                        "label": e.label,
                        "units": e.units,
                        "times": e.times,
                        "levels": e.levels,
                        "level_dim": e.level_dim,
                        "level_units": e.level_units,
                        "extra_dims": e.extra_dims,
                    }
                    for e in self.variables.values()
                ],
            }

    def get_frame(
        self,
        var_key: str,
        time_idx: int = 0,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Extract a 2D grid (North-to-South, West-to-East) + metadata for any dims (incl. ensembles)."""
        with self._lock:
            if var_key not in self.variables:
                raise KeyError(f"Unknown variable: {var_key}")
            entry = self.variables[var_key]
            ds = self.datasets[entry.ds_index]
            da = ds[entry.var_name]

            isel_dict: dict[str, int] = {}
            if entry.time_dim:
                t_idx = max(0, min(time_idx, da.sizes[entry.time_dim] - 1))
                isel_dict[entry.time_dim] = t_idx
            else:
                t_idx = 0

            dim_indices = dim_indices or {}
            dim_labels: list[str] = []
            for i, ed in enumerate(entry.extra_dims):
                dname = ed["dim"]
                raw_i = dim_indices.get(dname, level_idx if i == 0 else 0)
                idx_clamped = max(0, min(int(raw_i), da.sizes[dname] - 1))
                isel_dict[dname] = idx_clamped
                if idx_clamped < len(ed["values"]):
                    val_s = f"{ed['values'][idx_clamped]} {ed['units']}".strip()
                    dim_labels.append(f"{dname}={val_s}" if len(entry.extra_dims) > 1 else val_s)

            # Collapse any remaining unexpected dims to index 0
            for d in da.dims:
                if d not in (entry.lat_dim, entry.lon_dim) and d not in isel_dict:
                    isel_dict[d] = 0

            # Fast O(1) LRU frame cache lookup
            cache_key = (var_key, tuple(sorted(isel_dict.items())))
            cached = self._frame_cache.get(cache_key)
            if cached is not None:
                self._frame_cache.move_to_end(cache_key)
                return cached

            slice_da = da.isel(isel_dict).transpose(entry.lat_dim, entry.lon_dim)
            data = np.array(slice_da.values, dtype=np.float32, copy=True)

            # Cache lat/lon bounds & sort/flip instructions per variable (computed once!)
            geom = self._grid_geom_cache.get(var_key)
            if geom is None:
                lats = np.asarray(slice_da.coords[entry.lat_dim].values, dtype=np.float64)
                lons = np.asarray(slice_da.coords[entry.lon_dim].values, dtype=np.float64)
                lon_order: np.ndarray | None = None
                flip_lon = False
                if lons.size > 0 and float(np.nanmax(lons)) > 180.0:
                    lons_shifted = ((lons + 180.0) % 360.0) - 180.0
                    lon_order = np.argsort(lons_shifted)
                    lons = lons_shifted[lon_order]
                elif lons.size > 1 and lons[0] > lons[-1]:
                    flip_lon = True
                    lons = lons[::-1]
                flip_lat = bool(lats.size > 1 and lats[0] < lats[-1])
                if flip_lat:
                    lats = lats[::-1]
                geom = (
                    float(np.min(lats)),
                    float(np.max(lats)),
                    float(np.min(lons)),
                    float(np.max(lons)),
                    flip_lat,
                    lon_order,
                    flip_lon,
                )
                self._grid_geom_cache[var_key] = geom

            lat_min, lat_max, lon_min, lon_max, flip_lat, lon_order, flip_lon = geom
            if lon_order is not None:
                data = data[:, lon_order]
            elif flip_lon:
                data = data[:, ::-1]
            if flip_lat:
                data = data[::-1, :]

            # Fast min/max
            with np.errstate(all="ignore"):
                frame_min = float(np.nanmin(data))
                frame_max = float(np.nanmax(data))
            if not (np.isfinite(frame_min) and np.isfinite(frame_max)):
                frame_min, frame_max = 0.0, 1.0

            height, width = data.shape
            use_uint16 = (height * width) > 1_000_000

            if use_uint16:
                # 16-bit quantization (0..65534, 65535 = NaN) -> 2x smaller transfer & GPU VRAM, full spatial res
                span = frame_max - frame_min
                inv_span = (65534.0 / span) if span > 1e-12 else 0.0
                finite_mask = np.isfinite(data)
                q = np.empty(data.shape, dtype="<u2")
                if inv_span > 0.0:
                    scaled = np.clip((data - frame_min) * inv_span, 0.0, 65534.0)
                    q[:] = np.where(finite_mask, scaled.astype(np.uint16), np.uint16(65535))
                else:
                    q[:] = np.where(finite_mask, np.uint16(0), np.uint16(65535))
                payload = q.tobytes()
                dtype_name = "uint16"
            else:
                np.nan_to_num(data, copy=False, nan=-9.99e30, posinf=-9.99e30, neginf=-9.99e30)
                payload = np.ascontiguousarray(data, dtype="<f4").tobytes()
                dtype_name = "float32"

            time_label = entry.times[t_idx] if t_idx < len(entry.times) else ""
            # If valid_time is multi-dimensional (e.g. time_run x step), resolve exact date for selected run
            if entry.time_dim and "valid_time" in da.coords and da.coords["valid_time"].ndim >= 2:
                try:
                    vt_da = da.coords["valid_time"]
                    vt_isel = {k: v for k, v in isel_dict.items() if k in vt_da.dims}
                    if vt_isel:
                        time_label = _format_time_label(vt_da.isel(vt_isel).values)
                except Exception:
                    pass
            level_label = " • ".join(dim_labels)

            meta = {
                "width": int(width),
                "height": int(height),
                "dtype": dtype_name,
                "latMin": lat_min,
                "latMax": lat_max,
                "lonMin": lon_min,
                "lonMax": lon_max,
                "frameMin": frame_min,
                "frameMax": frame_max,
                "varName": entry.var_name,
                "label": entry.label,
                "units": entry.units,
                "timeIdx": t_idx,
                "timeLabel": time_label,
                "levelLabel": level_label,
            }
            # Store in memory-bounded LRU cache
            item_bytes = len(payload)
            if item_bytes <= self._frame_cache_max_bytes:
                self._frame_cache[cache_key] = (payload, meta)
                self._frame_cache_bytes += item_bytes
                while self._frame_cache_bytes > self._frame_cache_max_bytes and self._frame_cache:
                    _, (ev_payload, _) = self._frame_cache.popitem(last=False)
                    self._frame_cache_bytes -= len(ev_payload)
            return payload, meta

    def get_global_minmax(
        self,
        var_key: str,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
    ) -> tuple[float, float]:
        """Compute min/max across timesteps lazily (one slice at a time to stay low-RAM on 1GB+ files)."""
        with self._lock:
            dim_indices = dim_indices or {}
            cache_key = (var_key, level_idx, tuple(sorted((str(k), int(v)) for k, v in dim_indices.items())))
            if cache_key in self._global_minmax_cache:
                return self._global_minmax_cache[cache_key]

            entry = self.variables[var_key]
            ds = self.datasets[entry.ds_index]
            da = ds[entry.var_name]
            sel_extra: dict[str, int] = {}
            for i, ed in enumerate(entry.extra_dims):
                dname = ed["dim"]
                raw_i = dim_indices.get(dname, level_idx if i == 0 else 0)
                sel_extra[dname] = max(0, min(int(raw_i), da.sizes[dname] - 1))
            if sel_extra:
                da = da.isel(sel_extra)

            gmin = float("inf")
            gmax = float("-inf")
            if entry.time_dim and da.sizes[entry.time_dim] > 1:
                n_t = da.sizes[entry.time_dim]
                # Sample up to 24 evenly spaced frames on massive grids so Auto All stays instant & low-RAM
                step_indices = (
                    np.linspace(0, n_t - 1, 24, dtype=int)
                    if n_t > 24 and (da.sizes[entry.lat_dim] * da.sizes[entry.lon_dim]) > 500_000
                    else range(n_t)
                )
                for ti in step_indices:
                    vals = np.asarray(da.isel({entry.time_dim: int(ti)}).values, dtype=np.float32)
                    finite = vals[np.isfinite(vals)]
                    if finite.size:
                        gmin = min(gmin, float(np.min(finite)))
                        gmax = max(gmax, float(np.max(finite)))
            else:
                vals = np.asarray(da.values, dtype=np.float32)
                finite = vals[np.isfinite(vals)]
                if finite.size:
                    gmin = float(np.min(finite))
                    gmax = float(np.max(finite))

            res = (0.0, 1.0) if not np.isfinite(gmin) else (gmin, gmax)
            self._global_minmax_cache[cache_key] = res
            return res


@dataclass
class _ExportSession:
    session_id: str
    temp_dir: str
    output_path: str
    fmt: str  # "mp4" or "gif"
    fps: int
    frames: list[str] = field(default_factory=list)


class ExportSessionManager:
    """Collects composited WebGL+OSM PNG frames and encodes them into MP4 or GIF."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, _ExportSession] = {}

    def start(self, output_path: str, fmt: str = "mp4", fps: int = 6) -> str:
        sid = uuid.uuid4().hex
        temp_dir = tempfile.mkdtemp(prefix=f"metplot_exp_{sid[:8]}_")
        fmt_clean = "gif" if fmt.lower() == "gif" else "mp4"
        with self._lock:
            self._sessions[sid] = _ExportSession(
                session_id=sid,
                temp_dir=temp_dir,
                output_path=output_path,
                fmt=fmt_clean,
                fps=max(1, min(60, int(fps))),
            )
        return sid

    def add_frame(self, sid: str, index: int, png_bytes: bytes) -> int:
        with self._lock:
            sess = self._sessions.get(sid)
            if not sess:
                raise KeyError("Export session not found")
            frame_path = os.path.join(sess.temp_dir, f"frame_{index:05d}.png")
            with open(frame_path, "wb") as f:
                f.write(png_bytes)
            sess.frames.append(frame_path)
            return len(sess.frames)

    def finish(self, sid: str) -> str:
        with self._lock:
            sess = self._sessions.pop(sid, None)
        if not sess:
            raise KeyError("Export session not found")

        try:
            frames = sorted(sess.frames)
            if not frames:
                raise ValueError("No frames were captured for export.")

            out_path = sess.output_path
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

            if sess.fmt == "gif":
                self._encode_gif(frames, out_path, sess.fps)
            else:
                self._encode_mp4(frames, out_path, sess.fps)
            return out_path
        finally:
            shutil.rmtree(sess.temp_dir, ignore_errors=True)

    def abort(self, sid: str) -> None:
        with self._lock:
            sess = self._sessions.pop(sid, None)
        if sess:
            shutil.rmtree(sess.temp_dir, ignore_errors=True)

    @staticmethod
    def _encode_gif(frame_paths: list[str], out_path: str, fps: int) -> None:
        images = []
        for fp in frame_paths:
            img = Image.open(fp).convert("RGB")
            images.append(img.quantize(colors=256, method=Image.Quantize.MEDIANCUT))
        duration_ms = max(20, int(round(1000.0 / fps)))
        images[0].save(
            out_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )

    @staticmethod
    def _encode_mp4(frame_paths: list[str], out_path: str, fps: int) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            # Ensure even dimensions for yuv420p compatibility via pad filter
            pattern = os.path.join(os.path.dirname(frame_paths[0]), "frame_%05d.png")
            cmd = [
                ffmpeg_bin,
                "-y",
                "-framerate", str(fps),
                "-i", pattern,
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", "18",
                "-movflags", "+faststart",
                out_path,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(out_path):
                return
            logger.warning("ffmpeg failed (%s), falling back to OpenCV", res.stderr)

        # Fallback to OpenCV VideoWriter
        import cv2

        first = cv2.imread(frame_paths[0])
        h, w = first.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, float(fps), (w, h))
        try:
            for fp in frame_paths:
                img = cv2.imread(fp)
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h))
                writer.write(img)
        finally:
            writer.release()


class GridWebSocketServer:
    """Dedicated binary WebSocket server on its own port & event loop (isolated from NiceGUI).

    Wire format (Server -> Client binary frame):
      [4-byte uint32 LE headerLen] [headerLen bytes UTF-8 JSON padded to 4-byte alignment] [raw uint16/float32 bytes]
    """

    def __init__(self, dataset_mgr: DatasetManager, host: str = "127.0.0.1", port: int = 0) -> None:
        self.dataset_mgr = dataset_mgr
        self.host = host
        self._requested_port = port
        self.port: int = 0
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="grid-ws")

    def start(self) -> int:
        if self._thread is not None and self._thread.is_alive():
            return self.port
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="GridWSServer")
        self._thread.start()
        self._ready.wait(timeout=5.0)
        return self.port

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except Exception as exc:
            logger.error("GridWebSocketServer stopped: %s", exc)
        finally:
            loop.close()

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve

        async def handler(ws):
            loop = asyncio.get_running_loop()
            async for message in ws:
                try:
                    req = json.loads(message)
                    req_id = req.get("reqId")
                    var_key = req["varKey"]
                    time_idx = int(req.get("timeIdx", 0))
                    level_idx = int(req.get("levelIdx", 0))
                    dim_indices = req.get("dimIndices") or {}

                    payload, meta = await loop.run_in_executor(
                        self._executor,
                        self.dataset_mgr.get_frame,
                        var_key,
                        time_idx,
                        level_idx,
                        dim_indices,
                    )
                    meta["reqId"] = req_id
                    header_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
                    # Pad header to 4-byte boundary so JS TypedArray views are zero-copy aligned
                    pad = (4 - (len(header_bytes) % 4)) % 4
                    if pad:
                        header_bytes += b" " * pad
                    frame = struct.pack("<I", len(header_bytes)) + header_bytes + payload
                    await ws.send(frame)
                except Exception as exc:
                    err = json.dumps({"reqId": req.get("reqId") if isinstance(req, dict) else None, "error": str(exc)})
                    await ws.send(err)

        # compression=None is crucial on localhost so zlib deflate doesn't burn CPU
        async with serve(
            handler,
            self.host,
            self._requested_port,
            max_size=64 * 1024 * 1024,
            compression=None,
        ) as server:
            sock = next(iter(server.sockets))
            self.port = sock.getsockname()[1]
            logger.info("Dedicated binary Grid WebSocket listening on ws://%s:%d", self.host, self.port)
            self._ready.set()
            await asyncio.Future()  # run forever

