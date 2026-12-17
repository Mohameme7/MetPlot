"""Backend data loader (xarray/cfgrib), CPT parser, and video/GIF exporter for MetPlot."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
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

try:
    from frame_worker import decode_grib_frame, decode_netcdf_frame, pack_frame_fast
    from playback_cache import GB, MIB, PROFILES, PlaybackDiskCache
except ImportError:
    from GUI.frame_worker import decode_grib_frame, decode_netcdf_frame, pack_frame_fast
    from GUI.playback_cache import GB, MIB, PROFILES, PlaybackDiskCache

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
    "Ember & Ice (Glow)": [
        [0.00, 232, 249, 255], [0.12, 118, 212, 255], [0.26, 24, 134, 230],
        [0.40, 4, 42, 92], [0.50, 0, 0, 0],
        [0.60, 74, 28, 3], [0.74, 204, 102, 14], [0.88, 251, 186, 58],
        [1.00, 255, 249, 224],
    ],
    "Solar Ember (Glow)": [
        [0.00, 0, 0, 0], [0.18, 56, 18, 2], [0.40, 168, 66, 8],
        [0.62, 238, 138, 22], [0.82, 254, 206, 86], [1.00, 255, 250, 228],
    ],
    "Arctic Glow": [
        [0.00, 0, 0, 0], [0.18, 4, 34, 78], [0.42, 12, 108, 198],
        [0.68, 56, 186, 248], [0.86, 166, 232, 255], [1.00, 240, 251, 255],
    ],
    "IR Enhanced (Cloud Tops °C)": [
        [0.00, 15, 15, 20], [0.06, 245, 245, 255], [0.12, 165, 20, 190],
        [0.20, 220, 20, 45], [0.28, 250, 125, 15], [0.36, 250, 235, 30],
        [0.44, 40, 200, 65], [0.52, 20, 195, 235], [0.60, 25, 85, 220],
        [0.68, 230, 230, 235], [0.84, 115, 115, 120], [1.00, 18, 18, 22],
    ],
    "Water Vapor (WV °C)": [
        [0.00, 245, 252, 255], [0.18, 130, 225, 250], [0.36, 45, 135, 225],
        [0.52, 155, 175, 195], [0.68, 135, 110, 75], [0.84, 92, 58, 24],
        [1.00, 38, 18, 8],
    ],
}

DEFAULT_PROJECTION_CONFIG: dict[str, Any] = {
    "mode": "mercator",
    "centerLon": 0.0,
    "polarMinLat": 0.0,
    "showGraticule": True,
    "showGratLabels": True,
    "gratSpacing": "auto",
    "rimStyle": "crisp",
    "discBackdrop": "auto",
}

_VALID_PROJECTION_MODES = frozenset({
    "mercator",
    "orthographic",
    "polar_north",
    "polar_south",
    "equirectangular",
})
_VALID_GRAT_SPACINGS = frozenset({"auto", "10x30", "15x30", "20x30", "30x60"})
_VALID_RIM_STYLES = frozenset({"crisp", "cyan", "subtle", "none"})
_VALID_DISC_BACKDROPS = frozenset({"auto", "black", "navy", "white", "transparent"})


def normalize_projection_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Validate, clamp, and fill defaults for a WebGL2 map projection config."""
    out = dict(DEFAULT_PROJECTION_CONFIG)
    if not isinstance(cfg, dict):
        return out

    mode = str(cfg.get("mode", out["mode"]) or out["mode"]).strip()
    if mode in _VALID_PROJECTION_MODES:
        out["mode"] = mode

    raw_lon = cfg.get("centerLon", out["centerLon"])
    try:
        lon_val = float(raw_lon)
        if np.isfinite(lon_val):
            wrapped = ((lon_val + 180.0) % 360.0) - 180.0
            if lon_val > 0.0 and wrapped == -180.0:
                wrapped = 180.0
            out["centerLon"] = float(round(wrapped, 4))
    except (TypeError, ValueError):
        pass

    raw_min_lat = cfg.get("polarMinLat", out["polarMinLat"])
    try:
        lat_val = float(raw_min_lat)
        if np.isfinite(lat_val):
            out["polarMinLat"] = float(max(0.0, min(70.0, round(lat_val, 3))))
    except (TypeError, ValueError):
        pass

    if "showGraticule" in cfg:
        out["showGraticule"] = bool(cfg["showGraticule"])
    if "showGratLabels" in cfg:
        out["showGratLabels"] = bool(cfg["showGratLabels"])

    spacing = str(cfg.get("gratSpacing", out["gratSpacing"]) or out["gratSpacing"]).strip()
    if spacing in _VALID_GRAT_SPACINGS:
        out["gratSpacing"] = spacing

    rim = str(cfg.get("rimStyle", out["rimStyle"]) or out["rimStyle"]).strip()
    if rim in _VALID_RIM_STYLES:
        out["rimStyle"] = rim

    backdrop = str(cfg.get("discBackdrop", out["discBackdrop"]) or out["discBackdrop"]).strip()
    if backdrop in _VALID_DISC_BACKDROPS:
        out["discBackdrop"] = backdrop

    return out


def reverse_cmap_stops(stops: list[list[float]]) -> list[list[float]]:
    """Return a reversed copy of normalized [t, r, g, b] colormap stops sorted ascending by t."""
    if not stops:
        return []
    flipped = [
        [round(max(0.0, min(1.0, 1.0 - float(s[0]))), 6), float(s[1]), float(s[2]), float(s[3])]
        for s in reversed(stops)
    ]
    flipped.sort(key=lambda item: item[0])
    return flipped


def cmap_stops_to_css_gradient(
    stops: list[list[float]],
    reverse: bool = False,
    angle_deg: int = 90,
) -> str:
    """Convert normalized [t, r, g, b] colormap stops into a CSS linear-gradient string."""
    if not stops:
        return f"linear-gradient({int(angle_deg)}deg, #334155, #94a3b8)"
    ordered = reverse_cmap_stops(stops) if reverse else stops
    parts: list[str] = []
    for entry in ordered:
        pct = max(0.0, min(100.0, float(entry[0]) * 100.0))
        r = max(0, min(255, int(round(float(entry[1])))))
        g = max(0, min(255, int(round(float(entry[2])))))
        b = max(0, min(255, int(round(float(entry[3])))))
        parts.append(f"rgb({r}, {g}, {b}) {pct:.2f}%")
    return f"linear-gradient({int(angle_deg)}deg, {', '.join(parts)})"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert a #RRGGBB hex string into an (r, g, b) integer tuple in 0..255."""
    raw = str(hex_color or "#ffffff").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return (255, 255, 255)
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))
    except ValueError:
        return (255, 255, 255)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    """Convert RGB channels in 0..255 into a lowercase #rrggbb hex string."""
    ri = max(0, min(255, int(round(float(r)))))
    gi = max(0, min(255, int(round(float(g)))))
    bi = max(0, min(255, int(round(float(b)))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def build_stops_from_editor(
    points: list[dict[str, Any]],
    mode: str = "smooth",
) -> tuple[list[list[float]], float, float]:
    """Convert editor stops [{value, color}] into normalized [t, r, g, b] stops for smooth or discrete mode."""
    cleaned: list[tuple[float, int, int, int]] = []
    for pt in points:
        try:
            val = float(pt.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        r, g, b = _hex_to_rgb(str(pt.get("color", "#ffffff")))
        cleaned.append((val, r, g, b))

    if len(cleaned) < 2:
        raise ValueError("At least two color stops are required.")

    cleaned.sort(key=lambda item: item[0])
    vmin = cleaned[0][0]
    vmax = cleaned[-1][0]
    span = (vmax - vmin) if vmax > vmin else 1.0

    stops: list[list[float]] = []
    if str(mode).lower() == "discrete":
        for idx in range(len(cleaned) - 1):
            z0, r0, g0, b0 = cleaned[idx]
            z1 = cleaned[idx + 1][0]
            t0 = round(max(0.0, min(1.0, (z0 - vmin) / span)), 6)
            t1 = round(max(0.0, min(1.0, (z1 - vmin) / span)), 6)
            stops.append([t0, float(r0), float(g0), float(b0)])
            stops.append([t1, float(r0), float(g0), float(b0)])
    else:
        for z, r, g, b in cleaned:
            t = round(max(0.0, min(1.0, (z - vmin) / span)), 6)
            stops.append([t, float(r), float(g), float(b)])

    return stops, vmin, vmax


def generate_cpt_text(points: list[dict[str, Any]], mode: str = "smooth") -> str:
    """Serialize editor color stops into GMT/GRASS .cpt format in smooth or discrete mode."""
    cleaned: list[tuple[float, int, int, int]] = []
    for pt in points:
        try:
            val = float(pt.get("value", 0.0))
        except (TypeError, ValueError):
            continue
        r, g, b = _hex_to_rgb(str(pt.get("color", "#ffffff")))
        cleaned.append((val, r, g, b))

    if len(cleaned) < 2:
        raise ValueError("At least two color stops are required to export CPT.")

    cleaned.sort(key=lambda item: item[0])
    mode_norm = "discrete" if str(mode).lower() == "discrete" else "smooth"
    lines = [
        "# MetPlot CPT",
        "# COLOR_MODEL = RGB",
        f"# MODE = {mode_norm}",
    ]
    for idx in range(len(cleaned) - 1):
        z0, r0, g0, b0 = cleaned[idx]
        z1, r1, g1, b1 = cleaned[idx + 1]
        if mode_norm == "discrete":
            lines.append(f"{z0:g} {r0} {g0} {b0} {z1:g} {r0} {g0} {b0}")
        else:
            lines.append(f"{z0:g} {r0} {g0} {b0} {z1:g} {r1} {g1} {b1}")
    return "\n".join(lines) + "\n"


def stops_to_editor_points(
    stops: list[list[float]],
    vmin: float = 0.0,
    vmax: float = 100.0,
) -> tuple[list[dict[str, Any]], str]:
    """Convert normalized colormap stops into editable [{value, color}] points and auto-detect smooth vs discrete."""
    if not stops:
        return (
            [
                {"value": float(vmin), "color": "#0000ff"},
                {"value": float(vmin + (vmax - vmin) * 0.5), "color": "#00ff00"},
                {"value": float(vmax), "color": "#ff0000"},
            ],
            "smooth",
        )

    span = (float(vmax) - float(vmin)) if float(vmax) > float(vmin) else 100.0
    base_min = float(vmin)

    is_discrete = False
    if len(stops) >= 4 and len(stops) % 2 == 0:
        flat_bands = 0
        for i in range(0, len(stops), 2):
            s0, s1 = stops[i], stops[i + 1]
            same_rgb = (
                abs(float(s0[1]) - float(s1[1])) < 0.5
                and abs(float(s0[2]) - float(s1[2])) < 0.5
                and abs(float(s0[3]) - float(s1[3])) < 0.5
            )
            if same_rgb and float(s1[0]) >= float(s0[0]):
                flat_bands += 1
        if flat_bands == len(stops) // 2:
            is_discrete = True

    points: list[dict[str, Any]] = []
    if is_discrete:
        for i in range(0, len(stops), 2):
            s0 = stops[i]
            val = round(base_min + float(s0[0]) * span, 4)
            points.append({"value": val, "color": _rgb_to_hex(s0[1], s0[2], s0[3])})
        last = stops[-1]
        last_val = round(base_min + float(last[0]) * span, 4)
        points.append({"value": last_val, "color": _rgb_to_hex(last[1], last[2], last[3])})
        return points, "discrete"

    seen_t: set[float] = set()
    for s in stops:
        t_val = round(float(s[0]), 6)
        if t_val in seen_t:
            continue
        seen_t.add(t_val)
        val = round(base_min + t_val * span, 4)
        points.append({"value": val, "color": _rgb_to_hex(s[1], s[2], s[3])})
    if len(points) < 2:
        points.append({"value": round(base_min + span, 4), "color": points[0]["color"] if points else "#ffffff"})
    return points, "smooth"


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


class DatasetManager:
    """Manages loaded xarray datasets (NetCDF or GRIB via cfgrib) for WebGL plotting."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.file_path: str | None = None
        self.datasets: list[xr.Dataset] = []
        self._ds_locks: dict[int, threading.Lock] = {}
        self.variables: dict[str, VariableEntry] = {}
        self._global_minmax_cache: dict[tuple, tuple[float, float]] = {}
        self._grid_geom_cache: dict[str, tuple[Any, ...]] = {}
        self._frame_cache: OrderedDict[tuple, tuple[bytes, dict[str, Any]]] = OrderedDict()
        self._frame_cache_bytes: int = 0
        self._frame_cache_max_bytes: int = 192 * 1024 * 1024
        self._frame_generation = 0
        self.playback_disk_cache = PlaybackDiskCache(Path.home() / ".metplot_cache" / "playback")
        self.playback_profile = PROFILES["balanced"]
        self._nc_sources: dict[int, tuple[str, str | None]] = {}
        self._ds_sources: dict[int, dict[str, Any]] = {}
        self._inflight_frames: dict[tuple, threading.Event] = {}
        self._decode_pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._decode_pool_disabled: bool = False
        self._decode_pool_lock = threading.Lock()
        atexit.register(self._shutdown_decode_pool)

    def configure_playback(self, profile: str, disk_gb: int) -> None:
        """Apply the selected cache and decoder budgets."""
        with self._decode_pool_lock:
            new_profile = PROFILES.get(profile, PROFILES["balanced"])
            if new_profile["workers"] != self.playback_profile["workers"]:
                self._shutdown_decode_pool(cancel_pending=False)
            self.playback_profile = new_profile
        with self._lock:
            self._frame_cache_max_bytes = new_profile["pythonMiB"] * MIB
            self._trim_frame_cache()
        self.playback_disk_cache.configure(disk_gb * GB)

    def _trim_frame_cache(self) -> None:
        while self._frame_cache_bytes > self._frame_cache_max_bytes and self._frame_cache:
            _, (payload, _) = self._frame_cache.popitem(last=False)
            self._frame_cache_bytes -= len(payload)

    def playback_memory(self, rss: int) -> dict[str, int | float]:
        """Reduce packed frame retention under sustained process memory pressure."""
        with self._lock:
            profile = self.playback_profile
            ratio = rss / (profile["ramGB"] * GB)
            pressure = 2 if ratio >= 0.95 else 1 if ratio >= 0.85 else 0
            self._frame_cache_max_bytes = (profile["pythonMiB"] * MIB) >> pressure
            self._trim_frame_cache()
            return {"rss": rss, "pressure": pressure}

    def _get_decode_pool(self) -> concurrent.futures.ProcessPoolExecutor | None:
        """Lazily start a multi-core ProcessPoolExecutor for parallel GRIB/NetCDF decoding."""
        if self._decode_pool_disabled:
            return None
        if self._decode_pool is not None:
            return self._decode_pool
        with self._decode_pool_lock:
            if self._decode_pool is not None:
                return self._decode_pool
            if self._decode_pool_disabled:
                return None
            main_mod = sys.modules.get("__main__")
            main_file = getattr(main_mod, "__file__", None)
            if not main_file or str(main_file).startswith("<"):
                self._decode_pool_disabled = True
                return None
            try:
                gui_dir = str(Path(__file__).resolve().parent)
                repo_root = str(Path(__file__).resolve().parent.parent)
                cur_pp = os.environ.get("PYTHONPATH", "")
                pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
                for extra_dir in (repo_root, gui_dir):
                    if extra_dir not in pp_parts:
                        pp_parts.insert(0, extra_dir)
                os.environ["PYTHONPATH"] = os.pathsep.join(pp_parts)
                workers = min(self.playback_profile["workers"], os.cpu_count() or 1)
                self._decode_pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
                logger.info("Started multi-core frame decoder pool with %d worker processes", workers)
            except Exception as exc:
                logger.warning("Multi-core frame decoder pool unavailable (%s); using in-process fallback", exc)
                self._decode_pool_disabled = True
                return None
            return self._decode_pool

    def _shutdown_decode_pool(self, cancel_pending: bool = True) -> None:
        """Cleanly terminate worker processes on application exit."""
        pool = self._decode_pool
        self._decode_pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=cancel_pending)
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._frame_generation += 1
            datasets, ds_locks = self.datasets, self._ds_locks
            self.datasets = []
            self._ds_locks = {}
            self.variables = {}
            self._global_minmax_cache = {}
            self._grid_geom_cache = {}
            self._frame_cache.clear()
            self._frame_cache_bytes = 0
            self._nc_sources.clear()
            self._ds_sources.clear()
            self.file_path = None
        for index, ds in enumerate(datasets):
            with ds_locks.get(index, threading.Lock()):
                try:
                    ds.close()
                except Exception:
                    pass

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

        time_dim = _find_coord_name(da, ("valid_time", "step", "time", "forecast_time"))
        channel_dim: str | None = None
        is_rgb = False
        for d in da.dims:
            dstr = str(d)
            if dstr in (lat_dim, lon_dim, time_dim):
                continue
            if da.sizes[d] in (3, 4) and (
                bool(da.attrs.get("metplot_rgb"))
                or (dstr.lower() in ("channel", "band", "rgb", "rgba") and da.dtype == np.uint8)
            ):
                channel_dim = dstr
                is_rgb = True
                break
        other_dims = [str(d) for d in da.dims if d not in (lat_dim, lon_dim, time_dim, channel_dim)]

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
            is_rgb=is_rgb,
            channel_dim=channel_dim,
        )
        return key

    def load_file(self, path: str | Path, append: bool = False) -> dict[str, Any]:
        path = Path(path)
        st = path.stat()
        disk_source = (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns)

        if not append:
            self.close()

        ext = path.suffix.lower()
        loaded: list[tuple[str, xr.Dataset]] = []
        grib_idx_path: str | None = None
        grib_consolidated = False

        if ext in (".grib", ".grib2", ".grb", ".grb2"):
            import hashlib
            import cfgrib
            from MetPlot.Interpolation import consolidate_grib_datasets
            from MetPlot.utils.grib64 import patch_cfgrib_64bit_offsets

            patch_cfgrib_64bit_offsets()

            # Cache the cfgrib index in ~/.metplot_cache/grib_idx so multi-hypercube
            # files (like ensembles with cf+pf) scan the GRIB once instead of N times
            # and never leave .idx files next to the user's GRIB file.
            sig = hashlib.md5(f"v2|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
            idx_dir = Path.home() / ".metplot_cache" / "grib_idx"
            idx_dir.mkdir(parents=True, exist_ok=True)
            idx_path = str(idx_dir / f"{sig}.idx")
            grib_idx_path = idx_path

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
            grib_consolidated = needs_consolidation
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
                if ext not in (".grib", ".grib2", ".grb", ".grb2"):
                    grp = None if gname == "root" else gname
                    self._nc_sources[ds_idx] = (str(path.resolve()), grp)
                    self._ds_sources[ds_idx] = {"kind": "netcdf", "path": disk_source[0], "group": grp}
                elif not grib_consolidated:
                    self._ds_sources[ds_idx] = {
                        "kind": "grib",
                        "path": str(path.resolve()),
                        "idx_path": grib_idx_path or "",
                        "local_idx": local_idx,
                    }
                else:
                    self._ds_sources[ds_idx] = {"kind": "memory"}
                self._ds_sources[ds_idx]["playback_source"] = (*disk_source, local_idx)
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
        progress_cb: Any = None,
    ) -> tuple[str, dict[str, Any]]:
        """Evaluate a mathematical/xarray formula and register the result as a live variable."""
        from presets_and_formulas import evaluate_formula, extract_formula_names

        safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_") or "formula_var"
        needed_names = extract_formula_names(expression)

        with self._lock:
            if not self.variables:
                raise ValueError("Load a NetCDF or GRIB file before evaluating formulas.")

            env_vars: dict[str, xr.DataArray] = {}
            var_counts: dict[str, int] = {}
            for key, entry in self.variables.items():
                da = self.datasets[entry.ds_index][entry.var_name]
                count = var_counts.get(entry.var_name, 0) + 1
                var_counts[entry.var_name] = count
                if entry.var_name not in env_vars:
                    env_vars[entry.var_name] = da
                numbered = f"{entry.var_name}{count}"
                if numbered not in env_vars:
                    env_vars[numbered] = da

            if preset_store is not None:
                for uid in needed_names:
                    if uid in env_vars or uid not in preset_store.unified_ids:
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

        result_da = evaluate_formula(expression, env_vars, progress_cb=progress_cb)
        result_da = result_da.rename(safe_name)
        result_da.attrs["long_name"] = f"{name} ({expression})"
        if units:
            result_da.attrs["units"] = units

        with self._lock:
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

    def build_script_job_inputs(
        self,
        job_dir: Path,
        preset_store: Any = None,
        need_netcdf_fallback: bool = False,
    ) -> dict[str, Any]:
        """Build a serializable source/variable/UID manifest for the isolated script worker."""
        with self._lock:
            if not self.variables:
                raise ValueError("Load a NetCDF or GRIB file before running a script.")

            datasets_snap = list(self.datasets)
            sources_snap = dict(self._ds_sources)
            nc_snap = dict(self._nc_sources)
            var_records = [
                {
                    "key": e.key,
                    "var_name": e.var_name,
                    "ds_index": e.ds_index,
                    "units": e.units,
                    "label": e.label,
                }
                for e in self.variables.values()
            ]
            uid_map: dict[str, dict[str, Any]] = {}
            if preset_store is not None:
                for uid in preset_store.unified_ids:
                    vk, didx = self.resolve_var_for_preset(uid, preset_store)
                    if vk is not None and vk in self.variables:
                        entry = self.variables[vk]
                        extras = self.resolve_uid_extras(uid, preset_store, entry.var_name)
                        uid_map[uid] = {
                            "var_key": vk,
                            "dim_indices": didx,
                            "scale": extras.get("scale"),
                            "offset": extras.get("offset"),
                        }
            file_path_snap = self.file_path

        out_sources: list[dict[str, Any]] = []
        for ds_idx, ds in enumerate(datasets_snap):
            src = sources_snap.get(ds_idx)
            if src is None and ds_idx in nc_snap:
                nc_p, grp = nc_snap[ds_idx]
                src = {"kind": "netcdf", "path": nc_p, "group": grp}

            use_disk = False
            if src is not None:
                kind = src.get("kind")
                if kind == "netcdf" and Path(str(src.get("path", ""))).is_file():
                    use_disk = True
                elif kind == "grib" and not need_netcdf_fallback and Path(str(src.get("path", ""))).is_file():
                    use_disk = True

            if use_disk and src is not None:
                out_sources.append(dict(src))
            else:
                mat_path = Path(job_dir) / f"input_ds_{ds_idx}.nc"
                clean_ds = ds.copy()
                for vn in list(clean_ds.data_vars) + list(clean_ds.coords):
                    clean_ds[vn].attrs = {
                        str(ak): av
                        for ak, av in clean_ds[vn].attrs.items()
                        if isinstance(av, (str, int, float, np.integer, np.floating))
                    }
                clean_ds.attrs = {
                    str(ak): av
                    for ak, av in clean_ds.attrs.items()
                    if isinstance(av, (str, int, float, np.integer, np.floating))
                }
                clean_ds.to_netcdf(str(mat_path))
                out_sources.append({"kind": "netcdf", "path": str(mat_path), "group": None})

        return {
            "file_path": file_path_snap,
            "sources": out_sources,
            "variables": var_records,
            "uid_map": uid_map,
        }

    def register_script_outputs(
        self,
        output_nc_path: str | Path,
        vars_meta: list[dict[str, Any]] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Lazily open a script worker's output NetCDF and register all gridded variables."""
        out_path = Path(output_nc_path).resolve()
        if not out_path.is_file():
            raise FileNotFoundError(f"Script output NetCDF not found: {out_path}")

        ds = xr.open_dataset(str(out_path))
        meta_by_name = {str(m.get("name")): m for m in (vars_meta or []) if isinstance(m, dict)}
        registered_keys: list[str] = []

        with self._lock:
            ds_idx = len(self.datasets)
            self.datasets.append(ds)
            self._nc_sources[ds_idx] = (str(out_path), None)
            self._ds_sources[ds_idx] = {"kind": "netcdf", "path": str(out_path), "group": None}

            for vname, da in ds.data_vars.items():
                vstr = str(vname)
                safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", vstr).strip("_") or "script_var"
                key_override = f"script:{safe_name}"
                key = self._register_dataarray(
                    ds_idx=ds_idx,
                    gname="script",
                    vname=vstr,
                    da=da,
                    multi_group=True,
                    key_override=key_override,
                )
                if not key:
                    continue
                m = meta_by_name.get(vstr)
                if m and m.get("units") and not self.variables[key].units:
                    self.variables[key].units = str(m["units"])
                self._grid_geom_cache.pop(key, None)
                self._global_minmax_cache = {k: v for k, v in self._global_minmax_cache.items() if k[0] != key}
                for ck in [k for k in self._frame_cache if k[0] == key]:
                    old_payload, _ = self._frame_cache.pop(ck)
                    self._frame_cache_bytes -= len(old_payload)
                registered_keys.append(key)

            if not registered_keys:
                raise ValueError("Script output NetCDF contained no valid 2D lat/lon variables.")

            return registered_keys, self.get_metadata()

    @staticmethod
    def _detect_ensemble_dim(da: xr.DataArray, entry: VariableEntry, ens_dim: str | None = None) -> str:
        """Find the ensemble/member dimension on a DataArray, or raise ValueError."""
        if ens_dim and ens_dim in da.dims:
            return ens_dim
        for cand in ("number", "member", "ensemble", "realization", "ens", "perturbation"):
            for d in da.dims:
                if d.lower() == cand:
                    return d
        for ed in entry.extra_dims:
            if ed["dim"] in da.dims and da.sizes[ed["dim"]] > 1:
                return ed["dim"]
        raise ValueError("This variable has no multi-member ensemble dimension.")

    @staticmethod
    def _slice_extra_dims(
        da: xr.DataArray,
        entry: VariableEntry,
        dim_indices: dict[str, int] | None = None,
        level_idx: int = 0,
        skip_dim: str | None = None,
    ) -> xr.DataArray:
        """Slice all non-geo, non-time extra dimensions (except skip_dim) to the selected indices."""
        dmap = dict(dim_indices or {})
        for ed in entry.extra_dims:
            dn = ed["dim"]
            if dn == skip_dim or dn not in da.dims:
                continue
            raw_i = dmap.get(dn, level_idx if dn == entry.level_dim else 0)
            idx = max(0, min(da.sizes[dn] - 1, int(raw_i)))
            da = da.isel({dn: idx}, drop=True)
        return da

    @staticmethod
    def _normalize_geo_array(
        arr: np.ndarray, lats: np.ndarray, lons: np.ndarray, lat_ascending: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize a (..., lat, lon) array so lons are contiguous ascending and lats are ordered."""
        lons_norm, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons)
        if lon_split is not None:
            ord_lon = (np.arange(lons_norm.size) + lon_split) % lons_norm.size
            arr = arr[..., :, ord_lon]
        elif lon_order is not None:
            arr = arr[..., :, lon_order]
        elif flip_lon:
            arr = arr[..., :, ::-1]
        lons = lons_norm
        if lats.size > 1 and ((lat_ascending and lats[0] > lats[-1]) or (not lat_ascending and lats[0] < lats[-1])):
            lats = lats[::-1]
            arr = arr[..., ::-1, :]
        return arr, lats, lons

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

            da_a = self._slice_extra_dims(self.datasets[ea.ds_index][ea.var_name], ea, dim_a)
            da_b = self._slice_extra_dims(self.datasets[eb.ds_index][eb.var_name], eb, dim_b)

            def _norm_geo(da: xr.DataArray, lat_d: str, lon_d: str) -> xr.DataArray:
                if lon_d in da.coords:
                    lons = np.asarray(da[lon_d].values, dtype=np.float64)
                    lons_norm, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons)
                    if lon_split is not None:
                        ord_lon = (np.arange(lons_norm.size) + lon_split) % lons_norm.size
                        da = da.isel({lon_d: ord_lon})
                    elif lon_order is not None:
                        da = da.isel({lon_d: lon_order})
                    elif flip_lon:
                        da = da.isel({lon_d: slice(None, None, -1)})
                    da = da.assign_coords({lon_d: lons_norm})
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
            ens_dim = self._detect_ensemble_dim(da, entry, ens_dim)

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

            ens_dim = self._detect_ensemble_dim(da, entry, ens_dim)

            if entry.time_dim and entry.time_dim in da.dims:
                ti = max(0, min(da.sizes[entry.time_dim] - 1, int(time_idx)))
                da = da.isel({entry.time_dim: ti})
            da = self._slice_extra_dims(da, entry, dim_indices, level_idx=level_idx, skip_dim=ens_dim)

            lats = np.asarray(da[entry.lat_dim].values, dtype=np.float64)
            lons = np.asarray(da[entry.lon_dim].values, dtype=np.float64)
            arr3d = np.asarray(
                da.transpose(ens_dim, entry.lat_dim, entry.lon_dim).values, dtype=np.float32
            )
            arr3d, lats, lons = self._normalize_geo_array(arr3d, lats, lons, lat_ascending=False)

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

    @staticmethod
    def _detect_pressure_dim(
        da: xr.DataArray,
        entry: VariableEntry,
        preferred: str | None = None,
    ) -> str | None:
        """Identify a multi-level vertical pressure dimension on a DataArray."""
        if preferred and preferred in da.dims and da.sizes[preferred] >= 2:
            return preferred
        if entry.level_dim and entry.level_dim in da.dims and da.sizes[entry.level_dim] >= 2:
            return entry.level_dim
        candidates = (
            "isobaricinhpa",
            "isobaricinpa",
            "plev",
            "pressure",
            "level",
            "pl",
            "pres",
            "lev",
        )
        for cand in candidates:
            for d in da.dims:
                if str(d).lower() == cand and da.sizes[d] >= 2:
                    return str(d)
        for ed in entry.extra_dims:
            dn = ed["dim"]
            units_l = str(ed.get("units", "")).lower()
            if dn in da.dims and da.sizes[dn] >= 2 and any(u in units_l for u in ("hpa", "pa", "mb")):
                return dn
        return None

    @staticmethod
    def _pressure_values_hpa(da: xr.DataArray, p_dim: str) -> np.ndarray:
        """Extract numeric pressure coordinate values normalized to hPa."""
        if p_dim not in da.coords:
            raise ValueError(f"Pressure dimension '{p_dim}' has no coordinate values.")
        coord = da.coords[p_dim]
        vals = np.asarray(coord.values, dtype=np.float64)
        if vals.ndim != 1 or vals.size < 2 or not np.all(np.isfinite(vals)):
            raise ValueError(f"Pressure coordinate '{p_dim}' must be 1D with finite numeric values.")
        units_l = str(coord.attrs.get("units", "")).strip().lower()
        is_pa = (
            ("pa" in units_l and "hpa" not in units_l and "mb" not in units_l)
            or float(np.nanmax(vals)) > 2000.0
        )
        if is_pa:
            vals = vals / 100.0
        return vals

    @staticmethod
    def _omega_to_hpa_per_sec(da: xr.DataArray, entry: VariableEntry) -> float:
        """Return multiplicative factor converting omega units to hPa/s."""
        units_l = (str(entry.units or "") or str(da.attrs.get("units", ""))).strip().lower()
        units_compact = units_l.replace(" ", "").replace("**", "^")
        if any(tok in units_compact for tok in ("hpa/h", "mb/h", "hpah^-1", "mbh^-1", "hpah-1", "mbh-1")):
            return 1.0 / 3600.0
        if any(tok in units_compact for tok in ("hpa/s", "mb/s", "hpas^-1", "mbs^-1", "hpas-1", "mbs-1")):
            return 1.0
        if any(tok in units_compact for tok in ("pa/h", "pah^-1", "pah-1")):
            return 1.0 / 360000.0
        return 0.01

    @staticmethod
    def _pressure_to_alt_km(p_hpa: float) -> float:
        """Convert pressure in hPa to standard-atmosphere altitude in km."""
        p_clamped = max(1.0, min(1100.0, float(p_hpa)))
        return 44.3308 * (1.0 - (p_clamped / 1013.25) ** 0.190263)

    @staticmethod
    def _parse_time_step_seconds(times_lbl: list[str]) -> list[float]:
        """Parse per-step time deltas in seconds from formatted time labels (UTC-safe)."""
        from datetime import datetime, timezone

        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        ts_secs: list[float] = []
        rel_re = re.compile(r"^[+-]?\s*(\d+(?:\.\d+)?)\s*(s|m|h|d)\b", re.IGNORECASE)
        unit_mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}

        for tl in times_lbl:
            parsed: float | None = None
            s = str(tl).strip()
            for fmt in (
                "%Y-%m-%d %H:%M UTC",
                "%Y-%m-%d %H:%M:%S UTC",
                "%Y-%m-%d %H:%M",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M",
            ):
                try:
                    dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
                    parsed = (dt - epoch).total_seconds()
                    break
                except ValueError:
                    pass
            if parsed is None:
                m = rel_re.match(s)
                if m:
                    sign_val = -1.0 if s.startswith("-") else 1.0
                    parsed = sign_val * float(m.group(1)) * unit_mult[m.group(2).lower()]
            ts_secs.append(parsed if parsed is not None else float("nan"))

        dt_steps: list[float] = []
        for i in range(max(0, len(times_lbl) - 1)):
            if np.isfinite(ts_secs[i]) and np.isfinite(ts_secs[i + 1]) and ts_secs[i + 1] > ts_secs[i]:
                dt_steps.append(ts_secs[i + 1] - ts_secs[i])
            else:
                dt_steps.append(21600.0)
        return dt_steps

    def load_trajectory_demo(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Load a synthetic 4D baroclinic cyclone + jet stream dataset for 3D Omega trajectory demos."""
        n_t = 25
        times = np.array(
            [np.datetime64("2026-01-15T00:00", "m") + np.timedelta64(3 * i, "h") for i in range(n_t)]
        )
        plevs = np.array([1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0, 150.0], dtype=np.float64)
        lats = np.linspace(15.0, 75.0, 73, dtype=np.float64)
        lons = np.linspace(-100.0, 20.0, 145, dtype=np.float64)

        p_norm = (1000.0 - plevs) / 850.0
        jet_p = np.exp(-0.5 * ((plevs - 260.0) / 170.0) ** 2)
        low_p = np.exp(-0.5 * ((plevs - 880.0) / 180.0) ** 2)
        omega_p = np.sin(np.pi * np.clip((plevs - 150.0) / 850.0, 0.0, 1.0))

        lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
        lat_rad = np.deg2rad(lat2d)

        u4d = np.empty((n_t, len(plevs), len(lats), len(lons)), dtype=np.float32)
        v4d = np.empty_like(u4d)
        w4d = np.empty_like(u4d)
        t4d = np.empty_like(u4d)
        gh4d = np.empty_like(u4d)

        base_z = np.array([self._pressure_to_alt_km(p) * 1000.0 for p in plevs], dtype=np.float64)
        base_t = 288.15 - 0.0065 * np.minimum(base_z, 11000.0)

        for ti in range(n_t):
            hr = float(ti * 3.0)
            lon_c = -62.0 + 0.52 * hr
            lat_c = 38.0 + 0.14 * hr

            jet_lat = 44.0 + 5.5 * np.sin(np.deg2rad((lon2d - lon_c) * 4.5))
            jet_merid = np.exp(-0.5 * ((lat2d - jet_lat) / 10.5) ** 2)

            dlat = lat2d - lat_c
            dlon = (lon2d - lon_c) * np.cos(lat_rad)
            r2 = dlat * dlat + dlon * dlon
            cyc_env = np.exp(-r2 / (2.0 * 11.5 * 11.5))

            wave_phase = np.deg2rad((lon2d - lon_c) * 5.0)
            wave_lat_env = np.exp(-0.5 * ((lat2d - (lat_c + 4.0)) / 14.0) ** 2)

            wcb_dlon = lon2d - (lon_c + 9.0)
            wcb_dlat = lat2d - (lat_c + 1.0)
            wcb_env = np.exp(-0.5 * ((wcb_dlon / 10.0) ** 2 + (wcb_dlat / 9.0) ** 2))

            dry_dlon = lon2d - (lon_c - 11.0)
            dry_dlat = lat2d - (lat_c + 2.0)
            dry_env = np.exp(-0.5 * ((dry_dlon / 10.0) ** 2 + (dry_dlat / 9.5) ** 2))

            for pi in range(len(plevs)):
                u_bg = (6.0 + 46.0 * jet_p[pi]) * jet_merid + 4.0 * p_norm[pi]
                u_cyc = (-16.0 * low_p[pi] - 6.0 * (1.0 - jet_p[pi])) * (dlat / 10.0) * cyc_env
                u_grid = u_bg + u_cyc

                v_wave = (14.0 + 18.0 * jet_p[pi]) * np.sin(wave_phase) * wave_lat_env
                v_cyc = (16.0 * low_p[pi] + 5.0) * (dlon / 10.0) * cyc_env
                v_wcb = 12.0 * (0.4 + 0.6 * omega_p[pi]) * wcb_env
                v_grid = v_wave + v_cyc + v_wcb

                w_grid = (-1.15 * wcb_env + 0.85 * dry_env) * omega_p[pi]

                t_grid = (
                    base_t[pi]
                    - 0.52 * (lat2d - 42.0)
                    + 6.5 * np.sin(wave_phase) * wave_lat_env * (1.0 - 0.5 * p_norm[pi])
                )
                gh_grid = (
                    base_z[pi]
                    - 16.0 * (lat2d - 42.0) * (0.3 + 0.7 * p_norm[pi])
                    - 190.0 * cyc_env * (0.55 + 0.45 * p_norm[pi])
                )

                u4d[ti, pi] = u_grid.astype(np.float32)
                v4d[ti, pi] = v_grid.astype(np.float32)
                w4d[ti, pi] = w_grid.astype(np.float32)
                t4d[ti, pi] = t_grid.astype(np.float32)
                gh4d[ti, pi] = gh_grid.astype(np.float32)

        coords = {
            "time": times,
            "isobaricInhPa": ("isobaricInhPa", plevs, {"units": "hPa", "long_name": "pressure"}),
            "latitude": ("latitude", lats, {"units": "degrees_north"}),
            "longitude": ("longitude", lons, {"units": "degrees_east"}),
        }
        dims = ("time", "isobaricInhPa", "latitude", "longitude")
        ds = xr.Dataset(
            data_vars={
                "u": (dims, u4d, {"long_name": "U Component of Wind", "units": "m s**-1"}),
                "v": (dims, v4d, {"long_name": "V Component of Wind", "units": "m s**-1"}),
                "w": (dims, w4d, {"long_name": "Vertical Velocity (Omega)", "units": "Pa s**-1"}),
                "t": (dims, t4d, {"long_name": "Temperature", "units": "K"}),
                "gh": (dims, gh4d, {"long_name": "Geopotential Height", "units": "gpm"}),
            },
            coords=coords,
            attrs={"title": "MetPlot 3D Omega Baroclinic Demo", "source": "MetPlot Synthetic NWP"},
        )

        reg_keys: dict[str, str] = {}
        with self._lock:
            self.close()
            self.datasets = [ds]
            self.file_path = "3D_Omega_Baroclinic_Demo.nc"
            for vname in ds.data_vars:
                k = self._register_dataarray(0, "demo", vname, ds[vname], multi_group=False)
                if k:
                    reg_keys[str(vname)] = k
            meta = self.get_metadata()

        demo_cfg = {
            "u_key": reg_keys["u"],
            "v_key": reg_keys["v"],
            "w_key": reg_keys["w"],
            "bg_var_key": reg_keys["w"],
            "gh_var_key": reg_keys["gh"],
            "bg_level_idx": 4,
            "start_lat": 34.5,
            "start_lon": -54.0,
            "start_pressure_hpa": 850.0,
            "start_time_idx": 0,
            "direction": "forward",
            "cluster": True,
            "vertical_cluster": True,
            "max_days": 3.0,
        }
        return meta, demo_cfg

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
        w_key: str | None = None,
        start_pressure_hpa: float | None = None,
        level_dim: str | None = None,
        vertical_cluster: bool = False,
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        """Compute forward/backward 2D or 3D (Omega) air parcel trajectories via streaming 2D slabs."""
        R_EARTH = 6371000.0
        use_3d = bool(w_key and str(w_key).strip())

        def _report(done: int, total: int, detail: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(int(done), max(1, int(total)), str(detail))
                except Exception:
                    pass

        def _geo_norm_plan(
            lats_a: np.ndarray, lons_a: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, int | None, np.ndarray | None, bool, bool]:
            lons_a, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons_a)
            flip_lat = bool(lats_a.size > 1 and lats_a[0] > lats_a[-1])
            if flip_lat:
                lats_a = lats_a[::-1]
            return lats_a, lons_a, lon_split, lon_order, flip_lon, flip_lat

        class _SlabWindow:
            """On-demand 2D (lat, lon) slab loader retaining only the active time-step window."""

            def __init__(
                self,
                da: xr.DataArray,
                entry: VariableEntry,
                ds_lock: threading.Lock,
                lon_split: int | None,
                lon_order: np.ndarray | None,
                flip_lon: bool,
                flip_lat: bool,
                p_dim: str | None = None,
                ord_p: np.ndarray | None = None,
            ) -> None:
                self.da = da
                self.entry = entry
                self.ds_lock = ds_lock
                self.lon_split = lon_split
                self.lon_order = lon_order
                self.flip_lon = flip_lon
                self.flip_lat = flip_lat
                self.p_dim = p_dim
                self.ord_p = ord_p
                self.cache: dict[tuple[int, int], np.ndarray] = {}

            def get_slab(self, t_idx: int, p_idx: int = 0) -> np.ndarray:
                key = (int(t_idx), int(p_idx))
                cached = self.cache.get(key)
                if cached is not None:
                    return cached
                isel_map: dict[str, int] = {self.entry.time_dim: int(t_idx)}
                if self.p_dim is not None and self.ord_p is not None:
                    isel_map[self.p_dim] = int(self.ord_p[int(p_idx)])
                with self.ds_lock:
                    slab_da = self.da.isel(isel_map)
                    for d in slab_da.dims:
                        if d not in (self.entry.lat_dim, self.entry.lon_dim):
                            slab_da = slab_da.isel({d: 0})
                    slab = np.asarray(
                        slab_da.transpose(self.entry.lat_dim, self.entry.lon_dim).values,
                        dtype=np.float32,
                    )
                if self.lon_split is not None:
                    k0 = self.lon_split
                    slab = np.concatenate((slab[:, k0:], slab[:, :k0]), axis=1)
                elif self.lon_order is not None:
                    slab = slab[:, self.lon_order]
                elif self.flip_lon:
                    slab = slab[:, ::-1]
                if self.flip_lat:
                    slab = slab[::-1, :]
                self.cache[key] = slab
                return slab

            def retain_times(self, keep_times: set[int]) -> None:
                if not self.cache:
                    return
                stale = [k for k in self.cache if k[0] not in keep_times]
                for k in stale:
                    del self.cache[k]

            def clear(self) -> None:
                self.cache.clear()

        with self._lock:
            eu = self.variables.get(u_key)
            ev = self.variables.get(v_key)
            if eu is None or ev is None:
                raise ValueError("Both U-wind and V-wind variables must be selected.")
            ew = self.variables.get(w_key) if use_3d else None
            if use_3d and ew is None:
                raise ValueError(f"Selected Omega variable '{w_key}' was not found in dataset.")

            raw_u = self.datasets[eu.ds_index][eu.var_name]
            raw_v = self.datasets[ev.ds_index][ev.var_name]
            raw_w = self.datasets[ew.ds_index][ew.var_name] if ew is not None else None

            lock_u = self._ds_locks.setdefault(eu.ds_index, threading.Lock())
            lock_v = self._ds_locks.setdefault(ev.ds_index, threading.Lock())
            lock_w = self._ds_locks.setdefault(ew.ds_index, threading.Lock()) if ew is not None else None

            if use_3d and ew is not None and raw_w is not None:
                p_dim_u = self._detect_pressure_dim(raw_u, eu, preferred=level_dim)
                p_dim_v = self._detect_pressure_dim(raw_v, ev, preferred=level_dim)
                p_dim_w = self._detect_pressure_dim(raw_w, ew, preferred=level_dim)
                if not (p_dim_u and p_dim_v and p_dim_w):
                    raise ValueError(
                        "3D Omega trajectory requires U, V, and Omega to have at least 2 pressure levels."
                    )
                dau = self._slice_extra_dims(raw_u, eu, dim_indices, skip_dim=p_dim_u)
                dav = self._slice_extra_dims(raw_v, ev, dim_indices, skip_dim=p_dim_v)
                daw = self._slice_extra_dims(raw_w, ew, dim_indices, skip_dim=p_dim_w)
            else:
                p_dim_u = p_dim_v = p_dim_w = None
                dau = self._slice_extra_dims(raw_u, eu, dim_indices)
                dav = self._slice_extra_dims(raw_v, ev, dim_indices)
                daw = None

            if not eu.time_dim or eu.time_dim not in dau.dims or dau.sizes[eu.time_dim] < 2:
                raise ValueError("Wind variables need at least 2 time steps to compute a trajectory.")

            if use_3d and ew is not None and daw is not None:
                n_t = min(int(dau.sizes[eu.time_dim]), int(dav.sizes[ev.time_dim]), int(daw.sizes[ew.time_dim]))
            else:
                n_t = min(int(dau.sizes[eu.time_dim]), int(dav.sizes[ev.time_dim]))

            if n_t < 2:
                raise ValueError("Wind variables need at least 2 time steps to compute a trajectory.")

            times_lbl = list(eu.times[:n_t])

        def _build_window(
            da: xr.DataArray,
            e: VariableEntry,
            ds_lock: threading.Lock,
            p_dim: str | None = None,
        ) -> tuple[_SlabWindow, np.ndarray, np.ndarray, np.ndarray | None]:
            with ds_lock:
                lats_a = np.asarray(da[e.lat_dim].values, dtype=np.float64)
                lons_a = np.asarray(da[e.lon_dim].values, dtype=np.float64)
                p_raw = self._pressure_values_hpa(da, p_dim) if p_dim is not None else None
            lats_n, lons_n, lon_split, lon_order, flip_lon, flip_lat = _geo_norm_plan(lats_a, lons_a)
            ord_p: np.ndarray | None = None
            p_sorted: np.ndarray | None = None
            if p_raw is not None:
                ord_p = np.argsort(p_raw)
                p_sorted = p_raw[ord_p]
            win = _SlabWindow(
                da=da,
                entry=e,
                ds_lock=ds_lock,
                lon_split=lon_split,
                lon_order=lon_order,
                flip_lon=flip_lon,
                flip_lat=flip_lat,
                p_dim=p_dim,
                ord_p=ord_p,
            )
            return win, lats_n, lons_n, p_sorted

        if use_3d and ew is not None and daw is not None and lock_w is not None and p_dim_u and p_dim_v and p_dim_w:
            u_win, lats, lons, p_u = _build_window(dau, eu, lock_u, p_dim_u)
            v_win, _, _, p_v = _build_window(dav, ev, lock_v, p_dim_v)
            w_win, _, _, p_w = _build_window(daw, ew, lock_w, p_dim_w)
            assert p_u is not None and p_v is not None and p_w is not None
            omega_to_hpa_s = self._omega_to_hpa_per_sec(daw, ew)
            p_min = float(max(p_u[0], p_v[0], p_w[0]))
            p_max = float(min(p_u[-1], p_v[-1], p_w[-1]))
            if p_max <= p_min:
                p_min = float(min(p_u[0], p_v[0], p_w[0]))
                p_max = float(max(p_u[-1], p_v[-1], p_w[-1]))
            if start_pressure_hpa is not None and np.isfinite(start_pressure_hpa):
                p0_init = float(start_pressure_hpa)
            elif dim_indices and p_dim_u in dim_indices:
                with lock_u:
                    raw_p = self._pressure_values_hpa(raw_u, p_dim_u)
                idx_p = max(0, min(len(raw_p) - 1, int(dim_indices[p_dim_u])))
                p0_init = float(raw_p[idx_p])
            else:
                p0_init = float(np.clip(700.0, p_min, p_max))
            p0_init = float(np.clip(p0_init, p_min, p_max))
        else:
            u_win, lats, lons, _ = _build_window(dau, eu, lock_u, None)
            v_win, _, _, _ = _build_window(dav, ev, lock_v, None)
            w_win = None
            p_u = p_v = p_w = None
            omega_to_hpa_s = 0.01
            p_min = p_max = p0_init = None

        dt_steps = self._parse_time_step_seconds(times_lbl)

        lat_min, lat_max = float(lats[0]), float(lats[-1])
        lon_min, lon_max = float(lons[0]), float(lons[-1])
        is_global_lon = (lon_max - lon_min) >= 350.0
        n_lat, n_lon = len(lats), len(lons)
        seam_dlon = max(1e-9, (lon_min + 360.0) - lon_max) if is_global_lon else 1.0

        log_p_u = np.log(np.maximum(p_u, 1e-3)) if p_u is not None else None
        log_p_v = np.log(np.maximum(p_v, 1e-3)) if p_v is not None else None
        log_p_w = np.log(np.maximum(p_w, 1e-3)) if p_w is not None else None

        def _lon_bracket(lo: float) -> tuple[int, int, float] | None:
            if is_global_lon:
                lo = ((lo + 180.0) % 360.0) - 180.0
                if lo >= lon_max or lo < lon_min:
                    fx = ((lo - lon_max) % 360.0) / seam_dlon
                    return n_lon - 1, 0, max(0.0, min(1.0, fx))
            elif lo < lon_min or lo > lon_max:
                return None
            ix0 = int(np.searchsorted(lons, lo)) - 1
            ix0 = max(0, min(n_lon - 2, ix0))
            ix1 = ix0 + 1
            fx = (lo - lons[ix0]) / max(1e-9, lons[ix1] - lons[ix0])
            return ix0, ix1, max(0.0, min(1.0, fx))

        def _bilinear(grid2d: np.ndarray, la: float, lo: float) -> float | None:
            if la < lat_min or la > lat_max:
                return None
            lb = _lon_bracket(lo)
            if lb is None:
                return None
            ix0, ix1, fx = lb
            iy = int(np.searchsorted(lats, la)) - 1
            iy = max(0, min(n_lat - 2, iy))
            fy = (la - lats[iy]) / max(1e-9, lats[iy + 1] - lats[iy])
            fy = max(0.0, min(1.0, fy))
            v00 = float(grid2d[iy, ix0])
            v01 = float(grid2d[iy, ix1])
            v10 = float(grid2d[iy + 1, ix0])
            v11 = float(grid2d[iy + 1, ix1])
            if not (np.isfinite(v00) and np.isfinite(v01) and np.isfinite(v10) and np.isfinite(v11)):
                return None
            return (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy

        def _trilinear(
            win: _SlabWindow,
            t_idx: int,
            log_p_axis: np.ndarray,
            p_hpa: float,
            la: float,
            lo: float,
        ) -> float | None:
            if la < lat_min or la > lat_max:
                return None
            if not is_global_lon and (lo < lon_min or lo > lon_max):
                return None
            lp = float(np.log(max(1e-3, p_hpa)))
            lp = max(float(log_p_axis[0]), min(float(log_p_axis[-1]), lp))
            n_p = len(log_p_axis)
            iz0 = int(np.searchsorted(log_p_axis, lp)) - 1
            iz0 = max(0, min(n_p - 2, iz0))
            iz1 = iz0 + 1
            fp = (lp - float(log_p_axis[iz0])) / max(1e-9, float(log_p_axis[iz1] - log_p_axis[iz0]))
            fp = max(0.0, min(1.0, fp))
            if fp < 1e-9:
                val0 = _bilinear(win.get_slab(t_idx, iz0), la, lo)
                if val0 is not None:
                    return val0
                return _bilinear(win.get_slab(t_idx, iz1), la, lo)
            if fp > 1.0 - 1e-9:
                val1 = _bilinear(win.get_slab(t_idx, iz1), la, lo)
                if val1 is not None:
                    return val1
                return _bilinear(win.get_slab(t_idx, iz0), la, lo)
            val0 = _bilinear(win.get_slab(t_idx, iz0), la, lo)
            val1 = _bilinear(win.get_slab(t_idx, iz1), la, lo)
            if val0 is None and val1 is None:
                return None
            if val0 is None:
                return val1
            if val1 is None:
                return val0
            return val0 * (1.0 - fp) + val1 * fp

        def _sample_2d(tf: float, la: float, lo: float) -> tuple[float, float] | None:
            tf = max(0.0, min(float(n_t - 1), tf))
            i0 = int(np.floor(tf))
            i1 = min(n_t - 1, i0 + 1)
            frac = tf - i0
            if i1 != i0 and frac > 1.0 - 1e-6:
                i0 = i1
                frac = 0.0
            u0 = _bilinear(u_win.get_slab(i0), la, lo)
            v0 = _bilinear(v_win.get_slab(i0), la, lo)
            if u0 is None or v0 is None:
                return None
            if i1 == i0 or frac < 1e-6:
                return u0, v0
            u1 = _bilinear(u_win.get_slab(i1), la, lo)
            v1 = _bilinear(v_win.get_slab(i1), la, lo)
            if u1 is None or v1 is None:
                return u0, v0
            return u0 * (1.0 - frac) + u1 * frac, v0 * (1.0 - frac) + v1 * frac

        def _sample_3d(tf: float, la: float, lo: float, p_hpa: float) -> tuple[float, float, float] | None:
            assert w_win is not None and log_p_u is not None and log_p_v is not None and log_p_w is not None
            tf = max(0.0, min(float(n_t - 1), tf))
            i0 = int(np.floor(tf))
            i1 = min(n_t - 1, i0 + 1)
            frac = tf - i0
            if i1 != i0 and frac > 1.0 - 1e-6:
                i0 = i1
                frac = 0.0
            u0 = _trilinear(u_win, i0, log_p_u, p_hpa, la, lo)
            v0 = _trilinear(v_win, i0, log_p_v, p_hpa, la, lo)
            w0 = _trilinear(w_win, i0, log_p_w, p_hpa, la, lo)
            if u0 is None or v0 is None:
                return None
            w0_val = 0.0 if w0 is None else w0
            if i1 == i0 or frac < 1e-6:
                return u0, v0, w0_val
            u1 = _trilinear(u_win, i1, log_p_u, p_hpa, la, lo)
            v1 = _trilinear(v_win, i1, log_p_v, p_hpa, la, lo)
            w1 = _trilinear(w_win, i1, log_p_w, p_hpa, la, lo)
            if u1 is None or v1 is None:
                return u0, v0, w0_val
            w1_val = w0_val if w1 is None else w1
            return (
                u0 * (1.0 - frac) + u1 * frac,
                v0 * (1.0 - frac) + v1 * frac,
                w0_val * (1.0 - frac) + w1_val * frac,
            )

        def _deriv(
            tf: float, la: float, lo: float, p_hpa: float | None, sign: float
        ) -> tuple[float, float, float] | None:
            if use_3d and p_hpa is not None:
                uvw = _sample_3d(tf, la, lo, p_hpa)
                if uvw is None:
                    return None
                u_val, v_val, w_val = uvw[0] * sign, uvw[1] * sign, uvw[2] * sign
                dp_dt = w_val * omega_to_hpa_s
            else:
                uv = _sample_2d(tf, la, lo)
                if uv is None:
                    return None
                u_val, v_val = uv[0] * sign, uv[1] * sign
                dp_dt = 0.0
            dlat = float(np.rad2deg(v_val / R_EARTH))
            cos_lat = max(0.04, float(np.cos(np.deg2rad(la))))
            dlon = float(np.rad2deg(u_val / (R_EARTH * cos_lat)))
            return dlat, dlon, dp_dt

        def _clamp_p(val: float | None) -> float | None:
            if val is None or p_min is None or p_max is None:
                return val
            return max(p_min, min(p_max, val))

        def _make_point(
            la: float,
            lo: float,
            tf: float,
            hrs: float,
            day_bucket: int,
            is_day: bool,
            spd: float,
            p_val: float | None,
            omega_raw: float | None,
        ) -> dict[str, Any]:
            tl_i = max(0, min(n_t - 1, int(round(tf))))
            pt: dict[str, Any] = {
                "lat": round(la, 4),
                "lon": round(lo, 4),
                "t": round(tf, 4),
                "hours": round(hrs, 1),
                "day": day_bucket,
                "timeLabel": times_lbl[tl_i],
                "speed": round(spd, 2),
                "isDayMark": is_day,
            }
            if use_3d and p_val is not None:
                omega_pas = (omega_raw or 0.0) * (omega_to_hpa_s * 100.0)
                pt["pressure"] = round(p_val, 1)
                pt["omega"] = round(omega_pas, 3)
                pt["altKm"] = round(self._pressure_to_alt_km(p_val), 2)
            return pt

        seeds: list[tuple[float, float, float | None, bool]] = [(start_lat, start_lon, p0_init, True)]
        if cluster:
            d_deg = 0.6
            seeds.extend([
                (start_lat + d_deg, start_lon, p0_init, False),
                (start_lat - d_deg, start_lon, p0_init, False),
                (start_lat, start_lon + d_deg, p0_init, False),
                (start_lat, start_lon - d_deg, p0_init, False),
            ])
        if use_3d and vertical_cluster and p0_init is not None and p_min is not None and p_max is not None:
            for dp in (-75.0, 75.0):
                p_off = float(np.clip(p0_init + dp, p_min, p_max))
                if abs(p_off - p0_init) >= 15.0:
                    seeds.append((start_lat, start_lon, p_off, False))

        dirs = ["forward", "backward"] if direction == "both" else [direction]
        steps = max(2, int(substeps_per_frame))
        max_sec = float(max_days) * 86400.0 if (max_days is not None and float(max_days) > 0) else None
        start_idx = max(0, min(n_t - 1, int(start_time_idx)))

        def _count_dir_steps(dir_mode: str) -> int:
            idx = start_idx
            acc = 0.0
            cnt = 0
            while True:
                if dir_mode == "forward":
                    if idx >= n_t - 1:
                        break
                    fdt = dt_steps[idx]
                    idx += 1
                else:
                    if idx <= 0:
                        break
                    fdt = dt_steps[idx - 1]
                    idx -= 1
                cnt += 1
                acc += fdt
                if max_sec is not None and acc >= max_sec - 1e-3:
                    break
            return cnt

        dir_step_counts = {dm: _count_dir_steps(dm) for dm in dirs}
        total_steps = max(1, sum(dir_step_counts.values()))
        steps_done = 0

        def _retain_all(keep: set[int]) -> None:
            u_win.retain_times(keep)
            v_win.retain_times(keep)
            if w_win is not None:
                w_win.retain_times(keep)

        def _clear_all() -> None:
            u_win.clear()
            v_win.clear()
            if w_win is not None:
                w_win.clear()

        _report(0, total_steps, "Initializing air parcel trajectory...")
        tracks: list[dict[str, Any]] = []
        try:
            for d_mode in dirs:
                sign = 1.0 if d_mode == "forward" else -1.0
                dir_lbl = "Forward" if d_mode == "forward" else "Backward"
                cur_idx = start_idx
                _retain_all({cur_idx})

                parcels: list[dict[str, Any]] = []
                for la0, lo0, p0_s, is_p in seeds:
                    la = float(la0)
                    lo = float(lo0)
                    p_cur = _clamp_p(p0_s)
                    if is_global_lon:
                        lo = ((lo + 180.0) % 360.0) - 180.0
                    tf = float(cur_idx)
                    if use_3d and p_cur is not None:
                        s0 = _sample_3d(tf, la, lo, p_cur)
                        spd0 = float(np.hypot(s0[0], s0[1])) if s0 else 0.0
                        w0_init = s0[2] if s0 else 0.0
                    else:
                        s0_2d = _sample_2d(tf, la, lo)
                        spd0 = float(np.hypot(s0_2d[0], s0_2d[1])) if s0_2d else 0.0
                        w0_init = None
                    parcels.append({
                        "la0": float(la0),
                        "lo0": float(lo0),
                        "p0_s": p0_s,
                        "is_primary": is_p,
                        "la": la,
                        "lo": lo,
                        "p_cur": p_cur,
                        "tf": tf,
                        "elapsed_sec": 0.0,
                        "last_day_bucket": 0,
                        "active": True,
                        "pts": [_make_point(la, lo, tf, 0.0, 0, True, spd0, p_cur, w0_init)],
                    })

                dir_steps_done = 0
                while any(p["active"] for p in parcels):
                    if d_mode == "forward":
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

                    for p in parcels:
                        if not p["active"]:
                            continue
                        la = p["la"]
                        lo = p["lo"]
                        p_cur = p["p_cur"]
                        tf = p["tf"]
                        elapsed_sec = p["elapsed_sec"]
                        last_day_bucket = p["last_day_bucket"]
                        pts = p["pts"]
                        stopped = False

                        for s in range(steps):
                            k1 = _deriv(tf, la, lo, p_cur, sign)
                            if k1 is None:
                                stopped = True
                                break
                            p2 = _clamp_p(p_cur + 0.5 * dt_sub * k1[2]) if p_cur is not None else None
                            k2 = _deriv(tf + 0.5 * dt_t, la + 0.5 * dt_sub * k1[0], lo + 0.5 * dt_sub * k1[1], p2, sign)
                            if k2 is None:
                                stopped = True
                                break
                            p3 = _clamp_p(p_cur + 0.5 * dt_sub * k2[2]) if p_cur is not None else None
                            k3 = _deriv(tf + 0.5 * dt_t, la + 0.5 * dt_sub * k2[0], lo + 0.5 * dt_sub * k2[1], p3, sign)
                            if k3 is None:
                                stopped = True
                                break
                            p4 = _clamp_p(p_cur + dt_sub * k3[2]) if p_cur is not None else None
                            k4 = _deriv(tf + dt_t, la + dt_sub * k3[0], lo + dt_sub * k3[1], p4, sign)
                            if k4 is None:
                                stopped = True
                                break

                            la += (dt_sub / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                            lo += (dt_sub / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                            if p_cur is not None:
                                p_cur = _clamp_p(p_cur + (dt_sub / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]))
                            la = max(-89.5, min(89.5, la))
                            if is_global_lon:
                                lo = ((lo + 180.0) % 360.0) - 180.0
                            tf = float(next_idx) if s == steps - 1 else (tf + dt_t)
                            elapsed_sec += dt_sub * sign
                            hit_limit = max_sec is not None and abs(elapsed_sec) >= max_sec - 1e-3

                            hrs = elapsed_sec / 3600.0
                            day_bucket = (
                                int((hrs + 1e-6) // 24.0)
                                if d_mode == "forward"
                                else int(-(((-hrs) + 1e-6) // 24.0))
                            )
                            is_day = day_bucket != last_day_bucket
                            if is_day:
                                last_day_bucket = day_bucket

                            if s == steps - 1 or is_day or hit_limit or (s % 2 == 1):
                                if use_3d and p_cur is not None:
                                    sn = _sample_3d(tf, la, lo, p_cur)
                                    spd = float(np.hypot(sn[0], sn[1])) if sn else 0.0
                                    w_now = sn[2] if sn else 0.0
                                else:
                                    sn2 = _sample_2d(tf, la, lo)
                                    spd = float(np.hypot(sn2[0], sn2[1])) if sn2 else 0.0
                                    w_now = None
                                pts.append(_make_point(la, lo, tf, hrs, day_bucket, is_day, spd, p_cur, w_now))
                            if hit_limit:
                                stopped = True
                                break

                        p["la"] = la
                        p["lo"] = lo
                        p["p_cur"] = p_cur
                        p["tf"] = tf
                        p["elapsed_sec"] = elapsed_sec
                        p["last_day_bucket"] = last_day_bucket
                        if stopped:
                            p["active"] = False

                    cur_idx = next_idx
                    _retain_all({cur_idx})
                    dir_steps_done += 1
                    steps_done += 1
                    t_lbl = times_lbl[cur_idx] if 0 <= cur_idx < len(times_lbl) else ""
                    _report(min(steps_done, total_steps), total_steps, f"{dir_lbl} • {t_lbl}")

                remaining = max(0, dir_step_counts[d_mode] - dir_steps_done)
                if remaining:
                    steps_done += remaining
                    _report(min(steps_done, total_steps), total_steps, f"{dir_lbl} complete")

                for p in parcels:
                    out_tr: dict[str, Any] = {
                        "direction": d_mode,
                        "isPrimary": p["is_primary"],
                        "startLat": round(float(p["la0"]), 4),
                        "startLon": round(float(p["lo0"]), 4),
                        "points": p["pts"],
                    }
                    if use_3d and p["p0_s"] is not None:
                        out_tr["startPressure"] = round(float(_clamp_p(p["p0_s"]) or p["p0_s"]), 1)
                    tracks.append(out_tr)
        finally:
            _clear_all()

        _report(total_steps, total_steps, "Finalizing trajectory...")

        result: dict[str, Any] = {
            "startLat": round(float(start_lat), 4),
            "startLon": round(float(start_lon), 4),
            "startTimeIdx": int(start_time_idx),
            "direction": direction,
            "is3D": use_3d,
            "tracks": tracks,
        }
        if use_3d and p0_init is not None and p_min is not None and p_max is not None:
            pri_pts = [pt for tr in tracks if tr.get("isPrimary") for pt in tr.get("points", []) if "pressure" in pt]
            p_vals = [float(pt["pressure"]) for pt in pri_pts]
            w_vals = [float(pt.get("omega", 0.0)) for pt in pri_pts]
            result["startPressure"] = round(float(p0_init), 1)
            result["pMin"] = round(float(p_min), 1)
            result["pMax"] = round(float(p_max), 1)
            if p_vals:
                result["minPressure"] = round(min(p_vals), 1)
                result["maxPressure"] = round(max(p_vals), 1)
                result["deltaPressure"] = round(p_vals[-1] - p_vals[0], 1)
            if w_vals:
                result["maxAscentOmega"] = round(min(w_vals), 3)
                result["maxDescentOmega"] = round(max(w_vals), 3)
        return result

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
            totals: dict[str, int] = {}
            for e in self.variables.values():
                totals[e.var_name] = totals.get(e.var_name, 0) + 1

            seen: dict[str, int] = {}
            var_list: list[dict[str, Any]] = []
            for e in self.variables.values():
                idx = seen.get(e.var_name, 0) + 1
                seen[e.var_name] = idx
                is_dup = totals[e.var_name] > 1
                formula_name = f"{e.var_name}{idx}" if is_dup else e.var_name
                label = e.label
                if is_dup and label.startswith(f"{e.var_name} — "):
                    label = f"{formula_name} — {label[len(e.var_name) + 3:]}"
                elif is_dup:
                    label = f"{formula_name}: {label}"
                var_list.append(
                    {
                        "key": e.key,
                        "var_name": e.var_name,
                        "formula_name": formula_name,
                        "label": label,
                        "units": e.units,
                        "times": e.times,
                        "levels": e.levels,
                        "level_dim": e.level_dim,
                        "level_units": e.level_units,
                        "extra_dims": e.extra_dims,
                        "is_rgb": e.is_rgb,
                    }
                )
            return {
                "file_path": self.file_path,
                "file_name": Path(self.file_path).name if self.file_path else "",
                "frame_generation": self._frame_generation,
                "variables": var_list,
            }

    @staticmethod
    def _extract_grib_locator(
        da: xr.DataArray,
        isel_dict: dict[str, int],
        lat_dim: str,
        lon_dim: str,
    ) -> tuple[str, int | tuple[int, int], tuple[int, int], float | None, bool] | None:
        """Resolve exact GRIB file path and message byte offset for lock-free multi-core decoding."""
        try:
            node = da._variable._data
            lazy_tuples: list[tuple[Any, ...]] = []
            while hasattr(node, "array"):
                if type(node).__name__ == "LazilyIndexedArray":
                    key = getattr(node, "key", None)
                    tup = getattr(key, "tuple", None)
                    if not isinstance(tup, tuple):
                        return None
                    for elem in tup:
                        if isinstance(elem, (int, np.integer)):
                            continue
                        if isinstance(elem, slice) and elem == slice(None):
                            continue
                        return None
                    lazy_tuples.append(tup)
                node = node.array

            if type(node).__name__ != "OnDiskArray" or getattr(node, "geo_ndim", 0) != 2:
                return None
            fieldset = getattr(getattr(node, "index", None), "fieldset", None)
            grib_path = getattr(fieldset, "path", None)
            if not isinstance(grib_path, str) or not os.path.isfile(grib_path):
                return None

            cur: list[Any] = [
                slice(None) if d in (lat_dim, lon_dim) else int(isel_dict[d])
                for d in da.dims
            ]
            for tup in reversed(lazy_tuples):
                expanded: list[Any] = []
                pos = 0
                for elem in tup:
                    if isinstance(elem, (int, np.integer)):
                        expanded.append(int(elem))
                    else:
                        if pos >= len(cur):
                            return None
                        expanded.append(cur[pos])
                        pos += 1
                if pos != len(cur):
                    return None
                cur = expanded

            if len(cur) != len(node.shape) or len(cur) < 2:
                return None
            if not (isinstance(cur[-2], slice) and isinstance(cur[-1], slice)):
                return None

            header_key = tuple(int(x) for x in cur[:-2])
            msg_ids = node.field_id_index.get(header_key)
            if not msg_ids:
                return None

            shape_hw = (int(node.shape[-2]), int(node.shape[-1]))
            mv = getattr(node, "missing_value", None)
            missing_val = float(mv) if mv is not None else None
            transpose_hw = da.dims.index(lat_dim) > da.dims.index(lon_dim)
            return grib_path, msg_ids[0], shape_hw, missing_val, transpose_hw
        except Exception:
            return None

    def _ensure_grid_geom(
        self,
        var_key: str,
        da: xr.DataArray,
        entry: VariableEntry,
        ds_lock: threading.Lock,
    ) -> tuple[float, float, float, float, bool, int | None, np.ndarray | None, bool, np.ndarray, np.ndarray]:
        """Compute and cache normalized lat/lon bounds, orientation params, and sorted 1D axes."""
        with self._lock:
            if self.variables.get(var_key) is not entry:
                raise KeyError(f"Dataset changed while reading {var_key}")
            geom = self._grid_geom_cache.get(var_key)
        if geom is not None:
            return geom
        with ds_lock:
            self._check_frame_entry(var_key, entry)
            lats = np.asarray(da.coords[entry.lat_dim].values, dtype=np.float64)
            lons = np.asarray(da.coords[entry.lon_dim].values, dtype=np.float64)
        lons, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons)
        flip_lat = bool(lats.size > 1 and lats[0] < lats[-1])
        if flip_lat:
            lats = lats[::-1]
        geom = (
            float(np.min(lats)),
            float(np.max(lats)),
            float(np.min(lons)),
            float(np.max(lons)),
            flip_lat,
            lon_split,
            lon_order,
            flip_lon,
            np.ascontiguousarray(lats, dtype=np.float64),
            np.ascontiguousarray(lons, dtype=np.float64),
        )
        with self._lock:
            if self.variables.get(var_key) is entry:
                self._grid_geom_cache[var_key] = geom
        return geom

    def _check_frame_entry(self, key: str, entry: VariableEntry) -> None:
        with self._lock:
            if self.variables.get(key) is not entry:
                raise KeyError(f"Dataset changed while reading {key}")

    @staticmethod
    def _resolve_crop_rc(
        crop_bbox: tuple[float, float, float, float] | list[float] | None,
        lats_norm: np.ndarray,
        lons_norm: np.ndarray,
    ) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]] | None:
        """Convert (lat_s, lat_n, lon_w, lon_e) into exact grid pixel indices and boundary coords."""
        if not crop_bbox or len(crop_bbox) != 4:
            return None
        orig_h = int(lats_norm.size)
        orig_w = int(lons_norm.size)
        if orig_h < 8 or orig_w < 8:
            return None
        try:
            lat_s, lat_n, lon_w, lon_e = (float(v) for v in crop_bbox)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(lat_s) and np.isfinite(lat_n) and np.isfinite(lon_w) and np.isfinite(lon_e)):
            return None
        if lat_n <= lat_s or lon_e <= lon_w:
            return None

        neg_lats = -lats_norm
        r0 = max(0, int(np.searchsorted(neg_lats, -lat_n, side="left")) - 1)
        r1 = min(orig_h, int(np.searchsorted(neg_lats, -lat_s, side="right")) + 1)
        c0 = max(0, int(np.searchsorted(lons_norm, lon_w, side="left")) - 1)
        c1 = min(orig_w, int(np.searchsorted(lons_norm, lon_e, side="right")) + 1)

        if (r1 - r0) < 4 or (c1 - c0) < 4:
            return None
        if (r1 - r0) * (c1 - c0) >= int(0.70 * orig_h * orig_w):
            return None

        sub_bounds = (
            float(lats_norm[r1 - 1]),
            float(lats_norm[r0]),
            float(lons_norm[c0]),
            float(lons_norm[c1 - 1]),
        )
        return (r0, r1, c0, c1), sub_bounds

    def get_frame(
        self,
        var_key: str,
        time_idx: int = 0,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
        stride: int = 1,
        crop_bbox: tuple[float, float, float, float] | list[float] | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Extract a 2D grid (North-to-South, West-to-East) + metadata using parallel multi-core decoding."""
        req_stride = max(1, min(4, int(stride)))
        wait_ev: threading.Event | None = None
        my_ev: threading.Event | None = None
        while True:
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

                for d in da.dims:
                    if d not in (entry.lat_dim, entry.lon_dim, entry.channel_dim) and d not in isel_dict:
                        isel_dict[d] = 0

                orig_h = int(da.sizes[entry.lat_dim])
                orig_w = int(da.sizes[entry.lon_dim])
                eff_stride = min(req_stride, max(1, min(orig_w, orig_h) - 1))

                ds_lock = self._ds_locks.setdefault(entry.ds_index, threading.Lock())
                geom_cached = self._grid_geom_cache.get(var_key)
                nc_src = self._nc_sources.get(entry.ds_index)
                disk_source = self._ds_sources.get(entry.ds_index, {}).get("playback_source")

            if geom_cached is None:
                geom_cached = self._ensure_grid_geom(var_key, da, entry, ds_lock)

            (
                orig_lat_min,
                orig_lat_max,
                orig_lon_min,
                orig_lon_max,
                flip_lat,
                lon_split,
                lon_order,
                flip_lon,
                lats_norm,
                lons_norm,
            ) = geom_cached

            crop_rc: tuple[int, int, int, int] | None = None
            lat_min, lat_max, lon_min, lon_max = orig_lat_min, orig_lat_max, orig_lon_min, orig_lon_max
            active_crop_meta: list[float] | None = None
            if eff_stride == 1 and crop_bbox is not None:
                resolved = self._resolve_crop_rc(crop_bbox, lats_norm, lons_norm)
                if resolved is not None:
                    crop_rc, (lat_min, lat_max, lon_min, lon_max) = resolved
                    active_crop_meta = [float(crop_bbox[0]), float(crop_bbox[1]), float(crop_bbox[2]), float(crop_bbox[3])]
            elif eff_stride > 1:
                lon_span = orig_lon_max - orig_lon_min
                closed_world = lon_span >= 359.95
                periodic_world = lon_span + lon_span / max(1, orig_w - 1) * 1.15 >= 359.5
                if periodic_world:
                    period_cols = orig_w - int(closed_world)
                    eff_stride = next(step for step in range(eff_stride, 0, -1) if period_cols % step == 0)
                lat_min = float(lats_norm[::eff_stride][-1])
                lon_max = float(lons_norm[::eff_stride][-1])

            selection = tuple(sorted(isel_dict.items()))
            cache_key = (id(entry), var_key, selection, eff_stride, crop_rc)
            with self._lock:
                if self.variables.get(var_key) is not entry:
                    continue
                cached = self._frame_cache.get(cache_key)
                if cached is not None:
                    self._frame_cache.move_to_end(cache_key)
                    return cached

                wait_ev = self._inflight_frames.get(cache_key)
                if wait_ev is None:
                    my_ev = threading.Event()
                    self._inflight_frames[cache_key] = my_ev
                    break

            wait_ev.wait(timeout=30.0)

        try:
            disk_key = None
            generation = self.playback_disk_cache.generation
            if disk_source and crop_rc is None and orig_h * orig_w >= 250_000 and entry.time_dim:
                try:
                    st = os.stat(disk_source[0])
                    if (st.st_size, st.st_mtime_ns, st.st_ctime_ns) == disk_source[1:4]:
                        disk_key = self.playback_disk_cache.key(disk_source, entry.var_name, selection, eff_stride)
                except OSError:
                    pass
            if disk_key:
                hit = self.playback_disk_cache.get(disk_key)
                if hit is not None:
                    payload, cached_meta = hit
                    meta = {**cached_meta, "label": entry.label}
                    self._remember_frame(cache_key, entry, payload, meta)
                    return payload, meta

            if entry.is_rgb and entry.channel_dim:
                with ds_lock:
                    self._check_frame_entry(var_key, entry)
                    slice_da = da.isel(isel_dict).transpose(entry.lat_dim, entry.lon_dim, entry.channel_dim)
                    rgb_arr = np.array(slice_da.values, copy=True)
                if rgb_arr.dtype != np.uint8:
                    rgb_arr = np.clip(np.nan_to_num(rgb_arr, nan=0.0), 0, 255).astype(np.uint8)
                if flip_lat:
                    rgb_arr = rgb_arr[::-1, :, :]
                if lon_split is not None or lon_order is not None:
                    order = lon_order
                    if order is None:
                        order = (np.arange(orig_w) + lon_split) % orig_w
                    if eff_stride > 1:
                        rgb_arr = rgb_arr[::eff_stride, order[::eff_stride], :]
                    else:
                        rgb_arr = rgb_arr[:, order, :]
                elif flip_lon:
                    rgb_arr = rgb_arr[:, ::-1, :]
                if crop_rc is not None:
                    r0, r1, c0, c1 = crop_rc
                    rgb_arr = rgb_arr[r0:r1, c0:c1, :]
                elif eff_stride > 1 and lon_split is None and lon_order is None:
                    rgb_arr = rgb_arr[::eff_stride, ::eff_stride, :]
                if rgb_arr.shape[2] == 3:
                    alpha = np.full((rgb_arr.shape[0], rgb_arr.shape[1], 1), 255, dtype=np.uint8)
                    rgb_arr = np.concatenate((rgb_arr, alpha), axis=2)
                height, width = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                packed = (
                    np.ascontiguousarray(rgb_arr, dtype=np.uint8).tobytes(),
                    "rgba8",
                    0.0,
                    255.0,
                    width,
                    height,
                )
            else:
                use_uint16 = (orig_h * orig_w) > 1_000_000
                packed: tuple[bytes, str, float, float, int, int] | None = None
                if (orig_h * orig_w) >= 250_000 and (nc_src is not None or disk_source):
                    pool = self._get_decode_pool()
                    if pool is not None:
                        grib_loc = self._extract_grib_locator(da, isel_dict, entry.lat_dim, entry.lon_dim)
                        if grib_loc is not None:
                            grib_path, msg_offset, shape_hw, missing_val, transpose_hw = grib_loc
                            try:
                                packed = pool.submit(
                                    decode_grib_frame,
                                    grib_path,
                                    msg_offset,
                                    shape_hw,
                                    missing_val,
                                    transpose_hw,
                                    flip_lat,
                                    flip_lon,
                                    lon_split,
                                    lon_order,
                                    use_uint16,
                                    eff_stride,
                                    crop_rc,
                                ).result()
                            except Exception as exc:
                                logger.debug("Parallel GRIB decode fallback for %s: %s", var_key, exc)
                                packed = None
                        elif nc_src is not None and os.path.isfile(nc_src[0]):
                            nc_path, grp_name = nc_src
                            try:
                                idx_tuple = tuple(
                                    slice(None) if d in (entry.lat_dim, entry.lon_dim) else int(isel_dict[d])
                                    for d in da.dims
                                )
                                transpose_hw = da.dims.index(entry.lat_dim) > da.dims.index(entry.lon_dim)
                                packed = pool.submit(
                                    decode_netcdf_frame,
                                    nc_path,
                                    grp_name,
                                    entry.var_name,
                                    idx_tuple,
                                    transpose_hw,
                                    flip_lat,
                                    flip_lon,
                                    lon_split,
                                    lon_order,
                                    use_uint16,
                                    eff_stride,
                                    crop_rc,
                                ).result()
                            except Exception as exc:
                                logger.debug("Parallel NetCDF decode fallback for %s: %s", var_key, exc)
                                packed = None

                if packed is None:
                    with ds_lock:
                        self._check_frame_entry(var_key, entry)
                        slice_da = da.isel(isel_dict).transpose(entry.lat_dim, entry.lon_dim)
                        data = np.array(slice_da.values, dtype=np.float32, copy=True)
                    packed = pack_frame_fast(
                        data,
                        flip_lat,
                        flip_lon,
                        lon_split,
                        lon_order,
                        use_uint16,
                        stride=eff_stride,
                        crop_rc=crop_rc,
                    )

            payload, dtype_name, frame_min, frame_max, width, height = packed

            time_label = entry.times[t_idx] if t_idx < len(entry.times) else ""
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
                "origWidth": int(orig_w),
                "origHeight": int(orig_h),
                "stride": int(eff_stride),
                "crop": active_crop_meta,
                "dtype": dtype_name,
                "isRgb": bool(entry.is_rgb),
                "latMin": lat_min,
                "latMax": lat_max,
                "lonMin": lon_min,
                "lonMax": lon_max,
                "origLatMin": orig_lat_min,
                "origLatMax": orig_lat_max,
                "origLonMin": orig_lon_min,
                "origLonMax": orig_lon_max,
                "frameMin": frame_min,
                "frameMax": frame_max,
                "varName": entry.var_name,
                "label": entry.label,
                "units": entry.units,
                "timeIdx": t_idx,
                "timeLabel": time_label,
                "levelLabel": level_label,
            }
            self._remember_frame(cache_key, entry, payload, meta)
            if disk_key:
                self.playback_disk_cache.put(disk_key, (payload, meta), generation)
            return payload, meta
        finally:
            if my_ev is not None:
                with self._lock:
                    self._inflight_frames.pop(cache_key, None)
                my_ev.set()

    def _remember_frame(self, key: tuple, entry: VariableEntry, payload: bytes, meta: dict[str, Any]) -> None:
        with self._lock:
            if self.variables.get(key[1]) is entry and len(payload) <= self._frame_cache_max_bytes:
                self._frame_cache[key] = (payload, meta)
                self._frame_cache_bytes += len(payload)
                self._trim_frame_cache()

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
            if entry.is_rgb:
                self._global_minmax_cache[cache_key] = (0.0, 255.0)
                return (0.0, 255.0)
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
    def _find_ffmpeg() -> str | None:
        """Locate ffmpeg: PATH first, then the imageio-ffmpeg bundled binary (pip install imageio-ffmpeg)."""
        found = shutil.which("ffmpeg")
        if found:
            return found
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and os.path.exists(exe):
                return exe
        except Exception:
            pass
        return None

    @staticmethod
    def _encode_gif(frame_paths: list[str], out_path: str, fps: int) -> None:
        fps = max(1, int(fps))
        ffmpeg_bin = ExportSessionManager._find_ffmpeg()
        if ffmpeg_bin:
            # Single global optimal palette + error-diffusion dithering => no per-frame flicker / banding.
            pattern = os.path.join(os.path.dirname(frame_paths[0]), "frame_%05d.png")
            vf = (
                "split[s0][s1];"
                "[s0]palettegen=max_colors=256:stats_mode=full[p];"
                "[s1][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle"
            )
            cmd = [
                ffmpeg_bin, "-y",
                "-framerate", str(fps),
                "-i", pattern,
                "-vf", vf,
                "-loop", "0",
                out_path,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(out_path):
                return
            logger.warning("ffmpeg GIF encode failed (%s), falling back to Pillow", res.stderr[-400:])

        # Pillow fallback: ONE shared palette built from sampled frames (prevents palette flicker).
        n = len(frame_paths)
        sample_ids = sorted({int(round(i)) for i in np.linspace(0, n - 1, min(n, 10))})
        samples = [Image.open(frame_paths[i]).convert("RGB") for i in sample_ids]
        sw = min(samples[0].width, 640)
        sh = max(1, int(samples[0].height * sw / samples[0].width))
        small = [s.resize((sw, sh), Image.Resampling.LANCZOS) for s in samples]
        montage = Image.new("RGB", (sw, sh * len(small)))
        for k, s in enumerate(small):
            montage.paste(s, (0, k * sh))
        palette_img = montage.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

        images = []
        for fp in frame_paths:
            rgb = Image.open(fp).convert("RGB")
            images.append(rgb.quantize(palette=palette_img, dither=Image.Dither.FLOYDSTEINBERG))
        duration_ms = max(20, int(round(1000.0 / fps)))
        images[0].save(
            out_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
            disposal=1,
        )

    @staticmethod
    def _encode_mp4(frame_paths: list[str], out_path: str, fps: int) -> None:
        ffmpeg_bin = ExportSessionManager._find_ffmpeg()
        if ffmpeg_bin:
            # Lossless PNG frames -> high-quality H.264 (bt709 colour, even dimensions, web-friendly faststart).
            pattern = os.path.join(os.path.dirname(frame_paths[0]), "frame_%05d.png")
            vf = (
                "pad=ceil(iw/2)*2:ceil(ih/2)*2,"
                "scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int+lanczos,"
                "format=yuv420p"
            )
            cmd = [
                ffmpeg_bin, "-y",
                "-framerate", str(fps),
                "-i", pattern,
                "-vf", vf,
                "-c:v", "libx264",
                "-preset", "medium",
                "-crf", "15",
                "-pix_fmt", "yuv420p",
                "-colorspace", "bt709",
                "-color_primaries", "bt709",
                "-color_trc", "bt709",
                "-movflags", "+faststart",
                out_path,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(out_path):
                return
            logger.warning("ffmpeg failed (%s), falling back to OpenCV", res.stderr[-400:])

        # Fallback to OpenCV VideoWriter (prefers H.264 codecs when the build provides them)
        import cv2

        first = cv2.imread(frame_paths[0])
        h, w = first.shape[:2]
        w -= w % 2
        h -= h % 2
        writer = None
        for tag in ("avc1", "H264", "mp4v"):
            wr = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*tag), float(fps), (w, h))
            if wr.isOpened():
                writer = wr
                break
            wr.release()
        if writer is None:
            raise RuntimeError("No usable MP4 encoder found. Install ffmpeg or `pip install imageio-ffmpeg`.")
        try:
            for fp in frame_paths:
                img = cv2.imread(fp)
                if img.shape[:2] != (h, w):
                    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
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
        ws_workers = min(8, max(4, (os.cpu_count() or 4) // 2))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=ws_workers, thread_name_prefix="grid-ws")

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
            send_lock = asyncio.Lock()

            async def _handle_msg(message: str | bytes):
                req = None
                try:
                    req = json.loads(message)
                    req_id = req.get("reqId")
                    var_key = req["varKey"]
                    time_idx = int(req.get("timeIdx", 0))
                    level_idx = int(req.get("levelIdx", 0))
                    dim_indices = req.get("dimIndices") or {}
                    stride = int(req.get("stride", 1))
                    crop = req.get("crop")

                    payload, meta = await loop.run_in_executor(
                        self._executor,
                        self.dataset_mgr.get_frame,
                        var_key,
                        time_idx,
                        level_idx,
                        dim_indices,
                        stride,
                        crop,
                    )
                    header_bytes = json.dumps({**meta, "reqId": req_id}, separators=(",", ":")).encode("utf-8")
                    pad = (4 - (len(header_bytes) % 4)) % 4
                    if pad:
                        header_bytes += b" " * pad
                    async with send_lock:
                        await ws.send((struct.pack("<I", len(header_bytes)) + header_bytes, payload))
                except Exception as exc:
                    err = json.dumps({"reqId": req.get("reqId") if isinstance(req, dict) else None, "error": str(exc)})
                    try:
                        async with send_lock:
                            await ws.send(err)
                    except Exception:
                        pass

            tasks = set()
            async for message in ws:
                if len(tasks) >= 8:
                    _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    tasks.intersection_update(pending)
                t = asyncio.create_task(_handle_msg(message))
                tasks.add(t)
                t.add_done_callback(tasks.discard)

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

