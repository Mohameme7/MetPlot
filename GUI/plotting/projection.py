"""WebGL2 map projection configuration defaults and normalization."""

from __future__ import annotations

from typing import Any

import numpy as np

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
