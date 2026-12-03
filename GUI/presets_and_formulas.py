"""Safe xarray Formula Engine, Unified Cross-Model Parameter IDs, and Preset Store for MetPlot."""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

PRESETS_PATH = Path.home() / ".metplot_cache" / "user_presets.json"

DEFAULT_UNIFIED_IDS: dict[str, dict[str, Any]] = {
    "t2m": {
        "label": "2m Temperature",
        "models": {
            "GFS": {"variable": "TMP", "level": "lev_2_m_above_ground"},
            "ICON": {"variable": "t_2m", "level": ""},
            "GEM": {"variable": "TMP", "level": "TGL_2"},
            "GEPS": {"variable": "TMP", "level": "TGL_2"},
            "ECMWF IFS 0.1°": {"variable": "2t", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "2t", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "2t", "level": ""},
        },
        "plot_match": {"vars": ["t2m", "2t", "TMP", "t_2m"], "level_value": None},
    },
    "tp": {
        "label": "Total Precipitation",
        "models": {
            "GFS": {"variable": "APCP", "level": "lev_surface"},
            "ICON": {"variable": "tot_prec", "level": ""},
            "GEM": {"variable": "APCP", "level": "SFC_0"},
            "GEPS": {"variable": "APCP", "level": "SFC_0"},
            "ECMWF IFS 0.1°": {"variable": "tp", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "tp", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "tp", "level": ""},
        },
        "plot_match": {"vars": ["tp", "apcp", "APCP", "tot_prec"], "level_value": None},
    },
    "msl": {
        "label": "Mean Sea Level Pressure",
        "models": {
            "GFS": {"variable": "PRMSL", "level": "lev_mean_sea_level"},
            "ICON": {"variable": "pmsl", "level": ""},
            "GEM": {"variable": "PRMSL", "level": "MSL_0"},
            "GEPS": {"variable": "PRMSL", "level": "MSL_0"},
            "ECMWF IFS 0.1°": {"variable": "msl", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "msl", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "msl", "level": ""},
        },
        "plot_match": {"vars": ["msl", "prmsl", "PRMSL", "pmsl"], "level_value": None},
    },
    "gh500": {
        "label": "500 hPa Geopotential Height",
        "models": {
            "GFS": {"variable": "HGT", "level": "lev_500_mb"},
            "ICON": {"variable": "fi", "level": "500"},
            "GEM": {"variable": "HGT", "level": "ISBL_0500"},
            "GEPS": {"variable": "HGT", "level": "ISBL_0500"},
            "ECMWF IFS 0.1°": {"variable": "gh", "level": "500"},
            "ECMWF IFS 0.25°": {"variable": "gh", "level": "500"},
            "ECMWF AIFS 0.25°": {"variable": "gh", "level": "500"},
        },
        "plot_match": {"vars": ["gh", "z", "HGT", "fi"], "level_value": 500},
    },
    "u500": {
        "label": "500 hPa U-Wind",
        "models": {
            "GFS": {"variable": "UGRD", "level": "lev_500_mb"},
            "ICON": {"variable": "u", "level": "500"},
            "GEM": {"variable": "UGRD", "level": "ISBL_0500"},
            "GEPS": {"variable": "UGRD", "level": "ISBL_0500"},
            "ECMWF IFS 0.1°": {"variable": "u", "level": "500"},
            "ECMWF IFS 0.25°": {"variable": "u", "level": "500"},
            "ECMWF AIFS 0.25°": {"variable": "u", "level": "500"},
        },
        "plot_match": {"vars": ["u", "ugrd", "UGRD"], "level_value": 500},
    },
    "v500": {
        "label": "500 hPa V-Wind",
        "models": {
            "GFS": {"variable": "VGRD", "level": "lev_500_mb"},
            "ICON": {"variable": "v", "level": "500"},
            "GEM": {"variable": "VGRD", "level": "ISBL_0500"},
            "GEPS": {"variable": "VGRD", "level": "ISBL_0500"},
            "ECMWF IFS 0.1°": {"variable": "v", "level": "500"},
            "ECMWF IFS 0.25°": {"variable": "v", "level": "500"},
            "ECMWF AIFS 0.25°": {"variable": "v", "level": "500"},
        },
        "plot_match": {"vars": ["v", "vgrd", "VGRD"], "level_value": 500},
    },
    "t850": {
        "label": "850 hPa Temperature",
        "models": {
            "GFS": {"variable": "TMP", "level": "lev_850_mb"},
            "ICON": {"variable": "t", "level": "850"},
            "GEM": {"variable": "TMP", "level": "ISBL_0850"},
            "GEPS": {"variable": "TMP", "level": "ISBL_0850"},
            "ECMWF IFS 0.1°": {"variable": "t", "level": "850"},
            "ECMWF IFS 0.25°": {"variable": "t", "level": "850"},
            "ECMWF AIFS 0.25°": {"variable": "t", "level": "850"},
        },
        "plot_match": {"vars": ["t", "tmp", "TMP"], "level_value": 850},
    },
    "u10": {
        "label": "10m U-Wind",
        "models": {
            "GFS": {"variable": "UGRD", "level": "lev_10_m_above_ground"},
            "ICON": {"variable": "u_10m", "level": ""},
            "GEM": {"variable": "UGRD", "level": "TGL_10"},
            "GEPS": {"variable": "UGRD", "level": "TGL_10"},
            "ECMWF IFS 0.1°": {"variable": "10u", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "10u", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "10u", "level": ""},
        },
        "plot_match": {"vars": ["u10", "10u", "u_10m"], "level_value": None},
    },
    "v10": {
        "label": "10m V-Wind",
        "models": {
            "GFS": {"variable": "VGRD", "level": "lev_10_m_above_ground"},
            "ICON": {"variable": "v_10m", "level": ""},
            "GEM": {"variable": "VGRD", "level": "TGL_10"},
            "GEPS": {"variable": "VGRD", "level": "TGL_10"},
            "ECMWF IFS 0.1°": {"variable": "10v", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "10v", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "10v", "level": ""},
        },
        "plot_match": {"vars": ["v10", "10v", "v_10m"], "level_value": None},
    },
    "skewt_t": {
        "label": "Skew-T Temperature (All 1000–100 hPa)",
        "models": {
            "GFS": {"variable": "TMP", "level": "", "levels": [
                "lev_1000_mb", "lev_975_mb", "lev_950_mb", "lev_925_mb", "lev_900_mb",
                "lev_850_mb", "lev_800_mb", "lev_750_mb", "lev_700_mb", "lev_650_mb",
                "lev_600_mb", "lev_550_mb", "lev_500_mb", "lev_450_mb", "lev_400_mb",
                "lev_350_mb", "lev_300_mb", "lev_250_mb", "lev_200_mb", "lev_150_mb", "lev_100_mb",
            ]},
            "GEM": {"variable": "AirTemp", "level": "", "levels": [
                "IsbL-1000", "IsbL-0985", "IsbL-0970", "IsbL-0950", "IsbL-0925",
                "IsbL-0900", "IsbL-0875", "IsbL-0850", "IsbL-0800", "IsbL-0750",
                "IsbL-0700", "IsbL-0650", "IsbL-0600", "IsbL-0550", "IsbL-0500",
                "IsbL-0450", "IsbL-0400", "IsbL-0350", "IsbL-0300", "IsbL-0275",
                "IsbL-0250", "IsbL-0225", "IsbL-0200", "IsbL-0175", "IsbL-0150", "IsbL-0100",
            ]},
            "GEPS": {"variable": "TMP", "level": "", "levels": [
                "ISBL_1000", "ISBL_0925", "ISBL_0850", "ISBL_0700", "ISBL_0500",
                "ISBL_0400", "ISBL_0300", "ISBL_0250", "ISBL_0200", "ISBL_0100",
            ]},
            "ICON": {"variable": "t", "level": "", "levels": [
                "1000", "950", "925", "900", "850", "800", "700", "600",
                "500", "400", "300", "250", "200", "150", "100",
            ]},
            "ECMWF IFS 0.1°": {"variable": "t", "level": "", "levels": [
                "1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100",
            ]},
            "ECMWF IFS 0.25°": {"variable": "t", "level": "", "levels": [
                "1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100",
            ]},
            "ECMWF AIFS 0.25°": {"variable": "t", "level": "", "levels": [
                "1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100",
            ]},
        },
        "plot_match": {"vars": ["t", "tmp", "TMP"], "level_value": None},
    },
    "skewt_rh": {
        "label": "Skew-T Moisture (RH / q)",
        "models": {
            "GFS": {"variable": "RH", "level": ""},
            "GEM": {"variable": "RelativeHumidity", "level": ""},
            "GEPS": {"variable": "RH", "level": ""},
            "ICON": {"variable": "relhum", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "r", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "r", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "q", "level": ""},
        },
        "plot_match": {"vars": ["r", "rh", "RH", "relhum", "q"], "level_value": None},
    },
    "skewt_u": {
        "label": "Skew-T U-Wind",
        "models": {
            "GFS": {"variable": "UGRD", "level": ""},
            "GEM": {"variable": "WindU", "level": ""},
            "GEPS": {"variable": "UGRD", "level": ""},
            "ICON": {"variable": "u", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "u", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "u", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "u", "level": ""},
        },
        "plot_match": {"vars": ["u", "ugrd", "UGRD"], "level_value": None},
    },
    "skewt_v": {
        "label": "Skew-T V-Wind",
        "models": {
            "GFS": {"variable": "VGRD", "level": ""},
            "GEM": {"variable": "WindV", "level": ""},
            "GEPS": {"variable": "VGRD", "level": ""},
            "ICON": {"variable": "v", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "v", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "v", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "v", "level": ""},
        },
        "plot_match": {"vars": ["v", "vgrd", "VGRD"], "level_value": None},
    },
    "skewt_gh": {
        "label": "Skew-T Geopotential Height",
        "models": {
            "GFS": {"variable": "HGT", "level": ""},
            "GEM": {"variable": "GeopotentialHeight", "level": ""},
            "GEPS": {"variable": "HGT", "level": ""},
            "ICON": {"variable": "fi", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "gh", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "gh", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "gh", "level": ""},
        },
        "plot_match": {"vars": ["gh", "z", "HGT", "fi"], "level_value": None},
    },
}

DEFAULT_DOWNLOAD_BUNDLES: dict[str, list[str]] = {
    "Skew-T Full Sounding (All Levels)": ["skewt_t", "skewt_rh", "skewt_u", "skewt_v", "skewt_gh"],
    "Synoptic 500hPa + Precip": ["gh500", "u500", "v500", "tp"],
    "Surface Weather": ["t2m", "msl", "u10", "v10", "tp"],
    "850hPa Temp + 500hPa Height": ["t850", "gh500"],
}

DEFAULT_FORMULAS: dict[str, dict[str, str]] = {
    "Wind Speed (m/s)": {
        "expression": "sqrt(u**2 + v**2)",
        "units": "m/s",
        "description": "Horizontal wind speed magnitude from U and V components.",
    },
    "Precip Rate -> Est. Reflectivity (dBZ)": {
        "expression": "where(tprate > 0, 10 * log10(200 * (tprate * 3600)**1.6 + 1e-6), nan)",
        "units": "dBZ",
        "description": "Marshall-Palmer Z-R estimate from precipitation rate (kg/m2/s).",
    },
    "Total Precip Sum over Time (mm)": {
        "expression": "sum(tp, dim='time') * 1000",
        "units": "mm",
        "description": "Sum precipitation across all time steps and convert m -> mm.",
    },
    "Per-Step Precip (diff over Time, mm)": {
        "expression": "diff(tp, dim='time') * 1000",
        "units": "mm",
        "description": "Convert cumulative total precipitation into per-step accumulation.",
    },
    "Ensemble Mean": {
        "expression": "mean(tp, dim='number') * 1000",
        "units": "mm",
        "description": "Mean across ensemble member dimension ('number').",
    },
    "Ensemble Spread (Std Dev)": {
        "expression": "std(tp, dim='number') * 1000",
        "units": "mm",
        "description": "Standard deviation across ensemble members.",
    },
    "Ensemble Prob > 10mm (%)": {
        "expression": "prob(tp * 1000 > 10, dim='number')",
        "units": "%",
        "description": "Percentage of ensemble members exceeding 10 mm.",
    },
}

DEFAULT_MAP_LAYERS: dict[str, dict[str, Any]] = {
    "OpenStreetMap": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "attribution": "© OpenStreetMap contributors",
        "maxZoom": 19,
        "opacity": 1.0,
        "isOverlay": False,
    },
    "Esri Dark Gray": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 16,
        "opacity": 1.0,
        "isOverlay": False,
    },
    "Esri Light Gray": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 16,
        "opacity": 1.0,
        "isOverlay": False,
    },
    "Esri Satellite Imagery": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 18,
        "opacity": 1.0,
        "isOverlay": False,
    },
    "Esri Physical Relief": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Physical_Map/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 8,
        "opacity": 1.0,
        "isOverlay": False,
    },
    "OpenTopoMap": {
        "url": "https://a.tile.opentopomap.org/{z}/{x}/{y}.png",
        "attribution": "© OpenTopoMap",
        "maxZoom": 17,
        "opacity": 1.0,
        "isOverlay": False,
    },
    "OSM Humanitarian": {
        "url": "https://a.tile.openstreetmap.fr/hot/{z}/{x}/{y}.png",
        "attribution": "© OSM HOT",
        "maxZoom": 19,
        "opacity": 1.0,
        "isOverlay": False,
    },
    "Clean Borders & Labels (Light)": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 16,
        "opacity": 0.95,
        "isOverlay": True,
    },
    "Clean Borders & Labels (Dark)": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 16,
        "opacity": 0.95,
        "isOverlay": True,
    },
    "Esri Reference Overlay (Detailed)": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Reference_Overlay/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 16,
        "opacity": 0.92,
        "isOverlay": True,
    },
    "Esri Borders & Labels (Overlay)": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
        "attribution": "© Esri",
        "maxZoom": 16,
        "opacity": 0.9,
        "isOverlay": True,
    },
}


class PresetStore:
    """Persistent JSON store for Unified Parameter IDs, Download Bundles, Formulas, Plot Presets & Map Layers."""

    def __init__(self, path: Path = PRESETS_PATH) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {
            "unified_ids": json.loads(json.dumps(DEFAULT_UNIFIED_IDS)),
            "download_bundles": json.loads(json.dumps(DEFAULT_DOWNLOAD_BUNDLES)),
            "formulas": json.loads(json.dumps(DEFAULT_FORMULAS)),
            "plot_presets": {},
            "map_layers": json.loads(json.dumps(DEFAULT_MAP_LAYERS)),
            "settings": {"estimate_download_size": True},
        }
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.save()
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            for section in ("unified_ids", "download_bundles", "formulas", "plot_presets", "map_layers", "settings"):
                if isinstance(raw.get(section), dict):
                    if section in ("unified_ids", "download_bundles", "formulas", "map_layers", "settings"):
                        # Keep user edits/additions on top of defaults
                        self.data[section].update(raw[section])
                    else:
                        self.data[section] = raw[section]
        except Exception as exc:
            logger.warning("Failed to load presets from %s: %s", self.path, exc)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    # ---- Unified IDs ----
    @property
    def unified_ids(self) -> dict[str, dict[str, Any]]:
        return self.data["unified_ids"]

    def upsert_unified_id(self, uid: str, label: str, models: dict[str, dict[str, str]], plot_match: dict[str, Any]) -> None:
        uid = uid.strip()
        if not uid:
            raise ValueError("Unified ID cannot be empty.")
        self.data["unified_ids"][uid] = {
            "label": label.strip() or uid,
            "models": models,
            "plot_match": plot_match,
        }
        self.save()

    def delete_unified_id(self, uid: str) -> None:
        self.data["unified_ids"].pop(uid, None)
        self.save()

    # ---- Download Bundles ----
    @property
    def download_bundles(self) -> dict[str, list[str]]:
        return self.data["download_bundles"]

    def upsert_download_bundle(self, name: str, uids: list[str]) -> None:
        name = name.strip()
        if not name:
            raise ValueError("Bundle name cannot be empty.")
        self.data["download_bundles"][name] = [u.strip() for u in uids if u.strip()]
        self.save()

    def delete_download_bundle(self, name: str) -> None:
        self.data["download_bundles"].pop(name, None)
        self.save()

    # ---- Formulas ----
    @property
    def formulas(self) -> dict[str, dict[str, str]]:
        return self.data["formulas"]

    def upsert_formula(self, name: str, expression: str, units: str = "", description: str = "") -> None:
        name = name.strip()
        if not name:
            raise ValueError("Formula name cannot be empty.")
        self.data["formulas"][name] = {
            "expression": expression.strip(),
            "units": units.strip(),
            "description": description.strip(),
        }
        self.save()

    def delete_formula(self, name: str) -> None:
        self.data["formulas"].pop(name, None)
        self.save()

    # ---- Plot Presets ----
    @property
    def plot_presets(self) -> dict[str, list[dict[str, Any]]]:
        return self.data["plot_presets"]

    def upsert_plot_preset(self, name: str, layers: list[dict[str, Any]]) -> None:
        name = name.strip()
        if not name:
            raise ValueError("Plot preset name cannot be empty.")
        self.data["plot_presets"][name] = layers
        self.save()

    def delete_plot_preset(self, name: str) -> None:
        self.data["plot_presets"].pop(name, None)
        self.save()

    # ---- Map Tile Layers ----
    @property
    def map_layers(self) -> dict[str, dict[str, Any]]:
        return self.data["map_layers"]

    def upsert_map_layer(
        self,
        name: str,
        url: str,
        attribution: str = "",
        max_zoom: int = 18,
        opacity: float = 1.0,
        is_overlay: bool = False,
    ) -> None:
        name = name.strip()
        url = url.strip()
        if not name or not url:
            raise ValueError("Map layer name and URL cannot be empty.")
        self.data["map_layers"][name] = {
            "url": url,
            "attribution": attribution.strip(),
            "maxZoom": max(1, min(22, int(max_zoom))),
            "opacity": max(0.05, min(1.0, float(opacity))),
            "isOverlay": bool(is_overlay),
        }
        self.save()

    def delete_map_layer(self, name: str) -> None:
        self.data["map_layers"].pop(name, None)
        self.save()

    # ---- General Settings ----
    def get_setting(self, key: str, default: Any = None) -> Any:
        return self.data.setdefault("settings", {}).get(key, default)

    def set_setting(self, key: str, value: Any) -> None:
        self.data.setdefault("settings", {})[key] = value
        self.save()


# ---------------- Safe AST-Validated Formula Engine ----------------
_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Subscript,
    ast.Slice,
    ast.keyword,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.BitAnd,
    ast.BitOr,
    ast.Invert,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def _validate_ast(expr: str) -> ast.Expression:
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise ValueError(f"Unsupported syntax in formula: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("Names starting with '_' are not allowed in formulas.")
    return tree


def _resolve_dim(da: xr.DataArray, dim: str | None) -> str | None:
    if dim is None:
        return None
    if dim in da.dims:
        return dim
    dl = dim.lower()
    if dl in ("time", "t", "step", "valid_time"):
        for cand in ("valid_time", "time", "step", "forecast_time"):
            if cand in da.dims:
                return cand
    if dl in ("member", "ens", "ensemble", "number"):
        for cand in ("number", "member", "ensemble", "realization"):
            if cand in da.dims:
                return cand
    if dl in ("level", "plev", "isobaric"):
        for cand in ("isobaricInhPa", "level", "plev", "heightAboveGround"):
            if cand in da.dims:
                return cand
    raise ValueError(f"Dimension '{dim}' not found in variable dimensions {list(da.dims)}.")


def _make_reduction_helpers() -> dict[str, Any]:
    def fn_sum(x, dim=None):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            return x.sum(dim=d, skipna=True) if d else x.sum(skipna=True)
        return np.nansum(x)

    def fn_mean(x, dim=None):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            return x.mean(dim=d, skipna=True) if d else x.mean(skipna=True)
        return np.nanmean(x)

    def fn_std(x, dim=None):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            return x.std(dim=d, skipna=True) if d else x.std(skipna=True)
        return np.nanstd(x)

    def fn_min(x, dim=None):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            return x.min(dim=d, skipna=True) if d else x.min(skipna=True)
        return np.nanmin(x)

    def fn_max(x, dim=None):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            return x.max(dim=d, skipna=True) if d else x.max(skipna=True)
        return np.nanmax(x)

    def fn_percentile(x, q, dim=None):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            return x.quantile(float(q) / 100.0, dim=d, skipna=True).drop_vars("quantile", errors="ignore")
        return np.nanpercentile(x, q)

    def fn_prob(cond, dim=None):
        """Percentage (0..100) of True entries along `dim` (great for ensemble probabilities)."""
        if isinstance(cond, xr.DataArray):
            d = _resolve_dim(cond, dim)
            return cond.astype(np.float32).mean(dim=d, skipna=True) * 100.0
        return float(np.nanmean(cond) * 100.0)

    def fn_diff(x, dim="time", n=1):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            out = x.diff(dim=d, n=int(n))
            return out.reindex({d: x.coords[d]}).fillna(0.0)
        return np.diff(x, n=int(n))

    def fn_cumsum(x, dim="time"):
        if isinstance(x, xr.DataArray):
            d = _resolve_dim(x, dim)
            return x.cumsum(dim=d, skipna=True)
        return np.nancumsum(x)

    def fn_sel(x, **kwargs):
        if not isinstance(x, xr.DataArray):
            raise TypeError("sel() requires a DataArray variable.")
        resolved = {}
        for k, v in kwargs.items():
            resolved[_resolve_dim(x, k)] = v
        return x.sel(resolved, method="nearest")

    def fn_isel(x, **kwargs):
        if not isinstance(x, xr.DataArray):
            raise TypeError("isel() requires a DataArray variable.")
        resolved = {}
        for k, v in kwargs.items():
            resolved[_resolve_dim(x, k)] = v
        return x.isel(resolved)

    def fn_where(cond, x, y=np.nan):
        return xr.where(cond, x, y)

    def fn_daily_mean(x, dim="time"):
        """Resample a DataArray to daily calendar means (Day 0, Day 1, ...) along time/valid_time."""
        if not isinstance(x, xr.DataArray):
            raise TypeError("daily_mean() requires a DataArray variable.")
        d = _resolve_dim(x, dim)
        target = x
        if "valid_time" in x.coords and x.coords["valid_time"].dims == (d,) and not np.issubdtype(x.coords[d].dtype, np.datetime64):
            target = x.swap_dims({d: "valid_time"})
            d = "valid_time"
        return target.resample({d: "1D"}).mean(skipna=True)

    return {
        "sum": fn_sum,
        "mean": fn_mean,
        "std": fn_std,
        "min": fn_min,
        "max": fn_max,
        "percentile": fn_percentile,
        "prob": fn_prob,
        "diff": fn_diff,
        "cumsum": fn_cumsum,
        "daily_mean": fn_daily_mean,
        "sel": fn_sel,
        "isel": fn_isel,
        "where": fn_where,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "log": np.log,
        "log10": np.log10,
        "exp": np.exp,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "arctan2": np.arctan2,
        "hypot": np.hypot,
        "clip": np.clip,
        "minimum": np.minimum,
        "maximum": np.maximum,
        "nan": np.nan,
        "pi": np.pi,
    }


def evaluate_formula(expression: str, env_vars: dict[str, xr.DataArray]) -> xr.DataArray:
    """Safely evaluate a mathematical / xarray formula string into a float32 DataArray."""
    expr = expression.strip()
    if not expr:
        raise ValueError("Formula expression cannot be empty.")

    tree = _validate_ast(expr)
    ns: dict[str, Any] = {}
    ns.update(_make_reduction_helpers())
    ns.update(env_vars)

    code = compile(tree, "<formula>", "eval")
    result = eval(code, {"__builtins__": {}}, ns)  # noqa: S307 — AST-validated safe namespace

    if not isinstance(result, xr.DataArray):
        raise ValueError("Formula must evaluate to a gridded DataArray (not a scalar).")
    return result.astype(np.float32)
