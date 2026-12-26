"""Safe xarray Formula Engine, Unified Cross-Model Parameter IDs, and Preset Store for MetPlot."""

from __future__ import annotations

import ast
import concurrent.futures
from datetime import datetime, timezone
import json
import logging
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from theme import normalize_theme, read_custom_themes, validate_custom_theme

logger = logging.getLogger(__name__)

PRESETS_PATH = Path.home() / ".metplot_cache" / "user_presets.json"

DEFAULT_UNIFIED_IDS: dict[str, dict[str, Any]] = {
    "t2m": {
        "label": "2m Temperature",
        "models": {
            "GFS": {"variable": "TMP", "level": "lev_2_m_above_ground"},
            "GEFS 0.50°": {"variable": "TMP", "level": "lev_2_m_above_ground"},
            "GEFS 0.25°": {"variable": "TMP", "level": "lev_2_m_above_ground"},
            "ICON": {"variable": "t_2m", "level": ""},
            "GEM": {"variable": "TMP", "level": "TGL_2"},
            "GEPS": {"variable": "TMP", "level": "TGL_2"},
            "ECMWF IFS 0.1°": {"variable": "2t", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "2t", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "2t", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "2t", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "2t", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "2t", "level": ""},
            "UKMO Global 10km": {"variable": "temperature_at_screen_level", "level": ""},
        },
        "plot_match": {"vars": ["t2m", "2t", "TMP", "t_2m", "temperature_at_screen_level"], "level_value": None},
    },
    "tp": {
        "label": "Total Precipitation",
        "models": {
            "GFS": {"variable": "APCP", "level": "lev_surface"},
            "GEFS 0.50°": {"variable": "APCP", "level": "lev_surface"},
            "GEFS 0.25°": {"variable": "APCP", "level": "lev_surface"},
            "ICON": {"variable": "tot_prec", "level": ""},
            "GEM": {"variable": "APCP", "level": "SFC_0"},
            "GEPS": {"variable": "APCP", "level": "SFC_0"},
            "ECMWF IFS 0.1°": {"variable": "tp", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "tp", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "tp", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "tp", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "tp", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "tp", "level": ""},
            "UKMO Global 10km": {"variable": "precipitation_accumulation", "level": ""},
        },
        "plot_match": {"vars": ["tp", "apcp", "APCP", "tot_prec", "precipitation_accumulation", "precipitation_accumulation-PT01H"], "level_value": None},
    },
    "msl": {
        "label": "Mean Sea Level Pressure",
        "models": {
            "GFS": {"variable": "PRMSL", "level": "lev_mean_sea_level"},
            "GEFS 0.50°": {"variable": "PRMSL", "level": "lev_mean_sea_level"},
            "GEFS 0.25°": {"variable": "PRMSL", "level": "lev_mean_sea_level"},
            "ICON": {"variable": "pmsl", "level": ""},
            "GEM": {"variable": "PRMSL", "level": "MSL_0"},
            "GEPS": {"variable": "PRMSL", "level": "MSL_0"},
            "ECMWF IFS 0.1°": {"variable": "msl", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "msl", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "msl", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "msl", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "msl", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "msl", "level": ""},
            "UKMO Global 10km": {"variable": "pressure_at_mean_sea_level", "level": ""},
        },
        "plot_match": {"vars": ["msl", "prmsl", "PRMSL", "pmsl", "pressure_at_mean_sea_level"], "level_value": None},
    },
    "gh500": {
        "label": "500 hPa Geopotential Height",
        "models": {
            "GFS": {"variable": "HGT", "level": "lev_500_mb"},
            "GEFS 0.50°": {"variable": "HGT", "level": "lev_500_mb"},
            "ICON": {"variable": "fi", "level": "500"},
            "GEM": {"variable": "HGT", "level": "ISBL_0500"},
            "GEPS": {"variable": "HGT", "level": "ISBL_0500"},
            "ECMWF IFS 0.1°": {"variable": "gh", "level": "500"},
            "ECMWF IFS 0.25°": {"variable": "gh", "level": "500"},
            "ECMWF AIFS 0.25°": {"variable": "gh", "level": "500"},
            "ECMWF IFS ENS 0.1°": {"variable": "gh", "level": "500"},
            "ECMWF IFS ENS 0.25°": {"variable": "gh", "level": "500"},
            "ECMWF AIFS ENS 0.25°": {"variable": "z", "level": "500"},
            "UKMO Global 10km": {"variable": "geopotential_height_on_pressure_levels", "level": "500"},
        },
        "plot_match": {"vars": ["gh", "z", "HGT", "fi", "geopotential_height_on_pressure_levels"], "level_value": 500},
    },
    "u500": {
        "label": "500 hPa U-Wind",
        "models": {
            "GFS": {"variable": "UGRD", "level": "lev_500_mb"},
            "GEFS 0.50°": {"variable": "UGRD", "level": "lev_500_mb"},
            "ICON": {"variable": "u", "level": "500"},
            "GEM": {"variable": "UGRD", "level": "ISBL_0500"},
            "GEPS": {"variable": "UGRD", "level": "ISBL_0500"},
            "ECMWF IFS 0.1°": {"variable": "u", "level": "500"},
            "ECMWF IFS 0.25°": {"variable": "u", "level": "500"},
            "ECMWF AIFS 0.25°": {"variable": "u", "level": "500"},
            "ECMWF IFS ENS 0.1°": {"variable": "u", "level": "500"},
            "ECMWF IFS ENS 0.25°": {"variable": "u", "level": "500"},
            "ECMWF AIFS ENS 0.25°": {"variable": "u", "level": "500"},
        },
        "plot_match": {"vars": ["u", "ugrd", "UGRD"], "level_value": 500},
    },
    "v500": {
        "label": "500 hPa V-Wind",
        "models": {
            "GFS": {"variable": "VGRD", "level": "lev_500_mb"},
            "GEFS 0.50°": {"variable": "VGRD", "level": "lev_500_mb"},
            "ICON": {"variable": "v", "level": "500"},
            "GEM": {"variable": "VGRD", "level": "ISBL_0500"},
            "GEPS": {"variable": "VGRD", "level": "ISBL_0500"},
            "ECMWF IFS 0.1°": {"variable": "v", "level": "500"},
            "ECMWF IFS 0.25°": {"variable": "v", "level": "500"},
            "ECMWF AIFS 0.25°": {"variable": "v", "level": "500"},
            "ECMWF IFS ENS 0.1°": {"variable": "v", "level": "500"},
            "ECMWF IFS ENS 0.25°": {"variable": "v", "level": "500"},
            "ECMWF AIFS ENS 0.25°": {"variable": "v", "level": "500"},
        },
        "plot_match": {"vars": ["v", "vgrd", "VGRD"], "level_value": 500},
    },
    "t850": {
        "label": "850 hPa Temperature",
        "models": {
            "GFS": {"variable": "TMP", "level": "lev_850_mb"},
            "GEFS 0.50°": {"variable": "TMP", "level": "lev_850_mb"},
            "ICON": {"variable": "t", "level": "850"},
            "GEM": {"variable": "TMP", "level": "ISBL_0850"},
            "GEPS": {"variable": "TMP", "level": "ISBL_0850"},
            "ECMWF IFS 0.1°": {"variable": "t", "level": "850"},
            "ECMWF IFS 0.25°": {"variable": "t", "level": "850"},
            "ECMWF AIFS 0.25°": {"variable": "t", "level": "850"},
            "ECMWF IFS ENS 0.1°": {"variable": "t", "level": "850"},
            "ECMWF IFS ENS 0.25°": {"variable": "t", "level": "850"},
            "ECMWF AIFS ENS 0.25°": {"variable": "t", "level": "850"},
            "UKMO Global 10km": {"variable": "temperature_on_pressure_levels", "level": "850"},
        },
        "plot_match": {"vars": ["t", "tmp", "TMP", "temperature_on_pressure_levels"], "level_value": 850},
    },
    "u10": {
        "label": "10m U-Wind",
        "models": {
            "GFS": {"variable": "UGRD", "level": "lev_10_m_above_ground"},
            "GEFS 0.50°": {"variable": "UGRD", "level": "lev_10_m_above_ground"},
            "GEFS 0.25°": {"variable": "UGRD", "level": "lev_10_m_above_ground"},
            "ICON": {"variable": "u_10m", "level": ""},
            "GEM": {"variable": "UGRD", "level": "TGL_10"},
            "GEPS": {"variable": "UGRD", "level": "TGL_10"},
            "ECMWF IFS 0.1°": {"variable": "10u", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "10u", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "10u", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "10u", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "10u", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "10u", "level": ""},
        },
        "plot_match": {"vars": ["u10", "10u", "u_10m"], "level_value": None},
    },
    "v10": {
        "label": "10m V-Wind",
        "models": {
            "GFS": {"variable": "VGRD", "level": "lev_10_m_above_ground"},
            "GEFS 0.50°": {"variable": "VGRD", "level": "lev_10_m_above_ground"},
            "GEFS 0.25°": {"variable": "VGRD", "level": "lev_10_m_above_ground"},
            "ICON": {"variable": "v_10m", "level": ""},
            "GEM": {"variable": "VGRD", "level": "TGL_10"},
            "GEPS": {"variable": "VGRD", "level": "TGL_10"},
            "ECMWF IFS 0.1°": {"variable": "10v", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "10v", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "10v", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "10v", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "10v", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "10v", "level": ""},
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
            "ECMWF IFS ENS 0.1°": {"variable": "t", "level": "", "levels": [
                "1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100",
            ]},
            "ECMWF IFS ENS 0.25°": {"variable": "t", "level": "", "levels": [
                "1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100",
            ]},
            "ECMWF AIFS ENS 0.25°": {"variable": "t", "level": "", "levels": [
                "1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100",
            ]},
            "GEFS 0.50°": {"variable": "TMP", "level": "", "levels": [
                "lev_1000_mb", "lev_925_mb", "lev_850_mb", "lev_700_mb", "lev_500_mb",
                "lev_400_mb", "lev_300_mb", "lev_250_mb", "lev_200_mb", "lev_100_mb",
            ]},
            "UKMO Global 10km": {"variable": "temperature_on_pressure_levels", "level": "", "levels": [
                "1000", "925", "850", "700", "600", "500", "400", "300", "250", "200", "150", "100",
            ]},
        },
        "plot_match": {"vars": ["t", "tmp", "TMP"], "level_value": None},
    },
    "skewt_rh": {
        "label": "Skew-T Moisture (RH / q)",
        "models": {
            "GFS": {"variable": "RH", "level": ""},
            "GEFS 0.50°": {"variable": "RH", "level": ""},
            "GEM": {"variable": "RelativeHumidity", "level": ""},
            "GEPS": {"variable": "RH", "level": ""},
            "ICON": {"variable": "relhum", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "r", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "r", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "q", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "r", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "r", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "q", "level": ""},
            "UKMO Global 10km": {"variable": "relative_humidity_on_pressure_levels", "level": ""},
        },
        "plot_match": {"vars": ["r", "rh", "RH", "relhum", "q"], "level_value": None},
    },
    "skewt_u": {
        "label": "Skew-T U-Wind",
        "models": {
            "GFS": {"variable": "UGRD", "level": ""},
            "GEFS 0.50°": {"variable": "UGRD", "level": ""},
            "GEM": {"variable": "WindU", "level": ""},
            "GEPS": {"variable": "UGRD", "level": ""},
            "ICON": {"variable": "u", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "u", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "u", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "u", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "u", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "u", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "u", "level": ""},
        },
        "plot_match": {"vars": ["u", "ugrd", "UGRD"], "level_value": None},
    },
    "skewt_v": {
        "label": "Skew-T V-Wind",
        "models": {
            "GFS": {"variable": "VGRD", "level": ""},
            "GEFS 0.50°": {"variable": "VGRD", "level": ""},
            "GEM": {"variable": "WindV", "level": ""},
            "GEPS": {"variable": "VGRD", "level": ""},
            "ICON": {"variable": "v", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "v", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "v", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "v", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "v", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "v", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "v", "level": ""},
        },
        "plot_match": {"vars": ["v", "vgrd", "VGRD"], "level_value": None},
    },
    "skewt_gh": {
        "label": "Skew-T Geopotential Height",
        "models": {
            "GFS": {"variable": "HGT", "level": ""},
            "GEFS 0.50°": {"variable": "HGT", "level": ""},
            "GEM": {"variable": "GeopotentialHeight", "level": ""},
            "GEPS": {"variable": "HGT", "level": ""},
            "ICON": {"variable": "fi", "level": ""},
            "ECMWF IFS 0.1°": {"variable": "gh", "level": ""},
            "ECMWF IFS 0.25°": {"variable": "gh", "level": ""},
            "ECMWF AIFS 0.25°": {"variable": "gh", "level": ""},
            "ECMWF IFS ENS 0.1°": {"variable": "gh", "level": ""},
            "ECMWF IFS ENS 0.25°": {"variable": "gh", "level": ""},
            "ECMWF AIFS ENS 0.25°": {"variable": "z", "level": ""},
            "UKMO Global 10km": {"variable": "geopotential_height_on_pressure_levels", "level": ""},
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
        self._save_lock = threading.RLock()
        self._session_lock = threading.Lock()
        self._session_signature = ""
        self._closing = False
        self.data: dict[str, Any] = {
            "unified_ids": json.loads(json.dumps(DEFAULT_UNIFIED_IDS)),
            "download_bundles": json.loads(json.dumps(DEFAULT_DOWNLOAD_BUNDLES)),
            "formulas": json.loads(json.dumps(DEFAULT_FORMULAS)),
            "plot_presets": {},
            "map_layers": json.loads(json.dumps(DEFAULT_MAP_LAYERS)),
            "figure_layouts": {},
            "custom_colormaps": {},
            "custom_themes": {},
            "settings": {"estimate_download_size": True},
        }
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.save()
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            custom_themes = raw.get("custom_themes")
            self.data["custom_themes"] = read_custom_themes(custom_themes) if isinstance(custom_themes, dict) else {}
            for section in (
                "unified_ids",
                "download_bundles",
                "formulas",
                "plot_presets",
                "map_layers",
                "figure_layouts",
                "custom_colormaps",
                "settings",
            ):
                if isinstance(raw.get(section), dict):
                    if section in ("unified_ids", "download_bundles", "formulas", "map_layers", "custom_colormaps", "settings"):
                        self.data[section].update(raw[section])
                    else:
                        self.data[section] = raw[section]
        except Exception as exc:
            logger.warning("Failed to load presets from %s: %s", self.path, exc)

    def save(self) -> None:
        """Atomically persist presets to disk under a thread lock."""
        with self._save_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self.data, indent=2)
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=str(self.path.parent),
                    prefix=f".{self.path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as fh:
                    tmp_path = Path(fh.name)
                    fh.write(payload)
                tmp_path.replace(self.path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass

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

    @property
    def figure_layouts(self) -> dict[str, str]:
        """Mapping of saved figure layout preset names to their standalone JSON file paths."""
        return self.data.setdefault("figure_layouts", {})

    def register_figure_layout(self, name: str, file_path: str) -> None:
        """Record a saved figure layout JSON file path in user_presets.json."""
        clean = name.strip()
        if not clean:
            raise ValueError("Figure layout name cannot be empty.")
        self.data.setdefault("figure_layouts", {})[clean] = str(file_path)
        self.save()

    def unregister_figure_layout(self, name: str) -> None:
        """Remove a figure layout entry from user_presets.json."""
        self.data.setdefault("figure_layouts", {}).pop(name, None)
        self.save()

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Read an application setting from user_presets.json."""
        return self.data.setdefault("settings", {}).get(key, default)

    @property
    def custom_themes(self) -> dict[str, dict[str, str]]:
        """Return the stored custom application palettes."""
        return self.data["custom_themes"]

    def save_custom_theme(self, name: str, palette: dict, original: str | None = None) -> str:
        """Save and activate a custom palette without replacing another theme."""
        name = name.strip()
        colors = validate_custom_theme(name, palette)
        if any(key.casefold() == name.casefold() for key in self.custom_themes if key != original):
            raise ValueError("A custom theme with that name already exists.")
        if original is not None:
            self.custom_themes.pop(original, None)
        self.custom_themes[name] = colors
        self.set_setting("theme", name)
        return name

    def delete_custom_theme(self, name: str) -> None:
        """Delete a custom palette and reset the active theme if necessary."""
        self.custom_themes.pop(name, None)
        self.set_setting("theme", normalize_theme(self.get_setting("theme"), self.custom_themes))

    def set_setting(self, key: str, value: Any) -> None:
        """Persist an application setting into user_presets.json."""
        self.data.setdefault("settings", {})[key] = value
        self.save()

    @staticmethod
    def _norm_recent_key(path_str: str) -> str:
        """Normalize a path key for case-insensitive deduplication on Windows."""
        return path_str.lower() if Path.home().drive else path_str

    def _get_recent_list(self, key: str) -> list[str]:
        """Return a deduplicated list of stored recent paths."""
        raw = self.data.setdefault("settings", {}).get(key, [])
        if not isinstance(raw, list):
            return []
        seen: set[str] = set()
        out: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                continue
            norm = self._norm_recent_key(item.strip())
            if norm not in seen:
                seen.add(norm)
                out.append(item.strip())
        return out

    def _add_recent_item(self, key: str, path_str: str, limit: int) -> None:
        """Insert a path at the front of a capped recent list and save."""
        clean = (path_str or "").strip()
        if not clean:
            return
        try:
            resolved = str(Path(clean).resolve())
        except Exception:
            resolved = clean
        target_key = self._norm_recent_key(resolved)
        existing = [p for p in self._get_recent_list(key) if self._norm_recent_key(p) != target_key]
        self.data.setdefault("settings", {})[key] = [resolved, *existing][:limit]
        self.save()

    def get_recent_files(self) -> list[str]:
        """Return up to 12 recently opened weather dataset paths (most recent first)."""
        return self._get_recent_list("recent_files")

    def add_recent_file(self, path_str: str) -> None:
        """Record a dataset file path in the recent files MRU list."""
        self._add_recent_item("recent_files", path_str, limit=12)

    def clear_recent_files(self) -> None:
        """Clear all stored recent dataset file paths and their cached plot sessions."""
        self.data.setdefault("settings", {})["recent_files"] = []
        self.save()
        with self._session_lock:
            self._session_signature = ""
            try:
                self._recent_sessions_path().unlink(missing_ok=True)
            except OSError:
                pass

    @property
    def custom_colormaps(self) -> dict[str, dict[str, Any]]:
        """Persisted user-created and uploaded custom colormaps."""
        return self.data.setdefault("custom_colormaps", {})

    def upsert_custom_colormap(
        self,
        name: str,
        stops: list[list[float]],
        vmin: float = 0.0,
        vmax: float = 100.0,
        mode: str = "smooth",
    ) -> None:
        """Persist a custom colormap definition into user_presets.json."""
        clean = (name or "").strip()
        if not clean:
            raise ValueError("Colormap name cannot be empty.")
        self.data.setdefault("custom_colormaps", {})[clean] = {
            "name": clean,
            "stops": stops,
            "vmin": float(vmin),
            "vmax": float(vmax),
            "mode": "discrete" if str(mode).lower() == "discrete" else "smooth",
        }
        self.save()

    def delete_custom_colormap(self, name: str) -> None:
        """Remove a custom colormap from user_presets.json."""
        self.data.setdefault("custom_colormaps", {}).pop(name, None)
        self.save()

    def _last_session_path(self) -> Path:
        """Return the disk path storing the full plot workspace snapshot from the last exit."""
        return self.path.parent / "last_plot_session.json"

    def _recent_sessions_path(self) -> Path:
        """Return the disk path storing per-recent-file full plot snapshots."""
        return self.path.parent / "recent_plot_sessions.json"

    @staticmethod
    def _summarize_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
        """Build a compact UI summary of a saved plot snapshot."""
        layers = snapshot.get("layers") or []
        names: list[str] = []
        for lyr in layers:
            nm = lyr.get("customName") or lyr.get("varName") or lyr.get("varKey") or lyr.get("type", "Layer")
            if nm and nm not in names:
                names.append(str(nm))
        fs = snapshot.get("figure_studio") or {}
        studio_tpl = str(fs.get("template_name") or "") if fs.get("active") else ""
        return {
            "n_layers": len(layers),
            "layer_names": names[:4],
            "mv_layout": str(snapshot.get("mv_layout") or "1"),
            "studio_template": studio_tpl,
            "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }

    def persist_plot_session(self, snapshot: dict[str, Any], *, closing: bool = False) -> None:
        """Serialize background saves and ensure the shutdown snapshot wins."""
        with self._session_lock:
            if self._closing:
                return
            signature = json.dumps(snapshot, sort_keys=True, default=str)
            if signature != self._session_signature:
                self.save_last_session(snapshot)
                files = snapshot.get("loaded_files") or []
                if files and isinstance(files[0], str) and Path(files[0]).exists():
                    self.save_recent_session(files[0], snapshot)
                self._session_signature = signature
            self._closing = closing

    @staticmethod
    def _write_session(target: Path, payload: dict[str, Any]) -> None:
        """Publish complete JSON only; readers may restore while autosave runs."""
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            staged = Path(stream.name)
        try:
            staged.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)

    def save_last_session(self, snapshot: dict[str, Any]) -> None:
        """Persist the full /plot workspace snapshot so relaunching MetPlot restores it."""
        if not isinstance(snapshot, dict):
            return
        target = self._last_session_path()
        payload = dict(snapshot)
        payload["summary"] = self._summarize_snapshot(snapshot)
        self._write_session(target, payload)

    def load_last_session(self) -> dict[str, Any] | None:
        """Load the full /plot workspace snapshot saved on the previous exit, if any."""
        target = self._last_session_path()
        if not target.exists():
            return None
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else None
        except Exception as exc:
            logger.warning("Failed to read last plot session from %s: %s", target, exc)
            return None

    def clear_last_session(self) -> None:
        """Remove the saved last plot session file."""
        with self._session_lock:
            self._session_signature = ""
            try:
                self._last_session_path().unlink(missing_ok=True)
            except OSError:
                pass

    def _load_recent_sessions_map(self) -> dict[str, dict[str, Any]]:
        """Read the per-file recent plot sessions map from disk."""
        target = self._recent_sessions_path()
        if not target.exists():
            return {}
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def save_recent_session(self, file_path: str, snapshot: dict[str, Any]) -> None:
        """Associate a full plot snapshot with a recent dataset path (capped to 12 entries)."""
        clean = (file_path or "").strip()
        if not clean or not isinstance(snapshot, dict):
            return
        try:
            resolved = str(Path(clean).resolve())
        except Exception:
            resolved = clean
        key = self._norm_recent_key(resolved)
        all_sessions = self._load_recent_sessions_map()
        all_sessions[key] = {
            "file_path": resolved,
            "summary": self._summarize_snapshot(snapshot),
            "snapshot": snapshot,
        }
        allowed = {self._norm_recent_key(p) for p in self.get_recent_files()}
        allowed.add(key)
        trimmed = {k: v for k, v in all_sessions.items() if k in allowed}
        self._write_session(self._recent_sessions_path(), trimmed)

    def get_recent_session(self, file_path: str) -> dict[str, Any] | None:
        """Return the saved full plot snapshot for file_path, or None if not saved."""
        clean = (file_path or "").strip()
        if not clean:
            return None
        try:
            resolved = str(Path(clean).resolve())
        except Exception:
            resolved = clean
        entry = self._load_recent_sessions_map().get(self._norm_recent_key(resolved))
        if isinstance(entry, dict) and isinstance(entry.get("snapshot"), dict):
            return entry["snapshot"]
        return None

    def get_recent_session_summary(self, file_path: str) -> dict[str, Any] | None:
        """Return the compact saved session summary for file_path, or None if not saved."""
        clean = (file_path or "").strip()
        if not clean:
            return None
        try:
            resolved = str(Path(clean).resolve())
        except Exception:
            resolved = clean
        entry = self._load_recent_sessions_map().get(self._norm_recent_key(resolved))
        if isinstance(entry, dict) and isinstance(entry.get("summary"), dict):
            return entry["summary"]
        return None

    def get_recent_projects(self) -> list[str]:
        """Return up to 8 recently opened or saved .metplot template paths."""
        return self._get_recent_list("recent_projects")

    def add_recent_project(self, path_str: str) -> None:
        """Record a .metplot template path in the recent projects MRU list."""
        self._add_recent_item("recent_projects", path_str, limit=8)

    def clear_recent_projects(self) -> None:
        """Clear all stored recent .metplot template paths."""
        self.data.setdefault("settings", {})["recent_projects"] = []
        self.save()

    def export_backup(self, dest_path: str | Path) -> Path:
        """Write a full JSON backup of all presets and settings to dest_path."""
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        return target

    def import_backup(self, src_path: str | Path, merge: bool = True) -> dict[str, int]:
        """Import presets and settings from a JSON backup file (merge or replace)."""
        raw = json.loads(Path(src_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Backup file root must be a JSON object.")
        defaults: dict[str, Any] = {
            "unified_ids": json.loads(json.dumps(DEFAULT_UNIFIED_IDS)),
            "download_bundles": json.loads(json.dumps(DEFAULT_DOWNLOAD_BUNDLES)),
            "formulas": json.loads(json.dumps(DEFAULT_FORMULAS)),
            "plot_presets": {},
            "map_layers": json.loads(json.dumps(DEFAULT_MAP_LAYERS)),
            "figure_layouts": {},
            "custom_colormaps": {},
            "custom_themes": {},
            "settings": {"estimate_download_size": True},
        }
        sections = (
            "unified_ids",
            "download_bundles",
            "formulas",
            "plot_presets",
            "map_layers",
            "figure_layouts",
            "custom_colormaps",
            "custom_themes",
            "settings",
        )
        counts: dict[str, int] = {}
        for sec in sections:
            incoming = raw.get(sec)
            if isinstance(incoming, dict):
                if sec == "custom_themes":
                    incoming = read_custom_themes(incoming)
                if merge:
                    self.data.setdefault(sec, {}).update(incoming)
                else:
                    self.data[sec] = json.loads(json.dumps(incoming))
                counts[sec] = len(incoming)
            elif not merge:
                self.data[sec] = defaults[sec]
                counts[sec] = 0
        self.save()
        return counts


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

    def fn_prob(cond, dim=None, predicate=None):
        """Percentage (0..100) of True entries along `dim` (ensemble probability)."""
        if not isinstance(cond, xr.DataArray):
            m = predicate(np.asarray(cond)) if predicate else np.asarray(cond)
            return float(np.mean(m) * 100.0)

        d = _resolve_dim(cond, dim)
        if d is None:
            m = predicate(cond) if predicate else cond
            return float(m.mean()) * 100.0

        n = max(1, int(cond.sizes[d]))
        scale = np.float32(100.0 / n)

        if cond.chunks is not None:
            m = predicate(cond) if predicate else cond
            return m.sum(dim=d, dtype=np.int32) * scale

        arr = np.moveaxis(cond.values, cond.get_axis_num(d), 0)
        acc = np.zeros(arr.shape[1:], dtype=np.int32)
        for i in range(n):
            sl = arr[i]
            acc += predicate(sl) if predicate else sl

        template = cond.isel({d: 0}, drop=True)
        return xr.DataArray(
            acc * scale,
            dims=template.dims,
            coords=template.coords,
            name=cond.name,
            attrs=cond.attrs,
        )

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

    def _prepare_time_da(x: xr.DataArray, dim: str = "time") -> tuple[xr.DataArray, str]:
        d = _resolve_dim(x, dim)
        target = x
        if "valid_time" in x.coords and x.coords["valid_time"].dims == (d,) and not np.issubdtype(x.coords[d].dtype, np.datetime64):
            target = x.swap_dims({d: "valid_time"})
            d = "valid_time"
        return target, d

    def _parse_duration_td(spec: str) -> np.timedelta64 | None:
        m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(s|sec|min|m|mo|mon|month|h|hr|hour|d|day|w|wk|week|y|yr|year)s?\s*$", str(spec), re.IGNORECASE)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2).lower()
        secs_map = {
            "s": 1, "sec": 1,
            "min": 60,
            "h": 3600, "hr": 3600, "hour": 3600,
            "d": 86400, "day": 86400,
            "w": 7 * 86400, "wk": 7 * 86400, "week": 7 * 86400,
            "m": 30 * 86400, "mo": 30 * 86400, "mon": 30 * 86400, "month": 30 * 86400,
            "y": 365 * 86400, "yr": 365 * 86400, "year": 365 * 86400,
        }
        return np.timedelta64(int(round(val * secs_map[unit])), "s")

    def _to_resample_freq(period: str) -> str:
        s = str(period).strip()
        m = re.match(r"^(\d+)\s*(s|sec|min|m|mo|mon|month|h|hr|hour|d|day|w|wk|week|y|yr|year)s?$", s, re.IGNORECASE)
        if not m:
            return s
        n = int(m.group(1))
        u = m.group(2).lower()
        if u in ("s", "sec"):
            return f"{n}s"
        if u == "min":
            return f"{n}min"
        if u in ("h", "hr", "hour"):
            return f"{n}h"
        if u in ("d", "day"):
            return f"{n}D"
        if u in ("w", "wk", "week"):
            return f"{n}W"
        if u in ("m", "mo", "mon", "month"):
            return f"{n}ME"
        if u in ("y", "yr", "year"):
            return f"{n}YE"
        return s

    def fn_time_slice(x, start=None, end=None, dim="time"):
        """Slice a DataArray over a time window: relative ('0d', '2d', '-48h'), calendar date ('2026-12-03'), or step index."""
        if not isinstance(x, xr.DataArray):
            raise TypeError("time_slice() requires a DataArray variable.")
        if start is None and end is None:
            return x
        target, d = _prepare_time_da(x, dim)
        if d not in target.coords:
            s_i = int(start) if start is not None else None
            e_i = int(end) if end is not None else None
            return target.isel({d: slice(s_i, e_i)})

        coords = target.coords[d].values
        # Integer step indices
        if (start is None or isinstance(start, (int, np.integer))) and (end is None or isinstance(end, (int, np.integer))):
            return target.isel({d: slice(int(start) if start is not None else None, int(end) if end is not None else None)})

        is_dt = np.issubdtype(coords.dtype, np.datetime64)
        is_td = np.issubdtype(coords.dtype, np.timedelta64)
        if not (is_dt or is_td):
            return target.sel({d: slice(start, end)})

        c0 = coords[0]
        c_end = coords[-1]

        def _resolve_bound(b):
            if b is None:
                return None
            if isinstance(b, (int, np.integer)):
                idx = max(0, min(len(coords) - 1, int(b)))
                return coords[idx]
            td = _parse_duration_td(str(b))
            if td is not None:
                if td < np.timedelta64(0, "s"):
                    return c_end + td
                return c0 + td
            if is_dt:
                return np.datetime64(str(b).strip().replace(" ", "T"))
            raise ValueError(f"Cannot parse time bound '{b}'. Use e.g. '2d', '48h', '-2d', or 'YYYY-MM-DD'.")

        b_start = _resolve_bound(start)
        b_end = _resolve_bound(end)
        mask = np.ones(len(coords), dtype=bool)
        if b_start is not None:
            mask &= (coords >= b_start)
        if b_end is not None:
            mask &= (coords <= b_end)
        if not np.any(mask):
            raise ValueError(f"time_slice(start={start!r}, end={end!r}) matched 0 time steps.")
        return target.isel({d: mask})

    def _period_agg(x, agg: str, period=None, start=None, end=None, dim="time"):
        if not isinstance(x, xr.DataArray):
            raise TypeError(f"period_{agg}() requires a DataArray variable.")
        target = fn_time_slice(x, start=start, end=end, dim=dim) if (start is not None or end is not None) else x
        target, d = _prepare_time_da(target, dim)

        if period is None or str(period).strip().lower() in ("", "all", "window", "full"):
            return getattr(target, agg)(dim=d, skipna=True)

        coords = target.coords[d].values if d in target.coords else None
        # Pure timedelta64 coords without datetime64: group by integer period bins
        if coords is not None and np.issubdtype(coords.dtype, np.timedelta64):
            td = _parse_duration_td(str(period))
            if td is None or td <= np.timedelta64(0, "s"):
                raise ValueError(f"Invalid period '{period}'.")
            bins = ((coords - coords[0]) // td).astype(np.int64)
            grp = xr.DataArray(bins, dims=(d,), coords={d: coords}, name="_bin")
            res = getattr(target.groupby(grp), agg)(dim=d, skipna=True)
            bin_vals = res.coords["_bin"].values
            new_coords = coords[0] + bin_vals * td
            return res.rename({"_bin": d}).assign_coords({d: new_coords})

        freq = _to_resample_freq(str(period))
        try:
            return getattr(target.resample({d: freq}), agg)(skipna=True)
        except ValueError:
            # Compatibility fallback for older pandas ('ME'/'YE' -> 'M'/'Y')
            alt = freq.replace("ME", "M").replace("YE", "Y")
            return getattr(target.resample({d: alt}), agg)(skipna=True)

    def fn_period_mean(x, period="all", start=None, end=None, dim="time"):
        return _period_agg(x, "mean", period=period, start=start, end=end, dim=dim)

    def fn_period_sum(x, period="all", start=None, end=None, dim="time"):
        return _period_agg(x, "sum", period=period, start=start, end=end, dim=dim)

    def fn_period_max(x, period="all", start=None, end=None, dim="time"):
        return _period_agg(x, "max", period=period, start=start, end=end, dim=dim)

    def fn_period_min(x, period="all", start=None, end=None, dim="time"):
        return _period_agg(x, "min", period=period, start=start, end=end, dim=dim)

    def fn_period_std(x, period="all", start=None, end=None, dim="time"):
        return _period_agg(x, "std", period=period, start=start, end=end, dim=dim)

    def fn_rolling_mean(x, window="24h", dim="time"):
        """Moving average over a duration (e.g. '24h', '3d') or integer step count."""
        if not isinstance(x, xr.DataArray):
            raise TypeError("rolling_mean() requires a DataArray variable.")
        target, d = _prepare_time_da(x, dim)
        if isinstance(window, (int, np.integer)):
            n_steps = max(1, int(window))
        else:
            td = _parse_duration_td(str(window))
            coords = target.coords[d].values if d in target.coords else None
            if td is not None and coords is not None and len(coords) >= 2 and (
                np.issubdtype(coords.dtype, np.datetime64) or np.issubdtype(coords.dtype, np.timedelta64)
            ):
                step_td = np.median(np.diff(coords)).astype("timedelta64[s]")
                n_steps = max(1, int(round(td / max(np.timedelta64(1, "s"), step_td))))
            else:
                n_steps = max(1, int(float(window)))
        return target.rolling({d: n_steps}, min_periods=1).mean()

    def fn_daily_mean(x, dim="time"):
        """Resample a DataArray to daily calendar means (Day 0, Day 1, ...) along time/valid_time."""
        return _period_agg(x, "mean", period="1d", dim=dim)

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
        "period_mean": fn_period_mean,
        "period_sum": fn_period_sum,
        "period_max": fn_period_max,
        "period_min": fn_period_min,
        "period_std": fn_period_std,
        "time_slice": fn_time_slice,
        "rolling_mean": fn_rolling_mean,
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


def _normalize_formula_identifiers(
    expression: str,
    env_vars: dict[str, xr.DataArray],
) -> tuple[str, dict[str, xr.DataArray]]:
    """Map non-identifier variable names (e.g. hyphenated 'precipitation_accumulation-PT01H' or '2t') to valid AST names."""
    special_keys = [k for k in env_vars if not k.isidentifier()]
    if not special_keys:
        return expression, env_vars

    normalized_env = {k: v for k, v in env_vars.items() if k.isidentifier()}
    alias_map: dict[str, str] = {}
    used_names = set(normalized_env.keys())
    counter = 0

    for k in sorted(special_keys, key=len, reverse=True):
        alias = f"mpvar{counter}"
        while alias in used_names:
            counter += 1
            alias = f"mpvar{counter}"
        used_names.add(alias)
        alias_map[k] = alias
        normalized_env[alias] = env_vars[k]
        counter += 1

    pattern = re.compile(
        r"('(?:\\.|[^'])*'|\"(?:\\.|[^\"])*\")|"
        + r"|".join(
            rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])"
            for k in sorted(special_keys, key=len, reverse=True)
        )
    )

    def _repl(m: re.Match) -> str:
        if m.group(1) is not None:
            return m.group(1)
        return alias_map[m.group(0)]

    return pattern.sub(_repl, expression), normalized_env


_TIME_DEPENDENT_FUNCS = frozenset(
    {
        "diff",
        "cumsum",
        "daily_mean",
        "period_mean",
        "period_sum",
        "period_max",
        "period_min",
        "period_std",
        "time_slice",
        "rolling_mean",
    }
)
_SPATIAL_DIM_HINTS = frozenset({"lat", "latitude", "lon", "longitude", "y", "x", "rlat", "rlon"})
_DIM_ALIAS_GROUPS = (
    frozenset({"time", "t", "step", "valid_time", "forecast_time"}),
    frozenset({"member", "ens", "ensemble", "number", "realization"}),
    frozenset({"level", "plev", "isobaric", "isobaricinhpa", "heightaboveground"}),
)
_STREAM_DIM_PRIORITY = (
    "time",
    "step",
    "valid_time",
    "forecast_time",
    "isobaricInhPa",
    "level",
    "plev",
    "number",
    "member",
    "ensemble",
)


def extract_formula_names(expression: str) -> set[str]:
    """Return candidate identifier tokens referenced in a formula expression."""
    return set(re.findall(r"[A-Za-z0-9_\-]+", expression or ""))


_GLOBAL_REDUCTION_FUNCS = frozenset({"mean", "std", "min", "max", "sum", "median", "var"})


def _collect_blocked_dims(tree: ast.Expression) -> set[str]:
    """Identify dimension names that the formula reduces or slices across."""
    blocked: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _TIME_DEPENDENT_FUNCS:
                blocked.update(_DIM_ALIAS_GROUPS[0])
            if node.func.id in _GLOBAL_REDUCTION_FUNCS:
                has_explicit_dim = len(node.args) >= 2 or any(kw.arg == "dim" for kw in node.keywords)
                if not has_explicit_dim:
                    blocked.add("*")
            if node.func.id in ("sel", "isel"):
                for kw in node.keywords:
                    if kw.arg:
                        low = kw.arg.lower()
                        blocked.add(low)
                        for grp in _DIM_ALIAS_GROUPS:
                            if low in grp:
                                blocked.update(grp)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.strip().lower()
            blocked.add(low)
            for grp in _DIM_ALIAS_GROUPS:
                if low in grp:
                    blocked.update(grp)
    return blocked


def _pick_stream_dim(tree: ast.Expression, ref_das: list[xr.DataArray]) -> tuple[str, int] | None:
    """Dynamically pick the best independent non-spatial dimension to stream along."""
    blocked = _collect_blocked_dims(tree)
    if "*" in blocked:
        return None
    candidates: dict[str, int] = {}
    for da in ref_das:
        for dim in da.dims:
            dname = str(dim)
            dlow = dname.lower()
            if dlow in _SPATIAL_DIM_HINTS or dlow in blocked:
                continue
            sz = int(da.sizes[dim])
            if sz <= 1:
                continue
            if dname not in candidates:
                candidates[dname] = sz
            elif candidates[dname] != sz:
                candidates[dname] = -1

    valid = {d: sz for d, sz in candidates.items() if sz > 1}
    if not valid:
        return None
    for pref in _STREAM_DIM_PRIORITY:
        if pref in valid:
            return pref, valid[pref]
    best = max(valid.items(), key=lambda kv: kv[1])
    return best[0], best[1]


def evaluate_formula(
    expression: str,
    env_vars: dict[str, xr.DataArray],
    progress_cb: Any = None,
) -> xr.DataArray:
    """Safely evaluate a mathematical / xarray formula string into a float32 DataArray."""
    expr = expression.strip()
    if not expr:
        raise ValueError("Formula expression cannot be empty.")

    norm_expr, norm_env = _normalize_formula_identifiers(expr, env_vars)
    tree = _validate_ast(norm_expr)
    code = compile(tree, "<formula>", "eval")
    helpers = _make_reduction_helpers()

    ref_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id in norm_env}
    ref_das = [norm_env[n] for n in ref_names if isinstance(norm_env[n], xr.DataArray)]
    max_input_bytes = max((int(da.size) * 4 for da in ref_das), default=0)

    if ref_das and max_input_bytes > 64 * 1024 * 1024:
        sdim_info = _pick_stream_dim(tree, ref_das)
        if sdim_info is not None:
            sdim, n_slices = sdim_info
            anchor_da = next(da for da in ref_das if sdim in da.dims)

            def _load_slice(idx: int) -> dict[str, Any]:
                loaded: dict[str, Any] = {}
                for n in ref_names:
                    v = norm_env[n]
                    if isinstance(v, xr.DataArray) and sdim in v.dims:
                        loaded[n] = v.isel({sdim: idx}).load()
                    else:
                        loaded[n] = v
                return loaded

            if progress_cb is not None:
                progress_cb(0, n_slices, sdim)

            out_arr: np.ndarray | None = None
            template_step: xr.DataArray | None = None
            with concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="formula-io") as io_pool:
                next_fut = io_pool.submit(_load_slice, 0)
                for si in range(n_slices):
                    slice_env = next_fut.result()
                    if si + 1 < n_slices:
                        next_fut = io_pool.submit(_load_slice, si + 1)
                    ns_step: dict[str, Any] = dict(helpers)
                    ns_step.update(slice_env)
                    step_res = eval(code, {"__builtins__": {}}, ns_step)
                    if not isinstance(step_res, xr.DataArray):
                        raise ValueError("Formula must evaluate to a gridded DataArray (not a scalar).")
                    step_vals = np.asarray(step_res.values, dtype=np.float32)
                    if out_arr is None:
                        out_arr = np.empty((n_slices, *step_vals.shape), dtype=np.float32)
                        template_step = step_res
                    out_arr[si] = step_vals
                    if progress_cb is not None:
                        progress_cb(si + 1, n_slices, sdim)

            assert out_arr is not None and template_step is not None
            coords = {k: v for k, v in template_step.coords.items() if k != sdim}
            if sdim in anchor_da.coords:
                coords[sdim] = anchor_da.coords[sdim]
            if "valid_time" in anchor_da.coords and sdim in anchor_da.coords["valid_time"].dims:
                coords["valid_time"] = anchor_da.coords["valid_time"]
            return xr.DataArray(
                out_arr,
                dims=(sdim, *template_step.dims),
                coords=coords,
            )

    ns: dict[str, Any] = {}
    ns.update(helpers)
    ns.update(norm_env)

    result = eval(code, {"__builtins__": {}}, ns)

    if not isinstance(result, xr.DataArray):
        raise ValueError("Formula must evaluate to a gridded DataArray (not a scalar).")
    return result.astype(np.float32)
