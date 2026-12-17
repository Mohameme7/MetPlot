"""Figure Builder layout schema, per-file preset storage, and live label formula engine."""

from __future__ import annotations

import ast
import copy
import json
import logging
import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from presets_and_formulas import PresetStore, _make_reduction_helpers, _validate_ast

logger = logging.getLogger(__name__)

FIGURE_LAYOUTS_DIR = Path.home() / ".metplot_cache" / "figure_layouts"
SCHEMA_VERSION = 1


def default_figure_config() -> dict[str, Any]:
    """Return the default outer figure frame configuration."""
    return {
        "enabled": True,
        "bgColor": "#0f172a",
        "padding": {"top": 64, "right": 28, "bottom": 88, "left": 28},
        "axesBorder": {"width": 1, "color": "#475569"},
        "aspectRatio": "auto",
        "showAxisTicks": False,
        "axisTickColor": "#cbd5e1",
        "axisTickFontSize": 10,
        "applyToPanelGrid": True,
    }


def _make_builtin_layouts() -> dict[str, dict[str, Any]]:
    """Construct built-in reusable starter layouts decoupled from any specific dataset."""
    return {
        "Dark Studio": {
            "schema_version": SCHEMA_VERSION,
            "name": "Dark Studio",
            "description": "Dark matplotlib-style frame with header, viewport stats, and docked colorbar.",
            "figure": {
                "enabled": True,
                "bgColor": "#0f172a",
                "padding": {"top": 64, "right": 28, "bottom": 90, "left": 28},
                "axesBorder": {"width": 1, "color": "#334155"},
                "aspectRatio": "auto",
                "showAxisTicks": False,
                "axisTickColor": "#cbd5e1",
                "axisTickFontSize": 10,
                "applyToPanelGrid": True,
            },
            "widgets": [
                {
                    "id": "w_title",
                    "type": "text",
                    "anchor": "figure",
                    "x": 0.03,
                    "y": 0.025,
                    "w": 0.56,
                    "h": 0.06,
                    "zIndex": 20,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 18,
                        "fontWeight": "700",
                        "fontStyle": "normal",
                        "color": "#f8fafc",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 6,
                        "padding": 4,
                        "align": "left",
                        "opacity": 1.0,
                        "rotation": 0,
                        "shadow": False,
                    },
                    "config": {"template": "{var} ({units})"},
                },
                {
                    "id": "w_time",
                    "type": "text",
                    "anchor": "figure",
                    "x": 0.62,
                    "y": 0.03,
                    "w": 0.35,
                    "h": 0.05,
                    "zIndex": 20,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 13,
                        "fontWeight": "600",
                        "fontStyle": "normal",
                        "color": "#cbd5e1",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 6,
                        "padding": 4,
                        "align": "right",
                        "opacity": 1.0,
                        "rotation": 0,
                        "shadow": False,
                    },
                    "config": {"template": "Valid: {valid_time}"},
                },
                {
                    "id": "w_cb",
                    "type": "colorbar",
                    "anchor": "figure",
                    "x": 0.25,
                    "y": 0.905,
                    "w": 0.50,
                    "h": 0.08,
                    "zIndex": 25,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 11,
                        "fontWeight": "600",
                        "color": "#e2e8f0",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 6,
                        "padding": 4,
                        "opacity": 1.0,
                    },
                    "config": {
                        "layerBind": "active",
                        "orientation": "horizontal",
                        "ticks": 5,
                        "showTitle": True,
                        "titleTemplate": "{var} ({units})",
                        "barThickness": 14,
                    },
                },
                {
                    "id": "w_stats",
                    "type": "text",
                    "anchor": "figure",
                    "x": 0.03,
                    "y": 0.925,
                    "w": 0.21,
                    "h": 0.05,
                    "zIndex": 22,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 11,
                        "fontWeight": "600",
                        "fontStyle": "normal",
                        "color": "#94a3b8",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 4,
                        "padding": 4,
                        "align": "left",
                        "opacity": 1.0,
                        "rotation": 0,
                        "shadow": False,
                    },
                    "config": {"template": "Mean: {mean(active):.2f} | Max: {max(active):.2f}"},
                },
                {
                    "id": "w_north",
                    "type": "north_arrow",
                    "anchor": "figure",
                    "x": 0.91,
                    "y": 0.14,
                    "w": 0.05,
                    "h": 0.09,
                    "zIndex": 24,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "color": "#f8fafc",
                        "bgColor": "rgba(15,23,42,0.72)",
                        "borderColor": "rgba(255,255,255,0.2)",
                        "borderWidth": 1,
                        "borderRadius": 8,
                        "opacity": 1.0,
                    },
                    "config": {"label": "N"},
                },
            ],
        },
        "Publication Light": {
            "schema_version": SCHEMA_VERSION,
            "name": "Publication Light",
            "description": "Clean white matplotlib-style figure with lat/lon ticks, vertical colorbar, and scale bar.",
            "figure": {
                "enabled": True,
                "bgColor": "#ffffff",
                "padding": {"top": 62, "right": 106, "bottom": 62, "left": 60},
                "axesBorder": {"width": 1.5, "color": "#0f172a"},
                "aspectRatio": "auto",
                "showAxisTicks": True,
                "axisTickColor": "#1e293b",
                "axisTickFontSize": 10,
                "applyToPanelGrid": True,
            },
            "widgets": [
                {
                    "id": "w_pub_title",
                    "type": "text",
                    "anchor": "figure",
                    "x": 0.08,
                    "y": 0.02,
                    "w": 0.76,
                    "h": 0.055,
                    "zIndex": 20,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Georgia, serif",
                        "fontSize": 17,
                        "fontWeight": "700",
                        "fontStyle": "normal",
                        "color": "#0f172a",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 0,
                        "padding": 2,
                        "align": "center",
                        "opacity": 1.0,
                        "rotation": 0,
                        "shadow": False,
                    },
                    "config": {"template": "{var} — {valid_time}"},
                },
                {
                    "id": "w_pub_cb",
                    "type": "colorbar",
                    "anchor": "figure",
                    "x": 0.905,
                    "y": 0.14,
                    "w": 0.085,
                    "h": 0.72,
                    "zIndex": 25,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 10,
                        "fontWeight": "600",
                        "color": "#0f172a",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 4,
                        "padding": 4,
                        "opacity": 1.0,
                    },
                    "config": {
                        "layerBind": "active",
                        "orientation": "vertical",
                        "ticks": 6,
                        "showTitle": True,
                        "titleTemplate": "{units}",
                        "barThickness": 16,
                    },
                },
                {
                    "id": "w_pub_scale",
                    "type": "scale_bar",
                    "anchor": "figure",
                    "x": 0.09,
                    "y": 0.84,
                    "w": 0.16,
                    "h": 0.045,
                    "zIndex": 24,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "color": "#0f172a",
                        "bgColor": "rgba(255,255,255,0.85)",
                        "borderColor": "#334155",
                        "borderWidth": 1,
                        "borderRadius": 4,
                        "opacity": 1.0,
                        "fontSize": 10,
                    },
                    "config": {"units": "km"},
                },
                {
                    "id": "w_pub_stats",
                    "type": "text",
                    "anchor": "figure",
                    "x": 0.08,
                    "y": 0.935,
                    "w": 0.76,
                    "h": 0.045,
                    "zIndex": 22,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 11,
                        "fontWeight": "500",
                        "fontStyle": "normal",
                        "color": "#334155",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 0,
                        "padding": 2,
                        "align": "center",
                        "opacity": 1.0,
                        "rotation": 0,
                        "shadow": False,
                    },
                    "config": {"template": "Viewport Raw Stats — Min: {min(active):.2f}   Mean: {mean(active):.2f}   Max: {max(active):.2f}"},
                },
            ],
        },
        "Widescreen 16:9": {
            "schema_version": SCHEMA_VERSION,
            "name": "Widescreen 16:9",
            "description": "16:9 broadcast/presentation layout with side info panel and bottom colorbar.",
            "figure": {
                "enabled": True,
                "bgColor": "#111827",
                "padding": {"top": 44, "right": 24, "bottom": 84, "left": 210},
                "axesBorder": {"width": 1, "color": "#4b5563"},
                "aspectRatio": "16:9",
                "showAxisTicks": False,
                "axisTickColor": "#cbd5e1",
                "axisTickFontSize": 10,
                "applyToPanelGrid": True,
            },
            "widgets": [
                {
                    "id": "w_side_box",
                    "type": "box",
                    "anchor": "figure",
                    "x": 0.015,
                    "y": 0.06,
                    "w": 0.165,
                    "h": 0.86,
                    "zIndex": 5,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "bgColor": "rgba(30,41,59,0.75)",
                        "borderColor": "#334155",
                        "borderWidth": 1,
                        "borderRadius": 10,
                        "opacity": 1.0,
                    },
                    "config": {"shape": "rect"},
                },
                {
                    "id": "w_side_title",
                    "type": "text",
                    "anchor": "figure",
                    "x": 0.025,
                    "y": 0.09,
                    "w": 0.145,
                    "h": 0.12,
                    "zIndex": 20,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 15,
                        "fontWeight": "700",
                        "fontStyle": "normal",
                        "color": "#f8fafc",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 4,
                        "padding": 4,
                        "align": "left",
                        "opacity": 1.0,
                        "rotation": 0,
                        "shadow": False,
                    },
                    "config": {"template": "{var}\n({units})"},
                },
                {
                    "id": "w_side_meta",
                    "type": "text",
                    "anchor": "figure",
                    "x": 0.025,
                    "y": 0.25,
                    "w": 0.145,
                    "h": 0.30,
                    "zIndex": 20,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 11,
                        "fontWeight": "500",
                        "fontStyle": "normal",
                        "color": "#cbd5e1",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 4,
                        "padding": 4,
                        "align": "left",
                        "opacity": 1.0,
                        "rotation": 0,
                        "shadow": False,
                    },
                    "config": {
                        "template": "Valid:\n{valid_time}\n\nMean: {mean(active):.2f}\nMax: {max(active):.2f}\nMin: {min(active):.2f}",
                    },
                },
                {
                    "id": "w_ws_cb",
                    "type": "colorbar",
                    "anchor": "figure",
                    "x": 0.28,
                    "y": 0.875,
                    "w": 0.56,
                    "h": 0.11,
                    "zIndex": 25,
                    "visible": True,
                    "locked": False,
                    "style": {
                        "fontFamily": "Segoe UI, system-ui, sans-serif",
                        "fontSize": 11,
                        "fontWeight": "600",
                        "color": "#e2e8f0",
                        "bgColor": "transparent",
                        "borderColor": "transparent",
                        "borderWidth": 0,
                        "borderRadius": 6,
                        "padding": 4,
                        "opacity": 1.0,
                    },
                    "config": {
                        "layerBind": "active",
                        "orientation": "horizontal",
                        "ticks": 5,
                        "showTitle": True,
                        "titleTemplate": "{var} ({units})",
                        "barThickness": 14,
                    },
                },
            ],
        },
    }


BUILTIN_FIGURE_LAYOUTS: dict[str, dict[str, Any]] = _make_builtin_layouts()


def normalize_layout(raw: dict[str, Any], name_override: str | None = None) -> dict[str, Any]:
    """Normalize any loaded or imported layout dict to the current schema."""
    fig = default_figure_config()
    raw_fig = raw.get("figure") if isinstance(raw.get("figure"), dict) else {}
    for key in ("enabled", "bgColor", "aspectRatio", "showAxisTicks", "axisTickColor", "axisTickFontSize", "applyToPanelGrid"):
        if key in raw_fig:
            fig[key] = raw_fig[key]
    if isinstance(raw_fig.get("padding"), dict):
        for side in ("top", "right", "bottom", "left"):
            if side in raw_fig["padding"]:
                fig["padding"][side] = max(0, int(raw_fig["padding"][side]))
    if isinstance(raw_fig.get("axesBorder"), dict):
        if "width" in raw_fig["axesBorder"]:
            fig["axesBorder"]["width"] = max(0.0, float(raw_fig["axesBorder"]["width"]))
        if "color" in raw_fig["axesBorder"]:
            fig["axesBorder"]["color"] = str(raw_fig["axesBorder"]["color"])

    widgets: list[dict[str, Any]] = []
    raw_widgets = raw.get("widgets") if isinstance(raw.get("widgets"), list) else []
    for idx, w in enumerate(raw_widgets):
        if not isinstance(w, dict):
            continue
        item = copy.deepcopy(w)
        item.setdefault("id", f"w_{idx + 1}")
        item.setdefault("type", "text")
        item.setdefault("anchor", "figure")
        item.setdefault("x", 0.1)
        item.setdefault("y", 0.1)
        item.setdefault("w", 0.25)
        item.setdefault("h", 0.06)
        item.setdefault("zIndex", 20 + idx)
        item.setdefault("visible", True)
        item.setdefault("locked", False)
        if not isinstance(item.get("style"), dict):
            item["style"] = {}
        if not isinstance(item.get("config"), dict):
            item["config"] = {}
        widgets.append(item)

    return {
        "schema_version": SCHEMA_VERSION,
        "name": (name_override or str(raw.get("name") or "Custom Layout")).strip(),
        "description": str(raw.get("description") or "").strip(),
        "figure": fig,
        "widgets": widgets,
    }


def _slugify(name: str) -> str:
    """Convert a preset name into a safe cross-platform filename stem."""
    slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip()).strip("_").lower()
    return slug[:64] or "layout"


class FigureLayoutStore:
    """Manages shareable per-file figure layout presets indexed in PresetStore."""

    def __init__(self, preset_store: PresetStore, layouts_dir: Path = FIGURE_LAYOUTS_DIR) -> None:
        self.preset_store = preset_store
        self.layouts_dir = Path(layouts_dir)
        self.layouts_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_layout_path(self, raw_ref: str) -> Path:
        p = Path(raw_ref)
        if p.is_absolute():
            return p
        return self.layouts_dir / p

    def list_layouts(self) -> list[dict[str, Any]]:
        """List all built-in and saved user figure layouts with source metadata."""
        entries: list[dict[str, Any]] = []
        for bname, bdata in BUILTIN_FIGURE_LAYOUTS.items():
            entries.append(
                {
                    "name": bname,
                    "builtin": True,
                    "description": bdata.get("description", ""),
                    "path": "",
                }
            )
        for uname, ref in list(self.preset_store.figure_layouts.items()):
            fpath = self._resolve_layout_path(ref)
            if not fpath.exists():
                continue
            desc = ""
            try:
                raw = json.loads(fpath.read_text(encoding="utf-8"))
                desc = str(raw.get("description") or "")
            except Exception:
                pass
            entries.append(
                {
                    "name": uname,
                    "builtin": False,
                    "description": desc,
                    "path": str(fpath),
                }
            )
        return entries

    def load_layout(self, name: str) -> dict[str, Any]:
        """Load a figure layout by name from user files or built-in templates."""
        ref = self.preset_store.figure_layouts.get(name)
        if ref:
            fpath = self._resolve_layout_path(ref)
            if fpath.exists():
                raw = json.loads(fpath.read_text(encoding="utf-8"))
                return normalize_layout(raw, name_override=name)
        if name in BUILTIN_FIGURE_LAYOUTS:
            return normalize_layout(copy.deepcopy(BUILTIN_FIGURE_LAYOUTS[name]), name_override=name)
        raise KeyError(f"Figure layout '{name}' not found.")

    def save_layout(self, name: str, layout: dict[str, Any]) -> Path:
        """Save a layout to its own JSON file and register it in user_presets.json."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Layout name cannot be empty.")
        normalized = normalize_layout(layout, name_override=clean_name)
        self.layouts_dir.mkdir(parents=True, exist_ok=True)
        existing_ref = self.preset_store.figure_layouts.get(clean_name)
        if existing_ref:
            out_path = self._resolve_layout_path(existing_ref)
        else:
            fname = f"{_slugify(clean_name)}.json"
            out_path = self.layouts_dir / fname
            counter = 2
            registered_paths = {self._resolve_layout_path(r).resolve() for r in self.preset_store.figure_layouts.values()}
            while out_path.resolve() in registered_paths:
                out_path = self.layouts_dir / f"{_slugify(clean_name)}_{counter}.json"
                counter += 1
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
        self.preset_store.register_figure_layout(clean_name, str(out_path))
        return out_path

    def delete_layout(self, name: str) -> bool:
        """Delete a user layout file and remove its entry from user_presets.json."""
        ref = self.preset_store.figure_layouts.get(name)
        if not ref:
            return False
        fpath = self._resolve_layout_path(ref)
        try:
            if fpath.exists() and fpath.resolve().parent == self.layouts_dir.resolve():
                fpath.unlink()
        except Exception as exc:
            logger.warning("Could not delete figure layout file %s: %s", fpath, exc)
        self.preset_store.unregister_figure_layout(name)
        return True

    def export_layout_to_file(self, layout: dict[str, Any], dest_path: str | Path) -> Path:
        """Write a standalone shareable layout JSON file to any user-chosen path."""
        out = Path(dest_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        normalized = normalize_layout(layout)
        out.write_text(json.dumps(normalized, indent=2), encoding="utf-8")
        return out

    def import_layout_from_file(self, src_path: str | Path, name_override: str | None = None) -> tuple[str, dict[str, Any], Path]:
        """Import a shared layout JSON file, save it in layouts_dir, and register it."""
        src = Path(src_path)
        raw = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Invalid layout JSON: expected an object.")
        chosen_name = (name_override or str(raw.get("name") or src.stem)).strip()
        normalized = normalize_layout(raw, name_override=chosen_name)
        saved_path = self.save_layout(chosen_name, normalized)
        return chosen_name, normalized, saved_path


_PLACEHOLDER_RE = re.compile(r"\{\{|\}\}|\{([^{}]+)\}")


def _split_expr_and_format(token: str) -> tuple[str, str]:
    """Split a placeholder body like 'mean(tp) * 1000:.1f' into (expr, fmt_spec)."""
    depth = 0
    in_quote: str | None = None
    split_idx = -1
    for i, ch in enumerate(token):
        if in_quote:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch in ("(", "[", "{"):
            depth += 1
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            split_idx = i
    if split_idx >= 0:
        expr = token[:split_idx].strip()
        fmt = token[split_idx + 1 :].strip()
        return expr, fmt
    return token.strip(), ""


def _normalize_slice_geo(da: xr.DataArray, lat_dim: str, lon_dim: str) -> xr.DataArray:
    """Normalize a 2D DataArray so longitudes are contiguous ascending and latitudes ascending."""
    try:
        from plotting_backend import normalize_longitude_axis
    except ImportError:
        from GUI.plotting_backend import normalize_longitude_axis

    out = da
    if lon_dim in out.coords:
        lons = np.asarray(out.coords[lon_dim].values, dtype=np.float64)
        lons_norm, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons)
        if lon_split is not None:
            ord_lon = (np.arange(lons_norm.size) + lon_split) % lons_norm.size
            out = out.isel({lon_dim: ord_lon})
        elif lon_order is not None:
            out = out.isel({lon_dim: lon_order})
        elif flip_lon:
            out = out.isel({lon_dim: slice(None, None, -1)})
        out = out.assign_coords({lon_dim: lons_norm})
    if lat_dim in out.coords and out.sizes.get(lat_dim, 0) > 1:
        out = out.sortby(lat_dim)
    return out


def _crop_to_bbox(da: xr.DataArray, lat_dim: str, lon_dim: str, bbox: list[float] | None) -> xr.DataArray:
    """Crop a normalized 2D DataArray to [north, south, west, east] visible viewport bounds."""
    if not bbox or len(bbox) != 4:
        return da
    if lat_dim not in da.coords or lon_dim not in da.coords:
        return da
    north, south, west, east = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if north < south:
        north, south = south, north
    if (east - west) >= 359.5:
        lat_mask = (da.coords[lat_dim] >= south) & (da.coords[lat_dim] <= north)
        if bool(lat_mask.any()):
            return da.where(lat_mask, drop=True)
        return da
    lat_vals = np.asarray(da.coords[lat_dim].values, dtype=np.float64)
    lon_vals = np.asarray(da.coords[lon_dim].values, dtype=np.float64)
    lat_mask = (lat_vals >= south) & (lat_vals <= north)
    w_norm = ((west + 180.0) % 360.0) - 180.0
    e_norm = ((east + 180.0) % 360.0) - 180.0
    if w_norm <= e_norm:
        lon_mask = (lon_vals >= w_norm) & (lon_vals <= e_norm)
    else:
        lon_mask = (lon_vals >= w_norm) | (lon_vals <= e_norm)
    if not np.any(lat_mask) or not np.any(lon_mask):
        return da.isel({lat_dim: slice(0, 0), lon_dim: slice(0, 0)})
    return da.isel({lat_dim: lat_mask, lon_dim: lon_mask})


def _make_label_helpers() -> dict[str, Any]:
    """Build the safe function namespace for scalar label expressions."""
    helpers = _make_reduction_helpers()

    def fn_median(x, dim=None):
        if isinstance(x, xr.DataArray):
            return x.median(dim=dim, skipna=True) if dim else x.median(skipna=True)
        return float(np.nanmedian(x))

    def fn_count(x):
        arr = np.asarray(x.values if isinstance(x, xr.DataArray) else x, dtype=np.float64)
        return int(np.isfinite(arr).sum())

    def fn_area_mean(x):
        if isinstance(x, xr.DataArray):
            lat_dim = next((d for d in x.dims if "lat" in str(d).lower()), None)
            if lat_dim and lat_dim in x.coords:
                weights = np.cos(np.deg2rad(x.coords[lat_dim].astype(np.float64)))
                weights = weights.clip(min=0.0)
                return x.weighted(weights).mean(skipna=True)
            return x.mean(skipna=True)
        return float(np.nanmean(x))

    def fn_at(x, lat: float, lon: float):
        if not isinstance(x, xr.DataArray):
            raise TypeError("at() requires a gridded variable.")
        lat_dim = next((d for d in x.dims if "lat" in str(d).lower()), None)
        lon_dim = next((d for d in x.dims if "lon" in str(d).lower()), None)
        if not lat_dim or not lon_dim:
            raise ValueError("at() requires a variable with lat/lon coordinates.")
        return x.sel({lat_dim: float(lat), lon_dim: float(lon)}, method="nearest")

    def fn_round(x, ndigits: int = 0):
        val = float(x.values.item() if isinstance(x, xr.DataArray) and x.size == 1 else x)
        return round(val, int(ndigits))

    helpers.update(
        {
            "median": fn_median,
            "count": fn_count,
            "area_mean": fn_area_mean,
            "at": fn_at,
            "round": fn_round,
        }
    )
    return helpers


def _to_scalar(val: Any) -> Any:
    """Convert a 0D/1-element xarray/numpy value into a plain Python scalar."""
    if isinstance(val, xr.DataArray):
        if val.size == 0:
            return math.nan
        if val.size == 1:
            return val.values.reshape(()).item()
        return float(np.nanmean(val.values))
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return math.nan
        if val.size == 1:
            return val.reshape(()).item()
        return float(np.nanmean(val))
    if isinstance(val, np.generic):
        return val.item()
    return val


def _format_scalar(val: Any, fmt: str) -> str:
    """Format an evaluated scalar or metadata string cleanly."""
    if isinstance(val, str):
        return format(val, fmt) if fmt else val
    if val is None:
        return "—"
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return "N/A"
    try:
        if fmt:
            return format(val, fmt)
        if isinstance(val, float):
            return f"{val:.2f}" if abs(val) < 10000 else f"{val:.1f}"
        return str(val)
    except Exception:
        return str(val)


class LabelFormulaEngine:
    """Evaluates template strings with metadata tokens and safe AST scalar formulas."""

    def __init__(self, max_cache: int = 512) -> None:
        self._max_cache = max(32, int(max_cache))
        self._cache: OrderedDict[tuple[Any, ...], str] = OrderedDict()

    def clear_cache(self) -> None:
        """Clear cached evaluated label results."""
        self._cache.clear()

    def _slice_var_frame(
        self,
        dataset_mgr: Any,
        entry: Any,
        time_idx: int,
        level_idx: int,
        dim_indices: dict[str, int] | None,
        bbox: list[float] | None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Extract a raw 2D frame from DatasetManager's RAM cache first to avoid disk I/O during playback."""
        if hasattr(dataset_mgr, "get_frame"):
            try:
                payload, meta = dataset_mgr.get_frame(
                    entry.key,
                    time_idx=int(time_idx),
                    level_idx=int(level_idx),
                    dim_indices=dim_indices,
                )
                h = int(meta["height"])
                w = int(meta["width"])
                if meta.get("dtype") == "uint16":
                    q = np.frombuffer(payload, dtype="<u2").reshape(h, w)
                    fmin = float(meta["frameMin"])
                    fmax = float(meta["frameMax"])
                    span = fmax - fmin
                    arr = np.empty((h, w), dtype=np.float32)
                    valid = q < 65535
                    arr[~valid] = np.nan
                    if span > 1e-12:
                        arr[valid] = fmin + q[valid].astype(np.float32) * (span / 65534.0)
                    else:
                        arr[valid] = fmin
                else:
                    arr = np.frombuffer(payload, dtype="<f4").reshape(h, w).copy()
                    arr[arr <= -9.0e29] = np.nan
                lats = np.linspace(float(meta["latMax"]), float(meta["latMin"]), h, dtype=np.float64)[::-1]
                lons = np.linspace(float(meta["lonMin"]), float(meta["lonMax"]), w, dtype=np.float64)
                da = xr.DataArray(
                    arr[::-1, :],
                    dims=(entry.lat_dim, entry.lon_dim),
                    coords={entry.lat_dim: lats, entry.lon_dim: lons},
                    name=entry.var_name,
                )
                cropped = _crop_to_bbox(da, entry.lat_dim, entry.lon_dim, bbox)
                return cropped, da
            except Exception:
                pass
        with dataset_mgr._lock:
            da = dataset_mgr.datasets[entry.ds_index][entry.var_name]
        da = dataset_mgr._slice_extra_dims(da, entry, dim_indices, level_idx=level_idx)
        if entry.time_dim and entry.time_dim in da.dims:
            t_clamped = max(0, min(da.sizes[entry.time_dim] - 1, int(time_idx)))
            da = da.isel({entry.time_dim: t_clamped}, drop=True)
        da = _normalize_slice_geo(da.load(), entry.lat_dim, entry.lon_dim)
        cropped = _crop_to_bbox(da, entry.lat_dim, entry.lon_dim, bbox)
        return cropped, da

    def _build_env(
        self,
        dataset_mgr: Any,
        preset_store: PresetStore | None,
        active_var_key: str | None,
        time_idx: int,
        level_idx: int,
        dim_indices: dict[str, int] | None,
        bbox: list[float] | None,
        needed_names: set[str],
    ) -> dict[str, xr.DataArray]:
        """Lazily load only the variables referenced by the label formulas, in raw dataset units."""
        env: dict[str, xr.DataArray] = {}
        with dataset_mgr._lock:
            entries = dict(dataset_mgr.variables)

        loaded_by_key: dict[str, tuple[xr.DataArray, xr.DataArray]] = {}

        def _get_pair(vkey: str) -> tuple[xr.DataArray, xr.DataArray] | None:
            if vkey in loaded_by_key:
                return loaded_by_key[vkey]
            ent = entries.get(vkey)
            if ent is None:
                return None
            pair = self._slice_var_frame(dataset_mgr, ent, time_idx, level_idx, dim_indices, bbox)
            loaded_by_key[vkey] = pair
            return pair

        if active_var_key and active_var_key in entries and ("active" in needed_names or "full_active" in needed_names):
            pair = _get_pair(active_var_key)
            if pair is not None:
                env["active"] = pair[0]
                env["full_active"] = pair[1]

        for vk, ent in entries.items():
            vname = ent.var_name
            want_v = vname in needed_names
            want_full = f"full_{vname}" in needed_names
            if (want_v or want_full) and vname not in env:
                pair = _get_pair(vk)
                if pair is not None:
                    env[vname] = pair[0]
                    env[f"full_{vname}"] = pair[1]

        if preset_store is not None:
            for uid in preset_store.unified_ids:
                want_u = uid in needed_names
                want_full = f"full_{uid}" in needed_names
                if not (want_u or want_full) or uid in env:
                    continue
                with dataset_mgr._lock:
                    vk, _ = dataset_mgr.resolve_var_for_preset(uid, preset_store)
                if vk:
                    pair = _get_pair(vk)
                    if pair is not None:
                        env[uid] = pair[0]
                        env[f"full_{uid}"] = pair[1]

        return env

    def _extract_needed_names(self, templates: list[str], meta_tokens: dict[str, str]) -> set[str]:
        """Parse ASTs of all placeholders to determine which variable names must be sliced."""
        names: set[str] = set()
        helpers = set(_make_label_helpers().keys())
        for tmpl in templates:
            for match in _PLACEHOLDER_RE.finditer(tmpl):
                body = match.group(1)
                if not body:
                    continue
                expr, _ = _split_expr_and_format(body)
                if not expr or expr in meta_tokens:
                    continue
                try:
                    tree = _validate_ast(expr)
                except Exception:
                    continue
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and node.id not in helpers and node.id not in meta_tokens:
                        names.add(node.id)
        return names

    def evaluate_templates(
        self,
        templates: dict[str, str],
        dataset_mgr: Any,
        preset_store: PresetStore | None = None,
        active_var_key: str | None = None,
        time_idx: int = 0,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
        bbox: list[float] | None = None,
        meta_context: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        """Evaluate a batch of widget template strings for the current viewport and time step."""
        meta_tokens = self._build_meta_tokens(dataset_mgr, active_var_key, time_idx, level_idx, bbox, meta_context)
        bbox_key = tuple(round(float(v), 3) for v in bbox) if (bbox and len(bbox) == 4) else None
        dim_key = tuple(sorted((str(k), int(v)) for k, v in (dim_indices or {}).items()))
        file_tag = getattr(dataset_mgr, "file_path", "") or ""

        results: dict[str, str] = {}
        pending: dict[str, str] = {}
        for wid, tmpl in templates.items():
            ckey = (file_tag, str(tmpl), active_var_key or "", int(time_idx), int(level_idx), dim_key, bbox_key, tuple(sorted(meta_tokens.items())))
            cached = self._cache.get(ckey)
            if cached is not None:
                self._cache.move_to_end(ckey)
                results[wid] = cached
            else:
                pending[wid] = str(tmpl)

        if not pending:
            return results

        needed = self._extract_needed_names(list(pending.values()), meta_tokens)
        env = self._build_env(dataset_mgr, preset_store, active_var_key, time_idx, level_idx, dim_indices, bbox, needed) if needed else {}
        helpers = _make_label_helpers()
        ns: dict[str, Any] = {}
        ns.update(helpers)
        ns.update(meta_tokens)
        ns.update(env)

        for wid, tmpl in pending.items():
            rendered = self._render_single(tmpl, ns, meta_tokens)
            results[wid] = rendered
            ckey = (file_tag, tmpl, active_var_key or "", int(time_idx), int(level_idx), dim_key, bbox_key, tuple(sorted(meta_tokens.items())))
            self._cache[ckey] = rendered
            self._cache.move_to_end(ckey)
            while len(self._cache) > self._max_cache:
                self._cache.popitem(last=False)

        return results

    def _build_meta_tokens(
        self,
        dataset_mgr: Any,
        active_var_key: str | None,
        time_idx: int,
        level_idx: int,
        bbox: list[float] | None,
        meta_context: dict[str, Any] | None,
    ) -> dict[str, str]:
        """Build string metadata tokens ({var}, {valid_time}, {units}, etc.) for templates."""
        ctx = dict(meta_context or {})
        var_label = str(ctx.get("var") or "")
        units = str(ctx.get("units") or "")
        valid_time = str(ctx.get("valid_time") or "")
        level = str(ctx.get("level") or "")
        num_steps = str(ctx.get("num_steps") or "1")
        init_time = str(ctx.get("init_time") or "")

        with dataset_mgr._lock:
            entry = dataset_mgr.variables.get(active_var_key) if active_var_key else None
            file_path = dataset_mgr.file_path or ""
            ds_attrs = dict(dataset_mgr.datasets[entry.ds_index].attrs) if (entry is not None and entry.ds_index < len(dataset_mgr.datasets)) else {}
            da_attrs = dict(dataset_mgr.datasets[entry.ds_index][entry.var_name].attrs) if (entry is not None and entry.ds_index < len(dataset_mgr.datasets)) else {}

        model_name = str(ctx.get("model") or "").strip()
        if not model_name:
            blob = " ".join(
                str(v)
                for v in (
                    Path(file_path).name if file_path else "",
                    da_attrs.get("GRIB_centreDescription", ""),
                    da_attrs.get("GRIB_centre", ""),
                    ds_attrs.get("model", ""),
                    ds_attrs.get("source", ""),
                    ds_attrs.get("institution", ""),
                )
                if v
            ).lower()
            if "aifs" in blob:
                model_name = "ECMWF AIFS"
            elif "ecmwf" in blob or "european centre" in blob or "ifs" in blob:
                model_name = "ECMWF IFS"
            elif "icon" in blob or "offenbach" in blob or "dwd" in blob:
                model_name = "ICON"
            elif "geps" in blob:
                model_name = "GEPS"
            elif "gem" in blob or "montreal" in blob or "cmc" in blob:
                model_name = "GEM"
            elif "gfs" in blob or "ncep" in blob or "national weather service" in blob:
                model_name = "GFS"
            elif "era5" in blob:
                model_name = "ERA5"
            else:
                model_name = str(ds_attrs.get("model") or ds_attrs.get("source") or da_attrs.get("GRIB_centreDescription") or (Path(file_path).stem if file_path else ""))

        if entry is not None:
            if not var_label:
                var_label = entry.label or entry.var_name
            if not units:
                units = entry.units or ""
            if not valid_time and entry.times:
                ti = max(0, min(len(entry.times) - 1, int(time_idx)))
                valid_time = entry.times[ti]
            if not init_time and entry.times:
                init_time = entry.times[0]
            if not level and entry.levels:
                li = max(0, min(len(entry.levels) - 1, int(level_idx)))
                level = f"{entry.levels[li]} {entry.level_units}".strip()
            if not ctx.get("num_steps"):
                num_steps = str(max(1, len(entry.times)))

        bbox_str = ""
        if bbox and len(bbox) == 4:
            bbox_str = f"{bbox[1]:.1f}°..{bbox[0]:.1f}°N, {bbox[2]:.1f}°..{bbox[3]:.1f}°E"

        return {
            "var": var_label or "No Variable",
            "var_key": active_var_key or "",
            "units": units,
            "valid_time": valid_time or "—",
            "init_time": init_time or "—",
            "level": level or "Surface",
            "step": str(int(time_idx) + 1),
            "num_steps": num_steps,
            "bbox": bbox_str,
            "model": model_name or "Model",
            "file": Path(file_path).name if file_path else "",
        }

    def _render_single(self, template: str, ns: dict[str, Any], meta_tokens: dict[str, str]) -> str:
        """Render a single template string by replacing all {expr:fmt} blocks."""
        def _replace(match: re.Match[str]) -> str:
            raw = match.group(0)
            if raw == "{{":
                return "{"
            if raw == "}}":
                return "}"
            body = match.group(1) or ""
            expr, fmt = _split_expr_and_format(body)
            if not expr:
                return ""
            if expr in meta_tokens:
                return _format_scalar(meta_tokens[expr], fmt)
            try:
                tree = _validate_ast(expr)
                code = compile(tree, "<label-formula>", "eval")
                val = eval(code, {"__builtins__": {}}, ns)
                return _format_scalar(_to_scalar(val), fmt)
            except Exception as exc:
                return f"[err: {exc}]"

        return _PLACEHOLDER_RE.sub(_replace, template)
