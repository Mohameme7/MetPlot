"""Modular plotting backend package."""

from __future__ import annotations

from .colormaps import (
    BUILTIN_COLORMAPS,
    _hex_to_rgb,
    _parse_rgb_token,
    _rgb_to_hex,
    build_stops_from_editor,
    cmap_stops_to_css_gradient,
    generate_cpt_text,
    parse_cpt_text,
    reverse_cmap_stops,
    stops_to_editor_points,
)
from .coords import (
    VariableEntry,
    _find_base_datetime,
    _find_coord_name,
    _format_time_label,
    _resolve_time_labels,
    normalize_longitude_axis,
)
from .dataset_manager import DatasetManager
from .export import ExportSessionManager, _ExportSession
from .projection import (
    DEFAULT_PROJECTION_CONFIG,
    _VALID_DISC_BACKDROPS,
    _VALID_GRAT_SPACINGS,
    _VALID_PROJECTION_MODES,
    _VALID_RIM_STYLES,
    normalize_projection_config,
)
from .ws_server import GridWebSocketServer

__all__ = [
    "BUILTIN_COLORMAPS",
    "DEFAULT_PROJECTION_CONFIG",
    "DatasetManager",
    "ExportSessionManager",
    "GridWebSocketServer",
    "VariableEntry",
    "build_stops_from_editor",
    "cmap_stops_to_css_gradient",
    "generate_cpt_text",
    "normalize_longitude_axis",
    "normalize_projection_config",
    "parse_cpt_text",
    "reverse_cmap_stops",
    "stops_to_editor_points",
]
