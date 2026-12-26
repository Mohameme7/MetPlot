"""Backwards-compatible facade re-exporting the modular plotting backend.

The implementation lives in ``GUI/plotting/``:
- ``colormaps.py``: built-in colormaps, CPT parsing, editor stop helpers
- ``projection.py``: WebGL2 map projection config normalization
- ``coords.py``: coordinate/time resolution, longitude normalization, VariableEntry
- ``dataset_manager.py``: DatasetManager core loading, metadata, and playback pool
- ``derived.py``: formulas, scripts, diffs, ensembles, spaghetti contours
- ``trajectory.py``: air-parcel trajectories and cyclone/core tracking
- ``frames.py``: fast GRIB/NetCDF frame decoding, caching, prewarming, global minmax
- ``export.py``: MP4/GIF export session manager
- ``ws_server.py``: binary WebSocket grid frame server
"""

from __future__ import annotations

try:
    from frame_worker import decode_grib_frame, decode_grib_into, decode_netcdf_frame, pack_frame_fast
    from playback_cache import GB, MIB, PROFILES, PlaybackDiskCache
except ImportError:
    from GUI.frame_worker import decode_grib_frame, decode_grib_into, decode_netcdf_frame, pack_frame_fast
    from GUI.playback_cache import GB, MIB, PROFILES, PlaybackDiskCache

from MetPlot.utils.grib_fast import decode_grib2_packed, decode_grib2_values

if __package__:
    from .plotting import (
        BUILTIN_COLORMAPS,
        DEFAULT_PROJECTION_CONFIG,
        DatasetManager,
        ExportSessionManager,
        GridWebSocketServer,
        VariableEntry,
        _ExportSession,
        _VALID_DISC_BACKDROPS,
        _VALID_GRAT_SPACINGS,
        _VALID_PROJECTION_MODES,
        _VALID_RIM_STYLES,
        _find_base_datetime,
        _find_coord_name,
        _format_time_label,
        _hex_to_rgb,
        _parse_rgb_token,
        _resolve_time_labels,
        _rgb_to_hex,
        build_stops_from_editor,
        cmap_stops_to_css_gradient,
        generate_cpt_text,
        normalize_longitude_axis,
        normalize_projection_config,
        parse_cpt_text,
        reverse_cmap_stops,
        stops_to_editor_points,
    )
else:
    from plotting import (
        BUILTIN_COLORMAPS,
        DEFAULT_PROJECTION_CONFIG,
        DatasetManager,
        ExportSessionManager,
        GridWebSocketServer,
        VariableEntry,
        _ExportSession,
        _VALID_DISC_BACKDROPS,
        _VALID_GRAT_SPACINGS,
        _VALID_PROJECTION_MODES,
        _VALID_RIM_STYLES,
        _find_base_datetime,
        _find_coord_name,
        _format_time_label,
        _hex_to_rgb,
        _parse_rgb_token,
        _resolve_time_labels,
        _rgb_to_hex,
        build_stops_from_editor,
        cmap_stops_to_css_gradient,
        generate_cpt_text,
        normalize_longitude_axis,
        normalize_projection_config,
        parse_cpt_text,
        reverse_cmap_stops,
        stops_to_editor_points,
    )

__all__ = [
    "BUILTIN_COLORMAPS",
    "DEFAULT_PROJECTION_CONFIG",
    "DatasetManager",
    "ExportSessionManager",
    "GB",
    "GridWebSocketServer",
    "MIB",
    "PROFILES",
    "PlaybackDiskCache",
    "VariableEntry",
    "build_stops_from_editor",
    "cmap_stops_to_css_gradient",
    "decode_grib2_packed",
    "decode_grib2_values",
    "decode_grib_frame",
    "decode_grib_into",
    "decode_netcdf_frame",
    "generate_cpt_text",
    "normalize_longitude_axis",
    "normalize_projection_config",
    "pack_frame_fast",
    "parse_cpt_text",
    "reverse_cmap_stops",
    "stops_to_editor_points",
]
