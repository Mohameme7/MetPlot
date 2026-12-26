"""WebGL2 Multi-Layer Plotter page (/plot) entry module.

Routes and page logic live in ``GUI/pages/plot_parts/``:
- ``routes.py``: FastAPI endpoints (/plot_canvas, /api/plot/*, asset routes)
- ``constants.py``: UI option tables, head JS bridge, initial state factory
- ``gl_bridge.py``: WebGL2 iframe sync, projection sync, canvas event handlers
- ``layers.py``: layer factory, dataset loading, presets, sidebar layer/style editors
- ``sessions.py``: panel grid dialog, session/project snapshots, startup autoload
- ``ui_sidebar.py``: left sidebar UI layout
- ``ui_viewport.py``: right multi-view map viewport, toolbar, and playback bar
- ``controller.py``: PlotPageController composing the mixins
"""

from __future__ import annotations

from nicegui import ui

from components.navbar import global_navbar
import pages.plot_parts.routes
from pages.plot_parts.constants import (
    BASEMAP_OPTIONS,
    LABEL_COLORS,
    PROJECTION_OPTIONS,
    RENDER_MODE_NAMES,
    RENDER_MODES,
    UNIT_PRESETS,
    WIND_UNIT_PRESETS,
)
from pages.plot_parts.controller import PlotPageController

__all__ = [
    "BASEMAP_OPTIONS",
    "LABEL_COLORS",
    "PROJECTION_OPTIONS",
    "RENDER_MODE_NAMES",
    "RENDER_MODES",
    "UNIT_PRESETS",
    "WIND_UNIT_PRESETS",
    "plot_page",
]


@ui.page("/plot")
async def plot_page() -> None:
    global_navbar("/plot")
    controller = PlotPageController(ui.context.client)
    await controller.build()
