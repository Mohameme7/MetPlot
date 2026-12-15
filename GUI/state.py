"""Shared application state, paths, backend singletons, and native file dialog helpers."""

from __future__ import annotations

import logging
import os
import sys

import requests
import webview
from nicegui import app, ui

from figure_builder import FigureLayoutStore, LabelFormulaEngine
from playback_cache import DEFAULT_DISK_GB, disk_limit_gb
from plotting_backend import DatasetManager, ExportSessionManager, GridWebSocketServer
from presets_and_formulas import PresetStore
from script_engine import ScriptLibrary, ScriptRunner

BASE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
template_path = os.path.join(BASE_DIR, "templates", "CoordsMAP.html")
plot_template_path = os.path.join(BASE_DIR, "templates", "PlotMAP.html")
CoordsHTML = open(template_path, encoding="utf-8").read()

try:
    _resp = requests.get("https://nomads.ncep.noaa.gov/gribfilter.php?ds=gfs_0p25", timeout=10)
    nomads_content = _resp.content
except Exception as exc:
    logging.warning("Could not prefetch NOMADS GFS page: %s", exc)
    nomads_content = b""

# Shared backend managers
dataset_mgr = DatasetManager()
export_mgr = ExportSessionManager()
preset_store = PresetStore()


def configure_plot_playback() -> None:
    """Apply the persisted playback settings to the shared frame pipeline."""
    limit = disk_limit_gb(preset_store.get_setting("playback_disk_gb", DEFAULT_DISK_GB))
    dataset_mgr.configure_playback(
        str(preset_store.get_setting("playback_profile", "balanced")),
        limit if preset_store.get_setting("playback_disk_enabled", True) else 0,
    )


configure_plot_playback()
figure_layout_store = FigureLayoutStore(preset_store)
label_formula_engine = LabelFormulaEngine()
script_library = ScriptLibrary()
script_runner = ScriptRunner()
grid_ws_server = GridWebSocketServer(dataset_mgr)
grid_ws_server.start()
custom_colormaps: dict[str, dict] = dict(preset_store.custom_colormaps)


class PlotAppState:
    """Cross-navigation handoff state for the /plot page."""

    def __init__(self) -> None:
        self.pending_file: str | None = None
        self.pending_project: str | None = None
        self.restore_recent_session: bool = False
        self.saved_session: dict | None = None
        self.active_snapshot_fn = None


class DownloadAppState:
    def __init__(self) -> None:
        self.model: str | None = None
        self.coords: dict[str, float | None] = {}
        self.selected_vars: list[str] = []
        self.selected_levels: list[str] = []
        self.bundle: str | None = None
        self.uids: list[str] = []


class AppState:
    def __init__(self) -> None:
        self.inputs: dict = {}
        self.download_button = None
        self.temp_elements: list = []


plot_app_state = PlotAppState()
download_app_state = DownloadAppState()
state = AppState()


def open_in_plotter(file_path: str, restore_session: bool = False) -> None:
    """Queue a weather dataset path for /plot and navigate there."""
    plot_app_state.pending_file = os.path.abspath(file_path)
    plot_app_state.restore_recent_session = bool(restore_session)
    ui.navigate.to("/plot")


async def file_select_open(file_types=None):
    kwargs = {"dialog_type": webview.OPEN_DIALOG}
    if file_types:
        kwargs["file_types"] = file_types
    file = await app.native.main_window.create_file_dialog(**kwargs)
    return file if file else None


async def file_select_save(save_filename: str = "", file_types=None):
    kwargs = {"dialog_type": webview.SAVE_DIALOG}
    if save_filename:
        kwargs["save_filename"] = save_filename
    if file_types:
        kwargs["file_types"] = file_types
    file = await app.native.main_window.create_file_dialog(**kwargs)
    if isinstance(file, (tuple, list)):
        return file[0] if file else None
    return file if file else None
