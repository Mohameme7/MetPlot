"""Shared application state, paths, backend singletons, and native file dialog helpers."""

from __future__ import annotations

import logging
import os
import sys

import requests
import webview
from nicegui import app, ui

from plotting_backend import DatasetManager, ExportSessionManager, GridWebSocketServer
from presets_and_formulas import PresetStore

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
grid_ws_server = GridWebSocketServer(dataset_mgr)
grid_ws_server.start()
custom_colormaps: dict[str, dict] = {}


class PlotAppState:
    def __init__(self) -> None:
        self.pending_file: str | None = None


class AppState:
    def __init__(self) -> None:
        self.inputs: dict = {}
        self.download_button = None
        self.temp_elements: list = []


plot_app_state = PlotAppState()
state = AppState()


def open_in_plotter(file_path: str) -> None:
    plot_app_state.pending_file = os.path.abspath(file_path)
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
