"""Home landing page (/)."""

from __future__ import annotations

from nicegui import ui

from components.navbar import global_navbar


@ui.page("/")
def main_page():
    global_navbar()
    with ui.column().style("margin-top: 100px; padding: 24px; gap: 12px;"):
        ui.label("MetPlot — Meteorological Data Downloader & Plotter").style(
            "font-size: 24px; font-weight: 700;"
        )
        ui.label(
            "Download GFS, GEM, GEPS, ICON, or ECMWF weather model data, then visualize and animate "
            "NetCDF/GRIB fields on interactive maps."
        ).style("color: #cbd5e1; max-width: 720px;")
        with ui.row().style("gap: 12px; margin-top: 8px;"):
            ui.button("Go to Download", on_click=lambda: ui.navigate.to("/download"), color="#27272a")
            ui.button("Open Plotter", on_click=lambda: ui.navigate.to("/plot"), color="#ef4444")
