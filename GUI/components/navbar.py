"""Global top navigation bar."""

from __future__ import annotations

import subprocess
import sys

from nicegui import ui


def global_navbar() -> None:
    ui.dark_mode().enable()
    with ui.row().style(
        """
        background-color: #1a1a1d; color: white; display: flex; justify-content: space-between;
        align-items: center; padding: 12px 30px; position: fixed; top: 0; left: 0; right: 0;
        z-index: 1000; box-shadow: 0 2px 10px rgba(0, 0, 0, 0.25); height: 74px;
        """
    ):
        ui.label("MetPlot").style(
            """
            font-weight: bold; text-transform: uppercase; letter-spacing: 2px;
            background-color: #ef4444; color: white; font-size: 22px;
            padding: 10px 32px; border-radius: 10px;
            """
        )
        with ui.row().style("display: flex; gap: 26px; align-items: center;"):
            link_style = (
                "color: white; text-decoration: none; font-size: 15px; "
                "text-transform: uppercase; transition: color 0.2s ease;"
            )
            ui.link("Home", "/").style(link_style)
            ui.link("Download", "/download").style(link_style)
            ui.link("Process", "/process").style(link_style)
            ui.link("Plot", "/plot").style(link_style + " font-weight: 700; color: #f87171;")
            ui.link("Settings", "/settings").style(link_style)
            ui.link("ColormapTest", "/colormaptest").style(link_style)
            ui.button(
                "CPT_App",
                on_click=lambda: subprocess.Popen([sys.executable, "-m", "MetPlot.utils.colorgen"]),
                color="#27272a",
            )
