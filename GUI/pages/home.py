"""Home landing dashboard (/) with workflow cards, recent files, and quick-launch presets."""

from __future__ import annotations

import os
from pathlib import Path

from nicegui import ui

from components.navbar import global_navbar
from state import (
    dataset_mgr,
    download_app_state,
    file_select_open,
    open_in_plotter,
    plot_app_state,
    preset_store,
)


WORKFLOW_CARDS: tuple[dict[str, str], ...] = (
    {
        "step": "STEP 1",
        "title": "Download NWP Data",
        "route": "/download",
        "icon": "cloud_download",
        "accent": "#ef4444",
        "desc": "Fetch GFS, GEFS, ECMWF IFS/AIFS/ENS, ICON, GEM, GEPS, or UKMO with Unified IDs & regional cropping.",
    },
    {
        "step": "STEP 2",
        "title": "Process & Regrid",
        "route": "/process",
        "icon": "auto_fix_high",
        "accent": "#38bdf8",
        "desc": "Interpolate forecast steps to hourly/sub-hourly NetCDF, regrid ICON icosahedral grids, or crop any file.",
    },
    {
        "step": "STEP 3",
        "title": "Plot & Analyze",
        "route": "/plot",
        "icon": "public",
        "accent": "#4ade80",
        "desc": "60 FPS WebGL2 multi-layer maps, 3D Globes, Polar views, Skew-T, Cross-Sections, RK4 Trajectories & Studio.",
    },
    {
        "step": "STEP 4",
        "title": "Verify Skill",
        "route": "/verify",
        "icon": "fact_check",
        "accent": "#f59e0b",
        "desc": "Score single or multi-model NWP runs against live University of Wyoming upper-air radiosondes.",
    },
)


@ui.page("/")
def main_page() -> None:
    """Render the MetPlot workflow hub landing page."""
    global_navbar("/")

    async def _open_file_dialog() -> None:
        res = await file_select_open(
            file_types=("Weather Files (*.nc;*.nc4;*.grib;*.grib2;*.grb;*.grb2)", "All files (*.*)")
        )
        if not res:
            return
        fpath = res[0] if isinstance(res, (tuple, list)) else res
        if fpath:
            preset_store.add_recent_file(fpath)
            open_in_plotter(fpath)

    def _open_recent_project(proj_path: str) -> None:
        plot_app_state.pending_project = os.path.abspath(proj_path)
        ui.navigate.to("/plot")

    def _launch_bundle(bundle_name: str) -> None:
        uids = list(preset_store.download_bundles.get(bundle_name, []))
        download_app_state.bundle = bundle_name
        download_app_state.uids = uids
        ui.navigate.to("/download")

    with ui.column().style(
        "margin-top: 56px; padding: 26px 32px 48px 32px; width: 100%; "
        "max-width: 1360px; margin-left: auto; margin-right: auto; gap: 20px;"
    ):
        with ui.card().style(
            "width: 100%; padding: 24px 28px; "
            "background: linear-gradient(135deg, #18181b 0%, #1e1b24 100%); "
            "border: 1px solid #27272a; border-radius: 12px; gap: 12px;"
        ):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
                with ui.column().style("gap: 4px; max-width: 760px;"):
                    ui.label("MetPlot — Meteorological Data Downloader & Plotter").style(
                        "font-size: 24px; font-weight: 800; color: #f8fafc; letter-spacing: -0.2px;"
                    )
                    ui.label(
                        "End-to-end NWP workstation: download global & ensemble models, regrid or interpolate, "
                        "visualize at 60 FPS on WebGL2 globes/maps, and verify forecasts against radiosondes."
                    ).style("font-size: 13px; color: #94a3b8; line-height: 1.5;")

                if dataset_mgr.file_path:
                    with ui.row().style(
                        "align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px; "
                        "background: rgba(74, 222, 128, 0.12); border: 1px solid rgba(74, 222, 128, 0.35);"
                    ):
                        ui.icon("layers", size="16px", color="green-4")
                        ui.label(f"Loaded: {Path(dataset_mgr.file_path).name}").style(
                            "font-size: 12px; font-weight: 600; color: #86efac;"
                        )
                        ui.button("Resume", on_click=lambda: ui.navigate.to("/plot"), color="#16a34a").props(
                            "dense size=xs no-caps"
                        )
                else:
                    last_snap = preset_store.load_last_session()
                    last_files = (last_snap or {}).get("loaded_files") or []
                    if last_snap and last_files and Path(last_files[0]).exists():
                        last_sum = last_snap.get("summary") or {}
                        n_lyrs = int(last_sum.get("n_layers", len(last_snap.get("layers") or [])))
                        with ui.row().style(
                            "align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px; "
                            "background: rgba(56, 189, 248, 0.12); border: 1px solid rgba(56, 189, 248, 0.38);"
                        ):
                            ui.icon("restore", size="16px", color="light-blue-4")
                            ui.label(f"Last Session: {Path(last_files[0]).name} ({n_lyrs} layers)").style(
                                "font-size: 12px; font-weight: 600; color: #bae6fd;"
                            )
                            ui.button(
                                "Resume Session",
                                on_click=lambda fp=last_files[0]: open_in_plotter(fp, restore_session=True),
                                color="#0284c7",
                            ).props("dense size=xs no-caps")

            with ui.row().classes("gap-3 flex-wrap mt-1"):
                ui.button(
                    "Open Weather File...",
                    icon="folder_open",
                    on_click=_open_file_dialog,
                    color="#ef4444",
                ).props("no-caps")
                ui.button(
                    "Download NWP Data",
                    icon="cloud_download",
                    on_click=lambda: ui.navigate.to("/download"),
                    color="#27272a",
                ).props("no-caps")
                ui.button(
                    "Open Plotter",
                    icon="public",
                    on_click=lambda: ui.navigate.to("/plot"),
                    color="#27272a",
                ).props("no-caps")
                ui.button(
                    "Colormap Gallery",
                    icon="palette",
                    on_click=lambda: ui.navigate.to("/colormaptest"),
                    color="#27272a",
                ).props("no-caps")

        with ui.row().classes("w-full gap-4 flex-wrap"):
            for card_info in WORKFLOW_CARDS:
                route = card_info["route"]
                accent = card_info["accent"]
                with ui.card().style(
                    f"flex: 1 1 260px; padding: 18px 20px; background: #18181b; "
                    f"border: 1px solid #27272a; border-top: 3px solid {accent}; "
                    f"border-radius: 10px; cursor: pointer; gap: 8px; transition: border-color 0.15s ease;"
                ).on("click", lambda r=route: ui.navigate.to(r)):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(card_info["step"]).style(
                            f"font-size: 10px; font-weight: 800; color: {accent}; letter-spacing: 0.8px;"
                        )
                        ui.icon(card_info["icon"], size="22px").style(f"color: {accent};")
                    ui.label(card_info["title"]).style("font-size: 16px; font-weight: 700; color: #f8fafc;")
                    ui.label(card_info["desc"]).style("font-size: 12px; color: #94a3b8; line-height: 1.45;")

        with ui.row().classes("w-full gap-4 flex-wrap items-stretch"):
            with ui.card().style(
                "flex: 1.35 1 460px; padding: 18px 20px; background: #18181b; "
                "border: 1px solid #27272a; border-radius: 10px; gap: 10px;"
            ):
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("history", size="18px", color="red-4")
                        ui.label("Recent Datasets & Templates").style("font-size: 15px; font-weight: 700; color: #f8fafc;")
                    recent_clear_btn = ui.button("Clear", color="#27272a").props("flat dense size=sm color=grey-4")

                recent_col = ui.column().classes("w-full gap-2")

                def _render_recent() -> None:
                    recent_col.clear()
                    files = preset_store.get_recent_files()
                    projects = preset_store.get_recent_projects()
                    with recent_col:
                        if not files and not projects:
                            ui.label(
                                "No recent files yet. Open a .nc or .grib2 file or complete a download to see it here."
                            ).style("font-size: 12px; color: #71717a;")
                            return
                        if files:
                            ui.label("DATASETS (RESTORES SAVED PLOT SETTINGS)").style("font-size: 10px; font-weight: 700; color: #94a3b8;")
                            for fpath in files[:6]:
                                p = Path(fpath)
                                exists = p.exists()
                                sess_sum = preset_store.get_recent_session_summary(fpath)
                                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                                    "padding: 7px 10px; border-radius: 7px; background: #1f1f23; border: 1px solid #27272a;"
                                ):
                                    with ui.column().style("gap: 1px; flex: 1; min-width: 0;"):
                                        ui.label(p.name).style(
                                            "font-size: 13px; font-weight: 600; color: "
                                            + ("#f4f4f5;" if exists else "#71717a; text-decoration: line-through;")
                                            + " white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                                        )
                                        if sess_sum and sess_sum.get("n_layers"):
                                            lyr_list = ", ".join(sess_sum.get("layer_names") or [])
                                            st_part = f" • Studio: {sess_sum['studio_template']}" if sess_sum.get("studio_template") else ""
                                            ui.label(f"{sess_sum['n_layers']} layer(s): {lyr_list}{st_part}").style(
                                                "font-size: 10px; color: #38bdf8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                                            )
                                        ui.label(str(p.parent)).style(
                                            "font-size: 10px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                                        )
                                    if exists:
                                        ui.button(
                                            "Resume" if sess_sum else "Plot",
                                            icon="restore" if sess_sum else "map",
                                            on_click=lambda fp=fpath: open_in_plotter(fp, restore_session=True),
                                            color="#ef4444",
                                        ).props("dense size=xs no-caps")
                                    else:
                                        ui.label("Missing").style("font-size: 11px; color: #f59e0b;")

                        if projects:
                            ui.label("RECENT .METPLOT TEMPLATES").style(
                                "font-size: 10px; font-weight: 700; color: #94a3b8; margin-top: 6px;"
                            )
                            for ppath in projects[:4]:
                                p = Path(ppath)
                                exists = p.exists()
                                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                                    "padding: 6px 10px; border-radius: 7px; background: #1f1f23; border: 1px solid #27272a;"
                                ):
                                    ui.label(p.name).style(
                                        "font-size: 12px; font-weight: 600; color: "
                                        + ("#38bdf8;" if exists else "#71717a;")
                                        + " flex: 1; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                                    )
                                    if exists:
                                        ui.button(
                                            "Apply",
                                            icon="style",
                                            on_click=lambda pp=ppath: _open_recent_project(pp),
                                            color="#27272a",
                                        ).props("dense size=xs no-caps")

                def _clear_recent() -> None:
                    preset_store.clear_recent_files()
                    preset_store.clear_recent_projects()
                    _render_recent()
                    ui.notify("Cleared recent files & templates.", type="info")

                recent_clear_btn.on_click(_clear_recent)
                _render_recent()

            with ui.card().style(
                "flex: 1 1 360px; padding: 18px 20px; background: #18181b; "
                "border: 1px solid #27272a; border-radius: 10px; gap: 12px;"
            ):
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("bolt", size="18px", color="amber-4")
                        ui.label("Quick-Launch Presets & Bundles").style(
                            "font-size: 15px; font-weight: 700; color: #f8fafc;"
                        )
                    ui.button("Manage", on_click=lambda: ui.navigate.to("/settings"), color="#27272a").props(
                        "flat dense size=sm color=grey-4 no-caps"
                    )

                ui.label("DOWNLOAD BUNDLES (1-CLICK TO /DOWNLOAD)").style(
                    "font-size: 10px; font-weight: 700; color: #94a3b8;"
                )
                with ui.row().classes("w-full flex-wrap gap-2"):
                    if preset_store.download_bundles:
                        for bname, buids in preset_store.download_bundles.items():
                            ui.button(
                                f"{bname} ({len(buids)})",
                                icon="cloud_download",
                                on_click=lambda bn=bname: _launch_bundle(bn),
                                color="#27272a",
                            ).props("dense no-caps size=sm").tooltip(", ".join(buids))
                    else:
                        ui.label("No download bundles saved yet.").style("font-size: 12px; color: #71717a;")

                ui.separator()
                ui.label("LIBRARY SUMMARY").style("font-size: 10px; font-weight: 700; color: #94a3b8;")
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    for stat_lbl, stat_val, stat_col in (
                        ("Plot Presets", len(preset_store.plot_presets), "#f87171"),
                        ("Formulas", len(preset_store.formulas), "#38bdf8"),
                        ("Unified IDs", len(preset_store.unified_ids), "#4ade80"),
                        ("Map Layers", len(preset_store.map_layers), "#c084fc"),
                    ):
                        with ui.column().style(
                            "flex: 1 1 100px; padding: 10px 12px; border-radius: 8px; "
                            "background: #1f1f23; border: 1px solid #27272a; gap: 2px;"
                        ):
                            ui.label(str(stat_val)).style(f"font-size: 20px; font-weight: 800; color: {stat_col};")
                            ui.label(stat_lbl).style("font-size: 11px; color: #94a3b8;")
