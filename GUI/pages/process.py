"""Process page (/process) — Time Interpolation & ICON Icosahedral Regridding."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from nicegui import run as run_nc, ui

from components.navbar import global_navbar
from MetPlot.Interpolation import GribInterpolator, regrid_to_netcdf
from state import file_select_open, file_select_save, open_in_plotter


# ---------------- PROCESS PAGE (TIME INTERPOLATION & ICON REGRIDDING) ----------------
@ui.page("/process")
def process_page():
    global_navbar()

    with ui.column().style(
        "margin-top: 90px; padding: 24px 32px; width: 100%; max-width: 1120px; gap: 18px;"
    ):
        ui.label("Process — Time Interpolation & ICON Regridding").style(
            "font-size: 22px; font-weight: 700;"
        )
        ui.label(
            "Interpolate forecast steps to hourly/sub-hourly NetCDF, or regrid unstructured ICON "
            "icosahedral GRIB files onto a regular lon-lat grid (0.125° or 0.25°), then open directly in the Plotter."
        ).style("font-size: 13px; color: #94a3b8;")

        with ui.row().style("width: 100%; gap: 20px; align-items: stretch; flex-wrap: wrap;"):
            # -------- CARD 1: TIME INTERPOLATION --------
            with ui.card().style(
                "flex: 1; min-width: 420px; padding: 22px; background: #18181b; "
                "border: 1px solid #27272a; gap: 12px;"
            ):
                ui.label("1. Time Interpolation (GRIB → NetCDF)").style(
                    "font-size: 16px; font-weight: 700; color: #f87171;"
                )
                ui.label(
                    "Fills missing forecast steps (e.g., 3-hourly ECMWF/GFS → hourly) with real valid_time dates."
                ).style("font-size: 12px; color: #94a3b8;")

                with ui.row().classes("w-full gap-2 items-center"):
                    interp_src_in = ui.input(
                        label="Input GRIB File", placeholder="Select or paste .grib / .grib2 path..."
                    ).props("dense outlined").classes("flex-1")

                    async def _pick_interp_src():
                        res = await file_select_open(
                            file_types=("GRIB Files (*.grib;*.grib2;*.grb;*.grb2)", "All files (*.*)")
                        )
                        if res:
                            interp_src_in.set_value(res[0] if isinstance(res, (tuple, list)) else res)

                    ui.button("Browse", on_click=_pick_interp_src, color="#27272a").props("dense")

                with ui.row().classes("w-full gap-3 items-center"):
                    interp_freq_sel = ui.select(
                        label="Target Step",
                        options={"1h": "Hourly (1h)", "30min": "30 min", "3h": "3-Hourly (3h)", "15min": "15 min"},
                        value="1h",
                    ).props("dense outlined").classes("flex-1")
                    interp_grouped_cb = ui.checkbox("Grouped NetCDF", value=False)

                interp_spinner = ui.spinner("dots", size="md", color="red")
                interp_spinner.set_visibility(False)
                interp_status = ui.label("").style("font-size: 12px; color: #cbd5e1; word-break: break-all;")
                interp_last_out = SimpleNamespace(path=None)

                def _do_interp(src: str, dst: str, freq: str, grouped: bool) -> str:
                    with GribInterpolator(src, freq=freq) as gi:
                        try:
                            gi.to_netcdf(dst, grouped=grouped)
                        except Exception:
                            if not grouped:
                                gi.to_netcdf(dst, grouped=True)
                            else:
                                raise
                    return os.path.abspath(dst)

                async def _run_interp_card():
                    src = (interp_src_in.value or "").strip().strip('"')
                    if not src or not os.path.exists(src):
                        ui.notify("Please select a valid input GRIB file.", type="warning")
                        return
                    out_nc = await file_select_save(
                        save_filename=f"{Path(src).stem}_interpolated.nc",
                        file_types=("NetCDF File (*.nc)", "All files (*.*)"),
                    )
                    if not out_nc:
                        return
                    if not out_nc.lower().endswith(".nc"):
                        out_nc += ".nc"

                    interp_go_btn.disable()
                    interp_open_btn.set_visibility(False)
                    interp_spinner.set_visibility(True)
                    interp_status.set_text(f"Interpolating ({interp_freq_sel.value}) → {Path(out_nc).name} ...")
                    try:
                        saved = await run_nc.io_bound(
                            _do_interp, src, out_nc, interp_freq_sel.value, bool(interp_grouped_cb.value)
                        )
                        interp_last_out.path = saved
                        interp_status.set_text(f"Done! Saved to: {saved}")
                        interp_open_btn.set_visibility(True)
                        ui.notify("Interpolation complete!", type="positive")
                    except Exception as exc:
                        interp_status.set_text(f"Failed: {exc}")
                        ui.notify(f"Interpolation failed: {exc}", type="negative")
                    finally:
                        interp_spinner.set_visibility(False)
                        interp_go_btn.enable()

                with ui.row().classes("w-full gap-2 mt-2"):
                    interp_go_btn = ui.button(
                        "Interpolate & Save NetCDF", icon="auto_fix_high", on_click=_run_interp_card, color="#2563eb"
                    )
                    interp_open_btn = ui.button(
                        "Open in Plotter",
                        icon="map",
                        on_click=lambda: open_in_plotter(interp_last_out.path) if interp_last_out.path else None,
                        color="#ef4444",
                    )
                    interp_open_btn.set_visibility(False)

            # -------- CARD 2: ICON REGRIDDING --------
            with ui.card().style(
                "flex: 1; min-width: 420px; padding: 22px; background: #18181b; "
                "border: 1px solid #27272a; gap: 12px;"
            ):
                ui.label("2. ICON Regridding (Unstructured → Regular Lon-Lat)").style(
                    "font-size: 16px; font-weight: 700; color: #38bdf8;"
                )
                ui.label(
                    "Converts ICON icosahedral GRIB/NetCDF onto a regular lon-lat grid "
                    "(0.125° = 2879×1441 or 0.25° = 1440×721)"
                ).style("font-size: 12px; color: #94a3b8;")

                with ui.row().classes("w-full gap-2 items-center"):
                    regrid_src_in = ui.input(
                        label="Input ICON File", placeholder="Select or paste ICON .grib / .grib2 / .nc..."
                    ).props("dense outlined").classes("flex-1")

                    async def _pick_regrid_src():
                        res = await file_select_open(
                            file_types=("Weather Files (*.grib;*.grib2;*.grb;*.grb2;*.nc)", "All files (*.*)")
                        )
                        if res:
                            regrid_src_in.set_value(res[0] if isinstance(res, (tuple, list)) else res)

                    ui.button("Browse", on_click=_pick_regrid_src, color="#27272a").props("dense")

                regrid_res_sel = ui.select(
                    label="Target Regular Grid",
                    options={
                        0.125: "0.125° — Native ICON (~13 km, 2879×1441, xfirst=-180, yfirst=-90)",
                        0.25: "0.25° — Fast (~25 km, 1440×721)",
                    },
                    value=0.125,
                ).props("dense outlined").classes("w-full")

                with ui.row().classes("w-full gap-3 items-center"):
                    regrid_do_interp_cb = ui.checkbox("Also interpolate time steps", value=False)
                    regrid_freq_sel = ui.select(
                        label="Step",
                        options={"1h": "1h", "30min": "30min", "3h": "3h"},
                        value="1h",
                    ).props("dense outlined").style("width: 110px;")
                    regrid_freq_sel.bind_visibility_from(regrid_do_interp_cb, "value")
                    regrid_grouped_cb = ui.checkbox("Grouped", value=False)

                regrid_spinner = ui.spinner("dots", size="md", color="light-blue")
                regrid_spinner.set_visibility(False)
                regrid_status = ui.label("").style("font-size: 12px; color: #cbd5e1; word-break: break-all;")
                regrid_last_out = SimpleNamespace(path=None)

                async def _run_regrid_card():
                    src = (regrid_src_in.value or "").strip().strip('"')
                    if not src or not os.path.exists(src):
                        ui.notify("Please select a valid input ICON file.", type="warning")
                        return
                    res_val = float(regrid_res_sel.value)
                    tag = "0p125" if res_val <= 0.18 else "0p25"
                    out_nc = await file_select_save(
                        save_filename=f"{Path(src).stem}_lonlat_{tag}.nc",
                        file_types=("NetCDF File (*.nc)", "All files (*.*)"),
                    )
                    if not out_nc:
                        return
                    if not out_nc.lower().endswith(".nc"):
                        out_nc += ".nc"

                    regrid_go_btn.disable()
                    regrid_open_btn.set_visibility(False)
                    regrid_spinner.set_visibility(True)
                    regrid_status.set_text(f"Regridding to {res_val}° → {Path(out_nc).name} ...")
                    try:
                        freq = regrid_freq_sel.value if regrid_do_interp_cb.value else None
                        saved = await run_nc.io_bound(
                            regrid_to_netcdf,
                            src,
                            out_nc,
                            res_val,
                            freq,
                            bool(regrid_grouped_cb.value),
                        )
                        regrid_last_out.path = str(saved)
                        regrid_status.set_text(f"Done! Saved to: {saved}")
                        regrid_open_btn.set_visibility(True)
                        ui.notify("ICON regridding complete!", type="positive")
                    except Exception as exc:
                        regrid_status.set_text(f"Failed: {exc}")
                        ui.notify(f"Regridding failed: {exc}", type="negative")
                    finally:
                        regrid_spinner.set_visibility(False)
                        regrid_go_btn.enable()

                with ui.row().classes("w-full gap-2 mt-2"):
                    regrid_go_btn = ui.button(
                        "Regrid & Save NetCDF", icon="grid_on", on_click=_run_regrid_card, color="#0284c7"
                    )
                    regrid_open_btn = ui.button(
                        "Open in Plotter",
                        icon="map",
                        on_click=lambda: open_in_plotter(regrid_last_out.path) if regrid_last_out.path else None,
                        color="#ef4444",
                    )
                    regrid_open_btn.set_visibility(False)

