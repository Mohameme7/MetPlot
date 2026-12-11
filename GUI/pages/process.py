"""Process page (/process) — Time Interpolation, ICON Regridding, Region Subset & pipeline chaining."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from nicegui import run as run_nc, ui

from components.coords import initialize_coords, render_region_presets
from components.navbar import global_navbar
from MetPlot.Downloader.FileHandler import subset_file
from MetPlot.Interpolation import GribInterpolator, regrid_to_netcdf
from state import CoordsHTML, file_select_open, file_select_save, open_in_plotter, preset_store, state


def _attach_recent_picker(target_input: ui.input) -> None:
    """Render a compact Recent Files dropdown button that fills target_input in one click."""
    btn = ui.button(icon="history", color="#27272a").props("dense").tooltip("Pick from Recent Files")
    with btn, ui.menu().props("dark") as menu:
        menu_col = ui.column().style("min-width: 260px; max-width: 420px; padding: 4px; gap: 2px;")

        def _populate() -> None:
            menu_col.clear()
            files = [p for p in preset_store.get_recent_files() if Path(p).exists()]
            with menu_col:
                if not files:
                    ui.label("No recent files found.").style("font-size: 12px; color: #94a3b8; padding: 6px 10px;")
                    return
                for fpath in files[:8]:
                    p = Path(fpath)

                    def _pick(fp: str = fpath) -> None:
                        target_input.set_value(fp)
                        menu.close()

                    with ui.menu_item(on_click=_pick):
                        with ui.column().style("gap: 0; max-width: 360px;"):
                            ui.label(p.name).style("font-size: 12px; font-weight: 600;")
                            ui.label(str(p.parent)).style(
                                "font-size: 10px; color: #94a3b8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;"
                            )

        menu.on("before-show", _populate)


@ui.page("/process")
def process_page() -> None:
    """Render the Time Interpolation, ICON Regridding, and Region Subset page with pipeline handoffs."""
    global_navbar("/process")
    state.inputs.clear()

    with ui.column().style(
        "margin-top: 56px; padding: 22px 30px 44px 30px; width: 100%; "
        "max-width: 1240px; margin-left: auto; margin-right: auto; gap: 18px;"
    ):
        ui.label("Process — Time Interpolation, ICON Regridding & Region Subset").style(
            "font-size: 22px; font-weight: 700; color: #f8fafc;"
        )
        ui.label(
            "Interpolate forecast steps to hourly/sub-hourly NetCDF, regrid unstructured ICON "
            "icosahedral GRIB files onto a regular lon-lat grid, or crop any GRIB2/NetCDF file to a subregion."
        ).style("font-size: 13px; color: #94a3b8;")

        with ui.row().style("width: 100%; gap: 20px; align-items: stretch; flex-wrap: wrap;"):
            with ui.card().style(
                "flex: 1; min-width: 420px; padding: 22px; background: #18181b; "
                "border: 1px solid #27272a; border-radius: 10px; gap: 12px;"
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

                    async def _pick_interp_src() -> None:
                        res = await file_select_open(
                            file_types=("GRIB Files (*.grib;*.grib2;*.grb;*.grb2)", "All files (*.*)")
                        )
                        if res:
                            interp_src_in.set_value(res[0] if isinstance(res, (tuple, list)) else res)

                    _attach_recent_picker(interp_src_in)
                    ui.button("Browse", on_click=_pick_interp_src, color="#27272a").props("dense no-caps")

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

                async def _run_interp_card() -> None:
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
                    interp_to_sub_btn.set_visibility(False)
                    interp_spinner.set_visibility(True)
                    interp_status.set_text(f"Interpolating ({interp_freq_sel.value}) → {Path(out_nc).name} ...")
                    try:
                        saved = await run_nc.io_bound(
                            _do_interp, src, out_nc, interp_freq_sel.value, bool(interp_grouped_cb.value)
                        )
                        interp_last_out.path = saved
                        preset_store.add_recent_file(saved)
                        interp_status.set_text(f"Done! Saved to: {saved}")
                        interp_open_btn.set_visibility(True)
                        interp_to_sub_btn.set_visibility(True)
                        ui.notify("Interpolation complete!", type="positive")
                    except Exception as exc:
                        interp_status.set_text(f"Failed: {exc}")
                        ui.notify(f"Interpolation failed: {exc}", type="negative")
                    finally:
                        interp_spinner.set_visibility(False)
                        interp_go_btn.enable()

                with ui.row().classes("w-full gap-2 mt-2 flex-wrap"):
                    interp_go_btn = ui.button(
                        "Interpolate & Save NetCDF", icon="auto_fix_high", on_click=_run_interp_card, color="#2563eb"
                    ).props("no-caps")
                    interp_open_btn = ui.button(
                        "Open in Plotter",
                        icon="map",
                        on_click=lambda: open_in_plotter(interp_last_out.path) if interp_last_out.path else None,
                        color="#ef4444",
                    ).props("no-caps")
                    interp_open_btn.set_visibility(False)
                    interp_to_sub_btn = ui.button(
                        "Use in Region Subset",
                        icon="arrow_downward",
                        on_click=lambda: (
                            sub_src_in.set_value(interp_last_out.path),
                            ui.notify("Loaded interpolated file into Region Subset.", type="info"),
                        )
                        if interp_last_out.path
                        else None,
                        color="#27272a",
                    ).props("no-caps")
                    interp_to_sub_btn.set_visibility(False)

            with ui.card().style(
                "flex: 1; min-width: 420px; padding: 22px; background: #18181b; "
                "border: 1px solid #27272a; border-radius: 10px; gap: 12px;"
            ):
                ui.label("2. ICON Regridding (Unstructured → Regular Lon-Lat)").style(
                    "font-size: 16px; font-weight: 700; color: #38bdf8;"
                )
                ui.label(
                    "Converts ICON icosahedral GRIB/NetCDF onto a regular lon-lat grid "
                    "(0.125° = 2879×1441 or 0.25° = 1440×721)."
                ).style("font-size: 12px; color: #94a3b8;")

                with ui.row().classes("w-full gap-2 items-center"):
                    regrid_src_in = ui.input(
                        label="Input ICON File", placeholder="Select or paste ICON .grib / .grib2 / .nc..."
                    ).props("dense outlined").classes("flex-1")

                    async def _pick_regrid_src() -> None:
                        res = await file_select_open(
                            file_types=("Weather Files (*.grib;*.grib2;*.grb;*.grb2;*.nc)", "All files (*.*)")
                        )
                        if res:
                            regrid_src_in.set_value(res[0] if isinstance(res, (tuple, list)) else res)

                    _attach_recent_picker(regrid_src_in)
                    ui.button("Browse", on_click=_pick_regrid_src, color="#27272a").props("dense no-caps")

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

                async def _run_regrid_card() -> None:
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
                    regrid_to_sub_btn.set_visibility(False)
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
                        preset_store.add_recent_file(str(saved))
                        regrid_status.set_text(f"Done! Saved to: {saved}")
                        regrid_open_btn.set_visibility(True)
                        regrid_to_sub_btn.set_visibility(True)
                        ui.notify("ICON regridding complete!", type="positive")
                    except Exception as exc:
                        regrid_status.set_text(f"Failed: {exc}")
                        ui.notify(f"Regridding failed: {exc}", type="negative")
                    finally:
                        regrid_spinner.set_visibility(False)
                        regrid_go_btn.enable()

                with ui.row().classes("w-full gap-2 mt-2 flex-wrap"):
                    regrid_go_btn = ui.button(
                        "Regrid & Save NetCDF", icon="grid_on", on_click=_run_regrid_card, color="#0284c7"
                    ).props("no-caps")
                    regrid_open_btn = ui.button(
                        "Open in Plotter",
                        icon="map",
                        on_click=lambda: open_in_plotter(regrid_last_out.path) if regrid_last_out.path else None,
                        color="#ef4444",
                    ).props("no-caps")
                    regrid_open_btn.set_visibility(False)
                    regrid_to_sub_btn = ui.button(
                        "Use in Region Subset",
                        icon="arrow_downward",
                        on_click=lambda: (
                            sub_src_in.set_value(regrid_last_out.path),
                            ui.notify("Loaded regridded file into Region Subset.", type="info"),
                        )
                        if regrid_last_out.path
                        else None,
                        color="#27272a",
                    ).props("no-caps")
                    regrid_to_sub_btn.set_visibility(False)

        with ui.card().style(
            "width: 100%; padding: 22px; background: #18181b; "
            "border: 1px solid #27272a; border-radius: 10px; gap: 12px;"
        ):
            ui.label("3. Region Subset (GRIB2 & NetCDF)").style(
                "font-size: 16px; font-weight: 700; color: #4ade80;"
            )
            ui.label(
                "Crop an existing GRIB/GRIB2 or NetCDF file to a bounding box — pick a region preset, type coordinates, or draw on the map."
            ).style("font-size: 12px; color: #94a3b8;")

            with ui.row().classes("w-full gap-4 items-start").style("flex-wrap: wrap;"):
                with ui.column().style("flex: 1.15; min-width: 400px; gap: 10px;"):
                    with ui.row().classes("w-full gap-2 items-center"):
                        sub_src_in = ui.input(
                            label="Input GRIB / NetCDF File",
                            placeholder="Select or paste .grib / .grib2 / .nc path...",
                        ).props("dense outlined").classes("flex-1")

                        async def _pick_sub_src() -> None:
                            res = await file_select_open(
                                file_types=("Weather Files (*.grib;*.grib2;*.grb;*.grb2;*.nc;*.nc4)", "All files (*.*)")
                            )
                            if res:
                                sub_src_in.set_value(res[0] if isinstance(res, (tuple, list)) else res)

                        _attach_recent_picker(sub_src_in)
                        ui.button("Browse", on_click=_pick_sub_src, color="#27272a").props("dense no-caps")

                    sub_coord_inputs = initialize_coords()
                    render_region_presets(sub_coord_inputs)

                    sub_spinner = ui.spinner("dots", size="md", color="green")
                    sub_spinner.set_visibility(False)
                    sub_status = ui.label("").style("font-size: 12px; color: #cbd5e1; word-break: break-all;")
                    sub_last_out = SimpleNamespace(path=None)

                    async def _run_subset_card() -> None:
                        src = (sub_src_in.value or "").strip().strip('"')
                        if not src or not os.path.exists(src):
                            ui.notify("Please select a valid input GRIB or NetCDF file.", type="warning")
                            return
                        try:
                            top = float(sub_coord_inputs["top"].value)
                            bottom = float(sub_coord_inputs["bottom"].value)
                            left = float(sub_coord_inputs["left"].value)
                            right = float(sub_coord_inputs["right"].value)
                        except (KeyError, TypeError, ValueError):
                            ui.notify("Enter or draw Top, Bottom, Left, and Right coordinates first.", type="warning")
                            return
                        if bottom >= top:
                            ui.notify("Top Latitude must be greater than Bottom Latitude.", type="negative")
                            return

                        src_path = Path(src)
                        ext = src_path.suffix.lower() or ".grib2"
                        ftypes = (
                            ("GRIB2 File (*.grib2;*.grib)", "All files (*.*)")
                            if ext in (".grib", ".grib2", ".grb", ".grb2")
                            else ("NetCDF File (*.nc)", "All files (*.*)")
                        )

                        out_file = await file_select_save(
                            save_filename=f"{src_path.stem}_subset{ext}",
                            file_types=ftypes,
                        )
                        if not out_file:
                            return
                        if not Path(out_file).suffix:
                            out_file += ext

                        sub_go_btn.disable()
                        sub_open_btn.set_visibility(False)
                        sub_to_interp_btn.set_visibility(False)
                        sub_to_regrid_btn.set_visibility(False)
                        sub_spinner.set_visibility(True)
                        sub_status.set_text(
                            f"Subsetting [{bottom:g}..{top:g}N, {left:g}..{right:g}E] → {Path(out_file).name} ..."
                        )
                        try:
                            saved = await run_nc.io_bound(subset_file, src, out_file, top, bottom, left, right)
                            sub_last_out.path = saved
                            preset_store.add_recent_file(saved)
                            sub_status.set_text(f"Done! Saved to: {saved}")
                            sub_open_btn.set_visibility(True)
                            if Path(saved).suffix.lower() in (".grib", ".grib2", ".grb", ".grb2"):
                                sub_to_interp_btn.set_visibility(True)
                            sub_to_regrid_btn.set_visibility(True)
                            ui.notify("Region subset complete!", type="positive")
                        except Exception as exc:
                            sub_status.set_text(f"Failed: {exc}")
                            ui.notify(f"Region subset failed: {exc}", type="negative")
                        finally:
                            sub_spinner.set_visibility(False)
                            sub_go_btn.enable()

                    with ui.row().classes("w-full gap-2 mt-1 flex-wrap"):
                        sub_go_btn = ui.button(
                            "Subset & Save", icon="crop", on_click=_run_subset_card, color="#16a34a"
                        ).props("no-caps")
                        sub_open_btn = ui.button(
                            "Open in Plotter",
                            icon="map",
                            on_click=lambda: open_in_plotter(sub_last_out.path) if sub_last_out.path else None,
                            color="#ef4444",
                        ).props("no-caps")
                        sub_open_btn.set_visibility(False)
                        sub_to_interp_btn = ui.button(
                            "Use in Time Interp",
                            icon="arrow_upward",
                            on_click=lambda: (
                                interp_src_in.set_value(sub_last_out.path),
                                ui.notify("Loaded cropped file into Time Interpolation.", type="info"),
                            )
                            if sub_last_out.path
                            else None,
                            color="#27272a",
                        ).props("no-caps")
                        sub_to_interp_btn.set_visibility(False)
                        sub_to_regrid_btn = ui.button(
                            "Use in ICON Regrid",
                            icon="arrow_upward",
                            on_click=lambda: (
                                regrid_src_in.set_value(sub_last_out.path),
                                ui.notify("Loaded cropped file into ICON Regridding.", type="info"),
                            )
                            if sub_last_out.path
                            else None,
                            color="#27272a",
                        ).props("no-caps")
                        sub_to_regrid_btn.set_visibility(False)

                ui.html('<div id="process-map-slot" style="width: 100%; height: 260px;"></div>').style("flex: 0.9 1 360px; min-width: 300px;")

    ui.add_body_html(CoordsHTML)
