"""Satellite Imagery (NetCDF) download panel embedded inside the /download page."""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from nicegui import run as run_nc, ui

from MetPlot.Downloader.satellite import (
    GOES_BANDS,
    GOES_SECTORS,
    SATELLITE_REGION_PRESETS,
    SATELLITE_SOURCES,
    download_eumetview_to_netcdf,
    download_goes_to_netcdf,
    generate_utc_timestamps,
)
from state import file_select_save, open_in_plotter, preset_store


def _parse_utc_str(text: str) -> datetime:
    """Parse a 'YYYY-MM-DD HH:MM' or ISO-8601 UTC string into a timezone-aware datetime."""
    clean = str(text or "").strip().replace("Z", "").replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(clean, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"Invalid UTC datetime '{text}'. Expected YYYY-MM-DD HH:MM.")


def build_satellite_download_panel() -> ui.column:
    """Build the Satellite Imagery (NetCDF) download panel container."""
    source_names = list(SATELLITE_SOURCES.keys())
    init_source = source_names[0]
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=20)
    init_start = now_utc - timedelta(hours=6)

    sat_state: dict[str, Any] = {
        "source": init_source,
        "window_mode": "6h",
        "running": False,
        "cancel_event": None,
        "last_saved_path": None,
    }

    container = ui.column().classes("w-full gap-4")
    with container:
        with ui.row().classes("w-full gap-4 flex-wrap items-stretch"):
            with ui.card().style(
                "flex: 1.2 1 480px; padding: 18px; background: #18181b; "
                "border: 1px solid #27272a; border-radius: 10px; gap: 12px;"
            ):
                ui.label("1. SATELLITE SOURCE, PRODUCTS & TIME WINDOW").style(
                    "font-size: 11px; font-weight: 700; color: #f87171; letter-spacing: 0.6px;"
                )

                source_sel = ui.select(
                    label="Satellite Platform (Zero-Auth)",
                    options=source_names,
                    value=init_source,
                ).props("dense outlined").classes("w-full")

                products_sel = ui.select(
                    label="Products / Bands to Download",
                    options={},
                    value=[],
                    multiple=True,
                    with_input=True,
                ).props("dense outlined use-chips").classes("w-full")

                with ui.row().classes("w-full gap-2 items-center flex-wrap"):
                    window_sel = ui.select(
                        label="Time Range",
                        options={
                            "3h": "Last 3 Hours",
                            "6h": "Last 6 Hours",
                            "12h": "Last 12 Hours",
                            "24h": "Last 24 Hours",
                            "custom": "Custom UTC Window",
                        },
                        value="6h",
                    ).props("dense outlined").style("flex: 1 1 150px;")

                    cadence_sel = ui.select(
                        label="Cadence (Step)",
                        options={
                            10: "Every 10 min",
                            15: "Every 15 min",
                            30: "Every 30 min",
                            60: "Every 60 min (1 hr)",
                            180: "Every 3 hours",
                        },
                        value=30,
                    ).props("dense outlined").style("flex: 1 1 140px;")

                with ui.row().classes("w-full gap-2 items-center flex-wrap") as custom_time_row:
                    start_in = ui.input(
                        label="Start UTC (YYYY-MM-DD HH:MM)",
                        value=init_start.strftime("%Y-%m-%d %H:%M"),
                    ).props("dense outlined").classes("flex-1")
                    end_in = ui.input(
                        label="End UTC (YYYY-MM-DD HH:MM)",
                        value=now_utc.strftime("%Y-%m-%d %H:%M"),
                    ).props("dense outlined").classes("flex-1")
                custom_time_row.set_visibility(False)

                with ui.row().classes("w-full gap-2 items-center flex-wrap") as eumet_opts_row:
                    width_sel = ui.select(
                        label="Output Image Width (EPSG:4326)",
                        options={
                            1024: "1024 px (Fast, compact)",
                            1536: "1536 px (Balanced)",
                            2048: "2048 px (High Detail)",
                        },
                        value=1280 if 1280 in (1024, 1536, 2048) else 1536,
                    ).props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full gap-2 items-center flex-wrap") as goes_opts_row:
                    sector_sel = ui.select(
                        label="GOES Scan Sector",
                        options=GOES_SECTORS,
                        value="ABI-L2-CMIPF",
                    ).props("dense outlined").classes("flex-1")
                    res_sel = ui.select(
                        label="Reprojected Grid Resolution",
                        options={
                            0.05: "0.05° (~5 km — High Detail)",
                            0.10: "0.10° (~10 km — Balanced)",
                            0.20: "0.20° (~20 km — Fast)",
                        },
                        value=0.10,
                    ).props("dense outlined").classes("flex-1")
                goes_opts_row.set_visibility(False)

                info_hint = ui.label("").style("font-size: 11px; color: #94a3b8;")

            with ui.card().style(
                "flex: 1 1 380px; padding: 18px; background: #18181b; "
                "border: 1px solid #27272a; border-radius: 10px; gap: 12px;"
            ):
                ui.label("2. SPATIAL REGION (OPTIONAL BBOX)").style(
                    "font-size: 11px; font-weight: 700; color: #38bdf8; letter-spacing: 0.6px;"
                )

                region_preset_sel = ui.select(
                    label="Quick Region Preset",
                    options=list(SATELLITE_REGION_PRESETS.keys()),
                    value="Full Satellite Disk",
                ).props("dense outlined").classes("w-full")

                with ui.grid(columns=2).classes("w-full gap-2"):
                    north_in = ui.input(label="North Lat (°)", placeholder="Default disk").props("dense outlined")
                    south_in = ui.input(label="South Lat (°)", placeholder="Default disk").props("dense outlined")
                    west_in = ui.input(label="West Lon (°)", placeholder="Default disk").props("dense outlined")
                    east_in = ui.input(label="East Lon (°)", placeholder="Default disk").props("dense outlined")

                def _on_region_preset(e) -> None:
                    box = SATELLITE_REGION_PRESETS.get(e.value)
                    if box is None:
                        south_in.set_value("")
                        north_in.set_value("")
                        west_in.set_value("")
                        east_in.set_value("")
                    else:
                        s, n, w, ea = box
                        south_in.set_value(str(s))
                        north_in.set_value(str(n))
                        west_in.set_value(str(w))
                        east_in.set_value(str(ea))

                region_preset_sel.on_value_change(_on_region_preset)

                ui.label(
                    "Leave all 4 boxes blank to download the satellite's full default viewing disk. "
                    "EUMETView saves RGBA true-color/RGB NetCDFs; NOAA GOES saves true quantitative °C / reflectance NetCDFs."
                ).style("font-size: 11px; color: #71717a; line-height: 1.4;")

        with ui.card().style(
            "width: 100%; padding: 16px 18px; background: #18181b; "
            "border: 1px solid #27272a; border-radius: 10px; gap: 10px;"
        ):
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                status_lbl = ui.label("Select satellite products and click Download Satellite NetCDF.").style(
                    "font-size: 13px; color: #e4e4e7; font-weight: 600;"
                )
                with ui.row().classes("gap-2 items-center"):
                    open_plot_btn = ui.button(
                        "Open in Plotter",
                        icon="public",
                        color="#16a34a",
                    ).props("dense no-caps")
                    open_plot_btn.set_visibility(False)

                    cancel_btn = ui.button("Cancel", icon="stop", color="#b91c1c").props("dense no-caps")
                    cancel_btn.set_visibility(False)

                    dl_btn = ui.button(
                        "Download Satellite NetCDF...",
                        icon="satellite_alt",
                        color="#ef4444",
                    ).props("no-caps").style("font-weight: 700; padding: 6px 18px;")

            prog_bar = ui.linear_progress(value=0.0, show_value=False, color="red-5").props("instant-feedback rounded")
            prog_bar.set_visibility(False)

        def _sync_source_ui(_=None) -> None:
            src = str(source_sel.value or init_source)
            sat_state["source"] = src
            cfg = SATELLITE_SOURCES[src]
            is_goes = cfg["provider"] == "goes"
            eumet_opts_row.set_visibility(not is_goes)
            goes_opts_row.set_visibility(is_goes)
            if is_goes:
                opts = {k: v["label"] for k, v in GOES_BANDS.items()}
                info_hint.set_text(
                    "NOAA AWS S3 public bucket (no API key). Downloads native ABI L2 NetCDFs and reprojects to regular lat/lon (°C for IR bands)."
                )
            else:
                opts = dict(cfg["products"])
                info_hint.set_text(
                    "EUMETSAT EUMETView WMS 1.3.0 (no API key). Saves multi-frame RGBA NetCDF4 ready for WebGL2 overlay with NWP contours & wind."
                )
            products_sel.set_options(opts)
            products_sel.set_value(list(cfg.get("default_products") or [next(iter(opts))]))

        def _on_window_change(e) -> None:
            sat_state["window_mode"] = str(e.value or "6h")
            custom_time_row.set_visibility(sat_state["window_mode"] == "custom")

        def _get_sat_bbox() -> tuple[float, float, float, float] | None:
            raw = [
                str(south_in.value or "").strip(),
                str(north_in.value or "").strip(),
                str(west_in.value or "").strip(),
                str(east_in.value or "").strip(),
            ]
            if not any(raw):
                return None
            if not all(raw):
                raise ValueError("Enter all four North/South/West/East bounds, or leave all four blank.")
            return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))

        def _resolve_timestamps(native_step_min: int) -> list[datetime]:
            step_min = int(cadence_sel.value or 30)
            wmode = str(window_sel.value or "6h")
            if wmode == "custom":
                s_dt = _parse_utc_str(start_in.value or "")
                e_dt = _parse_utc_str(end_in.value or "")
            else:
                hrs = int(wmode.rstrip("h"))
                e_dt = datetime.now(timezone.utc) - timedelta(minutes=20)
                s_dt = e_dt - timedelta(hours=hrs)
            return generate_utc_timestamps(s_dt, e_dt, step_minutes=step_min, align_minutes=native_step_min)

        def _cancel_download() -> None:
            ev = sat_state.get("cancel_event")
            if ev is not None:
                ev.set()
                status_lbl.set_text("Cancelling satellite download...")

        def _open_last_in_plotter() -> None:
            p = sat_state.get("last_saved_path")
            if p and Path(p).is_file():
                open_in_plotter(str(p))

        async def _trigger_sat_download() -> None:
            if sat_state["running"]:
                return
            src = str(source_sel.value or init_source)
            cfg = SATELLITE_SOURCES[src]
            selected = list(products_sel.value or [])
            if not selected:
                ui.notify("Select at least one satellite product or band.", type="warning")
                return
            try:
                bbox = _get_sat_bbox()
                timestamps = _resolve_timestamps(int(cfg.get("native_step_min", 10)))
            except Exception as exc:
                ui.notify(str(exc), type="warning")
                return

            tag = "goes" if cfg["provider"] == "goes" else ("iodc" if "IODC" in src else "mtg")
            stamp_str = timestamps[-1].strftime("%Y%m%d_%H%MZ")
            default_fn = f"sat_{tag}_{stamp_str}.nc"
            dest = await file_select_save(save_filename=default_fn, file_types=("NetCDF4 (*.nc)",))
            if not dest:
                return
            if not str(dest).lower().endswith(".nc"):
                dest = str(dest) + ".nc"

            cancel_ev = threading.Event()
            sat_state["running"] = True
            sat_state["cancel_event"] = cancel_ev
            dl_btn.disable()
            cancel_btn.set_visibility(True)
            open_plot_btn.set_visibility(False)
            prog_bar.set_value(0.02)
            prog_bar.set_visibility(True)

            prog_info = {"frac": 0.02, "msg": f"Starting download ({len(timestamps)} timestamp(s))..."}
            status_lbl.set_text(prog_info["msg"])

            def _on_progress(frac: float, msg: str) -> None:
                prog_info["frac"] = max(0.0, min(1.0, float(frac)))
                prog_info["msg"] = str(msg)

            def _poll_progress() -> None:
                prog_bar.set_value(prog_info["frac"])
                pct = int(round(prog_info["frac"] * 100))
                status_lbl.set_text(f"{prog_info['msg']} ({pct}%)")

            timer = ui.timer(0.15, _poll_progress)
            try:
                if cfg["provider"] == "eumetview":
                    saved = await run_nc.io_bound(
                        download_eumetview_to_netcdf,
                        src,
                        selected,
                        bbox,
                        timestamps,
                        dest,
                        int(width_sel.value or 1536),
                        _on_progress,
                        cancel_ev,
                    )
                else:
                    saved = await run_nc.io_bound(
                        download_goes_to_netcdf,
                        src,
                        selected,
                        bbox,
                        timestamps,
                        dest,
                        float(res_sel.value or 0.10),
                        str(sector_sel.value or "ABI-L2-CMIPF"),
                        _on_progress,
                        cancel_ev,
                    )
                sat_state["last_saved_path"] = str(saved)
                try:
                    preset_store.add_recent_file(str(saved))
                except Exception:
                    pass
                prog_bar.set_value(1.0)
                status_lbl.set_text(f"Saved {saved.name} ({saved.stat().st_size / (1024 * 1024):.1f} MB)")
                open_plot_btn.set_visibility(True)
                ui.notify(f"Satellite NetCDF saved: {saved.name}", type="positive")
            except Exception as exc:
                status_lbl.set_text(f"Download stopped: {exc}")
                ui.notify(f"Satellite download error: {exc}", type="warning" if cancel_ev.is_set() else "negative")
            finally:
                timer.cancel()
                sat_state["running"] = False
                sat_state["cancel_event"] = None
                cancel_btn.set_visibility(False)
                dl_btn.enable()

        source_sel.on_value_change(_sync_source_ui)
        window_sel.on_value_change(_on_window_change)
        dl_btn.on_click(_trigger_sat_download)
        cancel_btn.on_click(_cancel_download)
        open_plot_btn.on_click(_open_last_in_plotter)

        _sync_source_ui()

    return container
