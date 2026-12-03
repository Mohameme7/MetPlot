import os
import subprocess
import threading
import time
from multiprocessing import Manager
from pathlib import Path

import webview
from nicegui import ElementFilter, app, run as run_nc, ui

from EventBus_Observers import EventBus, Observable
from MetPlot.Downloader.FileHandler import GribCreation
from MetPlot.Downloader.MemoryDownload import Downloader
from MetPlot.Downloader.Parsers.ModelAbstract import Selection, WeatherModel
from MetPlot.Interpolation import GribInterpolator

Bus = EventBus()


def _run_interpolation(src_grib: str, dst_nc: str, freq: str, grouped: bool, icon_res: float = 0.125) -> str:
    with GribInterpolator(src_grib, freq=freq, icon_res=icon_res) as gi:
        try:
            gi.to_netcdf(dst_nc, grouped=grouped)
        except Exception:
            if not grouped:
                # Fallback to grouped NetCDF if level coordinates clash during flat merge
                gi.to_netcdf(dst_nc, grouped=True)
            else:
                raise
    return os.path.abspath(dst_nc)


def interpolation_finished_dialog(dialog, nc_file: str, on_open_in_plotter=None):
    abs_nc = os.path.abspath(nc_file)

    def open_nc():
        dialog.close()
        if on_open_in_plotter:
            on_open_in_plotter(abs_nc)

    with dialog, ui.card().style("padding: 24px; min-width: 420px;"):
        ui.label("Interpolation Complete").style("font-size: 18px; font-weight: 700; color: #4ade80;")
        ui.label(f"Saved NetCDF to: {abs_nc}").style(
            "font-size: 12px; color: #94a3b8; word-break: break-all;"
        )
        ui.label("Would you like to open the interpolated file in the Plotting page now?").style(
            "margin-top: 8px;"
        )
        with ui.row().style("gap: 10px; margin-top: 14px; flex-wrap: wrap;"):
            if on_open_in_plotter:
                ui.button("Open in Plotter", on_click=open_nc, color="#ef4444")
            if os.getenv("PANOPLY_PATH"):
                ui.button(
                    "Open With Panoply",
                    on_click=lambda: (
                        dialog.close(),
                        subprocess.run(f'"{os.getenv("PANOPLY_PATH")}" "{abs_nc}"', shell=True),
                    ),
                )
            ui.button("Close", on_click=dialog.close, color="#3f3f46")


def finished_dialog(dialog, file: str, on_open_in_plotter=None):
    abs_file = os.path.abspath(file)

    def open_raw():
        dialog.close()
        if on_open_in_plotter:
            on_open_in_plotter(abs_file)

    with dialog, ui.card().style("padding: 24px; min-width: 440px;"):
        ui.label("Download Complete").style("font-size: 18px; font-weight: 700;")
        ui.label(f"Saved to: {abs_file}").style(
            "font-size: 12px; color: #94a3b8; word-break: break-all;"
        )
        ui.label("What would you like to do next?").style("margin-top: 8px;")

        with ui.row().style("gap: 10px; margin-top: 10px; flex-wrap: wrap;"):
            if on_open_in_plotter:
                ui.button("Open in Plotter", on_click=open_raw, color="#ef4444")
            if os.getenv("PANOPLY_PATH"):
                ui.button(
                    "Open With Panoply",
                    on_click=lambda: (
                        dialog.close(),
                        subprocess.run(f'"{os.getenv("PANOPLY_PATH")}" "{abs_file}"', shell=True),
                    ),
                )
            ui.button("Close", on_click=dialog.close, color="#3f3f46")

        ui.separator().style("margin: 14px 0 8px 0;")
        ui.label("Interpolate / Regrid → NetCDF").style(
            "font-size: 13px; font-weight: 700; color: #e2e8f0;"
        )
        with ui.row().classes("w-full items-center gap-2 mt-1"):
            freq_select = ui.select(
                label="Target Step",
                options={
                    "1h": "Hourly (1h)",
                    "30min": "30 min",
                    "3h": "3-Hourly (3h)",
                    "15min": "15 min",
                },
                value="1h",
            ).props("dense outlined").style("width: 145px;")
            icon_res_select = ui.select(
                label="ICON Grid",
                options={0.125: "0.125° (~13km)", 0.25: "0.25° (~25km)"},
                value=0.125,
            ).props("dense outlined").style("width: 140px;").tooltip("Used only for unstructured ICON files.")
            grouped_cb = ui.checkbox("Grouped", value=False).tooltip(
                "Store each vertical level type in its own NetCDF group (auto-used on coord clash)."
            )

        interp_status = ui.label("").style("font-size: 12px; color: #cbd5e1; margin-top: 4px;")
        interp_spinner = ui.spinner("dots", size="md", color="red")
        interp_spinner.set_visibility(False)

        async def start_interpolation():
            default_nc = f"{Path(abs_file).stem}_interpolated.nc"
            out_nc = await app.native.main_window.create_file_dialog(
                dialog_type=webview.SAVE_DIALOG,
                save_filename=default_nc,
                file_types=("NetCDF File (*.nc)", "All files (*.*)"),
            )
            if isinstance(out_nc, (tuple, list)):
                out_nc = out_nc[0] if out_nc else None
            if not out_nc:
                return
            if not out_nc.lower().endswith(".nc"):
                out_nc += ".nc"

            interp_btn.disable()
            interp_spinner.set_visibility(True)
            interp_status.set_text(f"Processing ({freq_select.value}) → {Path(out_nc).name} ...")
            try:
                saved_nc = await run_nc.io_bound(
                    _run_interpolation,
                    abs_file,
                    out_nc,
                    freq_select.value,
                    bool(grouped_cb.value),
                    float(icon_res_select.value),
                )
                dialog.clear()
                interpolation_finished_dialog(dialog, saved_nc, on_open_in_plotter=on_open_in_plotter)
            except Exception as exc:
                interp_spinner.set_visibility(False)
                interp_status.set_text(f"Interpolation failed: {exc}")
                ui.notify(f"Interpolation failed: {exc}", type="negative")
                interp_btn.enable()

        interp_btn = ui.button(
            "Interpolate to NetCDF",
            icon="auto_fix_high",
            on_click=start_interpolation,
            color="#2563eb",
        ).style("margin-top: 8px;")


def counter(prgrbar, sum_count, status_lbl=None, byte_tracker=None, cancel_event=None):
    queue = Manager().Queue()
    count = 0
    count_lock = threading.Lock()
    denom = max(1, sum_count)
    t_start = time.perf_counter()

    def count_handler(q, full_count):
        nonlocal count
        while True:
            item = q.get()
            if item is None:
                break
            with count_lock:
                count += 1
                frac = min(1.0, count / full_count)
                prgrbar.set_value(frac)
                if status_lbl is not None:
                    elapsed = max(0.05, time.perf_counter() - t_start)
                    mb = (byte_tracker["bytes"] / 1_000_000.0) if byte_tracker else 0.0
                    speed = mb / elapsed
                    eta_s = (elapsed / frac - elapsed) if frac > 0.02 else 0.0
                    eta_str = f" • ETA {int(eta_s)}s" if frac > 0.02 and frac < 0.99 else ""
                    if cancel_event is not None and cancel_event.is_set():
                        status_lbl.set_text("Cancelling...")
                    else:
                        status_lbl.set_text(f"{count}/{full_count} chunks • {mb:.1f} MB ({speed:.2f} MB/s){eta_str}")
                if count >= full_count:
                    break

    return queue, threading.Thread(target=count_handler, args=(queue, denom), daemon=True).start


def get_selections(from_hour, to_hour, hours):
    selected_hours = [h for h in hours if int(from_hour.value) <= int(h) <= int(to_hour.value)]
    selected_vars = [cb.text for cb in ElementFilter(kind=ui.checkbox, marker="Variable") if cb.value]
    selected_levels = [cb._markers[1] for cb in ElementFilter(kind=ui.checkbox, marker="Level") if cb.value]
    return selected_hours, selected_vars, selected_levels


def download(model: WeatherModel, sel: Selection, filename: str, cancel_event=None, stats_callback=None, estimate_size: bool = True):
    urls = model.build_urls(sel)
    if estimate_size and sel.size_var is not None:
        sel.size_var.value = model.estimate_size(urls, sel)
    chunks = Downloader(urls, sel.queue, cancel_event=cancel_event, stats_callback=stats_callback).submit_downloads()
    if cancel_event is not None and cancel_event.is_set():
        return
    chunks = model.postprocess(chunks)
    GribCreation(chunks, filename)
    model.finalize(filename, sel)


def download_multi_runs(
    model: WeatherModel,
    selections: list[Selection],
    filename: str,
    combine_single_file: bool = True,
    cancel_event=None,
    stats_callback=None,
    estimate_size: bool = True,
) -> str:
    """Download one or more (run_date, run) selections, streaming run-by-run to keep RAM low."""
    if len(selections) == 1:
        download(
            model, selections[0], filename,
            cancel_event=cancel_event, stats_callback=stats_callback, estimate_size=estimate_size,
        )
        return filename

    # Estimate total size across all queued runs
    url_batches = [model.build_urls(s) for s in selections]
    if estimate_size and selections[0].size_var is not None:
        total_est = sum(model.estimate_size(urls, s) for urls, s in zip(url_batches, selections))
        selections[0].size_var.value = total_est

    base_path = Path(filename)
    suffix = base_path.suffix or ".grib"
    stem = base_path.stem
    parent = base_path.parent

    if combine_single_file:
        # Remove existing target so we stream cleanly from scratch
        if os.path.exists(filename):
            os.remove(filename)
        with open(filename, "wb") as combined_out:
            for idx, (sel, urls) in enumerate(zip(selections, url_batches)):
                if cancel_event is not None and cancel_event.is_set():
                    break
                tmp_run_file = str(parent / f".{stem}_run{idx}_{sel.run_date}_{sel.run}.tmp{suffix}")
                try:
                    chunks = Downloader(urls, sel.queue, cancel_event=cancel_event, stats_callback=stats_callback).submit_downloads()
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    chunks = model.postprocess(chunks)
                    GribCreation(chunks, tmp_run_file)
                    model.finalize(tmp_run_file, sel)
                    if os.path.exists(tmp_run_file):
                        with open(tmp_run_file, "rb") as rf:
                            while True:
                                buf = rf.read(4 * 1024 * 1024)
                                if not buf:
                                    break
                                combined_out.write(buf)
                finally:
                    if os.path.exists(tmp_run_file):
                        try:
                            os.remove(tmp_run_file)
                        except OSError:
                            pass
        return filename
    else:
        first_out = filename
        for idx, (sel, urls) in enumerate(zip(selections, url_batches)):
            if cancel_event is not None and cancel_event.is_set():
                break
            tag = f"{sel.run_date}_{sel.run}".strip("_") or f"run{idx + 1}"
            run_out = str(parent / f"{stem}_{tag}{suffix}")
            if idx == 0:
                first_out = run_out
            chunks = Downloader(urls, sel.queue, cancel_event=cancel_event, stats_callback=stats_callback).submit_downloads()
            if cancel_event is not None and cancel_event.is_set():
                break
            chunks = model.postprocess(chunks)
            GribCreation(chunks, run_out)
            model.finalize(run_out, sel)
        return first_out


def load(
    model: WeatherModel,
    download_button: ui.button,
    top_entry,
    bottom_entry,
    left_entry,
    right_entry,
    generated_elements,
    on_open_in_plotter=None,
):
    Bus.clear_subscribers()
    for e in [top_entry, bottom_entry, left_entry, right_entry]:
        e.enable()

    queued_runs: list[tuple[str, str]] = []

    async def Download(run_date, run):
        targets = list(queued_runs) if queued_runs else ([(run_date, run)] if (run_date or run) else [])
        if not targets:
            ui.notify("Select a Run Date & Cycle (or queue runs) first.", type="warning")
            return

        file = await app.native.main_window.create_file_dialog(dialog_type=webview.SAVE_DIALOG)
        if isinstance(file, (tuple, list)):
            file = file[0] if file else None
        if not file:
            return

        # Use forecast hours from the first selected run
        first_date, first_run = targets[0]
        hours = list(model.forecast_hours(first_date, first_run))

        async def confirm_selection():
            if from_hour.value is None or to_hour.value is None:
                ui.notify("Select both From Hour and To Hour.", type="warning")
                return
            if int(to_hour.value) < int(from_hour.value):
                ui.notify('Invalid range! "To" hour must be >= "From" hour.', type="negative")
                return

            selected_hours, selected_vars, selected_levels = get_selections(from_hour, to_hour, hours)

            subregion = None
            if all([top_entry.value, left_entry.value, right_entry.value, bottom_entry.value]):
                subregion = [
                    int(float(top_entry.value)),
                    int(float(bottom_entry.value)),
                    int(float(left_entry.value)),
                    int(float(right_entry.value)),
                ]

            selections = [
                Selection(
                    hours=selected_hours,
                    variables=selected_vars,
                    levels=selected_levels,
                    run=r_cycle,
                    subregion=subregion,
                    size_var=size_var,
                    run_date=r_date,
                )
                for r_date, r_cycle in targets
            ]

            total_expected = sum(model.expected_count(s) for s in selections)
            cancel_event = threading.Event()
            byte_tracker = {"bytes": 0}
            byte_lock = threading.Lock()

            def _add_bytes(n: int):
                with byte_lock:
                    byte_tracker["bytes"] += n

            submit_btn.disable()
            cancel_btn.set_visibility(True)
            cancel_btn.on_click(lambda: (cancel_event.set(), dl_status_lbl.set_text("Cancelling download...")))
            prgrbar = ui.linear_progress(value=0)
            queue, counter_thread = counter(
                prgrbar, total_expected, status_lbl=dl_status_lbl, byte_tracker=byte_tracker, cancel_event=cancel_event
            )
            counter_thread()
            for s in selections:
                s.queue = queue

            from state import preset_store
            do_est = bool(preset_store.get_setting("estimate_download_size", True))
            if not do_est:
                size_label.set_text("Estimated Size: Disabled (Settings)")

            combine_flag = bool(combine_cb.value) if len(selections) > 1 else True
            out_file = await run_nc.io_bound(
                download_multi_runs, model, selections, file, combine_flag, cancel_event, _add_bytes, do_est
            )
            try:
                queue.put_nowait(None)
            except Exception:
                pass
            if cancel_event.is_set():
                ui.notify("Download cancelled.", type="warning")
                dialog.close()
                return
            dialog.clear()
            finished_dialog(dialog, out_file, on_open_in_plotter=on_open_in_plotter)

        with (ui.dialog() as dialog, ui.card().style("padding: 20px; min-width: 380px;")):
            ui.label("Select Forecast Hours Range").style("font-size: 16px; font-weight: bold;")
            if len(targets) > 1:
                run_summary = ", ".join(f"{d} {r}Z" for d, r in targets)
                ui.label(f"Downloading {len(targets)} runs: {run_summary}").style(
                    "font-size: 11px; color: #38bdf8; max-width: 380px;"
                )
            from_hour = ui.select(label="From Hour", options=hours).classes("w-full")
            to_hour = ui.select(label="To Hour", options=hours).classes("w-full")
            combine_cb = ui.checkbox("Combine all runs into 1 GRIB file", value=True)
            combine_cb.set_visibility(len(targets) > 1)
            with ui.row().classes("w-full gap-2 mt-2"):
                submit_btn = ui.button("Submit", on_click=confirm_selection, color="#ef4444")
                cancel_btn = ui.button("Cancel Download", color="#3f3f46")
                cancel_btn.set_visibility(False)
            size_label = ui.label("Estimated Size: ?")
            dl_status_lbl = ui.label("").style("font-size: 11px; color: #38bdf8;")
            size_var = Observable(name="Size", inital_value=0, bus=Bus)
            Bus.subscribe(
                "Size_changed",
                lambda: size_label.set_text(f"Estimated Size: {size_var.value / 1_000_000:.2f} MB"),
            )
        dialog.open()

    with ui.row().style("align-items: center; gap: 8px; flex-wrap: wrap;") as runs_row:
        model_data = model.run_options()
        run_dates = ui.select(label="Run Date", options=list(model_data.keys())).props("dense outlined").style("min-width: 135px;")
        runs = ui.select(label="Cycle", options=[""]).props("dense outlined").style("min-width: 95px;")
        run_dates.on_value_change(lambda: runs.set_options(model_data.get(run_dates.value, [])))

        queued_lbl = ui.label("").style("font-size: 11px; color: #38bdf8;")

        def _refresh_queue_lbl():
            if not queued_runs:
                queued_lbl.set_text("")
            else:
                queued_lbl.set_text(f"Queued ({len(queued_runs)}): " + ", ".join(f"{d}/{r}" for d, r in queued_runs))

        def _add_to_queue():
            d, r = run_dates.value, runs.value
            if not d or not r:
                ui.notify("Pick both a Run Date and Cycle first.", type="warning")
                return
            pair = (str(d), str(r))
            if pair not in queued_runs:
                queued_runs.append(pair)
                _refresh_queue_lbl()
            else:
                ui.notify(f"{d} {r} is already queued.", type="info")

        def _clear_queue():
            queued_runs.clear()
            _refresh_queue_lbl()

        ui.button("+ Add Run", on_click=_add_to_queue, color="#27272a").props("dense size=sm").tooltip(
            "Queue multiple dates/cycles to download together"
        )
        ui.button("Clear Runs", on_click=_clear_queue, color="#27272a").props("dense size=sm")

        generated_elements.append(runs_row)
        download_button._event_listeners.clear()
        download_button.on_click(lambda: Download(run_dates.value, runs.value))
