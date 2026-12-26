"""NWP download execution, forecast-hour selection modal, and post-download interpolation."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import webview
from nicegui import app, run as run_nc, ui

from MetPlot.Downloader.Parsers.ModelAbstract import Selection, WeatherModel
from MetPlot.Interpolation import GribInterpolator
from MetPlot.models import download_urls_to_file
from state import preset_store


class _SizeTracker:
    """Thread-safe holder compatible with Selection.size_var.value assignments."""

    def __init__(self, progress_state: dict[str, Any], lock: threading.Lock) -> None:
        self._state = progress_state
        self._lock = lock
        self._value = 0

    @property
    def value(self) -> int:
        return self._value

    @value.setter
    def value(self, val: int) -> None:
        self._value = int(val or 0)
        with self._lock:
            self._state["est_bytes"] = self._value


class _ProgressQueue:
    """Lightweight thread-safe queue adapter that increments chunk progress without multiprocessing IPC."""

    def __init__(self, progress_state: dict[str, Any], lock: threading.Lock) -> None:
        self._state = progress_state
        self._lock = lock

    def put(self, item: Any) -> None:
        """Record one completed download chunk."""
        if item is None:
            return
        with self._lock:
            self._state["done_chunks"] += 1

    def put_nowait(self, item: Any) -> None:
        """Record one completed download chunk without blocking."""
        self.put(item)


def _run_interpolation(
    src_grib: str,
    dst_nc: str,
    freq: str,
    grouped: bool,
    icon_res: float = 0.125,
) -> str:
    """Interpolate and optionally regrid a downloaded GRIB file into NetCDF."""
    with GribInterpolator(src_grib, freq=freq, icon_res=icon_res) as gi:
        try:
            gi.to_netcdf(dst_nc, grouped=grouped)
        except Exception:
            if not grouped:
                gi.to_netcdf(dst_nc, grouped=True)
            else:
                raise
    return os.path.abspath(dst_nc)


def _record_recent(path_str: str) -> None:
    """Persist a downloaded or processed dataset path into recent files."""
    try:
        from state import preset_store

        preset_store.add_recent_file(path_str)
    except Exception:
        pass


def interpolation_finished_dialog(
    dialog: ui.dialog,
    nc_file: str,
    on_open_in_plotter: Callable[[str], None] | None = None,
) -> None:
    """Display completion options after post-download NetCDF interpolation."""
    abs_nc = os.path.abspath(nc_file)
    _record_recent(abs_nc)

    def open_nc() -> None:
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
                ui.button("Open in Plotter", icon="map", on_click=open_nc, color="#ef4444").props("no-caps")
            panoply_exe = preset_store.get_setting("panoply_path") or os.getenv("PANOPLY_PATH")
            if panoply_exe:
                ui.button(
                    "Open With Panoply",
                    on_click=lambda exe=panoply_exe: (
                        dialog.close(),
                        subprocess.Popen([exe, abs_nc]),
                    ),
                ).props("no-caps")
            ui.button("Close", on_click=dialog.close, color="#3f3f46").props("no-caps")


def finished_dialog(
    dialog: ui.dialog,
    file: str,
    on_open_in_plotter: Callable[[str], None] | None = None,
) -> None:
    """Display post-download actions including Plotter launch and optional NetCDF interpolation."""
    abs_file = os.path.abspath(file)
    _record_recent(abs_file)

    def open_raw() -> None:
        dialog.close()
        if on_open_in_plotter:
            on_open_in_plotter(abs_file)

    with dialog, ui.card().style("padding: 24px; min-width: 460px;"):
        ui.label("Download Complete").style("font-size: 18px; font-weight: 700; color: #4ade80;")
        ui.label(f"Saved to: {abs_file}").style(
            "font-size: 12px; color: #94a3b8; word-break: break-all;"
        )
        ui.label("What would you like to do next?").style("margin-top: 8px;")

        with ui.row().style("gap: 10px; margin-top: 10px; flex-wrap: wrap;"):
            if on_open_in_plotter:
                ui.button("Open in Plotter", icon="map", on_click=open_raw, color="#ef4444").props("no-caps")
            panoply_exe = preset_store.get_setting("panoply_path") or os.getenv("PANOPLY_PATH")
            if panoply_exe:
                ui.button(
                    "Open With Panoply",
                    on_click=lambda exe=panoply_exe: (
                        dialog.close(),
                        subprocess.Popen([exe, abs_file]),
                    ),
                ).props("no-caps")
            ui.button("Close", on_click=dialog.close, color="#3f3f46").props("no-caps")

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

        async def start_interpolation() -> None:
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
        ).props("no-caps").style("margin-top: 8px;")


def download(
    model: WeatherModel,
    sel: Selection,
    filename: str,
    cancel_event: threading.Event | None = None,
    stats_callback: Callable[[int], None] | None = None,
    estimate_size: bool = True,
) -> None:
    """Download a single Selection by streaming directly to disk and finalizing the output file."""
    urls = model.build_urls(sel)
    if estimate_size and sel.size_var is not None:
        sel.size_var.value = model.estimate_size(urls, sel)
    if cancel_event is not None and cancel_event.is_set():
        return
    download_urls_to_file(
        model,
        urls,
        sel,
        filename,
        cancel_event=cancel_event,
        stats_callback=stats_callback,
        strict=False,
    )


def download_multi_runs(
    model: WeatherModel,
    selections: list[Selection],
    filename: str,
    combine_single_file: bool = True,
    cancel_event: threading.Event | None = None,
    stats_callback: Callable[[int], None] | None = None,
    estimate_size: bool = True,
) -> str:
    """Download one or more (run_date, run) selections, streaming directly to disk to keep RAM low."""
    if len(selections) == 1:
        download(
            model,
            selections[0],
            filename,
            cancel_event=cancel_event,
            stats_callback=stats_callback,
            estimate_size=estimate_size,
        )
        return filename

    url_batches = [model.build_urls(s) for s in selections]
    if estimate_size and selections[0].size_var is not None:
        total_est = sum(model.estimate_size(urls, s) for urls, s in zip(url_batches, selections))
        selections[0].size_var.value = total_est

    base_path = Path(filename)
    suffix = base_path.suffix or ".grib"
    stem = base_path.stem
    parent = base_path.parent

    if combine_single_file:
        if os.path.exists(filename):
            os.remove(filename)
        with open(filename, "wb") as combined_out:
            for idx, (sel, urls) in enumerate(zip(selections, url_batches)):
                if cancel_event is not None and cancel_event.is_set():
                    break
                tmp_run_file = str(parent / f".{stem}_run{idx}_{sel.run_date}_{sel.run}.tmp{suffix}")
                try:
                    ok = download_urls_to_file(
                        model,
                        urls,
                        sel,
                        tmp_run_file,
                        cancel_event=cancel_event,
                        stats_callback=stats_callback,
                        strict=False,
                    )
                    if not ok or (cancel_event is not None and cancel_event.is_set()):
                        break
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

    first_out = filename
    for idx, (sel, urls) in enumerate(zip(selections, url_batches)):
        if cancel_event is not None and cancel_event.is_set():
            break
        tag = f"{sel.run_date}_{sel.run}".strip("_") or f"run{idx + 1}"
        run_out = str(parent / f"{stem}_{tag}{suffix}")
        if idx == 0:
            first_out = run_out
        ok = download_urls_to_file(
            model,
            urls,
            sel,
            run_out,
            cancel_event=cancel_event,
            stats_callback=stats_callback,
            strict=False,
        )
        if not ok or (cancel_event is not None and cancel_event.is_set()):
            break
    return first_out


def _hour_to_int(val: Any) -> int:
    """Parse a forecast hour token into an integer."""
    try:
        return int(val)
    except (TypeError, ValueError):
        digits = "".join(ch for ch in str(val) if ch.isdigit())
        return int(digits) if digits else 0


def _pick_default_to_hour(hours: list[Any], target: int = 48) -> Any:
    """Pick the forecast hour closest to target (default 48h) without exceeding it when possible."""
    if not hours:
        return None
    le_target = [h for h in hours if _hour_to_int(h) <= target]
    if le_target:
        return le_target[-1]
    return hours[-1]


async def open_download_modal(
    model: WeatherModel,
    model_name: str,
    targets: list[tuple[str, str]],
    selected_vars: list[str],
    selected_levels: list[str],
    subregion: list[int] | None,
    on_open_in_plotter: Callable[[str], None] | None = None,
) -> None:
    """Fetch forecast hours asynchronously and open the Forecast Hours & Download modal."""
    if not targets:
        ui.notify("Select a Run Date & Cycle (or queue runs) first.", type="warning")
        return
    if not selected_vars:
        ui.notify("Select at least one variable before downloading.", type="warning")
        return

    first_date, first_run = targets[0]
    try:
        hours = list(await run_nc.io_bound(model.forecast_hours, first_date, first_run))
    except Exception as exc:
        ui.notify(f"Failed to fetch forecast hours for {model_name}: {exc}", type="negative")
        return

    if not hours:
        ui.notify(f"No forecast hours available for {model_name} ({first_date} {first_run}).", type="warning")
        return

    member_presets = model.member_options()
    default_ext = getattr(model, "default_file_extension", ".grib2")
    file_types = (
        ("NetCDF File (*.nc)", "All files (*.*)")
        if default_ext == ".nc"
        else ("GRIB2 File (*.grib2;*.grib)", "All files (*.*)")
    )

    default_from = hours[0]
    default_to = _pick_default_to_hour(hours, target=48)
    slug = "".join(ch if ch.isalnum() else "_" for ch in model_name.lower()).strip("_")
    default_filename = f"{slug}_{first_date}_{first_run}Z{default_ext}"

    def _filtered_hours(f_val: Any, t_val: Any, stride: int) -> list[Any]:
        if f_val is None or t_val is None:
            return []
        lo = _hour_to_int(f_val)
        hi = _hour_to_int(t_val)
        if hi < lo:
            return []
        in_range = [h for h in hours if lo <= _hour_to_int(h) <= hi]
        if stride <= 1:
            return in_range
        stepped = [h for h in in_range if (_hour_to_int(h) - lo) % stride == 0]
        return stepped or in_range

    with ui.dialog() as dialog, ui.card().style("padding: 20px; width: 460px; max-width: 95vw; gap: 10px;"):
        ui.label(f"Download {model_name}").style("font-size: 17px; font-weight: 700; color: #f8fafc;")
        run_summary = ", ".join(f"{d} {r}Z" for d, r in targets)
        region_txt = (
            f"Lat {subregion[1]}..{subregion[0]}°, Lon {subregion[2]}..{subregion[3]}°"
            if subregion
            else "Full Global Domain"
        )
        ui.label(
            f"{len(targets)} run(s): {run_summary}  •  {len(selected_vars)} vars × {len(selected_levels)} levels  •  {region_txt}"
        ).style("font-size: 11px; color: #94a3b8;")

        ui.label("QUICK FORECAST RANGE").style("font-size: 10px; font-weight: 700; color: #94a3b8; margin-top: 2px;")
        with ui.row().classes("w-full gap-1 flex-wrap"):
            def _apply_preset(max_h: int | None) -> None:
                from_hour.set_value(hours[0])
                to_hour.set_value(hours[-1] if max_h is None else _pick_default_to_hour(hours, target=max_h))
                _update_step_summary()

            for lbl, cap in (("0–24h", 24), ("0–48h", 48), ("0–72h", 72), ("0–120h", 120), ("All", None)):
                ui.button(
                    lbl,
                    on_click=lambda c=cap: _apply_preset(c),
                    color="#27272a",
                ).props("dense no-caps size=xs outline").style("color: #cbd5e1; border-color: #3f3f46;")

        with ui.row().classes("w-full gap-2"):
            from_hour = ui.select(label="From Hour", options=hours, value=default_from).props("dense outlined").classes("flex-1")
            to_hour = ui.select(label="To Hour", options=hours, value=default_to).props("dense outlined").classes("flex-1")
            stride_sel = ui.select(
                label="Stride",
                options={1: "All steps", 3: "Every 3h", 6: "Every 6h", 12: "Every 12h"},
                value=1,
            ).props("dense outlined").style("width: 115px;")

        step_count_lbl = ui.label("").style("font-size: 12px; font-weight: 600; color: #38bdf8;")

        def _update_step_summary(_=None) -> None:
            chosen = _filtered_hours(from_hour.value, to_hour.value, int(stride_sel.value or 1))
            if not chosen:
                step_count_lbl.set_text("Invalid range: 'To Hour' must be >= 'From Hour'.")
                step_count_lbl.style("font-size: 12px; font-weight: 600; color: #f87171;")
            else:
                step_count_lbl.set_text(
                    f"Selected: {len(chosen)} forecast step(s) ({chosen[0]}h → {chosen[-1]}h)"
                )
                step_count_lbl.style("font-size: 12px; font-weight: 600; color: #38bdf8;")

        from_hour.on_value_change(_update_step_summary)
        to_hour.on_value_change(_update_step_summary)
        stride_sel.on_value_change(_update_step_summary)
        _update_step_summary()

        member_sel = None
        if member_presets:
            preset_labels = list(member_presets.keys())
            member_sel = ui.select(
                label="Ensemble Members",
                options=preset_labels,
                value=preset_labels[0],
            ).props("dense outlined").classes("w-full")

        combine_cb = ui.checkbox("Combine all runs into 1 GRIB file", value=True)
        combine_cb.set_visibility(len(targets) > 1 and default_ext != ".nc")

        size_label = ui.label("Estimated Size: Ready").style("font-size: 12px; color: #cbd5e1;")
        dl_status_lbl = ui.label("").style("font-size: 11px; color: #38bdf8;")
        prgrbar = ui.linear_progress(value=0, show_value=False).props("color=red-5 rounded")
        prgrbar.set_visibility(False)

        async def confirm_selection() -> None:
            selected_hours = _filtered_hours(from_hour.value, to_hour.value, int(stride_sel.value or 1))
            if not selected_hours:
                ui.notify('Invalid range! "To" hour must be >= "From" hour.', type="negative")
                return

            file = await app.native.main_window.create_file_dialog(
                dialog_type=webview.SAVE_DIALOG,
                save_filename=default_filename,
                file_types=file_types,
            )
            if isinstance(file, (tuple, list)):
                file = file[0] if file else None
            if not file:
                return
            if default_ext == ".nc" and not file.lower().endswith(".nc"):
                file += ".nc"

            selected_members = (
                member_presets.get(member_sel.value)
                if (member_presets and member_sel is not None)
                else None
            )

            progress_lock = threading.Lock()
            progress_state: dict[str, Any] = {
                "done_chunks": 0,
                "total_chunks": 1,
                "bytes": 0,
                "est_bytes": None,
            }
            size_var = _SizeTracker(progress_state, progress_lock)
            prog_queue = _ProgressQueue(progress_state, progress_lock)
            cancel_event = threading.Event()

            selections = [
                Selection(
                    hours=selected_hours,
                    variables=list(selected_vars),
                    levels=list(selected_levels),
                    run=r_cycle,
                    subregion=subregion,
                    size_var=size_var,
                    run_date=r_date,
                    members=selected_members,
                    queue=prog_queue,
                )
                for r_date, r_cycle in targets
            ]

            total_expected = max(1, sum(model.expected_count(s) for s in selections))
            progress_state["total_chunks"] = total_expected
            t_start = time.perf_counter()

            def _add_bytes(n: int) -> None:
                with progress_lock:
                    progress_state["bytes"] += int(n)

            def _poll_progress() -> None:
                with progress_lock:
                    done = progress_state["done_chunks"]
                    total = progress_state["total_chunks"]
                    nbytes = progress_state["bytes"]
                    est = progress_state["est_bytes"]
                if est is not None and est > 0:
                    size_label.set_text(f"Estimated Size: {est / 1_000_000:.2f} MB")
                frac = min(1.0, done / max(1, total))
                prgrbar.set_value(frac)
                if cancel_event.is_set():
                    dl_status_lbl.set_text("Cancelling download...")
                else:
                    elapsed = max(0.05, time.perf_counter() - t_start)
                    mb = nbytes / 1_000_000.0
                    speed = mb / elapsed
                    eta_s = (elapsed / frac - elapsed) if 0.02 < frac < 0.99 else 0.0
                    eta_str = f" • ETA {int(eta_s)}s" if 0.02 < frac < 0.99 else ""
                    dl_status_lbl.set_text(f"{done}/{total} chunks • {mb:.1f} MB ({speed:.2f} MB/s){eta_str}")

            from state import preset_store

            do_est = bool(preset_store.get_setting("estimate_download_size", True))
            if not do_est:
                size_label.set_text("Estimated Size: Disabled (Settings)")
            else:
                size_label.set_text("Estimating download size...")

            submit_btn.disable()
            close_btn.disable()
            cancel_btn.set_visibility(True)
            prgrbar.set_visibility(True)
            prgrbar.set_value(0)
            dl_status_lbl.set_text("Starting download...")

            def _trigger_cancel() -> None:
                cancel_event.set()
                dl_status_lbl.set_text("Cancelling download...")

            cancel_btn.on_click(_trigger_cancel)
            poll_timer = ui.timer(0.15, _poll_progress)

            combine_flag = bool(combine_cb.value) if len(selections) > 1 else True
            try:
                out_file = await run_nc.io_bound(
                    download_multi_runs,
                    model,
                    selections,
                    file,
                    combine_flag,
                    cancel_event,
                    _add_bytes,
                    do_est,
                )
            except Exception as exc:
                dl_status_lbl.set_text(f"Download failed: {exc}")
                ui.notify(f"Download failed: {exc}", type="negative")
                submit_btn.enable()
                close_btn.enable()
                cancel_btn.set_visibility(False)
                return
            finally:
                poll_timer.deactivate()

            _poll_progress()
            if cancel_event.is_set():
                ui.notify("Download cancelled.", type="warning")
                dialog.close()
                return

            dialog.clear()
            finished_dialog(dialog, out_file, on_open_in_plotter=on_open_in_plotter)

        with ui.row().classes("w-full justify-between items-center mt-2"):
            close_btn = ui.button("Cancel", on_click=dialog.close, color="#3f3f46").props("dense no-caps")
            with ui.row().classes("gap-2"):
                cancel_btn = ui.button("Abort Download", icon="stop", color="#7f1d1d").props("dense no-caps")
                cancel_btn.set_visibility(False)
                submit_btn = ui.button(
                    "Choose Save Path & Download",
                    icon="download",
                    on_click=confirm_selection,
                    color="#ef4444",
                ).props("dense no-caps")

    dialog.open()
