"""Download page (/download) — async model catalogs, region picker, Unified IDs, and sticky summary."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from nicegui import run as run_nc, ui

from components.coords import initialize_coords, render_region_presets
from components.navbar import global_navbar
from MetPlot.Downloader.misc import file_read
from MetPlot.Downloader.Parsers.ecmwf import ECMWFUSE
from MetPlot.Downloader.Parsers.GEM import GEMUSE
from MetPlot.Downloader.Parsers.icon import ICONUSE
from MetPlot.Downloader.Parsers.ModelAbstract import WeatherModel
from MetPlot.Downloader.Parsers.NomadsUtils import GEFSUSE, GFSUSE
from MetPlot.Downloader.Parsers.ukmo import UKMOUSE
from MetPlot.Variables import catalog_path
from modeldownloads import open_download_modal
from pages.satellite_panel import build_satellite_download_panel
from state import CoordsHTML, download_app_state, nomads_content, open_in_plotter, preset_store, state


MODEL_CATALOG_FILES: dict[str, tuple[str, str]] = {
    "GFS": (catalog_path("GFS", "MERGED_PARAMS.json"), catalog_path("GFS", "VERTICAL_LEVELS.txt")),
    "GEFS 0.50°": (catalog_path("GEFS/0P50", "MERGED_PARAMS.json"), catalog_path("GEFS/0P50", "VERTICAL_LEVELS.txt")),
    "GEFS 0.25°": (catalog_path("GEFS/0P25", "MERGED_PARAMS.json"), catalog_path("GEFS/0P25", "VERTICAL_LEVELS.txt")),
    "GEM": (catalog_path("CMC/GEM", "MERGED_PARAMS.json"), catalog_path("CMC/GEM", "VERTICAL_LEVELS.txt")),
    "ICON": (catalog_path("ICON", "MERGED_PARAMS.json"), catalog_path("ICON", "VERTICAL_LEVELS.txt")),
    "GEPS": (catalog_path("CMC/GEPS", "MERGED_PARAMS.json"), catalog_path("CMC/GEPS", "VERTICAL_LEVELS.txt")),
    "ECMWF IFS 0.1°": (catalog_path("ECMWF/IFS", "MERGED_PARAMS.json"), catalog_path("ECMWF/IFS", "VERTICAL_LEVELS.txt")),
    "ECMWF IFS 0.25°": (catalog_path("ECMWF/IFS", "MERGED_PARAMS.json"), catalog_path("ECMWF/IFS", "VERTICAL_LEVELS.txt")),
    "ECMWF AIFS 0.25°": (catalog_path("ECMWF/AIFS", "MERGED_PARAMS.json"), catalog_path("ECMWF/AIFS", "VERTICAL_LEVELS.txt")),
    "ECMWF IFS ENS 0.1°": (catalog_path("ECMWF/IFS_ENS", "MERGED_PARAMS.json"), catalog_path("ECMWF/IFS_ENS", "VERTICAL_LEVELS.txt")),
    "ECMWF IFS ENS 0.25°": (catalog_path("ECMWF/IFS_ENS", "MERGED_PARAMS.json"), catalog_path("ECMWF/IFS_ENS", "VERTICAL_LEVELS.txt")),
    "ECMWF AIFS ENS 0.25°": (catalog_path("ECMWF/AIFS_ENS", "MERGED_PARAMS.json"), catalog_path("ECMWF/AIFS_ENS", "VERTICAL_LEVELS.txt")),
    "UKMO Global 10km": (catalog_path("UKMO/GLOBAL", "MERGED_PARAMS.json"), catalog_path("UKMO/GLOBAL", "VERTICAL_LEVELS.txt")),
}
_model_catalog_cache: dict[str, tuple[dict[str, str], dict[str, str]]] = {}


def build_model_parser(model_name: str) -> WeatherModel:
    """Instantiate the WeatherModel parser corresponding to a UI model catalog name."""
    factories: dict[str, Any] = {
        "GFS": lambda: GFSUSE(nomads_content),
        "GEM": lambda: GEMUSE("GEM"),
        "GEPS": lambda: GEMUSE("GEPS"),
        "ICON": lambda: ICONUSE(file_read(catalog_path("ICON", "MERGED_PARAMS.json"))),
        "ECMWF IFS 0.1°": lambda: ECMWFUSE("IFS_0P1"),
        "ECMWF IFS 0.25°": lambda: ECMWFUSE("IFS_0P25"),
        "ECMWF AIFS 0.25°": lambda: ECMWFUSE("AIFS_0P25"),
        "ECMWF IFS ENS 0.1°": lambda: ECMWFUSE("IFS_ENS_0P1"),
        "ECMWF IFS ENS 0.25°": lambda: ECMWFUSE("IFS_ENS_0P25"),
        "ECMWF AIFS ENS 0.25°": lambda: ECMWFUSE("AIFS_ENS_0P25"),
        "GEFS 0.50°": lambda: GEFSUSE("0P50"),
        "GEFS 0.25°": lambda: GEFSUSE("0P25"),
        "UKMO Global 10km": lambda: UKMOUSE(),
    }
    if model_name not in factories:
        raise KeyError(f"Unsupported weather model: {model_name}")
    return factories[model_name]()


def _fetch_model_and_runs(model_name: str) -> tuple[WeatherModel, dict[str, list[str]]]:
    """Construct a model parser and fetch its available run dates/cycles off the event loop."""
    parser = build_model_parser(model_name)
    raw = parser.run_options() or {}
    normalized: dict[str, list[str]] = {}
    for date_key in sorted(raw.keys(), reverse=True):
        cycles = [str(c) for c in (raw[date_key] or [])]
        cycles.sort(key=lambda c: int("".join(ch for ch in c if ch.isdigit()) or "0"), reverse=True)
        normalized[str(date_key)] = cycles
    return parser, normalized


def get_model_catalog_options(model: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return (var_options, level_options) loaded from the model's catalog files."""
    if model in _model_catalog_cache:
        return _model_catalog_cache[model]
    vfile, lfile = MODEL_CATALOG_FILES[model]
    variables = file_read(vfile) or {}
    level_lines = file_read(lfile) or []
    var_opts = {
        k: f"{k} — {v.get('name', k)}" if isinstance(v, dict) and v.get("name") else str(k)
        for k, v in variables.items()
    }
    lvl_opts: dict[str, str] = {}
    for line in level_lines:
        orig = line.strip()
        if not orig:
            continue
        fmt = orig.replace("lev_", "").replace("_mb", "mb")
        lvl_opts[orig] = f"{fmt} ({orig})" if fmt != orig else orig
    _model_catalog_cache[model] = (var_opts, lvl_opts)
    return var_opts, lvl_opts


def _chip_style(selected: bool) -> str:
    """Return consistent dark card styling for selectable variable and level chips."""
    if selected:
        return (
            "padding: 6px 9px; border-radius: 7px; background: rgba(239, 68, 68, 0.14); "
            "border: 1px solid rgba(239, 68, 68, 0.55); transition: border-color 0.15s ease;"
        )
    return (
        "padding: 6px 9px; border-radius: 7px; background: #1f1f23; "
        "border: 1px solid #27272a; transition: border-color 0.15s ease;"
    )


@ui.page("/download")
def downloader_page() -> None:
    """Render the redesigned NWP Download page with embedded region picker and sticky summary bar."""
    global_navbar("/download")
    state.temp_elements.clear()
    state.inputs.clear()

    all_model_names = list(MODEL_CATALOG_FILES.keys())
    dl_state = SimpleNamespace(
        model=download_app_state.model if download_app_state.model in MODEL_CATALOG_FILES else None,
        parser=None,
        run_options={},
        queued_runs=[],
        load_seq=0,
        var_controls={},
        lvl_controls={},
        selected_vars=set(download_app_state.selected_vars),
        selected_levels=set(download_app_state.selected_levels),
        coord_inputs={},
        syncing=False,
    )

    def _save_dl_coords() -> None:
        for side in ("top", "bottom", "left", "right"):
            inp = dl_state.coord_inputs.get(side)
            if inp is not None:
                download_app_state.coords[side] = inp.value

    def _get_subregion() -> list[int] | None:
        vals = [str(dl_state.coord_inputs.get(k).value or "").strip() for k in ("top", "bottom", "left", "right")]
        if all(vals):
            try:
                return [int(float(v)) for v in vals]
            except ValueError:
                return None
        return None

    def _uid_options() -> dict[str, str]:
        return {uid: f"{uid} — {info.get('label', uid)}" for uid, info in preset_store.unified_ids.items()}

    def _bundle_options() -> list[str]:
        return list(preset_store.download_bundles.keys())

    def _update_summary_bar() -> None:
        model_lbl = dl_state.model or "No model selected"
        if dl_state.queued_runs:
            run_txt = f"{len(dl_state.queued_runs)} runs queued"
        elif run_date_sel.value and cycle_sel.value:
            run_txt = f"{run_date_sel.value} {cycle_sel.value}Z"
        elif dl_state.model:
            run_txt = "No run selected"
        else:
            run_txt = "—"

        n_vars = len(dl_state.selected_vars)
        n_lvls = len(dl_state.selected_levels)
        sub = _get_subregion()
        reg_txt = f"Lat {sub[1]}..{sub[0]}°, Lon {sub[2]}..{sub[3]}°" if sub else "Global (Full)"

        sum_model_lbl.set_text(f"{model_lbl}  •  {run_txt}")
        sum_params_lbl.set_text(f"{n_vars} var(s) × {n_lvls} level(s)")
        sum_params_lbl.style(
            "font-size: 12px; font-weight: 700; color: " + ("#4ade80;" if n_vars > 0 else "#f59e0b;")
        )
        sum_region_lbl.set_text(f"Region: {reg_txt}")

    def _render_run_queue() -> None:
        queue_row.clear()
        with queue_row:
            if not dl_state.queued_runs:
                return
            ui.label("Queued:").style("font-size: 11px; font-weight: 700; color: #38bdf8;")
            for idx, (rdate, rcyc) in enumerate(dl_state.queued_runs):
                with ui.row().style(
                    "align-items: center; gap: 4px; padding: 2px 8px; border-radius: 999px; "
                    "background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.4);"
                ):
                    ui.label(f"{rdate} {rcyc}Z").style("font-size: 11px; color: #bae6fd;")

                    def _rem(i: int = idx) -> None:
                        dl_state.queued_runs.pop(i)
                        _render_run_queue()
                        _update_summary_bar()

                    ui.button(icon="close", on_click=_rem).props("flat round dense size=xs color=light-blue-3")
        _update_summary_bar()

    def _rebuild_var_level_cards(model_name: str) -> None:
        vars_card_body.clear()
        lvls_card_body.clear()
        dl_state.var_controls.clear()
        dl_state.lvl_controls.clear()

        if not model_name or model_name not in MODEL_CATALOG_FILES:
            with vars_card_body:
                ui.label("Select a weather model above to browse its variables.").style("font-size: 12px; color: #71717a;")
            with lvls_card_body:
                ui.label("Select a weather model above to browse vertical levels.").style("font-size: 12px; color: #71717a;")
            _update_summary_bar()
            return

        vfile, lfile = MODEL_CATALOG_FILES[model_name]
        variables = file_read(vfile) or {}
        raw_levels = file_read(lfile) or []
        level_data = [
            (line.strip(), line.strip().replace("lev_", "").replace("_mb", "mb"))
            for line in raw_levels
            if line.strip()
        ]

        valid_var_keys = set(variables.keys())
        valid_lvl_keys = {orig for orig, _ in level_data}
        dl_state.selected_vars = dl_state.selected_vars & valid_var_keys
        dl_state.selected_levels = dl_state.selected_levels & valid_lvl_keys
        download_app_state.selected_vars = sorted(dl_state.selected_vars)
        download_app_state.selected_levels = sorted(dl_state.selected_levels)

        with vars_card_body:
            with ui.row().classes("w-full items-center gap-2 flex-wrap mb-2"):
                var_search = ui.input(
                    placeholder="Search variables by code or description (e.g. TMP, geopo, wind)...",
                ).props("dense outlined clearable").style("min-width: 240px; flex: 1;")
                with var_search.add_slot("prepend"):
                    ui.icon("search").props("size=xs color=grey-5")
                var_sel_only = ui.switch("Selected Only", value=False).props("dense color=red-5")
                var_sel_vis_btn = ui.button("Select Visible", color="#27272a").props("dense no-caps size=sm")
                var_clear_btn = ui.button("Clear All", color="#27272a").props("dense no-caps size=sm")
                var_count_lbl = ui.label("").style("font-size: 11px; color: #94a3b8; font-variant-numeric: tabular-nums;")

            def _apply_var_filter(_=None) -> None:
                toks = (var_search.value or "").strip().lower().split()
                only_sel = bool(var_sel_only.value)
                shown = 0
                for key, (card_el, cb_el, hay) in dl_state.var_controls.items():
                    matches_q = (not toks) or all(tok in hay for tok in toks)
                    matches_sel = (not only_sel) or bool(cb_el.value)
                    vis = matches_q and matches_sel
                    card_el.set_visibility(vis)
                    if vis:
                        shown += 1
                var_count_lbl.set_text(
                    f"Selected: {len(dl_state.selected_vars)}  •  Showing {shown} / {len(dl_state.var_controls)}"
                )

            def _on_var_toggle(vk: str, checked: bool, card_el: ui.element) -> None:
                if checked:
                    dl_state.selected_vars.add(vk)
                else:
                    dl_state.selected_vars.discard(vk)
                download_app_state.selected_vars = sorted(dl_state.selected_vars)
                card_el.style(replace=_chip_style(checked))
                if not dl_state.syncing:
                    _apply_var_filter()
                    _update_summary_bar()

            def _select_visible_vars() -> None:
                dl_state.syncing = True
                try:
                    for key, (card_el, cb_el, _) in dl_state.var_controls.items():
                        if card_el.visible and not cb_el.value:
                            cb_el.set_value(True)
                            dl_state.selected_vars.add(key)
                            card_el.style(replace=_chip_style(True))
                    download_app_state.selected_vars = sorted(dl_state.selected_vars)
                finally:
                    dl_state.syncing = False
                _apply_var_filter()
                _update_summary_bar()

            def _clear_all_vars() -> None:
                dl_state.syncing = True
                try:
                    for key, (card_el, cb_el, _) in dl_state.var_controls.items():
                        if cb_el.value:
                            cb_el.set_value(False)
                            card_el.style(replace=_chip_style(False))
                    dl_state.selected_vars.clear()
                    download_app_state.selected_vars = []
                finally:
                    dl_state.syncing = False
                _apply_var_filter()
                _update_summary_bar()

            var_search.on_value_change(_apply_var_filter)
            var_sel_only.on_value_change(_apply_var_filter)
            var_sel_vis_btn.on_click(_select_visible_vars)
            var_clear_btn.on_click(_clear_all_vars)

            with ui.row().classes("w-full flex-wrap").style("gap: 6px; max-height: 360px; overflow-y: auto; padding-right: 4px;"):
                for key, info in variables.items():
                    v_name = info.get("name", "") if isinstance(info, dict) else ""
                    v_lvls = info.get("levels", []) if isinstance(info, dict) else []
                    levels_str = ", ".join(str(x) for x in v_lvls)
                    is_checked = key in dl_state.selected_vars
                    with ui.column().style(
                        _chip_style(is_checked) + " min-width: 155px; max-width: 225px; flex: 1 1 170px; gap: 1px;"
                    ).tooltip(f"Code: {key}\nName: {v_name or key}\nLevels: {levels_str or 'N/A'}") as v_card:
                        cb = ui.checkbox(
                            text=key,
                            value=is_checked,
                            on_change=lambda e, vk=key, cel=v_card: _on_var_toggle(vk, bool(e.value), cel),
                        ).props("dense color=red-5").style("font-weight: 700; font-size: 12px;")
                        if v_name and v_name != key:
                            ui.label(v_name).style(
                                "font-size: 10px; color: #94a3b8; padding-left: 26px; "
                                "white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%;"
                            )
                    hay = f"{key} {v_name} {levels_str}".lower()
                    dl_state.var_controls[key] = (v_card, cb, hay)

            _apply_var_filter()

        with lvls_card_body:
            if not level_data:
                ui.label("This model catalog does not require separate vertical level selection.").style(
                    "font-size: 12px; color: #94a3b8;"
                )
            else:
                with ui.row().classes("w-full items-center gap-2 flex-wrap mb-2"):
                    lvl_search = ui.input(
                        placeholder="Search levels (e.g. 500, 850, surface, 2_m)...",
                    ).props("dense outlined clearable").style("min-width: 220px; flex: 1;")
                    with lvl_search.add_slot("prepend"):
                        ui.icon("search").props("size=xs color=grey-5")
                    lvl_sel_only = ui.switch("Selected Only", value=False).props("dense color=red-5")
                    lvl_sel_vis_btn = ui.button("Select Visible", color="#27272a").props("dense no-caps size=sm")
                    lvl_clear_btn = ui.button("Clear All", color="#27272a").props("dense no-caps size=sm")
                    lvl_count_lbl = ui.label("").style("font-size: 11px; color: #94a3b8; font-variant-numeric: tabular-nums;")

                def _apply_lvl_filter(_=None) -> None:
                    toks = (lvl_search.value or "").strip().lower().split()
                    only_sel = bool(lvl_sel_only.value)
                    shown = 0
                    for orig, (chip_el, cb_el, hay) in dl_state.lvl_controls.items():
                        matches_q = (not toks) or all(tok in hay for tok in toks)
                        matches_sel = (not only_sel) or bool(cb_el.value)
                        vis = matches_q and matches_sel
                        chip_el.set_visibility(vis)
                        if vis:
                            shown += 1
                    lvl_count_lbl.set_text(
                        f"Selected: {len(dl_state.selected_levels)}  •  Showing {shown} / {len(dl_state.lvl_controls)}"
                    )

                def _on_lvl_toggle(orig_lvl: str, checked: bool, chip_el: ui.element) -> None:
                    if checked:
                        dl_state.selected_levels.add(orig_lvl)
                    else:
                        dl_state.selected_levels.discard(orig_lvl)
                    download_app_state.selected_levels = sorted(dl_state.selected_levels)
                    chip_el.style(replace=_chip_style(checked))
                    if not dl_state.syncing:
                        _apply_lvl_filter()
                        _update_summary_bar()

                def _select_visible_lvls() -> None:
                    dl_state.syncing = True
                    try:
                        for orig, (chip_el, cb_el, _) in dl_state.lvl_controls.items():
                            if chip_el.visible and not cb_el.value:
                                cb_el.set_value(True)
                                dl_state.selected_levels.add(orig)
                                chip_el.style(replace=_chip_style(True))
                        download_app_state.selected_levels = sorted(dl_state.selected_levels)
                    finally:
                        dl_state.syncing = False
                    _apply_lvl_filter()
                    _update_summary_bar()

                def _clear_all_lvls() -> None:
                    dl_state.syncing = True
                    try:
                        for orig, (chip_el, cb_el, _) in dl_state.lvl_controls.items():
                            if cb_el.value:
                                cb_el.set_value(False)
                                chip_el.style(replace=_chip_style(False))
                        dl_state.selected_levels.clear()
                        download_app_state.selected_levels = []
                    finally:
                        dl_state.syncing = False
                    _apply_lvl_filter()
                    _update_summary_bar()

                lvl_search.on_value_change(_apply_lvl_filter)
                lvl_sel_only.on_value_change(_apply_lvl_filter)
                lvl_sel_vis_btn.on_click(_select_visible_lvls)
                lvl_clear_btn.on_click(_clear_all_lvls)

                with ui.row().classes("w-full flex-wrap").style("gap: 6px; max-height: 240px; overflow-y: auto; padding-right: 4px;"):
                    for original, formatted in level_data:
                        is_checked = original in dl_state.selected_levels
                        with ui.row().style(_chip_style(is_checked) + " align-items: center;") as l_chip:
                            cb = ui.checkbox(
                                text=formatted,
                                value=is_checked,
                                on_change=lambda e, lo=original, cel=l_chip: _on_lvl_toggle(lo, bool(e.value), cel),
                            ).props("dense color=red-5").style("font-size: 12px;")
                        hay = f"{formatted} {original}".lower()
                        dl_state.lvl_controls[original] = (l_chip, cb, hay)

                _apply_lvl_filter()

        _update_summary_bar()

    async def _load_model_async(model_name: str, preserve_selection: bool = False) -> None:
        dl_state.load_seq += 1
        req_id = dl_state.load_seq
        dl_state.model = model_name
        download_app_state.model = model_name
        dl_state.parser = None
        dl_state.run_options = {}
        dl_state.queued_runs.clear()
        _render_run_queue()

        if not preserve_selection:
            dl_state.selected_vars.clear()
            dl_state.selected_levels.clear()
            download_app_state.selected_vars = []
            download_app_state.selected_levels = []

        _rebuild_var_level_cards(model_name)

        if not model_name or model_name not in MODEL_CATALOG_FILES:
            run_date_sel.set_options([])
            run_date_sel.set_value(None)
            cycle_sel.set_options([])
            cycle_sel.set_value(None)
            runs_loading_row.set_visibility(False)
            _update_summary_bar()
            return

        runs_loading_lbl.set_text(f"Fetching available runs for {model_name}...")
        runs_loading_row.set_visibility(True)
        run_date_sel.set_options([])
        run_date_sel.set_value(None)
        cycle_sel.set_options([])
        cycle_sel.set_value(None)
        _update_summary_bar()

        try:
            parser, runs_map = await run_nc.io_bound(_fetch_model_and_runs, model_name)
        except Exception as exc:
            if req_id != dl_state.load_seq:
                return
            runs_loading_row.set_visibility(False)
            ui.notify(f"Failed to load runs for {model_name}: {exc}", type="negative")
            _update_summary_bar()
            return

        if req_id != dl_state.load_seq:
            return

        dl_state.parser = parser
        dl_state.run_options = runs_map
        runs_loading_row.set_visibility(False)

        dates = list(runs_map.keys())
        run_date_sel.set_options(dates)
        if dates:
            newest_date = dates[0]
            run_date_sel.set_value(newest_date)
            cycles = runs_map.get(newest_date, [])
            cycle_sel.set_options(cycles)
            cycle_sel.set_value(cycles[0] if cycles else None)
        else:
            run_date_sel.set_value(None)
            cycle_sel.set_options([])
            cycle_sel.set_value(None)
            ui.notify(f"No live runs returned for {model_name}.", type="warning")

        _update_summary_bar()

    def _on_run_date_change(e) -> None:
        d = e.value
        cycles = dl_state.run_options.get(d, []) if d else []
        cycle_sel.set_options(cycles)
        cycle_sel.set_value(cycles[0] if cycles else None)
        _update_summary_bar()

    def _add_run_to_queue() -> None:
        d, r = run_date_sel.value, cycle_sel.value
        if not d or not r:
            ui.notify("Select both a Run Date and Cycle first.", type="warning")
            return
        pair = (str(d), str(r))
        if pair not in dl_state.queued_runs:
            dl_state.queued_runs.append(pair)
            _render_run_queue()
        else:
            ui.notify(f"{d} {r}Z is already queued.", type="info")

    def _clear_run_queue() -> None:
        dl_state.queued_runs.clear()
        _render_run_queue()

    async def _trigger_download() -> None:
        if not dl_state.model or dl_state.parser is None:
            ui.notify("Select a weather model and wait for runs to load first.", type="warning")
            return
        targets = (
            list(dl_state.queued_runs)
            if dl_state.queued_runs
            else ([(str(run_date_sel.value), str(cycle_sel.value))] if (run_date_sel.value and cycle_sel.value) else [])
        )
        if not targets:
            ui.notify("Select a Run Date & Cycle (or queue runs) first.", type="warning")
            return
        if not dl_state.selected_vars:
            ui.notify("Select at least one variable before downloading.", type="warning")
            return

        sticky_dl_btn.disable()
        sticky_dl_btn.props("loading")
        try:
            await open_download_modal(
                model=dl_state.parser,
                model_name=dl_state.model,
                targets=targets,
                selected_vars=sorted(dl_state.selected_vars),
                selected_levels=sorted(dl_state.selected_levels),
                subregion=_get_subregion(),
                on_open_in_plotter=open_in_plotter,
            )
        finally:
            sticky_dl_btn.props(remove="loading")
            sticky_dl_btn.enable()

    def _apply_unified_ids(clear_existing: bool = False) -> None:
        if not dl_state.model:
            ui.notify("Select a weather model first.", type="warning")
            return
        selected_uids = list(uid_multi_sel.value or [])
        if not selected_uids:
            ui.notify("Select one or more Unified IDs or a Bundle first.", type="warning")
            return

        target_vars: set[str] = set()
        target_levels: set[str] = set()
        missing: list[str] = []

        for uid in selected_uids:
            info = preset_store.unified_ids.get(uid, {})
            mapping = (info.get("models") or {}).get(dl_state.model)
            if not mapping or not mapping.get("variable"):
                missing.append(uid)
                continue
            target_vars.add(mapping["variable"].strip().lower())
            if mapping.get("level"):
                target_levels.add(str(mapping["level"]).strip().lower())
            for lv in (mapping.get("levels") or []):
                if lv:
                    target_levels.add(str(lv).strip().lower())

        dl_state.syncing = True
        matched_vars = 0
        matched_lvls = 0
        try:
            if clear_existing:
                dl_state.selected_vars.clear()
                dl_state.selected_levels.clear()
            for key, (card_el, cb_el, _) in dl_state.var_controls.items():
                if clear_existing and cb_el.value:
                    cb_el.set_value(False)
                    card_el.style(replace=_chip_style(False))
                if key.strip().lower() in target_vars:
                    cb_el.set_value(True)
                    dl_state.selected_vars.add(key)
                    card_el.style(replace=_chip_style(True))
                    matched_vars += 1
            for orig, (chip_el, cb_el, _) in dl_state.lvl_controls.items():
                if clear_existing and cb_el.value:
                    cb_el.set_value(False)
                    chip_el.style(replace=_chip_style(False))
                fmt_low = (cb_el.text or "").strip().lower()
                if orig.strip().lower() in target_levels or fmt_low in target_levels:
                    cb_el.set_value(True)
                    dl_state.selected_levels.add(orig)
                    chip_el.style(replace=_chip_style(True))
                    matched_lvls += 1
            download_app_state.selected_vars = sorted(dl_state.selected_vars)
            download_app_state.selected_levels = sorted(dl_state.selected_levels)
        finally:
            dl_state.syncing = False

        _update_summary_bar()
        msg = f"Applied to {dl_state.model}: checked {matched_vars} variable(s)"
        if target_levels:
            msg += f" and {matched_lvls} level(s)"
        if missing:
            msg += f". No mapping for: {', '.join(missing)}"
        ui.notify(msg, type="positive" if matched_vars > 0 and not missing else "warning")

    def _open_manage_unified_dialog() -> None:
        model_extras: dict[str, dict[str, Any]] = {m: {} for m in all_model_names}

        with ui.dialog() as mdlg, ui.card().style(
            "padding: 20px; width: 760px; max-width: 96vw; max-height: 90dvh; "
            "display: flex; flex-flow: column nowrap; overflow: hidden;"
        ):
            ui.label("Manage Unified Parameter IDs & Download Bundles").style("font-size: 18px; font-weight: 700;")
            with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as mtabs:
                t_uid = ui.tab("Unified IDs")
                t_bnd = ui.tab("Download Bundles")

            with ui.tab_panels(mtabs, value=t_uid).classes("w-full").style(
                "background: transparent; flex: 0 1 auto; min-height: 0; overflow-y: auto;"
            ).props('tabindex="0" aria-label="Parameter preset editor"'):
                with ui.tab_panel(t_uid).style("padding: 10px 2px;"):
                    ui.label(
                        "Pick each model's variable & level directly from its catalog. Use 'Extra' on any model "
                        "to configure custom scale (×), offset (+), unit, or plot var override."
                    ).style("font-size: 11px; color: #94a3b8; margin-bottom: 8px;")

                    with ui.row().classes("w-full gap-2 items-center"):
                        edit_uid_sel = ui.select(
                            label="Edit Existing ID (or leave blank for new)",
                            options=sorted(preset_store.unified_ids.keys()),
                            value=None,
                        ).props("dense outlined clearable").classes("flex-1")

                        def _del_uid() -> None:
                            if not edit_uid_sel.value:
                                return
                            preset_store.delete_unified_id(edit_uid_sel.value)
                            edit_uid_sel.set_options(sorted(preset_store.unified_ids.keys()))
                            edit_uid_sel.set_value(None)
                            uid_multi_sel.set_options(_uid_options())
                            bnd_uids_sel.set_options(_uid_options())
                            ui.notify("Unified ID deleted.", type="info")

                        ui.button(icon="delete", on_click=_del_uid, color="#3f3f46").props("dense")

                    with ui.row().classes("w-full gap-2 mt-2"):
                        uid_id_in = ui.input(label="Unified ID", placeholder="e.g. u500").props("dense outlined").classes("flex-1")
                        uid_lbl_in = ui.input(label="Description / Label", placeholder="e.g. 500 hPa U-Wind").props("dense outlined").classes("flex-1")

                    ui.label("PER-MODEL CATALOG MAPPINGS & EXTRA OPTIONS").style(
                        "font-size: 10px; font-weight: 700; color: #94a3b8; margin-top: 8px;"
                    )
                    model_controls: dict[str, tuple[ui.select, ui.select, ui.button, dict[str, str], dict[str, str]]] = {}

                    def _has_extra(ex: dict[str, Any]) -> bool:
                        sc = ex.get("scale")
                        off = ex.get("offset")
                        return (
                            (sc is not None and abs(float(sc) - 1.0) > 1e-12)
                            or (off is not None and abs(float(off)) > 1e-12)
                            or bool((ex.get("unit") or "").strip())
                            or bool((ex.get("plot_var") or "").strip())
                        )

                    def _refresh_extra_btn(mname: str) -> None:
                        _, _, btn, _, _ = model_controls[mname]
                        active = _has_extra(model_extras.get(mname, {}))
                        btn.props("color=red-6" if active else "color=grey-8")

                    def _open_model_extra_dialog(mname: str) -> None:
                        cur = dict(model_extras.get(mname) or {})
                        with ui.dialog() as edlg, ui.card().style("padding: 18px; width: 420px;"):
                            ui.label(f"Extra Options — {mname}").style("font-size: 16px; font-weight: 700;")
                            ui.label(
                                "Optional per-model value transform (val × scale + offset) applied automatically "
                                "when this Unified ID is used in Formulas or Plot Presets."
                            ).style("font-size: 11px; color: #94a3b8; margin-bottom: 6px;")

                            ex_scale_in = ui.number(
                                label="Scale Multiplier (×) — blank = 1.0",
                                value=cur.get("scale"),
                                format="%.8g",
                                placeholder="e.g. 1000 or 0.1",
                            ).props("dense outlined clearable").classes("w-full")
                            ex_offset_in = ui.number(
                                label="Offset (+) — blank = 0.0",
                                value=cur.get("offset"),
                                format="%.8g",
                                placeholder="e.g. -273.15",
                            ).props("dense outlined clearable").classes("w-full")
                            ex_unit_in = ui.input(
                                label="Display Unit Override (optional)",
                                value=cur.get("unit", ""),
                                placeholder="e.g. mm, dam, °C",
                            ).props("dense outlined").classes("w-full")
                            ex_pvar_in = ui.input(
                                label="Plot/NetCDF Variable Name Override (optional)",
                                value=cur.get("plot_var", ""),
                                placeholder="Only if GRIB/NetCDF name differs from catalog",
                            ).props("dense outlined").classes("w-full")

                            def _reset_ex() -> None:
                                model_extras[mname] = {}
                                _refresh_extra_btn(mname)
                                edlg.close()

                            def _save_ex() -> None:
                                new_ex: dict[str, Any] = {}
                                if ex_scale_in.value is not None:
                                    new_ex["scale"] = float(ex_scale_in.value)
                                if ex_offset_in.value is not None:
                                    new_ex["offset"] = float(ex_offset_in.value)
                                if (ex_unit_in.value or "").strip():
                                    new_ex["unit"] = ex_unit_in.value.strip()
                                if (ex_pvar_in.value or "").strip():
                                    new_ex["plot_var"] = ex_pvar_in.value.strip()
                                model_extras[mname] = new_ex
                                _refresh_extra_btn(mname)
                                edlg.close()

                            with ui.row().classes("w-full justify-between items-center mt-3"):
                                ui.button("Reset", on_click=_reset_ex, color="#27272a").props("dense")
                                with ui.row().classes("gap-2"):
                                    ui.button("Cancel", on_click=edlg.close, color="#3f3f46").props("dense")
                                    ui.button("Apply", on_click=_save_ex, color="#ef4444").props("dense")
                        edlg.open()

                    for mname in all_model_names:
                        var_opts, lvl_opts = get_model_catalog_options(mname)
                        with ui.row().classes("w-full gap-2 items-center no-wrap"):
                            ui.label(mname).style("width: 130px; min-width: 130px; font-size: 12px; color: #e2e8f0;")
                            v_sel = ui.select(
                                options=dict(var_opts),
                                with_input=True,
                                clearable=True,
                                label="Variable",
                            ).props("dense outlined").classes("flex-1")
                            l_sel = ui.select(
                                options=dict(lvl_opts),
                                with_input=True,
                                clearable=True,
                                label="Level",
                            ).props("dense outlined").style("width: 175px;")
                            ex_btn = ui.button(
                                "Extra",
                                icon="tune",
                                on_click=lambda mn=mname: _open_model_extra_dialog(mn),
                                color="#3f3f46",
                            ).props("dense").tooltip("Per-model scale, offset, unit & plot options")
                            model_controls[mname] = (v_sel, l_sel, ex_btn, var_opts, lvl_opts)

                    ui.label("PLOTTER & FORMULA MATCHING").style(
                        "font-size: 10px; font-weight: 700; color: #94a3b8; margin-top: 8px;"
                    )
                    with ui.row().classes("w-full gap-2"):
                        pm_vars_in = ui.input(
                            label="NetCDF/GRIB Var Names (comma-separated)",
                            placeholder="e.g. u, ugrd, UGRD",
                        ).props("dense outlined").classes("flex-1")
                        pm_lvl_in = ui.input(
                            label="Level Value (optional)",
                            placeholder="e.g. 500",
                        ).props("dense outlined").style("width: 140px;")

                    def _load_uid_into_form(e) -> None:
                        uid = e.value
                        if not uid or uid not in preset_store.unified_ids:
                            uid_id_in.set_value("")
                            uid_lbl_in.set_value("")
                            for mname, (v_sel, l_sel, _, base_vo, base_lo) in model_controls.items():
                                v_sel.set_options(dict(base_vo))
                                l_sel.set_options(dict(base_lo))
                                v_sel.set_value(None)
                                l_sel.set_value(None)
                                model_extras[mname] = {}
                                _refresh_extra_btn(mname)
                            pm_vars_in.set_value("")
                            pm_lvl_in.set_value("")
                            return
                        info = preset_store.unified_ids[uid]
                        uid_id_in.set_value(uid)
                        uid_lbl_in.set_value(info.get("label", uid))
                        m_map = info.get("models") or {}
                        for mname, (v_sel, l_sel, _, base_vo, base_lo) in model_controls.items():
                            entry = m_map.get(mname) or {}
                            vv = entry.get("variable") or None
                            ll = entry.get("level") or None
                            vo = dict(base_vo)
                            if vv and vv not in vo:
                                vo[vv] = vv
                            lo = dict(base_lo)
                            if ll and ll not in lo:
                                lo[ll] = ll
                            v_sel.set_options(vo)
                            l_sel.set_options(lo)
                            v_sel.set_value(vv)
                            l_sel.set_value(ll)
                            model_extras[mname] = {
                                k: entry[k]
                                for k in ("scale", "offset", "unit", "plot_var")
                                if k in entry and entry[k] not in (None, "")
                            }
                            _refresh_extra_btn(mname)
                        pm = info.get("plot_match") or {}
                        pm_vars_in.set_value(", ".join(pm.get("vars") or []))
                        lv = pm.get("level_value")
                        pm_lvl_in.set_value("" if lv is None else str(lv))

                    edit_uid_sel.on_value_change(_load_uid_into_form)

                    def _save_uid() -> None:
                        uid = (uid_id_in.value or "").strip()
                        if not uid:
                            ui.notify("Enter a Unified ID.", type="warning")
                            return
                        models_dict: dict[str, dict[str, Any]] = {}
                        auto_pm_vars: list[str] = []
                        for mname, (v_sel, l_sel, _, _, _) in model_controls.items():
                            vv = (v_sel.value or "").strip() if isinstance(v_sel.value, str) else ""
                            ll = (l_sel.value or "").strip() if isinstance(l_sel.value, str) else ""
                            ex = model_extras.get(mname) or {}
                            if vv or ll or ex:
                                entry: dict[str, Any] = {"variable": vv, "level": ll}
                                for k in ("scale", "offset", "unit", "plot_var"):
                                    if k in ex and ex[k] not in (None, ""):
                                        entry[k] = ex[k]
                                models_dict[mname] = entry
                                if vv and vv not in auto_pm_vars:
                                    auto_pm_vars.append(vv)
                                if ex.get("plot_var") and ex["plot_var"] not in auto_pm_vars:
                                    auto_pm_vars.append(ex["plot_var"])
                        pm_vars = [x.strip() for x in (pm_vars_in.value or "").split(",") if x.strip()]
                        lv_raw = (pm_lvl_in.value or "").strip()
                        lv_val: Any = None
                        if lv_raw:
                            try:
                                lv_val = float(lv_raw)
                                if lv_val.is_integer():
                                    lv_val = int(lv_val)
                            except ValueError:
                                lv_val = lv_raw
                        preset_store.upsert_unified_id(
                            uid,
                            uid_lbl_in.value or uid,
                            models_dict,
                            {"vars": pm_vars or auto_pm_vars or [uid], "level_value": lv_val},
                        )
                        edit_uid_sel.set_options(sorted(preset_store.unified_ids.keys()))
                        edit_uid_sel.set_value(uid)
                        uid_multi_sel.set_options(_uid_options())
                        bnd_uids_sel.set_options(_uid_options())
                        ui.notify(f"Saved Unified ID '{uid}'.", type="positive")

                    with ui.row().classes("w-full justify-end gap-2 mt-3"):
                        ui.button("Save Unified ID", icon="save", on_click=_save_uid, color="#ef4444").props("dense")

                with ui.tab_panel(t_bnd).style("padding: 10px 2px;"):
                    ui.label(
                        "Group multiple Unified IDs into a one-click Download Bundle (works across any model)."
                    ).style("font-size: 11px; color: #94a3b8; margin-bottom: 8px;")

                    with ui.row().classes("w-full gap-2 items-center"):
                        edit_bnd_sel = ui.select(
                            label="Edit Existing Bundle",
                            options=_bundle_options(),
                            value=None,
                        ).props("dense outlined clearable").classes("flex-1")

                        def _del_bnd() -> None:
                            if not edit_bnd_sel.value:
                                return
                            preset_store.delete_download_bundle(edit_bnd_sel.value)
                            edit_bnd_sel.set_options(_bundle_options())
                            edit_bnd_sel.set_value(None)
                            bundle_sel.set_options(_bundle_options())
                            ui.notify("Bundle deleted.", type="info")

                        ui.button(icon="delete", on_click=_del_bnd, color="#3f3f46").props("dense")

                    bnd_name_in = ui.input(label="Bundle Name", placeholder="e.g. Severe Convective Pack").props("dense outlined").classes("w-full mt-2")
                    bnd_uids_sel = ui.select(
                        label="Unified IDs in Bundle",
                        options=_uid_options(),
                        multiple=True,
                        value=[],
                    ).props("dense outlined use-chips").classes("w-full mt-2")

                    def _load_bnd(e) -> None:
                        nm = e.value
                        if nm and nm in preset_store.download_bundles:
                            bnd_name_in.set_value(nm)
                            bnd_uids_sel.set_value(list(preset_store.download_bundles[nm]))
                        else:
                            bnd_name_in.set_value("")
                            bnd_uids_sel.set_value([])

                    edit_bnd_sel.on_value_change(_load_bnd)

                    def _save_bnd() -> None:
                        nm = (bnd_name_in.value or "").strip()
                        uids = list(bnd_uids_sel.value or [])
                        if not nm or not uids:
                            ui.notify("Enter a bundle name and select at least one Unified ID.", type="warning")
                            return
                        preset_store.upsert_download_bundle(nm, uids)
                        edit_bnd_sel.set_options(_bundle_options())
                        edit_bnd_sel.set_value(nm)
                        bundle_sel.set_options(_bundle_options())
                        ui.notify(f"Saved bundle '{nm}'.", type="positive")

                    with ui.row().classes("w-full justify-end gap-2 mt-3"):
                        ui.button("Save Bundle", icon="save", on_click=_save_bnd, color="#ef4444").props("dense")

            with ui.row().classes("w-full justify-end mt-2"):
                ui.button("Close", on_click=mdlg.close, color="#3f3f46").props("dense")
        mdlg.open()

    with ui.column().style(
        "margin-top: 56px; padding: 18px 26px 90px 26px; width: 100%; "
        "max-width: 1460px; margin-left: auto; margin-right: auto; gap: 16px;"
    ):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.column().style("gap: 2px;"):
                dl_page_title = ui.label("Download NWP Model Data").style("font-size: 22px; font-weight: 700; color: #f8fafc;")
                dl_page_sub = ui.label(
                    "Choose a model, auto-loaded latest run cycle, optional region box, and variables or Unified Presets."
                ).style("font-size: 13px; color: #94a3b8;")

            dl_mode_toggle = ui.toggle(
                {"nwp": "NWP Forecast Models", "sat": "Satellite Imagery (NetCDF)"},
                value="nwp",
            ).props("dense no-caps toggle-color=red-5")

        nwp_container = ui.column().classes("w-full gap-4")
        with nwp_container:
            with ui.row().classes("w-full gap-4 flex-wrap items-stretch"):
                with ui.card().style(
                    "flex: 1.15 1 480px; padding: 18px; background: #18181b; "
                    "border: 1px solid #27272a; border-radius: 10px; gap: 12px;"
                ):
                    ui.label("1. MODEL, RUN CYCLE & UNIFIED PRESETS").style(
                        "font-size: 11px; font-weight: 700; color: #f87171; letter-spacing: 0.6px;"
                    )

                    async def _on_model_pick(e) -> None:
                        if e.value != dl_state.model:
                            await _load_model_async(e.value, preserve_selection=False)

                    model_sel = ui.select(
                        label="Weather Model",
                        options=all_model_names,
                        value=dl_state.model,
                        with_input=True,
                        on_change=_on_model_pick,
                    ).props("dense outlined").classes("w-full")

                    with ui.row().classes("w-full items-center gap-2") as runs_loading_row:
                        ui.spinner("dots", size="sm", color="red-4")
                        runs_loading_lbl = ui.label("Fetching available runs...").style("font-size: 12px; color: #fca5a5;")
                    runs_loading_row.set_visibility(False)

                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        run_date_sel = ui.select(
                            label="Run Date",
                            options=[],
                            on_change=_on_run_date_change,
                        ).props("dense outlined").style("flex: 1.1 1 135px;")
                        cycle_sel = ui.select(
                            label="Cycle (UTC)",
                            options=[],
                            on_change=lambda _: _update_summary_bar(),
                        ).props("dense outlined").style("flex: 0.8 1 100px;")
                        ui.button("+ Queue Run", on_click=_add_run_to_queue, color="#27272a").props(
                            "dense no-caps size=sm"
                        ).tooltip("Queue multiple dates/cycles to download together")
                        ui.button("Clear Queue", on_click=_clear_run_queue, color="#27272a").props("dense no-caps size=sm")

                    queue_row = ui.row().classes("w-full items-center gap-1 flex-wrap")

                    ui.separator()
                    ui.label("UNIFIED PARAMETER PRESETS (CROSS-MODEL)").style(
                        "font-size: 10px; font-weight: 700; color: #94a3b8;"
                    )

                    def _on_bundle_pick(e) -> None:
                        download_app_state.bundle = e.value
                        if e.value and e.value in preset_store.download_bundles:
                            uid_multi_sel.set_value(list(preset_store.download_bundles[e.value]))

                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        bundle_sel = ui.select(
                            label="Bundle",
                            options=_bundle_options(),
                            with_input=True,
                            value=download_app_state.bundle if download_app_state.bundle in preset_store.download_bundles else None,
                            on_change=_on_bundle_pick,
                        ).props("dense outlined clearable").style("flex: 0.8 1 160px;")

                        uid_multi_sel = ui.select(
                            label="Unified IDs",
                            options=_uid_options(),
                            multiple=True,
                            with_input=True,
                            value=[u for u in download_app_state.uids if u in preset_store.unified_ids],
                            on_change=lambda e: setattr(download_app_state, "uids", list(e.value or [])),
                        ).props("dense outlined use-chips").style("flex: 1.4 1 220px;")

                    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
                        ui.button(
                            "Apply to Model",
                            icon="check",
                            on_click=lambda: _apply_unified_ids(clear_existing=False),
                            color="#ef4444",
                        ).props("dense no-caps size=sm").tooltip("Check matching variables & levels for active model")
                        ui.button(
                            "Replace Selection",
                            icon="published_with_changes",
                            on_click=lambda: _apply_unified_ids(clear_existing=True),
                            color="#27272a",
                        ).props("dense no-caps size=sm").tooltip("Clear existing selections first, then apply")
                        ui.button(
                            "Manage IDs & Bundles",
                            icon="tune",
                            on_click=_open_manage_unified_dialog,
                            color="#3f3f46",
                        ).props("dense no-caps size=sm")

                with ui.card().style(
                    "flex: 1 1 440px; padding: 18px; background: #18181b; "
                    "border: 1px solid #27272a; border-radius: 10px; gap: 10px;"
                ):
                    ui.label("2. SPATIAL SUBREGION (OPTIONAL)").style(
                        "font-size: 11px; font-weight: 700; color: #38bdf8; letter-spacing: 0.6px;"
                    )

                    def _on_coords_changed() -> None:
                        _save_dl_coords()
                        _update_summary_bar()

                    dl_state.coord_inputs = initialize_coords(on_change_cb=_on_coords_changed)
                    render_region_presets(dl_state.coord_inputs, on_change_cb=_on_coords_changed)
                    ui.html('<div id="coords-map-slot" style="width: 100%; height: 235px; margin-top: 2px;"></div>').classes("w-full")

            with ui.card().style(
                "width: 100%; padding: 16px 18px; background: #18181b; border: 1px solid #27272a; border-radius: 10px; gap: 8px;"
            ):
                ui.label("3. VARIABLES").style("font-size: 11px; font-weight: 700; color: #f87171; letter-spacing: 0.6px;")
                vars_card_body = ui.column().classes("w-full gap-1")

            with ui.card().style(
                "width: 100%; padding: 16px 18px; background: #18181b; border: 1px solid #27272a; border-radius: 10px; gap: 8px;"
            ):
                ui.label("4. VERTICAL LEVELS").style("font-size: 11px; font-weight: 700; color: #38bdf8; letter-spacing: 0.6px;")
                lvls_card_body = ui.column().classes("w-full gap-1")

        sat_container = build_satellite_download_panel()
        sat_container.set_visibility(False)

    with ui.row().style(
        "position: fixed; bottom: 0; left: 0; right: 0; height: 58px; z-index: 900; "
        "background: rgba(20, 20, 24, 0.96); backdrop-filter: blur(8px); "
        "border-top: 1px solid #27272a; padding: 0 24px; "
        "align-items: center; justify-content: space-between; gap: 14px; flex-wrap: nowrap;"
    ) as sticky_nwp_bar:
        with ui.row().classes("items-center gap-4 flex-wrap").style("min-width: 0; overflow: hidden;"):
            sum_model_lbl = ui.label("No model selected").style(
                "font-size: 13px; font-weight: 700; color: #f8fafc; white-space: nowrap;"
            )
            sum_params_lbl = ui.label("0 var(s) × 0 level(s)").style(
                "font-size: 12px; font-weight: 700; color: #f59e0b; white-space: nowrap;"
            )
            sum_region_lbl = ui.label("Region: Global (Full)").style(
                "font-size: 12px; color: #94a3b8; white-space: nowrap;"
            )

        sticky_dl_btn = ui.button(
            "Download Forecast...",
            icon="download",
            on_click=_trigger_download,
            color="#ef4444",
        ).props("no-caps").style("font-weight: 700; padding: 6px 18px;")
        state.download_button = sticky_dl_btn

    def _on_dl_mode_switch(e) -> None:
        is_sat = e.value == "sat"
        nwp_container.set_visibility(not is_sat)
        sticky_nwp_bar.set_visibility(not is_sat)
        sat_container.set_visibility(is_sat)
        if is_sat:
            dl_page_title.set_text("Download Satellite Imagery (NetCDF)")
            dl_page_sub.set_text(
                "Zero-auth EUMETSAT MTG-I1 / Meteosat-9 IODC (RGBA) and NOAA GOES-19 / GOES-18 (quantitative °C & reflectance)."
            )
        else:
            dl_page_title.set_text("Download NWP Model Data")
            dl_page_sub.set_text(
                "Choose a model, auto-loaded latest run cycle, optional region box, and variables or Unified Presets."
            )

    dl_mode_toggle.on_value_change(_on_dl_mode_switch)

    for _side in ("top", "bottom", "left", "right"):
        _inp = dl_state.coord_inputs.get(_side)
        if _inp is not None and _side in download_app_state.coords and download_app_state.coords[_side] is not None:
            _inp.set_value(download_app_state.coords[_side])

    ui.add_body_html(CoordsHTML)
    ui.context.client.on_disconnect(_save_dl_coords)

    if dl_state.model and dl_state.model in MODEL_CATALOG_FILES:
        ui.timer(0.05, lambda: _load_model_async(dl_state.model, preserve_selection=True), once=True)
    else:
        _rebuild_var_level_cards("")
