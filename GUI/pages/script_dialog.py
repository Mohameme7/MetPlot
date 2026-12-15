"""Python Script Studio modal dialog for running isolated user scripts against loaded datasets."""

from __future__ import annotations

import shutil
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nicegui import run as run_nc, ui

from script_engine import (
    discover_python_interpreters,
    parse_script_metadata,
)
from state import (
    dataset_mgr,
    file_select_open,
    file_select_save,
    preset_store,
    script_library,
    script_runner,
)
from theme import theme_scheme


async def open_script_studio_dialog(ctx: SimpleNamespace) -> None:
    """Open the Python Script Studio dialog on the /plot page."""
    ps = ctx.ps
    if not ps.meta or not ps.meta["variables"]:
        ui.notify("Load a NetCDF or GRIB file first.", type="warning")
        return

    var_entries: list[tuple[str, str, str]] = []
    var_select_opts: dict[str, str] = {}
    for v in ps.meta["variables"]:
        fname = v.get("formula_name") or v["var_name"]
        dims = []
        if len(v.get("times") or []) > 1:
            dims.append(f"time({len(v['times'])})")
        for ed in v.get("extra_dims") or []:
            dims.append(f"{ed['dim']}({len(ed['values'])})")
        dim_s = f" [{', '.join(dims)}]" if dims else ""
        var_entries.append((fname, f"{fname}{dim_s}", v.get("label") or fname))
        var_select_opts[fname] = f"{fname}{dim_s}"

    for uid in sorted(preset_store.unified_ids.keys()):
        if uid not in var_select_opts:
            lbl = preset_store.unified_ids[uid].get("label") or uid
            var_select_opts[uid] = f"{uid} — {lbl} (Unified ID)"

    saved_interp = str(preset_store.get_setting("script_python_path", "builtin") or "builtin")
    interp_list = await run_nc.io_bound(discover_python_interpreters, saved_interp)
    interp_opts = {item["id"]: item["label"] for item in interp_list}
    if saved_interp not in interp_opts:
        saved_interp = "builtin"

    default_tpl = script_library.list_builtin_names()[0]
    init_name, init_code, _ = script_library.load_script(f"builtin:{default_tpl}")

    scheme = theme_scheme(preset_store.get_setting("theme"), preset_store.custom_themes)
    cm_theme = "basicLight" if scheme == "light" else "vscodeDark"

    dlg_state: dict[str, Any] = {
        "script_id": f"builtin:{default_tpl}",
        "is_builtin": True,
        "param_values": {},
        "last_output_nc": None,
        "running": False,
    }

    with ui.dialog() as sdlg, ui.card().style(
        "padding: 16px; width: 1120px; max-width: 96vw; height: 86vh; max-height: 92vh; "
        "display: flex; flex-direction: column; overflow: hidden;"
    ):
        with ui.row().classes("w-full items-center justify-between pb-2").style("border-bottom: 1px solid #27272a;"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("terminal", color="#ef4444").style("font-size: 22px;")
                ui.label("Python Script Studio").style("font-size: 17px; font-weight: 700;")
                ui.label("Isolated worker · xarray / NumPy / SciPy").style("font-size: 11px; color: #94a3b8;")
            ui.button(icon="close", on_click=sdlg.close, color="#27272a").props("dense flat round size=sm")

        with ui.row().classes("w-full flex-1 gap-3 mt-2").style("min-height: 0; overflow: hidden; flex-wrap: nowrap;"):
            with ui.column().style(
                "width: 265px; min-width: 220px; height: 100%; overflow-y: auto; "
                "padding-right: 6px; border-right: 1px solid #27272a;"
            ).classes("gap-2"):
                ui.label("Script Library").style("font-size: 12px; font-weight: 700; color: #e4e4e7;")

                with ui.row().classes("w-full gap-1"):
                    async def _import_py_file():
                        picked = await file_select_open(file_types=("Python scripts (*.py)", "All files (*.*)"))
                        if not picked:
                            return
                        fpath = Path(picked[0] if isinstance(picked, (list, tuple)) else picked)
                        if not fpath.is_file():
                            return
                        try:
                            text = fpath.read_text(encoding="utf-8")
                        except Exception as exc:
                            ui.notify(f"Could not read file: {exc}", type="negative")
                            return
                        meta, _ = parse_script_metadata(text)
                        name_in.set_value(str(meta.get("name") or fpath.stem))
                        editor.set_value(text)
                        dlg_state["script_id"] = ""
                        dlg_state["is_builtin"] = False
                        _rebuild_params_ui(text)
                        ui.notify(
                            f"Loaded '{fpath.name}' into editor. Review the code before clicking Run.",
                            type="info",
                        )

                    async def _export_py_file():
                        stem = (name_in.value or "metplot_script").strip().replace(" ", "_")
                        if not stem.endswith(".py"):
                            stem += ".py"
                        dest = await file_select_save(save_filename=stem, file_types=("Python scripts (*.py)",))
                        if not dest:
                            return
                        Path(dest).write_text(editor.value or "", encoding="utf-8")
                        ui.notify(f"Exported script to {Path(dest).name}", type="positive")

                    ui.button("Import .py", icon="upload_file", on_click=_import_py_file, color="#27272a").props("dense size=sm no-caps").classes("flex-1")
                    ui.button("Export .py", icon="download", on_click=_export_py_file, color="#27272a").props("dense size=sm no-caps").classes("flex-1")

                lib_box = ui.column().classes("w-full gap-1")

                ui.separator().style("margin: 4px 0;")
                ui.label("Loaded Variables (click to insert)").style("font-size: 11px; font-weight: 600; color: #94a3b8;")
                with ui.row().classes("w-full flex-wrap gap-1").style(
                    "max-height: 145px; overflow-y: auto; padding: 6px; background: #18181b; "
                    "border: 1px solid #27272a; border-radius: 6px;"
                ):
                    for fname, chip_lbl, full_lbl in var_entries:
                        def _insert_var(fn: str = fname) -> None:
                            cur = editor.value or ""
                            snippet = f'\n    da = ctx.get("{fn}")'
                            editor.set_value(cur + snippet)
                            ui.notify(f'Appended ctx.get("{fn}") to script.', type="info")

                        ui.button(chip_lbl, on_click=_insert_var, color="#27272a").props("dense no-caps size=xs").style(
                            "font-family: monospace; font-size: 10px; color: #38bdf8; padding: 2px 6px;"
                        ).tooltip(full_lbl)

                ui.label(
                    "Tip: Define def compute(ctx): returning a DataArray, Dataset, or dict[str, DataArray]. "
                    "Declare PARAMS = {...} for automatic UI inputs."
                ).style("font-size: 10px; color: #71717a; line-height: 1.35;")

            with ui.column().classes("flex-1 h-full gap-2").style("min-width: 0; overflow: hidden;"):
                with ui.row().classes("w-full gap-2 items-center"):
                    name_in = ui.input(label="Script / Output Name", value=init_name).props("dense outlined").classes("flex-1")

                    def _on_interp_change(e):
                        if e.value:
                            preset_store.set_setting("script_python_path", str(e.value))

                    interp_sel = ui.select(
                        label="Python Interpreter",
                        options=interp_opts,
                        value=saved_interp,
                        on_change=_on_interp_change,
                    ).props("dense outlined").style("min-width: 240px; max-width: 340px;")

                    async def _browse_python():
                        picked = await file_select_open(file_types=("Python executable (python.exe;python)", "All files (*.*)"))
                        if not picked:
                            return
                        p = Path(picked[0] if isinstance(picked, (list, tuple)) else picked)
                        if not p.is_file():
                            return
                        resolved = str(p.resolve())
                        interp_opts[resolved] = f"Custom: {p.parent.name}/{p.name}"
                        interp_sel.set_options(interp_opts)
                        interp_sel.set_value(resolved)
                        preset_store.set_setting("script_python_path", resolved)
                        ui.notify(f"Selected interpreter: {resolved}", type="positive")

                    ui.button(icon="folder_open", on_click=_browse_python, color="#27272a").props("dense").tooltip("Browse for a custom python.exe / venv interpreter")

                desc_lbl = ui.label("").style("font-size: 11px; color: #94a3b8;")

                params_container = ui.row().classes("w-full flex-wrap gap-2 items-center").style(
                    "padding: 6px 8px; background: #18181b; border: 1px solid #27272a; border-radius: 6px;"
                )

                with ui.element("div").classes("w-full flex-1").style(
                    "min-height: 180px; border: 1px solid #27272a; border-radius: 6px; overflow: hidden;"
                ):
                    editor = ui.codemirror(
                        value=init_code,
                        language="Python",
                        theme=cm_theme,
                        indent="    ",
                    ).classes("w-full h-full")

                prog_box = ui.column().classes("w-full gap-1")
                with prog_box:
                    prog_lbl = ui.label("").style("font-size: 11px; color: #38bdf8; font-weight: 600;")
                    prog_bar = ui.linear_progress(value=0.0, show_value=False, color="red-5").props("instant-feedback rounded")
                prog_box.set_visibility(False)

                with ui.expansion("Console Output & Tracebacks", icon="dvr", value=False).classes("w-full").props("dense") as console_exp:
                    console_area = ui.textarea(value="").props("readonly dense outlined rows=5").classes("w-full").style(
                        "font-family: monospace; font-size: 11px;"
                    )

                with ui.row().classes("w-full justify-between items-center pt-1"):
                    with ui.row().classes("gap-1"):
                        def _save_script_action():
                            nm = (name_in.value or "").strip()
                            code_txt = editor.value or ""
                            if not nm or not code_txt.strip():
                                ui.notify("Enter a script name and code before saving.", type="warning")
                                return
                            sid, path = script_library.save_user_script(nm, code_txt)
                            dlg_state["script_id"] = sid
                            dlg_state["is_builtin"] = False
                            _render_library()
                            ui.notify(f"Saved '{nm}' to {path.name}", type="positive")

                        def _refresh_params_action():
                            _rebuild_params_ui(editor.value or "")
                            ui.notify("Refreshed PARAMS controls from script.", type="info")

                        async def _export_output_nc():
                            src_nc = dlg_state.get("last_output_nc")
                            if not src_nc or not Path(src_nc).is_file():
                                ui.notify("Run a script first to export its output NetCDF.", type="warning")
                                return
                            stem = (name_in.value or "script_output").strip().replace(" ", "_") + ".nc"
                            dest = await file_select_save(save_filename=stem, file_types=("NetCDF4 (*.nc)",))
                            if not dest:
                                return
                            await run_nc.io_bound(shutil.copy2, src_nc, dest)
                            ui.notify(f"Saved NetCDF to {Path(dest).name}", type="positive")

                        ui.button("Save Script", icon="bookmark_add", on_click=_save_script_action, color="#27272a").props("dense no-caps size=sm")
                        ui.button("Parse Params", icon="tune", on_click=_refresh_params_action, color="#27272a").props("dense no-caps size=sm").tooltip("Re-parse PARAMS = {...} from the editor")
                        export_nc_btn = ui.button("Export .nc", icon="save_alt", on_click=_export_output_nc, color="#27272a").props("dense no-caps size=sm")
                        export_nc_btn.disable()

                    with ui.row().classes("gap-2"):
                        def _cancel_run():
                            if script_runner.cancel():
                                ui.notify("Cancelling script worker...", type="warning")

                        cancel_btn = ui.button("Stop", icon="stop", on_click=_cancel_run, color="#b91c1c").props("dense no-caps")
                        cancel_btn.set_visibility(False)
                        ui.button("Close", on_click=sdlg.close, color="#3f3f46").props("dense no-caps")
                        run_btn = ui.button("Run & Add Layer", icon="play_arrow", color="#ef4444").props("dense no-caps")

        def _rebuild_params_ui(code_text: str) -> None:
            meta, param_defs = parse_script_metadata(code_text)
            desc_lbl.set_text(str(meta.get("description") or ""))
            params_container.clear()
            new_vals: dict[str, Any] = {}
            if not param_defs:
                params_container.set_visibility(False)
                dlg_state["param_values"] = {}
                return

            params_container.set_visibility(True)
            with params_container:
                for pkey, spec in param_defs.items():
                    ptype = str(spec.get("type") or "").lower()
                    plabel = str(spec.get("label") or pkey)
                    pdef = spec.get("default")
                    if ptype == "var":
                        init_v = str(pdef or "")
                        if init_v not in var_select_opts and var_entries:
                            init_v = var_entries[0][0]
                        new_vals[pkey] = init_v
                        ui.select(
                            label=plabel,
                            options=var_select_opts,
                            value=init_v,
                            on_change=lambda e, k=pkey: dlg_state["param_values"].__setitem__(k, e.value),
                        ).props("dense outlined").style("min-width: 185px;")
                    elif ptype in ("int", "float"):
                        init_num = int(pdef) if (ptype == "int" and pdef is not None) else float(pdef or 0.0)
                        new_vals[pkey] = init_num
                        step = spec.get("step", 1 if ptype == "int" else 0.1)
                        ui.number(
                            label=plabel,
                            value=init_num,
                            min=spec.get("min"),
                            max=spec.get("max"),
                            step=step,
                            on_change=lambda e, k=pkey: dlg_state["param_values"].__setitem__(k, e.value),
                        ).props("dense outlined").style("width: 140px;")
                    elif ptype == "bool":
                        init_b = bool(pdef)
                        new_vals[pkey] = init_b
                        ui.switch(
                            plabel,
                            value=init_b,
                            on_change=lambda e, k=pkey: dlg_state["param_values"].__setitem__(k, bool(e.value)),
                        ).props("dense")
                    else:
                        init_s = "" if pdef is None else str(pdef)
                        new_vals[pkey] = init_s
                        ui.input(
                            label=plabel,
                            value=init_s,
                            on_change=lambda e, k=pkey: dlg_state["param_values"].__setitem__(k, e.value),
                        ).props("dense outlined").style("min-width: 140px;")

            dlg_state["param_values"] = new_vals

        def _select_library_item(script_id: str) -> None:
            try:
                dname, code_txt, is_builtin = script_library.load_script(script_id)
            except Exception as exc:
                ui.notify(f"Failed to load script: {exc}", type="negative")
                return
            dlg_state["script_id"] = script_id
            dlg_state["is_builtin"] = is_builtin
            name_in.set_value(dname)
            editor.set_value(code_txt)
            _rebuild_params_ui(code_txt)
            _render_library()

        def _render_library() -> None:
            lib_box.clear()
            with lib_box:
                ui.label("Starter Templates").style("font-size: 10px; color: #71717a; text-transform: uppercase; letter-spacing: 0.05em;")
                for bname in script_library.list_builtin_names():
                    sid = f"builtin:{bname}"
                    active = dlg_state["script_id"] == sid
                    ui.button(
                        bname,
                        on_click=lambda s=sid: _select_library_item(s),
                        color="#ef4444" if active else "#27272a",
                    ).props("dense no-caps align=left size=sm").classes("w-full").style("font-size: 11px;")

                user_items = script_library.list_user_scripts()
                if user_items:
                    ui.label("Saved Scripts").style("font-size: 10px; color: #71717a; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 6px;")
                    for item in user_items:
                        sid = item["id"]
                        active = dlg_state["script_id"] == sid
                        with ui.row().classes("w-full gap-1 items-center no-wrap"):
                            ui.button(
                                item["name"],
                                on_click=lambda s=sid: _select_library_item(s),
                                color="#ef4444" if active else "#27272a",
                            ).props("dense no-caps align=left size=sm").classes("flex-1").style("font-size: 11px; overflow: hidden;")

                            def _del_user(s: str = sid, nm: str = item["name"]) -> None:
                                script_library.delete_user_script(s)
                                if dlg_state["script_id"] == s:
                                    dlg_state["script_id"] = ""
                                _render_library()
                                ui.notify(f"Deleted script '{nm}'.", type="info")

                            ui.button(icon="delete", on_click=_del_user, color="#3f3f46").props("dense flat size=xs").tooltip("Delete saved script")

        async def _run_script_action() -> None:
            if dlg_state["running"]:
                return
            code_txt = (editor.value or "").strip()
            nm = (name_in.value or "script_var").strip()
            if not code_txt:
                ui.notify("Enter Python script code first.", type="warning")
                return

            dlg_state["running"] = True
            run_btn.disable()
            cancel_btn.set_visibility(True)
            prog_box.set_visibility(True)
            prog_lbl.set_text("Starting isolated script worker...")
            prog_bar.set_value(0.02)
            console_area.set_value("")
            ctx.set_busy(f"Running script '{nm}'...")

            log_lock = threading.Lock()
            log_buf: deque[str] = deque(maxlen=400)
            prog_state = {"frac": 0.02, "msg": "Starting isolated script worker...", "dirty_logs": False}

            def _on_log(line: str) -> None:
                with log_lock:
                    log_buf.append(line)
                    prog_state["dirty_logs"] = True

            def _on_progress(frac: float, msg: str) -> None:
                prog_state["frac"] = max(0.0, min(1.0, float(frac)))
                if msg:
                    prog_state["msg"] = msg

            def _poll_ui() -> None:
                frac = prog_state["frac"]
                pct = int(round(frac * 100))
                msg = prog_state["msg"]
                prog_lbl.set_text(f"{msg} ({pct}%)")
                prog_bar.set_value(frac)
                ctx.set_busy(f"{nm}: {msg} ({pct}%)")
                if prog_state["dirty_logs"]:
                    with log_lock:
                        text_out = "\n".join(log_buf)
                        prog_state["dirty_logs"] = False
                    console_area.set_value(text_out)

            poll_timer = ui.timer(0.12, _poll_ui)
            try:
                result = await run_nc.io_bound(
                    script_runner.run_script,
                    code_txt,
                    dataset_mgr,
                    preset_store,
                    dict(dlg_state["param_values"]),
                    nm,
                    str(interp_sel.value or "builtin"),
                    {"time_idx": getattr(ps, "time_idx", 0)},
                    _on_log,
                    _on_progress,
                )

                if result.logs:
                    console_area.set_value("\n".join(result.logs))

                if not result.ok:
                    if result.traceback_text:
                        existing = "\n".join(result.logs)
                        full_log = (existing + "\n\n" if existing else "") + result.traceback_text
                        console_area.set_value(full_log)
                    console_exp.set_value(True)
                    ui.notify(f"Script error: {result.error}", type="warning" if result.cancelled else "negative")
                    return

                assert result.output_nc is not None
                dlg_state["last_output_nc"] = result.output_nc
                export_nc_btn.enable()

                reg_keys, new_meta = await run_nc.io_bound(
                    dataset_mgr.register_script_outputs,
                    result.output_nc,
                    result.variables,
                )
                ps.meta = new_meta
                ctx.refresh_var_dropdowns()

                primary_key = reg_keys[0]
                primary_meta = result.variables[0] if result.variables else {}
                layer = ctx.make_scalar_layer(primary_key, mode=0, opacity=1.0)
                layer["customName"] = str(primary_meta.get("long_name") or primary_meta.get("name") or nm)
                if primary_meta.get("units"):
                    layer["displayUnit"] = str(primary_meta["units"])
                await ctx.autoscale_layer_frame(layer)
                ps.layers.append(layer)
                ps.active_id = layer["id"]
                ctx.render_layer_stack()
                ctx.populate_style_editor()
                await ctx.sync_layers_to_gl(fit_bounds=False)

                extra_note = f" (+{len(reg_keys) - 1} more variable(s) registered)" if len(reg_keys) > 1 else ""
                ui.notify(
                    f"Computed '{primary_meta.get('name', nm)}' in {result.duration_sec:.1f}s{extra_note}!",
                    type="positive",
                )
                sdlg.close()
            except Exception as exc:
                console_exp.set_value(True)
                ui.notify(f"Script studio error: {exc}", type="negative")
            finally:
                poll_timer.cancel()
                dlg_state["running"] = False
                cancel_btn.set_visibility(False)
                prog_box.set_visibility(False)
                run_btn.enable()
                ctx.set_busy(None)

        run_btn.on_click(_run_script_action)
        _rebuild_params_ui(init_code)
        _render_library()

    sdlg.open()
