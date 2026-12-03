"""Download page (/download) — model catalogs, Unified Parameter IDs, and Download Bundles."""

from __future__ import annotations

from types import SimpleNamespace

from nicegui import ElementFilter, ui

from components.coords import initialize_coords
from components.navbar import global_navbar
from MetPlot.Downloader.misc import file_read
from MetPlot.Downloader.Parsers.ecmwf import ECMWFUSE
from MetPlot.Downloader.Parsers.GEM import GEMUSE
from MetPlot.Downloader.Parsers.icon import ICONUSE
from MetPlot.Downloader.Parsers.NomadsUtils import GFSUSE
from MetPlot.Variables import catalog_path
from modeldownloads import load
from state import CoordsHTML, nomads_content, open_in_plotter, preset_store, state


model_loads = {
    "GFS": lambda: load(
        GFSUSE(nomads_content),
        state.download_button,
        state.inputs["top"],
        state.inputs["bottom"],
        state.inputs["left"],
        state.inputs["right"],
        state.temp_elements,
        on_open_in_plotter=open_in_plotter,
    ),
    "GEM": lambda: load(
        GEMUSE("GEM"),
        state.download_button,
        state.inputs["top"],
        state.inputs["bottom"],
        state.inputs["left"],
        state.inputs["right"],
        state.temp_elements,
        on_open_in_plotter=open_in_plotter,
    ),
    "GEPS": lambda: load(
        GEMUSE("GEPS"),
        state.download_button,
        state.inputs["top"],
        state.inputs["bottom"],
        state.inputs["left"],
        state.inputs["right"],
        state.temp_elements,
        on_open_in_plotter=open_in_plotter,
    ),
    "ICON": lambda: load(
        ICONUSE(file_read(catalog_path("ICON", "MERGED_PARAMS.json"))),
        state.download_button,
        state.inputs["top"],
        state.inputs["bottom"],
        state.inputs["left"],
        state.inputs["right"],
        state.temp_elements,
        on_open_in_plotter=open_in_plotter,
    ),
    "ECMWF IFS 0.1°": lambda: load(
        ECMWFUSE("IFS_0P1"),
        state.download_button,
        state.inputs["top"],
        state.inputs["bottom"],
        state.inputs["left"],
        state.inputs["right"],
        state.temp_elements,
        on_open_in_plotter=open_in_plotter,
    ),
    "ECMWF IFS 0.25°": lambda: load(
        ECMWFUSE("IFS_0P25"),
        state.download_button,
        state.inputs["top"],
        state.inputs["bottom"],
        state.inputs["left"],
        state.inputs["right"],
        state.temp_elements,
        on_open_in_plotter=open_in_plotter,
    ),
    "ECMWF AIFS 0.25°": lambda: load(
        ECMWFUSE("AIFS_0P25"),
        state.download_button,
        state.inputs["top"],
        state.inputs["bottom"],
        state.inputs["left"],
        state.inputs["right"],
        state.temp_elements,
        on_open_in_plotter=open_in_plotter,
    ),
}


MODEL_CATALOG_FILES: dict[str, tuple[str, str]] = {
    "GFS": (catalog_path("GFS", "MERGED_PARAMS.json"), catalog_path("GFS", "VERTICAL_LEVELS.txt")),
    "GEM": (catalog_path("CMC/GEM", "MERGED_PARAMS.json"), catalog_path("CMC/GEM", "VERTICAL_LEVELS.txt")),
    "ICON": (catalog_path("ICON", "MERGED_PARAMS.json"), catalog_path("ICON", "VERTICAL_LEVELS.txt")),
    "GEPS": (catalog_path("CMC/GEPS", "MERGED_PARAMS.json"), catalog_path("CMC/GEPS", "VERTICAL_LEVELS.txt")),
    "ECMWF IFS 0.1°": (catalog_path("ECMWF/IFS", "MERGED_PARAMS.json"), catalog_path("ECMWF/IFS", "VERTICAL_LEVELS.txt")),
    "ECMWF IFS 0.25°": (catalog_path("ECMWF/IFS", "MERGED_PARAMS.json"), catalog_path("ECMWF/IFS", "VERTICAL_LEVELS.txt")),
    "ECMWF AIFS 0.25°": (catalog_path("ECMWF/AIFS", "MERGED_PARAMS.json"), catalog_path("ECMWF/AIFS", "VERTICAL_LEVELS.txt")),
}
_model_catalog_cache: dict[str, tuple[dict[str, str], dict[str, str]]] = {}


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


def model_load(variables_file: str, levels_file: str, model: str, runs_container=None, vars_container=None):
    while state.temp_elements:
        element = state.temp_elements.pop()
        try:
            element.delete()
        except RuntimeError:
            pass
    if model in model_loads:
        if runs_container is not None:
            with runs_container:
                model_loads[model]()
        else:
            model_loads[model]()
    variables = file_read(variables_file)
    level_data = file_read(levels_file)
    level_data = [
        (line.strip(), line.strip().replace("lev_", "").replace("_mb", "mb"))
        for line in level_data
    ]

    def _build_var_level_ui():
        with ui.column().style("margin-top: 10px; padding: 10px; width: 100%;") as el:
            state.temp_elements.append(el)
            var_items: list[tuple[ui.checkbox, str]] = []
            with ui.row().classes("w-full items-center gap-3 mb-2"):
                ui.label("Variables").style("font-size: 14px; font-weight: 600;")
                var_count_lbl = ui.label(f"{len(variables)} / {len(variables)}").style("font-size: 11px; color: #94a3b8;")

                def _filter_vars(e=None):
                    q = (var_search.value or "").strip().lower()
                    toks = q.split()
                    shown = 0
                    for cb, hay in var_items:
                        vis = (not toks) or all(tok in hay for tok in toks)
                        cb.set_visibility(vis)
                        if vis:
                            shown += 1
                    var_count_lbl.set_text(f"{shown} / {len(var_items)}")

                var_search = ui.input(
                    placeholder="Search variables by code or name (e.g. HGT, geopo, wind)...",
                    on_change=_filter_vars,
                ).props("dense outlined clearable").style("min-width: 280px; max-width: 420px; flex: 1;")
                with var_search.add_slot("prepend"):
                    ui.icon("search").props("size=xs color=grey-5")

            with ui.row().classes("flex-wrap").style("align-items: center; gap: 4px 10px; width: 100%;"):
                for key, info in variables.items():
                    v_name = info.get("name", "") if isinstance(info, dict) else ""
                    v_lvls = info.get("levels", []) if isinstance(info, dict) else []
                    levels_str = ", ".join(str(x) for x in v_lvls)
                    cb = ui.checkbox(text=key).tooltip(
                        f"Name: {v_name}\nLevels: {levels_str}"
                    ).mark("Variable")
                    hay = f"{key} {v_name} {levels_str}".lower()
                    var_items.append((cb, hay))

        with ui.column().style("margin-top: 15px; padding: 10px; width: 100%;") as el:
            state.temp_elements.append(el)
            lvl_items: list[tuple[ui.checkbox, str]] = []
            with ui.row().classes("w-full items-center gap-3 mb-2"):
                ui.label("Vertical Levels").style("font-size: 14px; font-weight: 600;")
                lvl_count_lbl = ui.label(f"{len(level_data)} / {len(level_data)}").style("font-size: 11px; color: #94a3b8;")

                def _filter_lvls(e=None):
                    q = (lvl_search.value or "").strip().lower()
                    toks = q.split()
                    shown = 0
                    for cb, hay in lvl_items:
                        vis = (not toks) or all(tok in hay for tok in toks)
                        cb.set_visibility(vis)
                        if vis:
                            shown += 1
                    lvl_count_lbl.set_text(f"{shown} / {len(lvl_items)}")

                lvl_search = ui.input(
                    placeholder="Search levels (e.g. 300, 500, 850, surface)...",
                    on_change=_filter_lvls,
                ).props("dense outlined clearable").style("min-width: 240px; max-width: 380px; flex: 1;")
                with lvl_search.add_slot("prepend"):
                    ui.icon("search").props("size=xs color=grey-5")

            with ui.row().classes("flex-wrap").style("align-items: center; gap: 4px 10px; width: 100%;"):
                for original, formatted in level_data:
                    cb = ui.checkbox(text=formatted).mark(f"Level {original}")
                    hay = f"{formatted} {original}".lower()
                    lvl_items.append((cb, hay))

    if vars_container is not None:
        with vars_container:
            _build_var_level_ui()
    else:
        _build_var_level_ui()


MODELS = {
    name: (lambda n=name, vf=vfile, lf=lfile: lambda rc=None, vc=None: model_load(vf, lf, n, rc, vc))()
    for name, (vfile, lfile) in MODEL_CATALOG_FILES.items()
}



@ui.page("/download")
def downloader_page():
    global_navbar()
    state.temp_elements.clear()
    state.inputs.clear()

    dl_state = SimpleNamespace(model=None)
    all_model_names = list(MODELS.keys())

    def _uid_options():
        return {uid: f"{uid} — {info.get('label', uid)}" for uid, info in preset_store.unified_ids.items()}

    def _bundle_options():
        return list(preset_store.download_bundles.keys())

    def _on_model_change(e):
        dl_state.model = e.value
        if e.value in MODELS:
            MODELS[e.value](runs_container, vars_container)

    def _apply_unified_ids(clear_existing: bool = False):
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

        matched_vars = 0
        for cb in ElementFilter(kind=ui.checkbox, marker="Variable"):
            if clear_existing:
                cb.set_value(False)
            if (cb.text or "").strip().lower() in target_vars:
                cb.set_value(True)
                matched_vars += 1

        matched_lvls = 0
        for cb in ElementFilter(kind=ui.checkbox, marker="Level"):
            if clear_existing:
                cb.set_value(False)
            orig = (cb._markers[1] if len(cb._markers) > 1 else "").strip().lower()
            txt = (cb.text or "").strip().lower()
            if orig in target_levels or txt in target_levels:
                cb.set_value(True)
                matched_lvls += 1

        msg = f"Applied to {dl_state.model}: checked {matched_vars} variable(s)"
        if target_levels:
            msg += f" and {matched_lvls} level(s)"
        if missing:
            msg += f". No mapping for: {', '.join(missing)}"
        ui.notify(msg, type="positive" if matched_vars > 0 and not missing else "warning")

    def _open_manage_unified_dialog():
        # Per-model extra options buffer for the currently edited Unified ID:
        # {model_name: {"scale": float|None, "offset": float|None, "unit": str, "plot_var": str}}
        model_extras: dict[str, dict] = {m: {} for m in all_model_names}

        with ui.dialog() as mdlg, ui.card().style("padding: 20px; width: 760px; max-width: 96vw; max-height: 90vh; overflow-y: auto;"):
            ui.label("Manage Unified Parameter IDs & Download Bundles").style("font-size: 18px; font-weight: 700;")
            with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as mtabs:
                t_uid = ui.tab("Unified IDs")
                t_bnd = ui.tab("Download Bundles")

            with ui.tab_panels(mtabs, value=t_uid).classes("w-full").style("background: transparent;"):
                # ---- Tab 1: Unified IDs ----
                with ui.tab_panel(t_uid).style("padding: 10px 2px;"):
                    ui.label(
                        "Pick each model's variable & level directly from its catalog. Use 'Extra' on any model "
                        "to configure custom scale (×), offset (+), unit, or plot var override for that model."
                    ).style("font-size: 11px; color: #94a3b8; margin-bottom: 8px;")

                    with ui.row().classes("w-full gap-2 items-center"):
                        edit_uid_sel = ui.select(
                            label="Edit Existing ID (or leave blank for new)",
                            options=sorted(preset_store.unified_ids.keys()),
                            value=None,
                        ).props("dense outlined clearable").classes("flex-1")

                        def _del_uid():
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
                    model_controls: dict[str, tuple[ui.select, ui.select, ui.button, dict, dict]] = {}

                    def _has_extra(ex: dict) -> bool:
                        sc = ex.get("scale")
                        off = ex.get("offset")
                        return (
                            (sc is not None and abs(float(sc) - 1.0) > 1e-12)
                            or (off is not None and abs(float(off)) > 1e-12)
                            or bool((ex.get("unit") or "").strip())
                            or bool((ex.get("plot_var") or "").strip())
                        )

                    def _refresh_extra_btn(mname: str):
                        _, _, btn, _, _ = model_controls[mname]
                        active = _has_extra(model_extras.get(mname, {}))
                        btn.props("color=red-6" if active else "color=grey-8")

                    def _open_model_extra_dialog(mname: str):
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

                            def _reset_ex():
                                model_extras[mname] = {}
                                _refresh_extra_btn(mname)
                                edlg.close()

                            def _save_ex():
                                new_ex = {}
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

                    def _load_uid_into_form(e):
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

                    def _save_uid():
                        uid = (uid_id_in.value or "").strip()
                        if not uid:
                            ui.notify("Enter a Unified ID.", type="warning")
                            return
                        models_dict = {}
                        auto_pm_vars: list[str] = []
                        for mname, (v_sel, l_sel, _, _, _) in model_controls.items():
                            vv = (v_sel.value or "").strip() if isinstance(v_sel.value, str) else ""
                            ll = (l_sel.value or "").strip() if isinstance(l_sel.value, str) else ""
                            ex = model_extras.get(mname) or {}
                            if vv or ll or ex:
                                entry = {"variable": vv, "level": ll}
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
                        lv_val = None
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

                # ---- Tab 2: Download Bundles ----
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

                        def _del_bnd():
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

                    def _load_bnd(e):
                        nm = e.value
                        if nm and nm in preset_store.download_bundles:
                            bnd_name_in.set_value(nm)
                            bnd_uids_sel.set_value(list(preset_store.download_bundles[nm]))
                        else:
                            bnd_name_in.set_value("")
                            bnd_uids_sel.set_value([])

                    edit_bnd_sel.on_value_change(_load_bnd)

                    def _save_bnd():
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

    # 1. Model Selector (top-left, clear of navbar)
    ui.select(
        label="Model",
        options=all_model_names,
        on_change=_on_model_change,
    ).props("dense outlined").style("margin-top: 96px; margin-left: 10px; min-width: 220px;")

    # 2. Bounding-box Coordinates
    with ui.row().style("gap: 10px; margin-top: 12px; padding: 0 10px;"):
        initialize_coords()

    # 3. Download Button + Run Date / Cycle selectors (populated by model_loads[model])
    with ui.row().style("gap: 16px; margin-top: 16px; padding: 0 10px; align-items: center; flex-wrap: wrap;"):
        state.download_button = ui.button("Download", color="#ef4444")
        runs_container = ui.row().style("gap: 10px; align-items: center;")

    # 4. Compact Unified Parameter Presets bar (under coords & runs, above variables/levels)
    with ui.row().style(
        "margin-top: 12px; margin-left: 10px; padding: 6px 10px; background: #18181b; "
        "border: 1px solid #27272a; border-radius: 8px; max-width: 780px; "
        "align-items: center; gap: 8px; flex-wrap: wrap;"
    ):
        ui.label("Presets:").style("font-size: 12px; font-weight: 700; color: #f87171;")

        def _on_bundle_pick(e):
            if e.value and e.value in preset_store.download_bundles:
                uid_multi_sel.set_value(list(preset_store.download_bundles[e.value]))

        bundle_sel = ui.select(
            label="Bundle",
            options=_bundle_options(),
            value=None,
            on_change=_on_bundle_pick,
        ).props("dense outlined clearable").style("width: 175px;")

        uid_multi_sel = ui.select(
            label="Unified IDs",
            options=_uid_options(),
            multiple=True,
            value=[],
        ).props("dense outlined").style("min-width: 200px; max-width: 280px; flex: 1;")

        ui.button(
            "Apply",
            on_click=lambda: _apply_unified_ids(clear_existing=False),
            color="#ef4444",
        ).props("dense size=sm").tooltip("Check matching variables & levels for the active model")
        ui.button(
            "Replace",
            on_click=lambda: _apply_unified_ids(clear_existing=True),
            color="#27272a",
        ).props("dense size=sm").tooltip("Clear existing checkboxes first, then apply")
        ui.button(
            "Manage",
            icon="tune",
            on_click=_open_manage_unified_dialog,
            color="#3f3f46",
        ).props("dense size=sm")

    # 5. Variables & Vertical Levels container (populated by model_load)
    vars_container = ui.column().classes("w-full")

    ui.add_body_html(CoordsHTML)

