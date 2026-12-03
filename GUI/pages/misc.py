"""Miscellaneous pages: ColormapTest (/colormaptest) and Settings (/settings)."""

from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

from nicegui import ui

from components.coords import initialize_coords
from components.navbar import global_navbar
from MetPlot.utils.CMAPTest import PlotData
from state import CoordsHTML, file_select_open, file_select_save, preset_store, state


# ---------------- Existing Pages ----------------
async def save_plot(fig):
    file = await file_select_save()
    if file:
        fig.savefig(file, dpi=200)


@ui.page("/colormaptest")
def color_map_test():
    global_navbar()
    with ui.row().style("gap: 10px; margin-top: 80px; padding: 10px;"):
        initialize_coords()
    ui.add_body_html(CoordsHTML)

    CMAP = SimpleNamespace(text=None)

    async def type_selector(value):
        if value.value == "By CPT File":
            file = await file_select_open()
            if file:
                CMAP.text = file[0]
        else:
            with (ui.dialog() as dialog, ui.card().style("padding: 20px;")):
                cmap_entry = ui.input(label="Enter CMAP")
                ui.button("Submit", on_click=lambda e: (setattr(CMAP, "text", cmap_entry.value), dialog.close()))
            dialog.open()

    with ui.column().style("gap: 10px; margin-top: 40px; padding: 10px;"):
        ui.select(["By CPT File", "By Name"], on_change=lambda value: type_selector(value))
        ui.label("Current CMAP : None").bind_text_from(CMAP)
        with ui.row().style("margin-top:40px"):
            matplotlib_plot = ui.matplotlib(figsize=(8, 8))
            with matplotlib_plot.figure as fig:
                pass

            def plot_action():
                fig.clear()
                fig.set_constrained_layout(True)
                if all(
                    [
                        top := int(float(state.inputs["top"].value or 0)),
                        bottom := int(float(state.inputs["bottom"].value or 0)),
                        left := int(float(state.inputs["left"].value or 0)),
                        right := int(float(state.inputs["right"].value or 0)),
                    ]
                ):
                    subregion = [top, right, left, bottom]
                    PlotData(str(CMAP.text), *subregion, fig=fig)
                else:
                    PlotData(str(CMAP.text), fig=fig)
                fig.canvas.draw()
                matplotlib_plot.update()
                save_butt.enable()

            with ui.column():
                ui.button("Plot", on_click=plot_action)
                save_butt = ui.button("Save", on_click=lambda: save_plot(fig))
                save_butt.disable()


async def set_panoply_path():
    file = await file_select_open()
    if file:
        subprocess.run(["setx", "PANOPLY_PATH", file[0]], shell=True)
        ui.notify("Set Panoply Path")


@ui.page("/settings")
def settings_page():
    global_navbar()

    with ui.column().style(
        "margin-top: 90px; padding: 20px 28px; width: 100%; max-width: 1100px; gap: 16px;"
    ):
        ui.label("Settings & Preset Manager").style("font-size: 22px; font-weight: 700;")

        # ---- General / Paths Card ----
        with ui.card().style("width: 100%; padding: 16px; background: #18181b; border: 1px solid #27272a; gap: 10px;"):
            ui.label("GENERAL & STORAGE").style("font-size: 11px; font-weight: 700; color: #f87171;")
            with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                ui.button("Set Panoply Path", icon="folder_open", on_click=set_panoply_path, color="#27272a").props("dense")
                panoply_txt = os.getenv("PANOPLY_PATH") or "Not set"
                ui.label(f"Panoply Path: {panoply_txt}").style("font-size: 12px; color: #cbd5e1;")

            with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                ui.label(f"Presets File: {preset_store.path}").style("font-size: 12px; color: #94a3b8; word-break: break-all;")

                def _reload_presets():
                    preset_store.load()
                    render_all_tabs()
                    ui.notify("Reloaded presets from disk.", type="positive")

                def _open_presets_folder():
                    folder = str(preset_store.path.parent)
                    if os.name == "nt":
                        os.startfile(folder)

                ui.button("Reload", icon="refresh", on_click=_reload_presets, color="#27272a").props("dense size=sm")
                if os.name == "nt":
                    ui.button("Open Folder", icon="folder", on_click=_open_presets_folder, color="#27272a").props("dense size=sm")

            ui.switch(
                "Estimate download size before downloading (disable to avoid extra HEAD requests / rate limits)",
                value=bool(preset_store.get_setting("estimate_download_size", True)),
                on_change=lambda e: (
                    preset_store.set_setting("estimate_download_size", bool(e.value)),
                    ui.notify("Size estimation " + ("enabled." if e.value else "disabled."), type="info"),
                ),
            ).props("dense")

            with ui.row().classes("w-full gap-6 flex-wrap"):
                ui.switch(
                    "Show Map Zoom Buttons (+ / −)",
                    value=bool(preset_store.get_setting("show_zoom_buttons", True)),
                    on_change=lambda e: (
                        preset_store.set_setting("show_zoom_buttons", bool(e.value)),
                        ui.notify("Map zoom buttons " + ("shown." if e.value else "hidden."), type="info"),
                    ),
                ).props("dense")
                ui.switch(
                    "Show Bottom Lat/Lon/Value Readout",
                    value=bool(preset_store.get_setting("show_hover_hud", True)),
                    on_change=lambda e: (
                        preset_store.set_setting("show_hover_hud", bool(e.value)),
                        ui.notify("Bottom Lat/Lon readout " + ("shown." if e.value else "hidden."), type="info"),
                    ),
                ).props("dense")

        # ---- Presets, Formulas, Unified IDs & Bundles Manager ----
        with ui.card().style("width: 100%; padding: 16px; background: #18181b; border: 1px solid #27272a;"):
            with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as stabs:
                t_formulas = ui.tab("Formulas")
                t_plots = ui.tab("Plot Presets")
                t_uids = ui.tab("Unified IDs")
                t_bundles = ui.tab("Download Bundles")
                t_maps = ui.tab("Map Layers")

            with ui.tab_panels(stabs, value=t_formulas).classes("w-full").style("background: transparent;"):
                # ---- TAB 1: FORMULAS ----
                with ui.tab_panel(t_formulas).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center justify-between mb-2"):
                        ui.label("View, edit, or delete saved mathematical formulas.").style("font-size: 12px; color: #94a3b8;")
                        ui.button("+ New Formula", icon="add", on_click=lambda: _open_formula_edit_dialog(None), color="#ef4444").props("dense size=sm")
                    formulas_col = ui.column().classes("w-full gap-2")

                # ---- TAB 2: PLOT PRESETS ----
                with ui.tab_panel(t_plots).style("padding: 12px 2px;"):
                    ui.label("Multi-layer plot setups saved from /plot. Rename, inspect/edit JSON, or delete.").style(
                        "font-size: 12px; color: #94a3b8; margin-bottom: 8px;"
                    )
                    plots_col = ui.column().classes("w-full gap-2")

                # ---- TAB 3: UNIFIED PARAMETER IDS ----
                with ui.tab_panel(t_uids).style("padding: 12px 2px;"):
                    ui.label("Cross-model Unified IDs (manage full catalog dropdowns on /download or edit/remove here).").style(
                        "font-size: 12px; color: #94a3b8; margin-bottom: 8px;"
                    )
                    uids_col = ui.column().classes("w-full gap-2")

                # ---- TAB 4: DOWNLOAD BUNDLES ----
                with ui.tab_panel(t_bundles).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center justify-between mb-2"):
                        ui.label("One-click Download Bundles of Unified IDs.").style("font-size: 12px; color: #94a3b8;")
                        ui.button("+ New Bundle", icon="add", on_click=lambda: _open_bundle_edit_dialog(None), color="#ef4444").props("dense size=sm")
                    bundles_col = ui.column().classes("w-full gap-2")

                # ---- TAB 5: CUSTOM MAP TILE LAYERS ----
                with ui.tab_panel(t_maps).style("padding: 12px 2px;"):
                    with ui.row().classes("w-full items-center justify-between mb-2"):
                        ui.label("Add custom XYZ tile URLs (basemaps or overlays like borders/radar) usable in /plot.").style(
                            "font-size: 12px; color: #94a3b8;"
                        )
                        ui.button("+ Add Map Layer", icon="add", on_click=lambda: _open_map_edit_dialog(None), color="#ef4444").props("dense size=sm")
                    maps_col = ui.column().classes("w-full gap-2")

    # ---- Edit Dialogs ----
    def _open_formula_edit_dialog(orig_name: str | None):
        cur = preset_store.formulas.get(orig_name, {}) if orig_name else {}
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 540px; max-width: 95vw;"):
            ui.label("Edit Formula" if orig_name else "New Formula Preset").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Name", value=orig_name or "").props("dense outlined").classes("w-full")
            ex_in = ui.textarea(label="Expression", value=cur.get("expression", "")).props("dense outlined rows=3").classes("w-full").style("font-family: monospace;")
            un_in = ui.input(label="Units", value=cur.get("units", "")).props("dense outlined").classes("w-full")
            ds_in = ui.input(label="Description", value=cur.get("description", "")).props("dense outlined").classes("w-full")

            def _save():
                nm = (nm_in.value or "").strip()
                ex = (ex_in.value or "").strip()
                if not nm or not ex:
                    ui.notify("Name and Expression are required.", type="warning")
                    return
                if orig_name and orig_name != nm:
                    preset_store.delete_formula(orig_name)
                preset_store.upsert_formula(nm, ex, un_in.value or "", ds_in.value or "")
                dlg.close()
                render_formulas()
                ui.notify(f"Saved formula '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def _open_plot_preset_edit_dialog(orig_name: str):
        layers = preset_store.plot_presets.get(orig_name, [])
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 580px; max-width: 95vw;"):
            ui.label(f"Edit Plot Preset — {orig_name}").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Preset Name", value=orig_name).props("dense outlined").classes("w-full")
            js_in = ui.textarea(
                label="Layers JSON",
                value=json.dumps(layers, indent=2),
            ).props("dense outlined rows=12").classes("w-full").style("font-family: monospace; font-size: 12px;")

            def _save():
                nm = (nm_in.value or "").strip()
                if not nm:
                    ui.notify("Preset name cannot be empty.", type="warning")
                    return
                try:
                    parsed = json.loads(js_in.value or "[]")
                    if not isinstance(parsed, list):
                        raise ValueError("Layers JSON must be a list.")
                except Exception as exc:
                    ui.notify(f"Invalid JSON: {exc}", type="negative")
                    return
                if nm != orig_name:
                    preset_store.delete_plot_preset(orig_name)
                preset_store.upsert_plot_preset(nm, parsed)
                dlg.close()
                render_plot_presets()
                ui.notify(f"Updated plot preset '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def _open_uid_edit_dialog(orig_uid: str):
        info = preset_store.unified_ids.get(orig_uid, {})
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 580px; max-width: 95vw;"):
            ui.label(f"Edit Unified ID — {orig_uid}").style("font-size: 17px; font-weight: 700;")
            uid_in = ui.input(label="Unified ID", value=orig_uid).props("dense outlined").classes("w-full")
            lbl_in = ui.input(label="Label", value=info.get("label", orig_uid)).props("dense outlined").classes("w-full")
            json_in = ui.textarea(
                label="Models & Plot Match JSON (including scale / offset / levels)",
                value=json.dumps({"models": info.get("models", {}), "plot_match": info.get("plot_match", {})}, indent=2),
            ).props("dense outlined rows=12").classes("w-full").style("font-family: monospace; font-size: 12px;")

            def _save():
                uid = (uid_in.value or "").strip()
                if not uid:
                    ui.notify("Unified ID cannot be empty.", type="warning")
                    return
                try:
                    parsed = json.loads(json_in.value or "{}")
                    models = parsed.get("models", {})
                    pm = parsed.get("plot_match", {})
                    if not isinstance(models, dict) or not isinstance(pm, dict):
                        raise ValueError("'models' and 'plot_match' must be JSON objects.")
                except Exception as exc:
                    ui.notify(f"Invalid JSON: {exc}", type="negative")
                    return
                if uid != orig_uid:
                    preset_store.delete_unified_id(orig_uid)
                preset_store.upsert_unified_id(uid, lbl_in.value or uid, models, pm)
                dlg.close()
                render_uids()
                render_bundles()
                ui.notify(f"Saved Unified ID '{uid}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def _open_bundle_edit_dialog(orig_name: str | None):
        cur_uids = list(preset_store.download_bundles.get(orig_name, [])) if orig_name else []
        uid_opts = {u: f"{u} — {v.get('label', u)}" for u, v in preset_store.unified_ids.items()}
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 500px; max-width: 95vw;"):
            ui.label("Edit Download Bundle" if orig_name else "New Download Bundle").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Bundle Name", value=orig_name or "").props("dense outlined").classes("w-full")
            sel_in = ui.select(label="Unified IDs", options=uid_opts, multiple=True, value=cur_uids).props("dense outlined use-chips").classes("w-full")

            def _save():
                nm = (nm_in.value or "").strip()
                uids = list(sel_in.value or [])
                if not nm or not uids:
                    ui.notify("Bundle name and at least one Unified ID are required.", type="warning")
                    return
                if orig_name and orig_name != nm:
                    preset_store.delete_download_bundle(orig_name)
                preset_store.upsert_download_bundle(nm, uids)
                dlg.close()
                render_bundles()
                ui.notify(f"Saved bundle '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    # ---- List Renderers ----
    def render_formulas():
        formulas_col.clear()
        with formulas_col:
            if not preset_store.formulas:
                ui.label("No saved formulas yet.").style("font-size: 12px; color: #71717a;")
                return
            for name, info in preset_store.formulas.items():
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        u_s = f" [{info['units']}]" if info.get("units") else ""
                        ui.label(f"{name}{u_s}").style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(info.get("expression", "")).style(
                            "font-size: 11px; color: #38bdf8; font-family: monospace; word-break: break-all;"
                        )
                        if info.get("description"):
                            ui.label(info["description"]).style("font-size: 11px; color: #94a3b8;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_formula_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: (preset_store.delete_formula(n), render_formulas(), ui.notify(f"Deleted '{n}'.", type="info")),
                        ).props("flat round dense size=sm color=red-4")

    def render_plot_presets():
        plots_col.clear()
        with plots_col:
            if not preset_store.plot_presets:
                ui.label("No saved multi-layer plot presets yet. Save one from the Layers tab in /plot.").style(
                    "font-size: 12px; color: #71717a;"
                )
                return
            for name, layers in preset_store.plot_presets.items():
                summary = "  •  ".join(
                    (f"{l.get('customName') or l.get('varSpec', 'Layer')} ({'WIND' if l.get('type') == 'wind' else 'SCALAR'})")
                    for l in layers
                )
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(f"{name} ({len(layers)} layers)").style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(summary).style("font-size: 11px; color: #94a3b8;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_plot_preset_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: (preset_store.delete_plot_preset(n), render_plot_presets(), ui.notify(f"Deleted '{n}'.", type="info")),
                        ).props("flat round dense size=sm color=red-4")

    def render_uids():
        uids_col.clear()
        with uids_col:
            if not preset_store.unified_ids:
                ui.label("No Unified Parameter IDs defined.").style("font-size: 12px; color: #71717a;")
                return
            for uid, info in sorted(preset_store.unified_ids.items()):
                m_map = info.get("models") or {}
                m_parts = []
                for mname, cfg in m_map.items():
                    ex_bits = []
                    if cfg.get("scale") is not None:
                        ex_bits.append(f"×{cfg['scale']}")
                    if cfg.get("offset") is not None:
                        ex_bits.append(f"+{cfg['offset']}")
                    if cfg.get("levels"):
                        ex_bits.append(f"{len(cfg['levels'])} lvls")
                    ex_s = f" ({', '.join(ex_bits)})" if ex_bits else ""
                    m_parts.append(f"{mname}: {cfg.get('variable', '?')}{ex_s}")
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(f"{uid} — {info.get('label', uid)}").style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(" | ".join(m_parts)).style("font-size: 11px; color: #94a3b8; word-break: break-word;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda u=uid: _open_uid_edit_dialog(u)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda u=uid: (preset_store.delete_unified_id(u), render_uids(), ui.notify(f"Deleted '{u}'.", type="info")),
                        ).props("flat round dense size=sm color=red-4")

    def render_bundles():
        bundles_col.clear()
        with bundles_col:
            if not preset_store.download_bundles:
                ui.label("No Download Bundles defined.").style("font-size: 12px; color: #71717a;")
                return
            for name, uids in preset_store.download_bundles.items():
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(name).style("font-size: 13px; font-weight: 600; color: #f4f4f5;")
                        ui.label(", ".join(uids)).style("font-size: 11px; color: #38bdf8;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_bundle_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: (preset_store.delete_download_bundle(n), render_bundles(), ui.notify(f"Deleted '{n}'.", type="info")),
                        ).props("flat round dense size=sm color=red-4")

    def _open_map_edit_dialog(orig_name: str | None):
        cur = preset_store.map_layers.get(orig_name, {}) if orig_name else {}
        with ui.dialog() as dlg, ui.card().style("padding: 20px; width: 540px; max-width: 95vw;"):
            ui.label("Edit Map Tile Layer" if orig_name else "Add Custom Map Tile Layer").style("font-size: 17px; font-weight: 700;")
            nm_in = ui.input(label="Layer Name", value=orig_name or "", placeholder="e.g. Custom Dark Map").props("dense outlined").classes("w-full")
            url_in = ui.input(
                label="XYZ Tile URL ({z}/{x}/{y})",
                value=cur.get("url", ""),
                placeholder="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
            ).props("dense outlined").classes("w-full")
            with ui.row().classes("w-full gap-2"):
                mz_in = ui.number(label="Max Zoom", value=cur.get("maxZoom", 18), min=1, max=22, step=1).props("dense outlined").classes("flex-1")
                op_in = ui.number(label="Opacity (0.1–1.0)", value=cur.get("opacity", 1.0), min=0.1, max=1.0, step=0.05).props("dense outlined").classes("flex-1")
            att_in = ui.input(label="Attribution (optional)", value=cur.get("attribution", "")).props("dense outlined").classes("w-full")
            ov_sw = ui.switch("Overlay layer (stack on top of basemap, e.g. borders/labels/radar)", value=bool(cur.get("isOverlay", False))).props("dense")

            def _save():
                nm = (nm_in.value or "").strip()
                u = (url_in.value or "").strip()
                if not nm or not u:
                    ui.notify("Name and Tile URL are required.", type="warning")
                    return
                if orig_name and orig_name != nm:
                    preset_store.delete_map_layer(orig_name)
                preset_store.upsert_map_layer(
                    nm, u, att_in.value or "", int(mz_in.value or 18), float(op_in.value or 1.0), bool(ov_sw.value)
                )
                dlg.close()
                render_maps()
                ui.notify(f"Saved map layer '{nm}'.", type="positive")

            with ui.row().classes("w-full justify-end gap-2 mt-3"):
                ui.button("Cancel", on_click=dlg.close, color="#3f3f46").props("dense")
                ui.button("Save", on_click=_save, color="#ef4444").props("dense")
        dlg.open()

    def render_maps():
        maps_col.clear()
        with maps_col:
            if not preset_store.map_layers:
                ui.label("No map tile layers configured.").style("font-size: 12px; color: #71717a;")
                return
            for name, cfg in preset_store.map_layers.items():
                kind = "OVERLAY" if cfg.get("isOverlay") else "BASEMAP"
                with ui.row().classes("w-full items-center justify-between no-wrap").style(
                    "background: #1f1f23; border: 1px solid #27272a; border-radius: 6px; padding: 8px 12px;"
                ):
                    with ui.column().style("gap: 2px; flex: 1; min-width: 0;"):
                        ui.label(f"{name}  [{kind} • z≤{cfg.get('maxZoom', 18)} • {int(round(cfg.get('opacity', 1.0)*100))}%]").style(
                            "font-size: 13px; font-weight: 600; color: #f4f4f5;"
                        )
                        ui.label(cfg.get("url", "")).style("font-size: 11px; color: #38bdf8; font-family: monospace; word-break: break-all;")
                    with ui.row().classes("gap-1 no-wrap"):
                        ui.button(icon="edit", on_click=lambda n=name: _open_map_edit_dialog(n)).props("flat round dense size=sm color=grey-4")
                        ui.button(
                            icon="delete",
                            on_click=lambda n=name: (preset_store.delete_map_layer(n), render_maps(), ui.notify(f"Deleted '{n}'.", type="info")),
                        ).props("flat round dense size=sm color=red-4")

    def render_all_tabs():
        render_formulas()
        render_plot_presets()
        render_uids()
        render_bundles()
        render_maps()

    render_all_tabs()

