"""Collapsible Figure Builder Studio panel for /plot."""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from nicegui import run as run_nc, ui

from figure_builder import BUILTIN_FIGURE_LAYOUTS, FigureLayoutStore, normalize_layout
from state import file_select_open, file_select_save


ASPECT_OPTIONS = {
    "auto": "Auto (Fill)",
    "16:9": "16:9 Widescreen",
    "4:3": "4:3 Standard",
    "1:1": "1:1 Square",
    "3:2": "3:2 Photo",
    "A4-L": "A4 Landscape",
    "A4-P": "A4 Portrait",
}

FONT_OPTIONS = {
    "Segoe UI, system-ui, sans-serif": "Sans (Segoe UI)",
    "Georgia, serif": "Serif (Georgia)",
    "ui-monospace, Consolas, monospace": "Monospace",
    "Arial, Helvetica, sans-serif": "Arial",
}

FORMULA_SNIPPETS = [
    ("{model}", "Model"),
    ("{var}", "Variable"),
    ("{valid_time}", "Valid Time"),
    ("{init_time}", "Init Time"),
    ("{units}", "Units"),
    ("{mean(active):.2f}", "Mean"),
    ("{max(active):.2f}", "Max"),
    ("{min(active):.2f}", "Min"),
    ("{std(active):.2f}", "Std"),
    ("{area_mean(active):.2f}", "Area Mean"),
]


def build_studio_panel(
    ps: Any,
    layout_store: FigureLayoutStore,
    run_js: Callable[[str], Any],
    get_view_count: Callable[[], int],
) -> SimpleNamespace:
    """Mount the collapsible right-hand Figure Builder Studio panel and return its controller."""
    st = SimpleNamespace(
        panel_open=False,
        figure_active=False,
        edit_mode=True,
        layout=copy.deepcopy(BUILTIN_FIGURE_LAYOUTS["Dark Studio"]),
        selected_id=None,
        syncing_ui=False,
    )

    def _push_mode() -> None:
        run_js(
            f"window._metplotCallAll({get_view_count()}, 'setFigureMode', "
            f"{json.dumps(st.figure_active)}, {json.dumps(st.edit_mode)}, {json.dumps(st.layout)})"
        )

    def _push_edit_mode() -> None:
        run_js(f"window._metplotCallAll({get_view_count()}, 'setFigureEditMode', {json.dumps(st.edit_mode)})")

    def _push_layout() -> None:
        run_js(f"window._metplotCallAll({get_view_count()}, 'setFigureLayout', {json.dumps(st.layout)})")

    def _push_figure_patch(patch: dict[str, Any]) -> None:
        run_js(f"window._metplotCallAll({get_view_count()}, 'updateFigureConfig', {json.dumps(patch)})")

    def _push_widget_patch(wid: str, patch: dict[str, Any], refresh_list: bool = False) -> None:
        for w in st.layout.get("widgets", []):
            if w.get("id") == wid:
                if "style" in patch and isinstance(patch["style"], dict):
                    w.setdefault("style", {}).update(patch["style"])
                if "config" in patch and isinstance(patch["config"], dict):
                    w.setdefault("config", {}).update(patch["config"])
                for k, v in patch.items():
                    if k not in ("style", "config"):
                        w[k] = v
                break
        run_js(f"window._metplotCallAll({get_view_count()}, 'updateFigureWidget', {json.dumps(wid)}, {json.dumps(patch)})")
        if refresh_list:
            _render_widget_list()

    panel_col = ui.column().style(
        "width: 340px; min-width: 320px; max-width: 360px; height: 100%; "
        "background: #141418; border-left: 1px solid #27272a; padding: 10px; "
        "overflow-y: auto; gap: 10px; flex-shrink: 0;"
    )
    panel_col.set_visibility(False)

    def _layout_options() -> dict[str, str]:
        opts: dict[str, str] = {}
        for item in layout_store.list_layouts():
            tag = " [Built-in]" if item["builtin"] else " [Saved]"
            opts[item["name"]] = f"{item['name']}{tag}"
        return opts

    with panel_col:
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Figure Studio").style("font-size: 14px; font-weight: 700; color: #f8fafc;")
            with ui.row().classes("items-center gap-2"):
                def _on_edit_switch(e):
                    st.edit_mode = bool(e.value)
                    _push_edit_mode()

                edit_sw = ui.switch("Edit Handles", value=True, on_change=_on_edit_switch).props("dense color=cyan")

        ui.label(
            "Build matplotlib-style frames, drag & resize widgets, and embed live viewport formulas like {mean(tp):.1f}."
        ).style("font-size: 11px; color: #94a3b8; line-height: 1.3;")

        with ui.expansion("Layout Templates (Reusable)", icon="dashboard", value=True).classes("w-full bg-zinc-900 rounded"):
            with ui.column().classes("w-full gap-2 p-2"):
                layout_sel = ui.select(
                    options=_layout_options(),
                    value="Dark Studio",
                    label="Template",
                ).props("dense outlined").classes("w-full")

                def _refresh_layout_dropdown(select_name: str | None = None) -> None:
                    opts = _layout_options()
                    layout_sel.set_options(opts)
                    if select_name and select_name in opts:
                        layout_sel.set_value(select_name)

                def _load_selected_layout() -> None:
                    name = layout_sel.value
                    if not name:
                        return
                    try:
                        st.layout = layout_store.load_layout(str(name))
                        st.selected_id = None
                        _sync_figure_controls()
                        _render_widget_list()
                        _render_inspector()
                        _push_layout()
                        ui.notify(f"Loaded layout '{name}'", type="positive")
                    except Exception as exc:
                        ui.notify(f"Failed to load layout: {exc}", type="negative")

                def _delete_selected_layout() -> None:
                    name = str(layout_sel.value or "")
                    if not name or name in BUILTIN_FIGURE_LAYOUTS:
                        ui.notify("Built-in templates cannot be deleted.", type="warning")
                        return
                    if layout_store.delete_layout(name):
                        _refresh_layout_dropdown("Dark Studio")
                        ui.notify(f"Deleted layout '{name}'", type="info")

                with ui.row().classes("w-full gap-1"):
                    ui.button("Load", icon="download_done", on_click=_load_selected_layout, color="#2563eb").props("dense size=sm").classes("flex-1")
                    ui.button("Delete", icon="delete", on_click=_delete_selected_layout, color="#7f1d1d").props("dense size=sm")

                save_name_in = ui.input(label="Save as layout name", placeholder="e.g. Publication Dark").props("dense outlined").classes("w-full")

                def _save_current_layout() -> None:
                    name = (save_name_in.value or "").strip()
                    if not name:
                        ui.notify("Enter a layout name first.", type="warning")
                        return
                    try:
                        saved_path = layout_store.save_layout(name, st.layout)
                        _refresh_layout_dropdown(name)
                        ui.notify(f"Saved '{name}' to {saved_path.name}", type="positive")
                    except Exception as exc:
                        ui.notify(f"Save failed: {exc}", type="negative")

                async def _export_layout_json() -> None:
                    slug = (st.layout.get("name") or "figure_layout").replace(" ", "_").lower()
                    dest = await file_select_save(
                        save_filename=f"{slug}.json",
                        file_types=("MetPlot Layout (*.json)",),
                    )
                    if not dest:
                        return
                    try:
                        out = await run_nc.io_bound(layout_store.export_layout_to_file, st.layout, dest)
                        ui.notify(f"Exported shareable layout to {out.name}", type="positive")
                    except Exception as exc:
                        ui.notify(f"Export failed: {exc}", type="negative")

                async def _import_layout_json() -> None:
                    picked = await file_select_open(file_types=("MetPlot Layout (*.json)",))
                    if not picked:
                        return
                    src = picked[0] if isinstance(picked, (list, tuple)) else picked
                    try:
                        name, loaded, _ = await run_nc.io_bound(layout_store.import_layout_from_file, src)
                        st.layout = loaded
                        st.selected_id = None
                        _refresh_layout_dropdown(name)
                        _sync_figure_controls()
                        _render_widget_list()
                        _render_inspector()
                        _push_layout()
                        ui.notify(f"Imported layout '{name}'", type="positive")
                    except Exception as exc:
                        ui.notify(f"Import failed: {exc}", type="negative")

                with ui.row().classes("w-full gap-1"):
                    ui.button("Save", icon="save", on_click=_save_current_layout, color="#16a34a").props("dense size=sm").classes("flex-1")
                    ui.button("Export", icon="ios_share", on_click=_export_layout_json, color="#334155").props("dense size=sm").tooltip("Export standalone .json to share")
                    ui.button("Import", icon="file_open", on_click=_import_layout_json, color="#334155").props("dense size=sm").tooltip("Import a shared .json layout")

        with ui.expansion("Figure Frame & Axes", icon="crop_free", value=False).classes("w-full bg-zinc-900 rounded"):
            with ui.column().classes("w-full gap-2 p-2"):
                def _on_fig_change() -> None:
                    if st.syncing_ui:
                        return
                    patch = {
                        "bgColor": fig_bg_in.value or "#0f172a",
                        "aspectRatio": fig_ar_sel.value or "auto",
                        "padding": {
                            "top": max(0, int(pad_top_in.value or 0)),
                            "right": max(0, int(pad_right_in.value or 0)),
                            "bottom": max(0, int(pad_bot_in.value or 0)),
                            "left": max(0, int(pad_left_in.value or 0)),
                        },
                        "axesBorder": {
                            "width": max(0.0, float(ax_bw_in.value or 0)),
                            "color": ax_bc_in.value or "#475569",
                        },
                        "showAxisTicks": bool(ax_ticks_sw.value),
                        "axisTickColor": ax_tcol_in.value or "#cbd5e1",
                        "applyToPanelGrid": bool(panel_grid_sw.value),
                    }
                    st.layout["figure"].update(patch)
                    _push_figure_patch(patch)

                with ui.row().classes("w-full gap-2"):
                    fig_bg_in = ui.color_input(label="Outer Bg", value="#0f172a", on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")
                    fig_ar_sel = ui.select(options=ASPECT_OPTIONS, value="auto", label="Aspect", on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")

                ui.label("Outer Margins (px)").style("font-size: 11px; color: #94a3b8;")
                with ui.row().classes("w-full gap-1"):
                    pad_top_in = ui.number(label="Top", value=64, min=0, max=400, step=4, on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")
                    pad_bot_in = ui.number(label="Bottom", value=90, min=0, max=400, step=4, on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")
                with ui.row().classes("w-full gap-1"):
                    pad_left_in = ui.number(label="Left", value=28, min=0, max=400, step=4, on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")
                    pad_right_in = ui.number(label="Right", value=28, min=0, max=400, step=4, on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full gap-2"):
                    ax_bw_in = ui.number(label="Axes Border", value=1, min=0, max=8, step=0.5, on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")
                    ax_bc_in = ui.color_input(label="Border Col", value="#334155", on_change=lambda _: _on_fig_change()).props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full items-center justify-between"):
                    ax_ticks_sw = ui.switch("Lat/Lon Ticks", value=False, on_change=lambda _: _on_fig_change()).props("dense")
                    ax_tcol_in = ui.color_input(label="Tick Col", value="#cbd5e1", on_change=lambda _: _on_fig_change()).props("dense outlined").style("width: 120px;")

                panel_grid_sw = ui.switch("Wrap Panel Grid Export", value=True, on_change=lambda _: _on_fig_change()).props("dense")

        def _sync_figure_controls() -> None:
            st.syncing_ui = True
            try:
                fig = st.layout.get("figure", {})
                pad = fig.get("padding", {})
                ab = fig.get("axesBorder", {})
                fig_bg_in.set_value(fig.get("bgColor", "#0f172a"))
                fig_ar_sel.set_value(fig.get("aspectRatio", "auto"))
                pad_top_in.set_value(pad.get("top", 64))
                pad_bot_in.set_value(pad.get("bottom", 90))
                pad_left_in.set_value(pad.get("left", 28))
                pad_right_in.set_value(pad.get("right", 28))
                ax_bw_in.set_value(ab.get("width", 1))
                ax_bc_in.set_value(ab.get("color", "#334155"))
                ax_ticks_sw.set_value(bool(fig.get("showAxisTicks", False)))
                ax_tcol_in.set_value(fig.get("axisTickColor", "#cbd5e1"))
                panel_grid_sw.set_value(bool(fig.get("applyToPanelGrid", True)))
            finally:
                st.syncing_ui = False

        with ui.expansion("Add Widgets", icon="add_box", value=True).classes("w-full bg-zinc-900 rounded"):
            with ui.grid(columns=2).classes("w-full gap-1 p-2"):
                def _add_widget(wtype: str) -> None:
                    run_js(f"window._metplotCallAll({get_view_count()}, 'addFigureWidget', {json.dumps(wtype)})")

                ui.button("+ Text / Formula", icon="title", on_click=lambda: _add_widget("text"), color="#27272a").props("dense size=sm align=left")
                ui.button("+ Colorbar", icon="gradient", on_click=lambda: _add_widget("colorbar"), color="#27272a").props("dense size=sm align=left")
                ui.button("+ Image / Logo", icon="image", on_click=lambda: _add_widget("image"), color="#27272a").props("dense size=sm align=left")
                ui.button("+ Scale Bar", icon="straighten", on_click=lambda: _add_widget("scale_bar"), color="#27272a").props("dense size=sm align=left")
                ui.button("+ North Arrow", icon="navigation", on_click=lambda: _add_widget("north_arrow"), color="#27272a").props("dense size=sm align=left")
                ui.button("+ Box / Divider", icon="crop_square", on_click=lambda: _add_widget("box"), color="#27272a").props("dense size=sm align=left")

        with ui.expansion("Widget Layers", icon="layers", value=True).classes("w-full bg-zinc-900 rounded"):
            widget_list_col = ui.column().classes("w-full gap-1 p-2")

        inspector_card = ui.column().classes("w-full gap-2 p-2 bg-zinc-900 rounded")

    def _get_selected_widget() -> dict[str, Any] | None:
        if not st.selected_id:
            return None
        for w in st.layout.get("widgets", []):
            if w.get("id") == st.selected_id:
                return w
        return None

    def _render_widget_list() -> None:
        widget_list_col.clear()
        widgets = st.layout.get("widgets", [])
        if not widgets:
            with widget_list_col:
                ui.label("No widgets yet. Click '+ Add' above.").style("font-size: 11px; color: #64748b;")
            return
        with widget_list_col:
            for w in sorted(widgets, key=lambda item: item.get("zIndex", 20), reverse=True):
                wid = w["id"]
                is_sel = wid == st.selected_id
                wtype = w.get("type", "text")
                preview = wtype.replace("_", " ").title()
                if wtype == "text":
                    raw_t = str(w.get("config", {}).get("template") or "").replace("\n", " ")
                    preview = f"Text: {raw_t[:20]}" if raw_t else "Text"
                bg = "#1e293b" if is_sel else "#18181b"
                bd = "1px solid #38bdf8" if is_sel else "1px solid #27272a"
                with ui.row().style(
                    f"width: 100%; background: {bg}; border: {bd}; border-radius: 5px; "
                    "padding: 3px 6px; align-items: center; justify-content: space-between; gap: 4px; flex-wrap: nowrap;"
                ):
                    lbl = ui.label(preview).style(
                        "font-size: 11px; color: #e2e8f0; cursor: pointer; flex: 1; "
                        "overflow: hidden; text-overflow: ellipsis; white-space: nowrap;"
                    )
                    lbl.on("click", lambda _, target_id=wid: _select_widget(target_id))

                    vis = bool(w.get("visible", True))
                    lck = bool(w.get("locked", False))
                    ui.button(
                        icon="visibility" if vis else "visibility_off",
                        on_click=lambda _, target_id=wid, cur=vis: _push_widget_patch(target_id, {"visible": not cur}, refresh_list=True),
                        color="transparent",
                    ).props("flat dense size=xs")
                    ui.button(
                        icon="lock" if lck else "lock_open",
                        on_click=lambda _, target_id=wid, cur=lck: _push_widget_patch(target_id, {"locked": not cur}, refresh_list=True),
                        color="transparent",
                    ).props("flat dense size=xs")
                    ui.button(
                        icon="close",
                        on_click=lambda _, target_id=wid: run_js(
                            f"window._metplotCallAll({get_view_count()}, 'deleteFigureWidget', {json.dumps(target_id)})"
                        ),
                        color="transparent",
                    ).props("flat dense size=xs color=red")

    def _select_widget(wid: str | None) -> None:
        st.selected_id = wid
        run_js(f"window._metplotCallAll({get_view_count()}, 'selectFigureWidget', {json.dumps(wid)})")
        _render_widget_list()
        _render_inspector()

    def _render_inspector() -> None:
        inspector_card.clear()
        w = _get_selected_widget()
        with inspector_card:
            if not w:
                ui.label("Select a widget on the figure to style it.").style("font-size: 11px; color: #64748b;")
                return
            wid = w["id"]
            wtype = w.get("type", "text")
            style = w.get("style", {})
            cfg = w.get("config", {})

            with ui.row().classes("w-full items-center justify-between"):
                ui.label(f"Inspector: {wtype.replace('_', ' ').title()}").style("font-size: 12px; font-weight: 700; color: #38bdf8;")
                ui.switch(
                    "Pin to Lat/Lon",
                    value=(w.get("anchor") == "geo"),
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"anchor": "geo" if e.value else "figure"}),
                ).props("dense color=amber")

            if wtype == "text":
                tmpl_in = ui.textarea(
                    label="Text / Formula Template",
                    value=cfg.get("template", ""),
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"template": str(e.value or "")}}),
                ).props("dense outlined rows=2").classes("w-full")

                with ui.row().classes("w-full gap-1 flex-wrap"):
                    for snip, label in FORMULA_SNIPPETS:
                        def _insert_snip(s=snip, ta=tmpl_in, tid=wid):
                            nxt = (ta.value or "") + s
                            ta.set_value(nxt)
                            _push_widget_patch(tid, {"config": {"template": nxt}})

                        ui.button(label, on_click=_insert_snip, color="#27272a").props("dense size=xs no-caps")

                with ui.row().classes("w-full gap-1"):
                    ui.select(
                        options=FONT_OPTIONS,
                        value=style.get("fontFamily", "Segoe UI, system-ui, sans-serif"),
                        label="Font",
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"fontFamily": e.value}}),
                    ).props("dense outlined").classes("flex-1")
                    ui.number(
                        label="Size",
                        value=style.get("fontSize", 14),
                        min=8,
                        max=72,
                        step=1,
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"fontSize": int(e.value or 14)}}),
                    ).props("dense outlined").style("width: 72px;")

                with ui.row().classes("w-full gap-1"):
                    ui.select(
                        options={"left": "Left", "center": "Center", "right": "Right"},
                        value=style.get("align", "left"),
                        label="Align",
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"align": e.value}}),
                    ).props("dense outlined").classes("flex-1")
                    ui.select(
                        options={"400": "Regular", "600": "SemiBold", "700": "Bold"},
                        value=str(style.get("fontWeight", "700")),
                        label="Weight",
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"fontWeight": e.value}}),
                    ).props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full items-center gap-2"):
                    ui.color_input(
                        label="Text Color",
                        value=style.get("color", "#f8fafc"),
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"color": e.value}}),
                    ).props("dense outlined").classes("flex-1")
                    ui.switch(
                        "Shadow",
                        value=bool(style.get("shadow", False)),
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"shadow": bool(e.value)}}),
                    ).props("dense")

            elif wtype == "colorbar":
                layer_opts = {"active": "Active Scalar Layer"}
                for lyr in ps.layers:
                    if lyr.get("type") == "scalar":
                        layer_opts[lyr["id"]] = lyr.get("customName") or lyr.get("varKey") or lyr["id"]
                cur_bind = cfg.get("layerBind", "active")
                if cur_bind not in layer_opts:
                    cur_bind = "active"
                ui.select(
                    options=layer_opts,
                    value=cur_bind,
                    label="Bind Layer",
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"layerBind": e.value}}),
                ).props("dense outlined").classes("w-full")
                with ui.row().classes("w-full gap-1"):
                    ui.select(
                        options={"horizontal": "Horizontal", "vertical": "Vertical"},
                        value=cfg.get("orientation", "horizontal"),
                        label="Orientation",
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"orientation": e.value}}),
                    ).props("dense outlined").classes("flex-1")
                    ui.number(
                        label="Ticks",
                        value=cfg.get("ticks", 5),
                        min=2,
                        max=11,
                        step=1,
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"ticks": int(e.value or 5)}}),
                    ).props("dense outlined").style("width: 72px;")
                ui.input(
                    label="Title Template",
                    value=cfg.get("titleTemplate", "{var} ({units})"),
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"titleTemplate": str(e.value or "")}}),
                ).props("dense outlined").classes("w-full")
                with ui.row().classes("w-full gap-1"):
                    ui.color_input(
                        label="Text Color",
                        value=style.get("color", "#e2e8f0"),
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"color": e.value}}),
                    ).props("dense outlined").classes("flex-1")
                    ui.number(
                        label="Bar px",
                        value=cfg.get("barThickness", 14),
                        min=6,
                        max=40,
                        step=1,
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"barThickness": int(e.value or 14)}}),
                    ).props("dense outlined").style("width: 78px;")

            elif wtype == "image":
                async def _pick_logo(tid=wid) -> None:
                    picked = await file_select_open(file_types=("Images (*.png;*.jpg;*.jpeg;*.svg;*.webp)",))
                    if not picked:
                        return
                    fpath = Path(picked[0] if isinstance(picked, (list, tuple)) else picked)
                    raw_bytes = await run_nc.io_bound(fpath.read_bytes)
                    ext = fpath.suffix.lower().lstrip(".")
                    mime = "image/svg+xml" if ext == "svg" else f"image/{'jpeg' if ext == 'jpg' else ext}"
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    _push_widget_patch(tid, {"config": {"src": f"data:{mime};base64,{b64}"}})

                ui.button("Upload Logo / Image", icon="upload_file", on_click=_pick_logo, color="#2563eb").props("dense size=sm").classes("w-full")

            elif wtype == "scale_bar":
                with ui.row().classes("w-full gap-1"):
                    ui.select(
                        options={"km": "Kilometers (km)", "mi": "Miles (mi)"},
                        value=cfg.get("units", "km"),
                        label="Units",
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"units": e.value}}),
                    ).props("dense outlined").classes("flex-1")
                    ui.color_input(
                        label="Color",
                        value=style.get("color", "#f8fafc"),
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"color": e.value}}),
                    ).props("dense outlined").classes("flex-1")

            elif wtype == "north_arrow":
                with ui.row().classes("w-full gap-1"):
                    ui.input(
                        label="Label",
                        value=cfg.get("label", "N"),
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"label": str(e.value or "N")}}),
                    ).props("dense outlined").classes("flex-1")
                    ui.color_input(
                        label="Color",
                        value=style.get("color", "#f8fafc"),
                        on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"color": e.value}}),
                    ).props("dense outlined").classes("flex-1")

            elif wtype == "box":
                ui.select(
                    options={"rect": "Box / Card", "hline": "Horizontal Divider"},
                    value=cfg.get("shape", "rect"),
                    label="Shape",
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"config": {"shape": e.value}}),
                ).props("dense outlined").classes("w-full")

            ui.separator().classes("my-1")
            ui.label("Box & Layer Style").style("font-size: 11px; color: #94a3b8;")
            with ui.row().classes("w-full gap-1"):
                ui.color_input(
                    label="Bg Color",
                    value=style.get("bgColor", "transparent"),
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"bgColor": e.value or "transparent"}}),
                ).props("dense outlined").classes("flex-1")
                ui.button(
                    "Clear Bg",
                    on_click=lambda _, tid=wid: _push_widget_patch(tid, {"style": {"bgColor": "transparent"}}),
                    color="#27272a",
                ).props("dense size=xs")
            with ui.row().classes("w-full gap-1"):
                ui.color_input(
                    label="Border Col",
                    value=style.get("borderColor", "transparent"),
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"borderColor": e.value or "transparent"}}),
                ).props("dense outlined").classes("flex-1")
                ui.number(
                    label="Border px",
                    value=style.get("borderWidth", 0),
                    min=0,
                    max=8,
                    step=1,
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"borderWidth": float(e.value or 0)}}),
                ).props("dense outlined").style("width: 82px;")
            with ui.row().classes("w-full gap-1"):
                ui.number(
                    label="Radius",
                    value=style.get("borderRadius", 4),
                    min=0,
                    max=32,
                    step=1,
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"borderRadius": int(e.value or 0)}}),
                ).props("dense outlined").classes("flex-1")
                ui.number(
                    label="Opacity",
                    value=style.get("opacity", 1.0),
                    min=0.05,
                    max=1.0,
                    step=0.05,
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"style": {"opacity": float(e.value or 1.0)}}),
                ).props("dense outlined").classes("flex-1")
                ui.number(
                    label="Z-Order",
                    value=w.get("zIndex", 20),
                    min=1,
                    max=200,
                    step=1,
                    on_change=lambda e, tid=wid: _push_widget_patch(tid, {"zIndex": int(e.value or 20)}),
                ).props("dense outlined").classes("flex-1")

    def toggle_studio() -> bool:
        """Toggle Figure Builder Studio mode on/off without altering default full-bleed behavior."""
        st.panel_open = not st.panel_open
        st.figure_active = st.panel_open
        panel_col.set_visibility(st.panel_open)
        if st.panel_open:
            _sync_figure_controls()
            _render_widget_list()
            _render_inspector()
        _push_mode()
        return st.panel_open

    def handle_iframe_state(payload: dict[str, Any]) -> None:
        """Receive live layout/selection changes from the canvas drag/resize interactions."""
        if not isinstance(payload, dict):
            return
        if isinstance(payload.get("layout"), dict):
            st.layout = payload["layout"]
        reason = payload.get("reason", "")
        prev_sel = st.selected_id
        st.selected_id = payload.get("selectedId")
        if reason in ("add", "delete", "select", "inline_edit") or st.selected_id != prev_sel:
            _render_widget_list()
            _render_inspector()

    def get_snapshot() -> dict[str, Any]:
        """Return a serializable snapshot of the Figure Studio state for .metplot & session restore."""
        return {
            "active": bool(st.figure_active),
            "edit_mode": bool(st.edit_mode),
            "template_name": str(layout_sel.value or ""),
            "layout": copy.deepcopy(st.layout),
        }

    def apply_snapshot(snap: dict[str, Any] | None) -> bool:
        """Restore Figure Studio state from a .metplot template or saved navigation session."""
        if not isinstance(snap, dict):
            return False
        active = bool(snap.get("active", False))
        edit_mode = bool(snap.get("edit_mode", True))
        if isinstance(snap.get("layout"), dict):
            st.layout = normalize_layout(snap["layout"])
        st.figure_active = active
        st.panel_open = active
        st.edit_mode = edit_mode
        st.selected_id = None
        panel_col.set_visibility(active)
        edit_sw.set_value(edit_mode)
        tname = str(snap.get("template_name") or "")
        opts = _layout_options()
        layout_sel.set_options(opts)
        if tname and tname in opts:
            layout_sel.set_value(tname)
        _sync_figure_controls()
        _render_widget_list()
        _render_inspector()
        _push_mode()
        return active

    return SimpleNamespace(
        state=st,
        panel=panel_col,
        toggle_studio=toggle_studio,
        handle_iframe_state=handle_iframe_state,
        push_mode=_push_mode,
        get_snapshot=get_snapshot,
        apply_snapshot=apply_snapshot,
    )
