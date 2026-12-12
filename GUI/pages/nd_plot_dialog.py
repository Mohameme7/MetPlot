"""Interactive Flexible N-Dimensional Plot Studio modal dialog for MetPlot."""

from __future__ import annotations

import base64
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from nicegui import run as run_nc, ui

from nd_plotter import (
    PLOT_TYPES_1D,
    PLOT_TYPES_2D,
    REDUCER_MODES_1D,
    REDUCER_MODES_2D,
    SERIES_PALETTE,
    export_nd_slice_to_csv,
    export_nd_slices_to_netcdf,
    inspect_variable_dims,
    list_all_nd_colormaps,
    render_nd_figure,
    suggest_presets,
)
from state import custom_colormaps, dataset_mgr, file_select_save, preset_store
from theme import normalize_theme

LINE_COLOR_OPTIONS: dict[str, str] = {
    "#ffffff": "White",
    "#111827": "Black",
    "#38bdf8": "Sky Blue",
    "#ef4444": "Red",
    "#f97316": "Orange",
    "#22c55e": "Green",
    "#eab308": "Yellow",
    "#a855f7": "Purple",
    "#ec4899": "Pink",
    "#94a3b8": "Slate Gray",
}

CONTOUR_STYLE_OPTIONS: dict[str, str] = {
    "solid": "Solid",
    "dashed": "Dashed",
    "dotted": "Dotted",
    "solid_pos_dashed_neg": "Solid (+) / Dashed (−)",
}

LINE_STYLE_OPTIONS: dict[str, str] = {
    "solid": "Solid",
    "dashed": "Dashed",
    "dotted": "Dotted",
    "dashdot": "Dash-Dot",
}


def _make_default_layer(var_key: str, mode: str, idx: int, dark_mode: bool) -> dict[str, Any]:
    """Build a default layer specification dictionary for 1D or 2D N-D plotting."""
    if mode == "2d":
        ptype = "contourf" if idx == 0 else "contour"
    else:
        ptype = "line_markers" if idx == 0 else "line"
    return {
        "id": uuid.uuid4().hex[:8],
        "var_key": var_key,
        "visible": True,
        "plot_type": ptype,
        "cmap": "RdBu_r",
        "cmap_reverse": False,
        "symmetric": False,
        "levels": 16 if ptype in ("contourf", "contourf_contour") else 12,
        "contour_levels": 12,
        "vmin": "",
        "vmax": "",
        "opacity": 1.0 if idx == 0 else 0.9,
        "show_colorbar": idx == 0,
        "color": ("#ffffff" if dark_mode else "#111827") if (mode == "2d" and idx > 0) else SERIES_PALETTE[idx % len(SERIES_PALETTE)],
        "line_width": 1.2 if mode == "2d" else 2.0,
        "line_style": "solid_pos_dashed_neg" if (mode == "2d" and idx > 0) else "solid",
        "contour_labels": True,
        "right_axis": False,
    }


async def open_nd_plot_dialog(ctx: SimpleNamespace) -> None:
    """Open the Flexible N-Dimensional Plot Studio dialog on the /plot page."""
    ps = ctx.ps
    if not ps.meta or not ps.meta.get("variables"):
        ui.notify("Load a NetCDF or GRIB file first.", type="warning")
        return

    var_opts: dict[str, str] = {v["key"]: v["label"] for v in ps.meta["variables"]}
    var_keys = list(var_opts.keys())

    active = ctx.active_layer() if callable(getattr(ctx, "active_layer", None)) else None
    init_var_key = (
        active["varKey"]
        if (isinstance(active, dict) and active.get("type") == "scalar" and active.get("varKey") in var_opts)
        else var_keys[0]
    )

    dim_cache: dict[str, dict[str, Any]] = {}
    init_dim_info = await run_nc.io_bound(inspect_variable_dims, dataset_mgr, init_var_key)
    dim_cache[init_var_key] = init_dim_info

    init_presets = suggest_presets(init_dim_info)
    first_preset = init_presets[0] if init_presets else None

    cur_theme = normalize_theme(preset_store.get_setting("theme", "Dark"))
    init_dark = cur_theme != "Light"
    cmap_list = list_all_nd_colormaps(custom_colormaps)

    dims_list = init_dim_info["dims"]
    plottable_dims = [d["name"] for d in dims_list if d["size"] >= 2]
    fallback_x = plottable_dims[0] if plottable_dims else (dims_list[0]["name"] if dims_list else "")
    fallback_y = plottable_dims[1] if len(plottable_dims) > 1 else None

    init_mode = first_preset["mode"] if first_preset else ("2d" if fallback_y else "1d")
    init_x = first_preset["x_dim"] if first_preset else fallback_x
    init_y = first_preset["y_dim"] if first_preset else fallback_y
    init_controls = dict(first_preset["dim_controls"]) if first_preset else {}

    first_layer = _make_default_layer(init_var_key, init_mode, 0, init_dark)
    if first_preset and first_preset.get("plot_type"):
        first_layer["plot_type"] = first_preset["plot_type"]

    st: dict[str, Any] = {
        "mode": init_mode,
        "x_dim": init_x,
        "y_dim": init_y,
        "invert_x": bool(first_preset.get("invert_x", False)) if first_preset else False,
        "invert_y": bool(first_preset.get("invert_y", False)) if first_preset else False,
        "log_y": bool(first_preset.get("log_y", False)) if first_preset else False,
        "swap_1d": bool(first_preset.get("swap_1d", False)) if first_preset else False,
        "show_grid": True,
        "dark_mode": init_dark,
        "title": "",
        "dim_controls": init_controls,
        "axis_slices": {},
        "layers": [first_layer],
        "last_extracted": [],
        "last_title": "",
        "rendering": False,
    }

    async def _get_dim_info(vk: str) -> dict[str, Any]:
        if vk not in dim_cache:
            dim_cache[vk] = await run_nc.io_bound(inspect_variable_dims, dataset_mgr, vk)
        return dim_cache[vk]

    def _collect_union_dims() -> list[dict[str, Any]]:
        seen: set[str] = set()
        out: list[dict[str, Any]] = []
        for lyr in st["layers"]:
            info = dim_cache.get(lyr["var_key"])
            if not info:
                continue
            for d in info["dims"]:
                if d["name"] not in seen:
                    seen.add(d["name"])
                    out.append(d)
        return out

    def _ensure_dim_controls() -> None:
        all_dims = _collect_union_dims()
        for d in all_dims:
            dn = d["name"]
            if dn not in st["dim_controls"]:
                idx = d["size"] // 2
                if d["kind"] == "pressure" and d["numeric_values"]:
                    best = min(range(len(d["numeric_values"])), key=lambda i: abs(d["numeric_values"][i] - 500.0))
                    idx = best
                elif d["kind"] == "time":
                    idx = d["size"] - 1 if dn.lower() == "time" else 0
                st["dim_controls"][dn] = {
                    "mode": "slice",
                    "index": idx,
                    "start": 0,
                    "end": max(0, d["size"] - 1),
                    "step": 1,
                }
            else:
                st["dim_controls"][dn].setdefault("step", 1)
            if dn not in st["axis_slices"]:
                st["axis_slices"][dn] = {
                    "start": 0,
                    "end": max(0, d["size"] - 1),
                    "step": 1,
                }

    _ensure_dim_controls()

    with ui.dialog() as dlg, ui.card().style(
        "padding: 16px; width: 1280px; max-width: 96vw; height: 88vh; max-height: 92vh; "
        "display: flex; flex-direction: column; overflow: hidden;"
    ):
        with ui.row().classes("w-full items-center justify-between pb-2").style("border-bottom: 1px solid #27272a;"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("auto_graph", color="#ef4444").style("font-size: 22px;")
                ui.label("N-D Dimension Plot Studio").style("font-size: 17px; font-weight: 700;")
                ui.label("Arbitrary Axes · Range Reductions · Multi-Layer Plot Overlays").style("font-size: 11px; color: #94a3b8;")
            ui.button(icon="close", on_click=dlg.close, color="#27272a").props("dense flat round size=sm")

        with ui.row().classes("w-full flex-1 gap-3 mt-2").style("min-height: 0; overflow: hidden; flex-wrap: nowrap;"):
            with ui.column().style(
                "width: 410px; min-width: 340px; height: 100%; overflow-y: auto; "
                "padding-right: 8px; border-right: 1px solid #27272a;"
            ).classes("gap-2"):
                ui.label("Quick Presets").style("font-size: 11px; font-weight: 700; color: #94a3b8; text-transform: uppercase;")
                presets_row = ui.row().classes("w-full flex-wrap gap-1")

                with ui.card().classes("w-full p-2 gap-2").style("background: #18181b; border: 1px solid #27272a;"):
                    ui.label("Axes & Canvas").style("font-size: 12px; font-weight: 700;")

                    mode_toggle = ui.toggle(
                        {"2d": "2D Plot (X × Y)", "1d": "1D Plot (X Only)"},
                        value=st["mode"],
                    ).props("dense no-caps spread toggle-color=red-5").classes("w-full")

                    axes_box = ui.row().classes("w-full gap-2 items-center")

                    axis_slice_box = ui.column().classes("w-full gap-1")

                    with ui.row().classes("w-full flex-wrap gap-x-3 gap-y-1 items-center"):
                        inv_x_cb = ui.checkbox("Invert X", value=st["invert_x"]).props("dense")
                        inv_y_cb = ui.checkbox("Invert Y", value=st["invert_y"]).props("dense")
                        log_y_cb = ui.checkbox("Log Y", value=st["log_y"]).props("dense")
                        grid_cb = ui.checkbox("Grid", value=st["show_grid"]).props("dense")
                        dark_cb = ui.checkbox("Dark", value=st["dark_mode"]).props("dense")
                        swap_cb = ui.checkbox("Swap X/Y (Vertical Profile)", value=st["swap_1d"]).props("dense")

                    title_in = ui.input(
                        label="Custom Title (optional)",
                        placeholder="Auto-generated from variables & slices",
                        value=st["title"],
                    ).props("dense outlined").classes("w-full")

                with ui.card().classes("w-full p-2 gap-1").style("background: #18181b; border: 1px solid #27272a;"):
                    ui.label("Remaining Dimensions (Slice / Reduce)").style("font-size: 12px; font-weight: 700;")
                    dims_ctrl_box = ui.column().classes("w-full gap-2")

                with ui.card().classes("w-full p-2 gap-2").style("background: #18181b; border: 1px solid #27272a;"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Plot Layers (Combine Overlays)").style("font-size: 12px; font-weight: 700;")
                        add_layer_btn = ui.button("+ Add Overlay", icon="layers", color="#27272a").props("dense no-caps size=sm")
                    layers_box = ui.column().classes("w-full gap-2")

            with ui.column().classes("flex-1 h-full gap-2").style("min-width: 0; overflow: hidden;"):
                with ui.row().classes("w-full items-center justify-between gap-2"):
                    with ui.row().classes("gap-2 items-center"):
                        render_btn = ui.button("Render Plot", icon="play_arrow", color="#ef4444").props("dense no-caps")
                        status_lbl = ui.label("Ready").style("font-size: 11px; color: #94a3b8;")
                    with ui.row().classes("gap-1 items-center"):
                        exp_png_btn = ui.button("Export PNG (300 DPI)", icon="photo_camera", color="#27272a").props("dense no-caps size=sm")
                        exp_nc_btn = ui.button("Export .nc", icon="save_alt", color="#27272a").props("dense no-caps size=sm")
                        exp_csv_btn = ui.button("Export CSV", icon="table_view", color="#27272a").props("dense no-caps size=sm")

                with ui.element("div").classes("w-full flex-1 flex items-center justify-center relative").style(
                    "min-height: 220px; background: #0b1120; border: 1px solid #27272a; border-radius: 8px; overflow: auto; padding: 8px;"
                ):
                    preview_img = ui.image("").style("max-width: 100%; max-height: 100%; object-fit: contain;")
                    busy_spinner = ui.spinner(size="lg", color="red-5").style("position: absolute;")
                    busy_spinner.set_visibility(False)

                stats_box = ui.row().classes("w-full flex-wrap gap-2").style(
                    "padding: 6px 8px; background: #18181b; border: 1px solid #27272a; border-radius: 6px; font-size: 11px;"
                )

        def _build_spec() -> dict[str, Any]:
            st["invert_x"] = bool(inv_x_cb.value)
            st["invert_y"] = bool(inv_y_cb.value)
            st["log_y"] = bool(log_y_cb.value)
            st["show_grid"] = bool(grid_cb.value)
            st["dark_mode"] = bool(dark_cb.value)
            st["swap_1d"] = bool(swap_cb.value)
            st["title"] = str(title_in.value or "")
            return {
                "mode": st["mode"],
                "x_dim": st["x_dim"],
                "y_dim": st["y_dim"] if st["mode"] == "2d" else None,
                "invert_x": st["invert_x"],
                "invert_y": st["invert_y"],
                "log_y": st["log_y"],
                "swap_1d": st["swap_1d"],
                "show_grid": st["show_grid"],
                "title": st["title"],
                "dim_controls": st["dim_controls"],
                "axis_slices": {
                    "x": dict(st["axis_slices"].get(st["x_dim"], {})) if st["x_dim"] else {},
                    "y": dict(st["axis_slices"].get(st["y_dim"], {})) if (st["mode"] == "2d" and st["y_dim"]) else {},
                },
                "layers": st["layers"],
            }

        async def _render_plot() -> None:
            if st["rendering"]:
                return
            st["rendering"] = True
            render_btn.disable()
            busy_spinner.set_visibility(True)
            status_lbl.set_text("Rendering...")
            try:
                spec = _build_spec()
                res = await run_nc.io_bound(
                    render_nd_figure,
                    spec,
                    dataset_mgr,
                    custom_colormaps,
                    140,
                    bool(st["dark_mode"]),
                )
                b64 = base64.b64encode(res["png_bytes"]).decode("ascii")
                preview_img.set_source(f"data:image/png;base64,{b64}")
                st["last_extracted"] = res["extracted"]
                st["last_title"] = res["title"]
                status_lbl.set_text(f"Rendered {len(res['summary'])} layer(s)")

                stats_box.clear()
                with stats_box:
                    for row in res["summary"]:
                        unit_s = f" {row['units']}" if row["units"] else ""
                        sh_s = "×".join(str(x) for x in row["shape"])
                        ui.label(
                            f"{row['var_name']} ({row['plot_type']}, {sh_s}): "
                            f"min={row['min']:.3g}, max={row['max']:.3g}, mean={row['mean']:.3g}{unit_s}"
                        ).style("font-family: monospace; color: #cbd5e1;")
            except Exception as exc:
                status_lbl.set_text(f"Error: {exc}")
                ui.notify(f"N-D Plot error: {exc}", type="negative")
            finally:
                busy_spinner.set_visibility(False)
                render_btn.enable()
                st["rendering"] = False

        def _render_axes_controls() -> None:
            all_dims = _collect_union_dims()
            plottable = [d for d in all_dims if d["size"] >= 2]
            dim_opts = {d["name"]: f"{d['name']} ({d['size']})" for d in (plottable or all_dims)}
            dim_names = list(dim_opts.keys())

            if st["x_dim"] not in dim_opts and dim_names:
                st["x_dim"] = dim_names[0]
            if st["mode"] == "2d":
                if not st["y_dim"] or st["y_dim"] not in dim_opts or st["y_dim"] == st["x_dim"]:
                    alt = [n for n in dim_names if n != st["x_dim"]]
                    st["y_dim"] = alt[0] if alt else None

            swap_cb.set_visibility(st["mode"] == "1d")
            axes_box.clear()
            with axes_box:
                def _on_x_change(e):
                    st["x_dim"] = e.value
                    if st["mode"] == "2d" and st["y_dim"] == st["x_dim"]:
                        alt = [n for n in dim_names if n != st["x_dim"]]
                        st["y_dim"] = alt[0] if alt else None
                    _render_axes_controls()
                    _render_remaining_dims()

                ui.select(
                    label="X-Axis Dim",
                    options=dim_opts,
                    value=st["x_dim"],
                    on_change=_on_x_change,
                ).props("dense outlined").classes("flex-1")

                if st["mode"] == "2d":
                    def _on_y_change(e):
                        st["y_dim"] = e.value
                        y_meta = next((d for d in all_dims if d["name"] == st["y_dim"]), None)
                        if y_meta and y_meta["kind"] == "pressure":
                            inv_y_cb.set_value(True)
                            log_y_cb.set_value(True)
                        _render_axes_controls()
                        _render_remaining_dims()

                    ui.select(
                        label="Y-Axis Dim",
                        options=dim_opts,
                        value=st["y_dim"],
                        on_change=_on_y_change,
                    ).props("dense outlined").classes("flex-1")

            axis_slice_box.clear()
            axis_pairs = [("X", st["x_dim"])]
            if st["mode"] == "2d" and st["y_dim"]:
                axis_pairs.append(("Y", st["y_dim"]))
            with axis_slice_box:
                for axis_lbl, adim in axis_pairs:
                    dmeta = next((d for d in all_dims if d["name"] == adim), None)
                    if not dmeta:
                        continue
                    max_i = max(0, dmeta["size"] - 1)
                    aspec = st["axis_slices"].setdefault(adim, {"start": 0, "end": max_i, "step": 1})
                    aspec["start"] = max(0, min(max_i, int(aspec.get("start", 0))))
                    aspec["end"] = max(0, min(max_i, int(aspec.get("end", max_i))))
                    aspec["step"] = max(1, int(aspec.get("step", 1)))
                    val_opts = {i: lbl for i, lbl in enumerate(dmeta["labels"])}
                    with ui.row().classes("w-full gap-1 items-center no-wrap"):
                        ui.label(f"{axis_lbl}:").style("font-size: 11px; font-weight: 700; color: #94a3b8; width: 16px;")
                        ui.select(
                            label="From",
                            options=val_opts,
                            value=aspec["start"],
                            on_change=lambda e, dn=adim: st["axis_slices"][dn].__setitem__("start", int(e.value)),
                        ).props("dense outlined").classes("flex-1")
                        ui.select(
                            label="To",
                            options=val_opts,
                            value=aspec["end"],
                            on_change=lambda e, dn=adim: st["axis_slices"][dn].__setitem__("end", int(e.value)),
                        ).props("dense outlined").classes("flex-1")
                        ui.number(
                            label="Step",
                            value=aspec["step"],
                            min=1,
                            max=max(1, dmeta["size"] // 2),
                            on_change=lambda e, dn=adim: st["axis_slices"][dn].__setitem__("step", max(1, int(e.value or 1))),
                        ).props("dense outlined").style("width: 66px;")

        def _render_remaining_dims() -> None:
            _ensure_dim_controls()
            all_dims = _collect_union_dims()
            active_axes = {st["x_dim"]}
            if st["mode"] == "2d" and st["y_dim"]:
                active_axes.add(st["y_dim"])

            mode_opts = REDUCER_MODES_2D if st["mode"] == "2d" else REDUCER_MODES_1D
            dims_ctrl_box.clear()
            remaining = [d for d in all_dims if d["name"] not in active_axes]
            with dims_ctrl_box:
                if not remaining:
                    ui.label("All dimensions are mapped to X/Y axes.").style("font-size: 11px; color: #71717a;")
                    return
                for d in remaining:
                    dn = d["name"]
                    ctrl = st["dim_controls"][dn]
                    if st["mode"] == "2d" and ctrl.get("mode") == "series":
                        ctrl["mode"] = "slice"
                    val_opts = {i: lbl for i, lbl in enumerate(d["labels"])}
                    max_i = max(0, d["size"] - 1)
                    ctrl["index"] = max(0, min(max_i, int(ctrl.get("index", 0))))
                    ctrl["start"] = max(0, min(max_i, int(ctrl.get("start", 0))))
                    ctrl["end"] = max(0, min(max_i, int(ctrl.get("end", max_i))))

                    with ui.column().classes("w-full gap-1 p-1.5").style(
                        "background: #111114; border: 1px solid #27272a; border-radius: 6px;"
                    ):
                        with ui.row().classes("w-full items-center justify-between gap-2"):
                            ui.label(f"{dn} ({d['size']})").style("font-size: 11px; font-weight: 600; color: #38bdf8;")

                            def _on_rmode(e, dim_name: str = dn):
                                st["dim_controls"][dim_name]["mode"] = e.value
                                _render_remaining_dims()

                            ui.select(
                                options=mode_opts,
                                value=ctrl["mode"],
                                on_change=_on_rmode,
                            ).props("dense outlined").style("width: 175px;")

                        if ctrl["mode"] == "slice":
                            ui.select(
                                label="Value",
                                options=val_opts,
                                value=ctrl["index"],
                                on_change=lambda e, dim_name=dn: st["dim_controls"][dim_name].__setitem__("index", int(e.value)),
                            ).props("dense outlined").classes("w-full")
                        else:
                            with ui.row().classes("w-full gap-1 items-center no-wrap"):
                                ui.select(
                                    label="From",
                                    options=val_opts,
                                    value=ctrl["start"],
                                    on_change=lambda e, dim_name=dn: st["dim_controls"][dim_name].__setitem__("start", int(e.value)),
                                ).props("dense outlined").classes("flex-1")
                                ui.select(
                                    label="To",
                                    options=val_opts,
                                    value=ctrl["end"],
                                    on_change=lambda e, dim_name=dn: st["dim_controls"][dim_name].__setitem__("end", int(e.value)),
                                ).props("dense outlined").classes("flex-1")
                                ui.number(
                                    label="Step",
                                    value=max(1, int(ctrl.get("step", 1))),
                                    min=1,
                                    max=max(1, d["size"]),
                                    on_change=lambda e, dim_name=dn: st["dim_controls"][dim_name].__setitem__("step", max(1, int(e.value or 1))),
                                ).props("dense outlined").style("width: 66px;")
                            if ctrl["mode"] == "series":
                                ui.label("Overlays up to 24 curves across From..To using Step.").style("font-size: 10px; color: #94a3b8;")

        def _render_presets_bar() -> None:
            presets_row.clear()
            primary_vk = st["layers"][0]["var_key"]
            info = dim_cache.get(primary_vk)
            if not info:
                return
            plist = suggest_presets(info)
            with presets_row:
                for p in plist:
                    async def _apply_preset(preset: dict[str, Any] = p):
                        st["mode"] = preset["mode"]
                        mode_toggle.set_value(preset["mode"])
                        st["x_dim"] = preset["x_dim"]
                        st["y_dim"] = preset["y_dim"]
                        st["invert_x"] = bool(preset.get("invert_x", False))
                        st["invert_y"] = bool(preset.get("invert_y", False))
                        st["log_y"] = bool(preset.get("log_y", False))
                        st["swap_1d"] = bool(preset.get("swap_1d", False))
                        inv_x_cb.set_value(st["invert_x"])
                        inv_y_cb.set_value(st["invert_y"])
                        log_y_cb.set_value(st["log_y"])
                        swap_cb.set_value(st["swap_1d"])
                        for dk, dv in (preset.get("dim_controls") or {}).items():
                            st["dim_controls"][dk] = dict(dv)
                        valid_types = PLOT_TYPES_2D if st["mode"] == "2d" else PLOT_TYPES_1D
                        for i_l, lyr in enumerate(st["layers"]):
                            if i_l == 0 and preset.get("plot_type") in valid_types:
                                lyr["plot_type"] = preset["plot_type"]
                            elif lyr["plot_type"] not in valid_types:
                                lyr["plot_type"] = ("contourf" if i_l == 0 else "contour") if st["mode"] == "2d" else "line"
                        _render_axes_controls()
                        _render_remaining_dims()
                        _render_layers_ui()
                        await _render_plot()

                    ui.button(p["label"], on_click=_apply_preset, color="#27272a").props("dense no-caps size=xs").style(
                        "font-size: 11px; padding: 2px 8px;"
                    )

        def _render_layers_ui() -> None:
            layers_box.clear()
            pt_opts = PLOT_TYPES_2D if st["mode"] == "2d" else PLOT_TYPES_1D
            with layers_box:
                for idx, lyr in enumerate(st["layers"]):
                    if lyr["plot_type"] not in pt_opts:
                        lyr["plot_type"] = ("contourf" if idx == 0 else "contour") if st["mode"] == "2d" else "line"

                    with ui.card().classes("w-full p-2 gap-1.5").style("background: #111114; border: 1px solid #27272a;"):
                        with ui.row().classes("w-full items-center justify-between gap-1"):
                            ui.checkbox(
                                f"Layer {idx + 1}",
                                value=bool(lyr.get("visible", True)),
                                on_change=lambda e, l=lyr: l.__setitem__("visible", bool(e.value)),
                            ).props("dense").style("font-weight: 600; font-size: 12px;")
                            with ui.row().classes("gap-0.5"):
                                if idx > 0:
                                    def _move_up(i: int = idx):
                                        st["layers"][i - 1], st["layers"][i] = st["layers"][i], st["layers"][i - 1]
                                        _render_layers_ui()
                                    ui.button(icon="arrow_upward", on_click=_move_up, color="#27272a").props("dense flat size=xs")
                                if idx < len(st["layers"]) - 1:
                                    def _move_dn(i: int = idx):
                                        st["layers"][i + 1], st["layers"][i] = st["layers"][i], st["layers"][i + 1]
                                        _render_layers_ui()
                                    ui.button(icon="arrow_downward", on_click=_move_dn, color="#27272a").props("dense flat size=xs")
                                if len(st["layers"]) > 1:
                                    def _del_layer(i: int = idx):
                                        st["layers"].pop(i)
                                        _render_axes_controls()
                                        _render_remaining_dims()
                                        _render_layers_ui()
                                    ui.button(icon="delete", on_click=_del_layer, color="#3f3f46").props("dense flat size=xs")

                        async def _on_var_change(e, l: dict[str, Any] = lyr, is_primary: bool = (idx == 0)):
                            l["var_key"] = e.value
                            await _get_dim_info(e.value)
                            _ensure_dim_controls()
                            if is_primary:
                                _render_presets_bar()
                            _render_axes_controls()
                            _render_remaining_dims()

                        ui.select(
                            label="Variable",
                            options=var_opts,
                            value=lyr["var_key"],
                            on_change=_on_var_change,
                            with_input=True,
                        ).props("dense outlined").classes("w-full")

                        def _on_ptype_change(e, l: dict[str, Any] = lyr):
                            l["plot_type"] = e.value
                            _render_layers_ui()

                        ui.select(
                            label="Plot Type",
                            options=pt_opts,
                            value=lyr["plot_type"],
                            on_change=_on_ptype_change,
                        ).props("dense outlined").classes("w-full")

                        pt = lyr["plot_type"]
                        if st["mode"] == "2d" and pt in ("contourf", "contourf_contour", "pcolormesh"):
                            with ui.row().classes("w-full gap-1 items-center"):
                                ui.select(
                                    label="Colormap",
                                    options=cmap_list,
                                    value=lyr["cmap"] if lyr["cmap"] in cmap_list else "RdBu_r",
                                    on_change=lambda e, l=lyr: l.__setitem__("cmap", e.value),
                                    with_input=True,
                                ).props("dense outlined").classes("flex-1")
                                ui.checkbox(
                                    "Rev",
                                    value=bool(lyr.get("cmap_reverse", False)),
                                    on_change=lambda e, l=lyr: l.__setitem__("cmap_reverse", bool(e.value)),
                                ).props("dense")
                                ui.checkbox(
                                    "±0",
                                    value=bool(lyr.get("symmetric", False)),
                                    on_change=lambda e, l=lyr: l.__setitem__("symmetric", bool(e.value)),
                                ).props("dense").tooltip("Symmetric range around 0")
                            with ui.row().classes("w-full gap-1 items-center"):
                                ui.input(
                                    label="vmin",
                                    value=str(lyr.get("vmin", "")),
                                    placeholder="auto",
                                    on_change=lambda e, l=lyr: l.__setitem__("vmin", e.value),
                                ).props("dense outlined").classes("flex-1")
                                ui.input(
                                    label="vmax",
                                    value=str(lyr.get("vmax", "")),
                                    placeholder="auto",
                                    on_change=lambda e, l=lyr: l.__setitem__("vmax", e.value),
                                ).props("dense outlined").classes("flex-1")
                                if pt in ("contourf", "contourf_contour"):
                                    ui.number(
                                        label="Fill Lvls",
                                        value=int(lyr.get("levels", 16)),
                                        min=3,
                                        max=60,
                                        on_change=lambda e, l=lyr: l.__setitem__("levels", int(e.value or 16)),
                                    ).props("dense outlined").style("width: 78px;")
                            with ui.row().classes("w-full gap-2 items-center"):
                                ui.number(
                                    label="Opacity",
                                    value=float(lyr.get("opacity", 1.0)),
                                    min=0.1,
                                    max=1.0,
                                    step=0.1,
                                    on_change=lambda e, l=lyr: l.__setitem__("opacity", float(e.value or 1.0)),
                                ).props("dense outlined").style("width: 90px;")
                                ui.checkbox(
                                    "Colorbar",
                                    value=bool(lyr.get("show_colorbar", idx == 0)),
                                    on_change=lambda e, l=lyr: l.__setitem__("show_colorbar", bool(e.value)),
                                ).props("dense")

                        if st["mode"] == "2d" and pt in ("contour", "contourf_contour"):
                            with ui.row().classes("w-full gap-1 items-center"):
                                ui.select(
                                    label="Line Color",
                                    options=LINE_COLOR_OPTIONS,
                                    value=lyr["color"] if lyr["color"] in LINE_COLOR_OPTIONS else "#ffffff",
                                    on_change=lambda e, l=lyr: l.__setitem__("color", e.value),
                                ).props("dense outlined").classes("flex-1")
                                ui.select(
                                    label="Line Style",
                                    options=CONTOUR_STYLE_OPTIONS,
                                    value=lyr["line_style"] if lyr["line_style"] in CONTOUR_STYLE_OPTIONS else "solid",
                                    on_change=lambda e, l=lyr: l.__setitem__("line_style", e.value),
                                ).props("dense outlined").classes("flex-1")
                            with ui.row().classes("w-full gap-1 items-center"):
                                lvl_key = "contour_levels" if pt == "contourf_contour" else "levels"
                                ui.number(
                                    label="Line Lvls",
                                    value=int(lyr.get(lvl_key, 12)),
                                    min=3,
                                    max=60,
                                    on_change=lambda e, l=lyr, k=lvl_key: l.__setitem__(k, int(e.value or 12)),
                                ).props("dense outlined").style("width: 82px;")
                                ui.number(
                                    label="Width",
                                    value=float(lyr.get("line_width", 1.0)),
                                    min=0.4,
                                    max=4.0,
                                    step=0.2,
                                    on_change=lambda e, l=lyr: l.__setitem__("line_width", float(e.value or 1.0)),
                                ).props("dense outlined").style("width: 78px;")
                                ui.checkbox(
                                    "Labels",
                                    value=bool(lyr.get("contour_labels", True)),
                                    on_change=lambda e, l=lyr: l.__setitem__("contour_labels", bool(e.value)),
                                ).props("dense")

                        if st["mode"] == "1d":
                            with ui.row().classes("w-full gap-1 items-center"):
                                ui.select(
                                    label="Color",
                                    options=LINE_COLOR_OPTIONS,
                                    value=lyr["color"] if lyr["color"] in LINE_COLOR_OPTIONS else "#38bdf8",
                                    on_change=lambda e, l=lyr: l.__setitem__("color", e.value),
                                ).props("dense outlined").classes("flex-1")
                                ui.select(
                                    label="Style",
                                    options=LINE_STYLE_OPTIONS,
                                    value=lyr["line_style"] if lyr["line_style"] in LINE_STYLE_OPTIONS else "solid",
                                    on_change=lambda e, l=lyr: l.__setitem__("line_style", e.value),
                                ).props("dense outlined").classes("flex-1")
                            with ui.row().classes("w-full gap-2 items-center"):
                                ui.number(
                                    label="Width",
                                    value=float(lyr.get("line_width", 2.0)),
                                    min=0.5,
                                    max=6.0,
                                    step=0.5,
                                    on_change=lambda e, l=lyr: l.__setitem__("line_width", float(e.value or 2.0)),
                                ).props("dense outlined").style("width: 82px;")
                                ui.number(
                                    label="Opacity",
                                    value=float(lyr.get("opacity", 1.0)),
                                    min=0.1,
                                    max=1.0,
                                    step=0.1,
                                    on_change=lambda e, l=lyr: l.__setitem__("opacity", float(e.value or 1.0)),
                                ).props("dense outlined").style("width: 82px;")
                                if idx > 0:
                                    ui.checkbox(
                                        "Right Y-Axis",
                                        value=bool(lyr.get("right_axis", False)),
                                        on_change=lambda e, l=lyr: l.__setitem__("right_axis", bool(e.value)),
                                    ).props("dense")

        def _on_mode_toggle(e) -> None:
            st["mode"] = str(e.value or "2d")
            valid = PLOT_TYPES_2D if st["mode"] == "2d" else PLOT_TYPES_1D
            for i_l, lyr in enumerate(st["layers"]):
                if lyr["plot_type"] not in valid:
                    lyr["plot_type"] = ("contourf" if i_l == 0 else "contour") if st["mode"] == "2d" else ("line_markers" if i_l == 0 else "line")
            _render_axes_controls()
            _render_remaining_dims()
            _render_layers_ui()

        async def _add_overlay_layer() -> None:
            next_vk = var_keys[min(len(st["layers"]), len(var_keys) - 1)]
            await _get_dim_info(next_vk)
            st["layers"].append(_make_default_layer(next_vk, st["mode"], len(st["layers"]), bool(dark_cb.value)))
            _ensure_dim_controls()
            _render_axes_controls()
            _render_remaining_dims()
            _render_layers_ui()

        async def _export_png_action() -> None:
            dest = await file_select_save(save_filename="metplot_nd_plot.png", file_types=("PNG Image (*.png)",))
            if not dest:
                return
            if not dest.lower().endswith(".png"):
                dest += ".png"
            try:
                spec = _build_spec()
                res = await run_nc.io_bound(
                    render_nd_figure,
                    spec,
                    dataset_mgr,
                    custom_colormaps,
                    300,
                    bool(st["dark_mode"]),
                )
                Path(dest).write_bytes(res["png_bytes"])
                ui.notify(f"Saved 300 DPI PNG to {Path(dest).name}", type="positive")
            except Exception as exc:
                ui.notify(f"PNG export failed: {exc}", type="negative")

        async def _export_nc_action() -> None:
            if not st["last_extracted"]:
                ui.notify("Render a plot first before exporting NetCDF.", type="warning")
                return
            dest = await file_select_save(save_filename="metplot_nd_slice.nc", file_types=("NetCDF4 (*.nc)",))
            if not dest:
                return
            if not dest.lower().endswith(".nc"):
                dest += ".nc"
            try:
                await run_nc.io_bound(export_nd_slices_to_netcdf, st["last_extracted"], dest)
                ui.notify(f"Saved NetCDF to {Path(dest).name}", type="positive")
            except Exception as exc:
                ui.notify(f"NetCDF export failed: {exc}", type="negative")

        async def _export_csv_action() -> None:
            if not st["last_extracted"]:
                ui.notify("Render a plot first before exporting CSV.", type="warning")
                return
            dest = await file_select_save(save_filename="metplot_nd_slice.csv", file_types=("CSV (*.csv)",))
            if not dest:
                return
            if not dest.lower().endswith(".csv"):
                dest += ".csv"
            try:
                await run_nc.io_bound(export_nd_slice_to_csv, st["last_extracted"][0], dest)
                ui.notify(f"Saved CSV to {Path(dest).name}", type="positive")
            except Exception as exc:
                ui.notify(f"CSV export failed: {exc}", type="negative")

        mode_toggle.on_value_change(_on_mode_toggle)
        add_layer_btn.on_click(_add_overlay_layer)
        render_btn.on_click(_render_plot)
        exp_png_btn.on_click(_export_png_action)
        exp_nc_btn.on_click(_export_nc_action)
        exp_csv_btn.on_click(_export_csv_action)

        _render_presets_bar()
        _render_axes_controls()
        _render_remaining_dims()
        _render_layers_ui()

    dlg.open()
    await _render_plot()
