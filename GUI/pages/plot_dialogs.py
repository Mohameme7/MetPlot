"""Standalone dialog builders extracted from GUI/pages/plot.py for maintainability."""

from __future__ import annotations

import json
from types import SimpleNamespace

from nicegui import run as run_nc, ui

from state import dataset_mgr, export_mgr, file_select_save, preset_store


async def open_add_wind_dialog(ctx: SimpleNamespace) -> None:
    ps = ctx.ps
    if not ps.meta or not ps.meta["variables"]:
        ui.notify("Load a NetCDF or GRIB file first.", type="warning")
        return
    var_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
    keys = list(var_opts.keys())
    guess_u = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("u", "u10", "u100", "ugrd", "u_component_of_wind")), keys[0])
    guess_v = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("v", "v10", "v100", "vgrd", "v_component_of_wind")), keys[min(1, len(keys) - 1)])

    with ui.dialog() as wdlg, ui.card().style("padding: 20px; width: 400px;"):
        ui.label("Add Wind Vector Layer").style("font-size: 17px; font-weight: 700;")
        u_sel = ui.select(label="U-Component (East-West)", options=var_opts, value=guess_u, with_input=True).classes("w-full")
        v_sel = ui.select(label="V-Component (North-South)", options=var_opts, value=guess_v, with_input=True).classes("w-full")
        style_sel = ui.select(
            label="Vector Style",
            options={
                "arrows": "Arrows",
                "barbs": "Wind Barbs (kt)",
                "streamlines": "Animated Streamlines",
                "static_streamlines": "Static Streamlines",
            },
            value="arrows",
        ).classes("w-full")
        stream_arrows_sw = ui.switch("Streamline Arrowheads", value=False).props("dense")
        stream_arrows_sw.set_visibility(False)

        def _on_style_change(e):
            is_stream = e.value in ("streamlines", "static_streamlines")
            stream_arrows_sw.set_visibility(is_stream)
            if e.value == "static_streamlines":
                stream_arrows_sw.set_value(True)

        style_sel.on_value_change(_on_style_change)

        async def _confirm_wind():
            wl = ctx.make_wind_layer(u_sel.value, v_sel.value)
            wl["vectorStyle"] = style_sel.value
            wl["streamArrows"] = bool(stream_arrows_sw.value)
            ps.layers.append(wl)
            ps.active_id = wl["id"]
            wdlg.close()
            ctx.render_layer_stack()
            ctx.populate_style_editor()
            await ctx.sync_layers_to_gl(fit_bounds=False)
            ctx.sidebar_tabs.set_value("Style")

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancel", on_click=wdlg.close, color="#3f3f46")
            ui.button("Add Wind Layer", on_click=_confirm_wind, color="#ef4444")
    wdlg.open()


async def open_formula_dialog(ctx: SimpleNamespace) -> None:
    ps = ctx.ps
    if not ps.meta or not ps.meta["variables"]:
        ui.notify("Load a NetCDF or GRIB file first.", type="warning")
        return

    var_entries: list[tuple[str, str, str]] = []
    for v in ps.meta["variables"]:
        fname = v.get("formula_name") or v["var_name"]
        dims = []
        if len(v.get("times") or []) > 1:
            dims.append(f"time({len(v['times'])})")
        for ed in v.get("extra_dims") or []:
            dims.append(f"{ed['dim']}({len(ed['values'])})")
        dim_s = f" [{', '.join(dims)}]" if dims else ""
        var_entries.append((fname, f"{fname}{dim_s}", v.get("label") or fname))
    uid_hints = ", ".join(sorted(preset_store.unified_ids.keys()))

    with ui.dialog() as fdlg, ui.card().style("padding: 20px; width: 600px; max-width: 95vw;"):
        ui.label("Formula Builder & Saved Presets").style("font-size: 18px; font-weight: 700;")

        def _insert_token(token: str) -> None:
            cur = f_expr_in.value or ""
            sep = " " if cur and not cur[-1].isspace() and cur[-1] not in "(+-*/,[" else ""
            f_expr_in.set_value(f"{cur}{sep}{token}")

        ui.label("Click a variable to insert into formula:").style("font-size: 11px; color: #94a3b8; margin-top: 2px;")
        with ui.row().classes("w-full flex-wrap gap-1").style(
            "max-height: 110px; overflow-y: auto; padding: 6px; background: #18181b; "
            "border: 1px solid #27272a; border-radius: 6px;"
        ):
            for fname, chip_lbl, full_lbl in var_entries:
                ui.button(
                    chip_lbl,
                    on_click=lambda fn=fname: _insert_token(fn),
                    color="#27272a",
                ).props("dense no-caps size=sm").style(
                    "font-family: monospace; font-size: 11px; color: #38bdf8; padding: 2px 8px;"
                ).tooltip(full_lbl)

        ui.label(f"Unified IDs available in formulas: {uid_hints}").style("font-size: 11px; color: #a1a1aa; word-break: break-word; margin-top: 4px;")
        ui.label(
            "Functions: sqrt, log10, exp, abs, clip, where, sum/mean/std/min/max, percentile, prob, diff, cumsum, sel, isel, "
            "period_mean(x, '14d', start='0d', end='2d'), period_sum/max/min/std, time_slice(x, start='1d', end='3d'), rolling_mean(x, '24h')"
        ).style("font-size: 10px; color: #94a3b8; margin-bottom: 6px;")

        def _preset_names():
            return list(preset_store.formulas.keys())

        with ui.row().classes("w-full gap-2 items-center"):
            f_preset_sel = ui.select(label="Load Formula Preset", options=_preset_names(), value=None).props("dense outlined clearable").classes("flex-1")

            def _del_f_preset():
                if not f_preset_sel.value:
                    return
                preset_store.delete_formula(f_preset_sel.value)
                f_preset_sel.set_options(_preset_names())
                f_preset_sel.set_value(None)
                ui.notify("Formula preset deleted.", type="info")

            ui.button(icon="delete", on_click=_del_f_preset, color="#3f3f46").props("dense").tooltip("Delete selected preset")

        f_name_in = ui.input(label="Derived Parameter Name", placeholder="e.g. Reflectivity_dBZ or Total_7d_Precip").props("dense outlined").classes("w-full")
        f_expr_in = ui.textarea(
            label="Formula Expression",
            placeholder="e.g. sum(tp, dim='time') * 1000  or  where(tprate > 0, 10*log10(200*(tprate*3600)**1.6 + 1e-6), nan)",
        ).props("dense outlined rows=3").classes("w-full").style("font-family: monospace;")
        f_units_in = ui.input(label="Display Units", placeholder="e.g. dBZ, mm, m/s, %").props("dense outlined").classes("w-full")
        f_desc_lbl = ui.label("").style("font-size: 11px; color: #94a3b8;")

        def _on_pick_f_preset(e):
            if e.value and e.value in preset_store.formulas:
                item = preset_store.formulas[e.value]
                f_name_in.set_value(e.value)
                f_expr_in.set_value(item.get("expression", ""))
                f_units_in.set_value(item.get("units", ""))
                f_desc_lbl.set_text(item.get("description", ""))

        f_preset_sel.on_value_change(_on_pick_f_preset)

        def _save_f_preset():
            nm = (f_name_in.value or "").strip()
            ex = (f_expr_in.value or "").strip()
            if not nm or not ex:
                ui.notify("Enter both a Name and Expression to save.", type="warning")
                return
            preset_store.upsert_formula(nm, ex, f_units_in.value or "")
            f_preset_sel.set_options(_preset_names())
            f_preset_sel.set_value(nm)
            ui.notify(f"Saved formula preset '{nm}'.", type="positive")

        prog_box = ui.column().classes("w-full gap-1 mt-2")
        with prog_box:
            prog_lbl = ui.label("").style("font-size: 11px; color: #38bdf8; font-weight: 600;")
            prog_bar = ui.linear_progress(value=0.0, show_value=False, color="red-5").props("instant-feedback rounded")
        prog_box.set_visibility(False)

        async def _eval_and_add():
            nm = (f_name_in.value or "").strip()
            ex = (f_expr_in.value or "").strip()
            un = (f_units_in.value or "").strip()
            if not nm or not ex:
                ui.notify("Enter both a Name and Expression.", type="warning")
                return
            prog_state = {"done": 0, "total": 0, "dim": ""}

            def _on_progress(done: int, total: int, dim_name: str) -> None:
                prog_state["done"] = int(done)
                prog_state["total"] = int(total)
                prog_state["dim"] = str(dim_name)

            def _poll_progress() -> None:
                tot = prog_state["total"]
                dn = prog_state["done"]
                dm = prog_state["dim"]
                if tot > 0:
                    frac = max(0.0, min(1.0, dn / tot))
                    pct = int(round(frac * 100))
                    msg = f"Processing {dm} {dn} / {tot} ({pct}%)"
                    prog_lbl.set_text(msg)
                    prog_bar.set_value(frac)
                    ctx.set_busy(f"{nm}: {dm} {dn}/{tot} ({pct}%)")

            eval_btn.disable()
            prog_lbl.set_text(f"Evaluating '{nm}'...")
            prog_bar.set_value(0.0)
            prog_box.set_visibility(True)
            ctx.set_busy(f"Evaluating formula '{nm}'...")
            prog_timer = ui.timer(0.15, _poll_progress)
            try:
                new_key, new_meta = await run_nc.io_bound(
                    dataset_mgr.add_formula_variable, nm, ex, un, preset_store, _on_progress
                )
                ps.meta = new_meta
                ctx.refresh_var_dropdowns()
                layer = ctx.make_scalar_layer(new_key, mode=0, opacity=1.0)
                layer["customName"] = nm
                layer["formulaExpr"] = ex
                if un:
                    layer["displayUnit"] = un
                await ctx.autoscale_layer_frame(layer)
                ps.layers.append(layer)
                ps.active_id = layer["id"]
                fdlg.close()
                ctx.render_layer_stack()
                ctx.populate_style_editor()
                await ctx.sync_layers_to_gl(fit_bounds=False)
                ui.notify(f"Computed '{nm}' and added layer!", type="positive")
            except Exception as exc:
                ui.notify(f"Formula error: {exc}", type="negative")
            finally:
                prog_timer.cancel()
                prog_box.set_visibility(False)
                eval_btn.enable()
                ctx.set_busy(None)

        with ui.row().classes("w-full justify-between items-center mt-3"):
            ui.button("Save as Preset", icon="bookmark_add", on_click=_save_f_preset, color="#27272a").props("dense")
            with ui.row().classes("gap-2"):
                ui.button("Cancel", on_click=fdlg.close, color="#3f3f46").props("dense")
                eval_btn = ui.button("Evaluate & Add Layer", icon="functions", on_click=_eval_and_add, color="#ef4444").props("dense")
    fdlg.open()


async def open_save_plot_preset_dialog(ctx: SimpleNamespace) -> None:
    ps = ctx.ps
    if not ps.layers:
        ui.notify("Add at least one layer before saving a plot preset.", type="warning")
        return
    with ui.dialog() as spdlg, ui.card().style("padding: 20px; width: 400px;"):
        ui.label("Save Multi-Layer Plot Preset").style("font-size: 16px; font-weight: 700;")
        ui.label(
            "Saves your current layer stack (e.g. gh contours + tp shading + wind) so you can "
            "re-apply it across any model or forecast file."
        ).style("font-size: 11px; color: #94a3b8;")
        p_name_in = ui.input(label="Preset Name", placeholder="e.g. 500hPa GH + Total Precip").props("dense outlined").classes("w-full")

        def _confirm_save():
            nm = (p_name_in.value or "").strip()
            if not nm:
                ui.notify("Enter a preset name.", type="warning")
                return
            saved_layers = []
            for l in ps.layers:
                entry = dict(l)
                entry.pop("id", None)
                if l["type"] == "scalar":
                    vi = ctx.get_var_info(l["varKey"])
                    entry["varSpec"] = vi["var_name"] if vi else l["varKey"]
                elif l["type"] == "wind":
                    ui_v = ctx.get_var_info(l["uVarKey"])
                    vi_v = ctx.get_var_info(l["vVarKey"])
                    entry["uVarSpec"] = ui_v["var_name"] if ui_v else l["uVarKey"]
                    entry["vVarSpec"] = vi_v["var_name"] if vi_v else l["vVarKey"]
                saved_layers.append(entry)
            preset_store.upsert_plot_preset(nm, saved_layers)
            ctx.plot_preset_sel.set_options(list(preset_store.plot_presets.keys()))
            ctx.plot_preset_sel.set_value(nm)
            spdlg.close()
            ui.notify(f"Saved plot preset '{nm}' ({len(saved_layers)} layers).", type="positive")

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancel", on_click=spdlg.close, color="#3f3f46").props("dense")
            ui.button("Save Preset", on_click=_confirm_save, color="#ef4444").props("dense")
    spdlg.open()


def compute_multiview_export_layout(
    total_w: int,
    total_h: int,
    view_count: int,
    cols: int,
    *,
    gap: int = 0,
    pane_fit: str = "fill",
) -> dict[str, int | float | str]:
    """Compute even-pixel canvas and per-pane export dimensions for single or multi-view layouts."""
    n = max(1, int(view_count))
    c = max(1, int(cols))
    r = max(1, (n + c - 1) // c)
    g = max(0, int(gap)) if n > 1 else 0

    if total_w <= 0 or total_h <= 0:
        return {
            "total_w": 0,
            "total_h": 0,
            "pane_w": 0,
            "pane_h": 0,
            "cols": c,
            "rows": r,
            "gap": g,
            "aspect": 0.0,
            "pane_fit": str(pane_fit or "fill"),
        }

    out_w = max(320, (int(round(total_w)) // 2) * 2)
    out_h = max(240, (int(round(total_h)) // 2) * 2)

    cell_w = max(64, ((out_w - g * (c - 1)) // c // 2) * 2)
    cell_h = max(64, ((out_h - g * (r - 1)) // r // 2) * 2)

    fit_norm = str(pane_fit or "fill").strip().lower()
    target_ar = {"pad_16_9": 16.0 / 9.0, "pad_4_3": 4.0 / 3.0}.get(fit_norm)
    if target_ar is not None and n > 1:
        if (cell_w / max(1, cell_h)) > target_ar:
            pane_h = cell_h
            pane_w = max(64, (int(round(cell_h * target_ar)) // 2) * 2)
        else:
            pane_w = cell_w
            pane_h = max(64, (int(round(cell_w / target_ar)) // 2) * 2)
        pane_w = min(cell_w, pane_w)
        pane_h = min(cell_h, pane_h)
    else:
        pane_w = cell_w
        pane_h = cell_h

    return {
        "total_w": out_w,
        "total_h": out_h,
        "pane_w": pane_w,
        "pane_h": pane_h,
        "cols": c,
        "rows": r,
        "gap": g,
        "aspect": round(pane_w / max(1, pane_h), 2),
        "pane_fit": fit_norm,
    }


async def open_export_dialog(ctx: SimpleNamespace) -> None:
    ps = ctx.ps
    if not ps.layers:
        ui.notify("Load a dataset first before exporting.", type="warning")
        return
    ps.playing = False
    ctx.play_btn.props("icon=play_arrow")
    await ctx.push_playback()

    n_times = ps.num_times
    drawn_box = await ui.run_javascript("window._metplotCall('getRegionBounds')", timeout=10.0)
    view_box = await ui.run_javascript("window._metplotCall('getCurrentViewBounds')", timeout=10.0)
    init_box = drawn_box or view_box or [45.0, 10.0, 20.0, 60.0]

    with ui.dialog() as exp_dlg, ui.card().style("padding: 22px; width: 450px;"):
        ui.label("Export Multi-Layer Animation (Video / GIF)").style("font-size: 18px; font-weight: 700;")
        ui.label(
            "Exports all visible layers (shading, contours, wind vectors, map labels, "
            "OSM basemap & HUD) with smooth transitions."
        ).style("font-size: 12px; color: #94a3b8; margin-bottom: 8px;")

        fmt_select = ui.select(label="Output Format", options={"mp4": "MP4 Video (.mp4)", "gif": "Animated GIF (.gif)"}, value="mp4").classes("w-full")
        res_select = ui.select(
            label="Output Resolution (Device-Independent)",
            options={
                "1920x1080": "1080p Full HD (1920×1080) — 16:9",
                "1280x720": "720p HD (1280×720) — 16:9",
                "2560x1440": "1440p 2K QHD (2560×1440) — 16:9",
                "1600x1000": "Publication 16:10 (1600×1000)",
                "1920x720": "Wide Side-by-Side (1920×720) — 1×2 Friendly",
                "2560x1080": "Ultrawide 21:9 (2560×1080) — 1×2 Friendly",
                "1280x1440": "Tall Stacked (1280×1440) — 2×1 Friendly",
                "1080x1920": "Vertical 9:16 (1080×1920) — 2×1 / Mobile",
                "1440x1440": "Square 1:1 (1440×1440)",
                "window": "Current Window Size",
                "custom": "Custom Width × Height...",
            },
            value="1920x1080",
        ).classes("w-full")

        with ui.row().classes("w-full gap-2") as custom_res_row:
            custom_w_in = ui.number(label="Width (px)", value=1920, min=320, max=7680, step=2).classes("flex-1")
            custom_h_in = ui.number(label="Height (px)", value=1080, min=240, max=4320, step=2).classes("flex-1")
        custom_res_row.bind_visibility_from(res_select, "value", backward=lambda v: v == "custom")

        is_mv = ctx.mv_count() > 1
        with ui.row().classes("w-full gap-2") as mv_layout_row:
            pane_gap_sel = ui.select(
                label="Pane Gap",
                options={0: "0 px (None)", 4: "4 px", 8: "8 px (Default)", 12: "12 px", 16: "16 px"},
                value=8,
            ).classes("w-36")
            pane_fit_sel = ui.select(
                label="Pane Aspect Fit",
                options={
                    "fill": "Fill Grid (Stretch to Slot)",
                    "pad_16_9": "Keep 16:9 (Pad Margins)",
                    "pad_4_3": "Keep 4:3 (Pad Margins)",
                },
                value="fill",
            ).classes("flex-1")
        mv_layout_row.set_visibility(is_mv)

        layout_preview_lbl = ui.label("").style(
            "font-size: 11px; color: #38bdf8; font-variant-numeric: tabular-nums;"
        )

        def _current_export_layout() -> dict[str, int | float | str]:
            res_val = res_select.value or "1920x1080"
            if res_val == "window":
                raw_w, raw_h = 0, 0
            elif res_val == "custom":
                raw_w = int(custom_w_in.value or 1920)
                raw_h = int(custom_h_in.value or 1080)
            else:
                raw_w, raw_h = tuple(int(x) for x in res_val.split("x"))
            return compute_multiview_export_layout(
                raw_w,
                raw_h,
                ctx.mv_count(),
                ctx.mv_cols(),
                gap=int(pane_gap_sel.value or 0) if is_mv else 0,
                pane_fit=str(pane_fit_sel.value or "fill") if is_mv else "fill",
            )

        def _refresh_layout_preview(_=None) -> None:
            info = _current_export_layout()
            if info["total_w"] == 0:
                if is_mv:
                    layout_preview_lbl.set_text(
                        f"Output: Window size × {ctx.mv_count()} panes ({info['cols']}×{info['rows']}, gap {info['gap']}px)"
                    )
                else:
                    layout_preview_lbl.set_text("Output: Current window size")
                return
            if is_mv:
                pad_tag = ", padded" if info["pane_fit"] != "fill" else ""
                layout_preview_lbl.set_text(
                    f"Output: {info['total_w']} × {info['total_h']} px  •  "
                    f"{ctx.mv_count()} panes @ {info['pane_w']} × {info['pane_h']} ({info['aspect']:.2f}:1{pad_tag})"
                )
            else:
                layout_preview_lbl.set_text(
                    f"Output: {info['total_w']} × {info['total_h']} px ({info['aspect']:.2f}:1)"
                )

        res_select.on_value_change(_refresh_layout_preview)
        custom_w_in.on_value_change(_refresh_layout_preview)
        custom_h_in.on_value_change(_refresh_layout_preview)
        pane_gap_sel.on_value_change(_refresh_layout_preview)
        pane_fit_sel.on_value_change(_refresh_layout_preview)
        _refresh_layout_preview()
        region_mode = ui.select(
            label="Region",
            options={
                "view": "Current Map Viewport",
                "drawn": "Drawn Box (Shift+Drag)" if drawn_box else "Drawn Box (none drawn yet)",
                "custom": "Custom Lat/Lon Bounding Box",
            },
            value="drawn" if drawn_box else "view",
        ).classes("w-full")

        with ui.grid(columns=2).classes("w-full gap-2") as bbox_grid:
            exp_top = ui.number(label="Top Lat", value=init_box[0], format="%.3f")
            exp_bot = ui.number(label="Bottom Lat", value=init_box[1], format="%.3f")
            exp_left = ui.number(label="Left Lon", value=init_box[2], format="%.3f")
            exp_right = ui.number(label="Right Lon", value=init_box[3], format="%.3f")
        bbox_grid.bind_visibility_from(region_mode, "value", backward=lambda v: v == "custom")

        with ui.row().classes("w-full gap-2"):
            start_in = ui.number(label="Start Step", value=0, min=0, max=max(0, n_times - 1), step=1).classes("flex-1")
            end_in = ui.number(label="End Step", value=max(0, n_times - 1), min=0, max=max(0, n_times - 1), step=1).classes("flex-1")

        with ui.row().classes("w-full gap-2"):
            subframes_select = ui.select(
                label="Smoothness (Sub-frames/step)",
                options={1: "1 (Discrete steps)", 3: "3 (Light smooth)", 6: "6 (Smooth)", 12: "12 (Ultra smooth)"},
                value=6 if ps.smooth_interp else 1,
            ).classes("flex-1")
            fps_in = ui.number(label="Output FPS", value=24 if ps.smooth_interp else 6, min=1, max=60, step=1).classes("w-28")

        with ui.row().classes("w-full items-center gap-2"):
            include_hud_cb = ui.checkbox("Include Title, Timestamp & Colorbar HUD", value=True).classes("flex-1")
            hud_scale_sel = ui.select(
                label="HUD Scale",
                options={0.85: "0.85x Compact", 1.0: "1.0x Auto", 1.25: "1.25x Large", 1.5: "1.5x Presentation"},
                value=1.0,
            ).props("dense outlined").classes("w-36")
        hud_scale_sel.bind_visibility_from(include_hud_cb, "value")
        crop_data_cb = ui.checkbox("Crop Export to Data Box Only (no empty map margins)", value=False)
        exp_progress = ui.linear_progress(value=0).classes("w-full")
        exp_progress.set_visibility(False)
        exp_status = ui.label("").style("font-size: 12px; color: #cbd5e1;")

        async def run_export_action():
            s_idx = max(0, min(n_times - 1, int(start_in.value or 0)))
            e_idx = max(s_idx, min(n_times - 1, int(end_in.value or 0)))
            subf = max(1, int(subframes_select.value or 1))
            fps_val = max(1, min(60, int(fps_in.value or 24)))
            fmt = fmt_select.value

            bbox = None
            if region_mode.value == "drawn":
                if not drawn_box:
                    ui.notify("No Shift+Drag box drawn; using current map view.", type="warning")
                else:
                    bbox = drawn_box
            elif region_mode.value == "custom":
                bbox = [float(exp_top.value), float(exp_bot.value), float(exp_left.value), float(exp_right.value)]

            out_path = await file_select_save(
                save_filename=f"metplot_animation.{fmt}",
                file_types=(("MP4 Video (*.mp4)",) if fmt == "mp4" else ("Animated GIF (*.gif)",)),
            )
            if not out_path:
                return
            if not out_path.lower().endswith(f".{fmt}"):
                out_path += f".{fmt}"

            total_frames = (e_idx - s_idx) * subf + 1
            export_go_btn.disable()
            exp_progress.set_visibility(True)
            exp_progress.set_value(0.05)
            exp_status.set_text(f"Rendering {total_frames} multi-layer frames...")

            sid = export_mgr.start(out_path, fmt=fmt, fps=fps_val)
            layout_info = _current_export_layout()
            exp_w = int(layout_info["total_w"])
            exp_h = int(layout_info["total_h"])
            try:
                opts = {
                    "sessionId": sid,
                    "startIdx": s_idx,
                    "endIdx": e_idx,
                    "includeHud": bool(include_hud_cb.value),
                    "cropDataOnly": bool(crop_data_cb.value),
                    "bbox": bbox,
                    "subframes": subf,
                    "fps": fps_val,
                    "exportWidth": exp_w,
                    "exportHeight": exp_h,
                    "paneWidth": int(layout_info["pane_w"]),
                    "paneHeight": int(layout_info["pane_h"]),
                    "paneGap": int(layout_info["gap"]),
                    "paneFit": str(layout_info["pane_fit"]),
                    "hudScale": float(hud_scale_sel.value or 1.0),
                }
                timeout_sec = max(90.0, total_frames * 1.4 * ctx.mv_count())
                if ctx.mv_count() > 1:
                    bg_hex = "#f8fafc" if ctx.mv_ui_state.theme == "light" else "#060b16"
                    await ctx.run_js(
                        f"window._metplotExportMultiViewVideo({ctx.mv_count()}, {ctx.mv_cols()}, {json.dumps(bg_hex)}, {json.dumps(opts)})",
                        timeout=timeout_sec,
                    )
                else:
                    await ctx.run_js(f"window._metplotCall('runExport', {json.dumps(opts)})", timeout=timeout_sec)
                exp_progress.set_value(0.85)
                exp_status.set_text(f"Encoding {fmt.upper()} file...")
                saved = await run_nc.io_bound(export_mgr.finish, sid)
                exp_progress.set_value(1.0)
                exp_status.set_text(f"Saved: {saved}")
                ui.notify(f"Exported successfully to {saved}", type="positive")
            except Exception as exc:
                export_mgr.abort(sid)
                exp_status.set_text(f"Export failed: {exc}")
                ui.notify(f"Export failed: {exc}", type="negative")
            finally:
                export_go_btn.enable()

        with ui.row().classes("w-full justify-end gap-2 mt-3"):
            ui.button("Cancel", on_click=exp_dlg.close, color="#3f3f46")
            export_go_btn = ui.button("Save & Export", on_click=run_export_action, color="#ef4444")
    exp_dlg.open()


async def open_trajectory_dialog(ctx: SimpleNamespace) -> None:
    ps = ctx.ps
    has_data = bool(ps.meta and ps.meta.get("variables"))
    vars_list = ps.meta["variables"] if has_data else []
    v_opts = {v["key"]: v["label"] for v in vars_list}
    keys = list(v_opts.keys())

    def _has_multi_level(v: dict) -> bool:
        return any(len(ed.get("values") or []) >= 2 for ed in (v.get("extra_dims") or []))

    def _find_var(names: tuple[str, ...], prefer_multi: bool = True, fallback: str | None = None) -> str | None:
        if prefer_multi:
            hit = next((v["key"] for v in vars_list if v["var_name"].lower() in names and _has_multi_level(v)), None)
            if hit:
                return hit
        hit = next((v["key"] for v in vars_list if v["var_name"].lower() in names), None)
        return hit if hit is not None else fallback

    auto_u = _find_var(("u", "ugrd", "u10", "u100", "u_10m"), prefer_multi=True, fallback=keys[0] if keys else "")
    auto_v = _find_var(
        ("v", "vgrd", "v10", "v100", "v_10m"),
        prefer_multi=True,
        fallback=keys[min(1, len(keys) - 1)] if keys else "",
    )
    auto_w = _find_var(("w", "vvel", "omega", "wz", "dzdt", "vertical_velocity"), prefer_multi=True, fallback=None)

    with ui.dialog() as tdlg, ui.card().style("min-width: 500px; max-width: 580px; padding: 18px;"):
        ui.label("Trajectory & Core Tracker").style("font-size: 16px; font-weight: 700;")

        if not has_data:
            ui.label(
                "No dataset is currently loaded. Load a GRIB/NetCDF dataset first to trace air parcels or track feature cores."
            ).style("font-size: 12px; color: #cbd5e1; margin: 10px 0;")
            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                ui.button("Close", on_click=tdlg.close, color="#27272a").props("dense")
            tdlg.open()
            return

        async def _clear_trajs():
            ps.trajectories = []
            ps.layers = [l for l in ps.layers if l.get("type") != "trajectory"]
            if ps.active_id and not ctx.active_layer():
                ps.active_id = ps.layers[-1]["id"] if ps.layers else None
            ps.traj_follow_cam = False
            ctx.follow_cam_sw.set_value(False)
            ctx.follow_cam_sw.set_visibility(False)
            ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setTrajFollowCam', false)")
            ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setTrajectories', [])")
            ctx.render_layer_stack()
            ctx.populate_style_editor()
            await ctx.sync_layers_to_gl(fit_bounds=False)
            tdlg.close()
            ui.notify("Cleared all tracks & trajectories.", type="info")

        init_tab = "core" if ps.traj_cfg.get("tracker_tab") == "core" else "wind"
        with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as tracker_tabs:
            tab_wind = ui.tab("wind", label="Wind Trajectory", icon="air")
            tab_core = ui.tab("core", label="Core Tracker", icon="gps_fixed")

        with ui.tab_panels(tracker_tabs, value=init_tab).classes("w-full bg-transparent"):
            with ui.tab_panel(tab_wind).style("padding: 8px 0 0 0;"):
                ui.label(
                    "Trace 2D isobaric or 3D kinematic (U, V, ω=dp/dt) airmass trajectories with 4th-order Runge-Kutta integration."
                ).style("font-size: 11px; color: #94a3b8; margin-bottom: 6px;")

                dir_sel = ui.select(
                    label="Direction",
                    options={
                        "forward": "Forward (Where airmass goes →)",
                        "backward": "Backward (Where airmass came from ←)",
                        "both": "Both Forward & Backward (← →)",
                    },
                    value=ps.traj_cfg.get("direction", "forward"),
                ).props("dense outlined").classes("w-full")

                with ui.row().classes("w-full gap-2 mt-1"):
                    tu_sel = ui.select(
                        label="U-Wind",
                        options=v_opts,
                        value=ps.traj_cfg.get("u_key") if ps.traj_cfg.get("u_key") in v_opts else auto_u,
                        with_input=True,
                    ).props("dense outlined").classes("flex-1")
                    tv_sel = ui.select(
                        label="V-Wind",
                        options=v_opts,
                        value=ps.traj_cfg.get("v_key") if ps.traj_cfg.get("v_key") in v_opts else auto_v,
                        with_input=True,
                    ).props("dense outlined").classes("flex-1")

                saved_w = ps.traj_cfg.get("w_key")
                init_w = saved_w if (saved_w and saved_w in v_opts) else auto_w
                init_use_3d = bool(ps.traj_cfg.get("use_3d", init_w is not None))

                use_3d_sw = ui.switch(
                    "3D Vertical Motion using Omega (ω = dp/dt in Pa/s)",
                    value=init_use_3d and (init_w is not None),
                ).props("dense")

                w_row = ui.row().classes("w-full gap-2 items-center")
                with w_row:
                    tw_sel = ui.select(
                        label="Omega / Vertical Velocity (ω)",
                        options=v_opts,
                        value=init_w if init_w in v_opts else (keys[0] if keys else None),
                        with_input=True,
                    ).props("dense outlined").classes("flex-1")

                lvl_box = ui.column().classes("w-full gap-1")
                saved_dims = dict(ps.traj_cfg.get("dim_indices") or {})
                dim_state: dict[str, int] = dict(saved_dims)
                p_level_state: dict[str, object] = {"dim": None, "pressure": ps.traj_cfg.get("start_pressure_hpa")}

                def _is_pressure_dim(ed: dict) -> bool:
                    dn = str(ed.get("dim", "")).lower()
                    ul = str(ed.get("units", "")).lower()
                    return dn in ("isobaricinhpa", "isobaricinpa", "plev", "pressure", "level", "pl", "pres", "lev") or any(
                        u in ul for u in ("hpa", "pa", "mb")
                    )

                def _parse_hpa(val_str: str, units_str: str) -> float | None:
                    try:
                        v = float(val_str)
                    except (TypeError, ValueError):
                        return None
                    ul = str(units_str or "").lower()
                    if ("pa" in ul and "hpa" not in ul and "mb" not in ul) or v > 2000.0:
                        v /= 100.0
                    return v

                def _refresh_lvl():
                    lvl_box.clear()
                    dim_state.clear()
                    p_level_state["dim"] = None
                    vi = ctx.get_var_info(tu_sel.value)
                    if not vi or not vi.get("extra_dims"):
                        return
                    with lvl_box:
                        for ed in vi["extra_dims"]:
                            dn = ed["dim"]
                            vals = ed.get("values") or []
                            if not vals:
                                continue
                            is_p = _is_pressure_dim(ed)
                            opts = {i: f"{val} {ed.get('units', '')}".strip() for i, val in enumerate(vals)}
                            cur_i = int(saved_dims.get(dn, 0))
                            if is_p and p_level_state.get("pressure") is not None:
                                target_p = float(p_level_state["pressure"])
                                parsed = [_parse_hpa(v, ed.get("units", "")) for v in vals]
                                best_i = min(
                                    range(len(vals)),
                                    key=lambda idx: abs((parsed[idx] if parsed[idx] is not None else 1e9) - target_p),
                                )
                                cur_i = best_i
                            cur_i = max(0, min(len(vals) - 1, cur_i))
                            dim_state[dn] = cur_i
                            if is_p:
                                p_level_state["dim"] = dn
                                p_level_state["pressure"] = _parse_hpa(vals[cur_i], ed.get("units", ""))

                            lbl = f"Start Pressure ({dn})" if (is_p and use_3d_sw.value) else f"Level / {dn}"

                            def _make_cb(dim_name: str, is_pres: bool, dim_vals: list, dim_units: str):
                                def _cb(e):
                                    idx_v = int(e.value or 0)
                                    dim_state[dim_name] = idx_v
                                    saved_dims[dim_name] = idx_v
                                    if is_pres and 0 <= idx_v < len(dim_vals):
                                        p_level_state["pressure"] = _parse_hpa(dim_vals[idx_v], dim_units)
                                return _cb

                            ui.select(
                                label=lbl,
                                options=opts,
                                value=cur_i,
                                with_input=True,
                                on_change=_make_cb(dn, is_p, vals, ed.get("units", "")),
                            ).props("dense outlined").classes("w-full")

                def _sync_3d_vis(_=None):
                    is3 = bool(use_3d_sw.value)
                    w_row.set_visibility(is3)
                    vclust_sw.set_visibility(is3)
                    if is3 and color_sel.value == "time":
                        color_sel.set_value("pressure")
                    elif not is3 and color_sel.value in ("pressure", "omega"):
                        color_sel.set_value("time")
                    _refresh_lvl()

                with ui.row().classes("w-full gap-2 items-center mt-1"):
                    max_days_in = ui.number(
                        label="Max Days (0 = full file)",
                        value=float(ps.traj_cfg.get("max_days", 5.0)),
                        min=0,
                        max=60,
                        step=1,
                    ).props("dense outlined").classes("flex-1")
                    color_sel = ui.select(
                        label="Color Track By",
                        options={
                            "pressure": "Pressure / Altitude (hPa)",
                            "time": "Elapsed Time",
                            "speed": "Wind Speed (m/s)",
                            "omega": "Vertical Velocity ω (Pa/s)",
                        },
                        value=ps.traj_cfg.get("color_mode", "pressure" if use_3d_sw.value else "time"),
                    ).props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full gap-3 items-center"):
                    clust_sw = ui.switch("5-Parcel Cluster (±0.6°)", value=bool(ps.traj_cfg.get("cluster", False))).props("dense")
                    vclust_sw = ui.switch(
                        "Vertical Spread (±75 hPa)",
                        value=bool(ps.traj_cfg.get("vertical_cluster", False)),
                    ).props("dense")

                with ui.row().classes("w-full gap-2 items-center mt-1"):
                    prog_dlg_sw = ui.switch(
                        "Draw Line Over Time (animate track progressively as time plays)",
                        value=bool(ps.traj_cfg.get("progressive_draw", False)),
                    ).props("dense")

                trail_dlg_sel = ui.select(
                    label="Animated Trail Window",
                    options={
                        0: "Full Path (Keep Drawn)",
                        12: "Last 12 hours (Fading Tail)",
                        24: "Last 24 hours (Fading Tail)",
                        48: "Last 48 hours (Fading Tail)",
                        72: "Last 72 hours (Fading Tail)",
                    },
                    value=int(ps.traj_cfg.get("trail_hours", 0) or 0),
                ).props("dense outlined").classes("w-full")
                trail_dlg_sel.set_visibility(bool(prog_dlg_sw.value))
                prog_dlg_sw.on_value_change(lambda e: trail_dlg_sel.set_visibility(bool(e.value)))

                follow_dlg_sw = ui.switch(
                    "Follow-Cam Animation (keep map / 3D globe centered on track as time plays & exports)",
                    value=bool(ps.traj_follow_cam),
                ).props("dense")

                tu_sel.on_value_change(lambda _: _refresh_lvl())
                use_3d_sw.on_value_change(_sync_3d_vis)
                _sync_3d_vis()

                def _start_traj_pick():
                    is3 = bool(use_3d_sw.value)
                    ps.traj_follow_cam = bool(follow_dlg_sw.value)
                    ps.traj_cfg = {
                        "tracker_tab": "wind",
                        "u_key": tu_sel.value,
                        "v_key": tv_sel.value,
                        "w_key": tw_sel.value if is3 else "",
                        "use_3d": is3,
                        "direction": dir_sel.value or "forward",
                        "dim_indices": dict(dim_state),
                        "start_pressure_hpa": p_level_state.get("pressure") if is3 else None,
                        "level_dim": p_level_state.get("dim") if is3 else None,
                        "cluster": bool(clust_sw.value),
                        "vertical_cluster": bool(vclust_sw.value) if is3 else False,
                        "max_days": float(max_days_in.value or 0.0),
                        "color_mode": color_sel.value or ("pressure" if is3 else "time"),
                        "progressive_draw": bool(prog_dlg_sw.value),
                        "trail_hours": int(trail_dlg_sel.value or 0),
                    }
                    tdlg.close()
                    ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setTrajFollowCam', {json.dumps(ps.traj_follow_cam)})")
                    ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setAnalysisPickMode', 'trajectory')")
                    mode_txt = "3D Omega" if is3 else "2D"
                    ui.notify(f"Click anywhere on the map to launch the {mode_txt} air parcel trajectory!", type="info")

                with ui.row().classes("w-full justify-between items-center mt-3"):
                    ui.button("Clear All", on_click=_clear_trajs, color="#3f3f46").props("dense")
                    with ui.row().classes("gap-2"):
                        ui.button("Cancel", on_click=tdlg.close, color="#27272a").props("dense")
                        ui.button("Click Map to Trace", icon="near_me", on_click=_start_traj_pick, color="#ef4444").props("dense")

            with ui.tab_panel(tab_core).style("padding: 8px 0 0 0;"):
                ui.label(
                    "Track a moving scalar feature core (IVT core, cyclone MSLP low, vorticity max, precip core) across time."
                ).style("font-size: 11px; color: #94a3b8; margin-bottom: 6px;")

                core_cfg = getattr(ps, "core_track_cfg", None) or {}
                act_layer = ctx.active_layer()
                active_scalar_key = (
                    act_layer.get("varKey")
                    if (act_layer and act_layer.get("type") == "scalar" and act_layer.get("varKey") in v_opts)
                    else None
                )
                saved_core_var = core_cfg.get("var_key")
                auto_core_var = (
                    saved_core_var
                    if (saved_core_var and saved_core_var in v_opts)
                    else (
                        active_scalar_key
                        or _find_var(("ivt", "ivt_1000_600", "msl", "prmsl", "vo", "absv", "tp"), prefer_multi=False, fallback=keys[0] if keys else "")
                    )
                )

                core_var_sel = ui.select(
                    label="Target Scalar Variable",
                    options=v_opts,
                    value=auto_core_var,
                    with_input=True,
                ).props("dense outlined").classes("w-full")

                core_lvl_box = ui.column().classes("w-full gap-1 mt-1")
                saved_core_dims: dict[str, int] = dict(core_cfg.get("dim_indices") or {})
                if not saved_core_dims and act_layer and act_layer.get("type") == "scalar":
                    saved_core_dims = dict(act_layer.get("dimIndices") or {})
                core_dim_state: dict[str, int] = dict(saved_core_dims)

                def _refresh_core_lvl():
                    core_lvl_box.clear()
                    core_dim_state.clear()
                    vi = ctx.get_var_info(core_var_sel.value)
                    if not vi or not vi.get("extra_dims"):
                        return
                    with core_lvl_box:
                        for ed in vi["extra_dims"]:
                            dn = ed["dim"]
                            vals = ed.get("values") or []
                            if not vals:
                                continue
                            opts = {i: f"{val} {ed.get('units', '')}".strip() for i, val in enumerate(vals)}
                            cur_i = max(0, min(len(vals) - 1, int(saved_core_dims.get(dn, 0))))
                            core_dim_state[dn] = cur_i

                            def _make_core_cb(dim_name: str):
                                def _cb(e):
                                    idx_v = int(e.value or 0)
                                    core_dim_state[dim_name] = idx_v
                                    saved_core_dims[dim_name] = idx_v
                                return _cb

                            ui.select(
                                label=f"Level / {dn}",
                                options=opts,
                                value=cur_i,
                                with_input=True,
                                on_change=_make_core_cb(dn),
                            ).props("dense outlined").classes("w-full")

                core_dir_sel = ui.select(
                    label="Direction",
                    options={
                        "both": "Both Forward & Backward (← →)",
                        "forward": "Forward (Where core goes →)",
                        "backward": "Backward (Where core came from ←)",
                    },
                    value=core_cfg.get("direction", "both"),
                ).props("dense outlined").classes("w-full mt-1")

                min_like_names = {"msl", "prmsl", "pmsl", "pressure_at_mean_sea_level"}
                init_vi = ctx.get_var_info(auto_core_var)
                init_vname = str((init_vi or {}).get("var_name", "")).lower()
                init_extr = core_cfg.get("extremum") or ("min" if init_vname in min_like_names else "max")

                with ui.row().classes("w-full gap-2 mt-1"):
                    core_extr_sel = ui.select(
                        label="Feature Polarity",
                        options={
                            "max": "Maximum Core (IVT, Vort, Precip)",
                            "min": "Minimum Core (MSLP Low / Cyclone)",
                        },
                        value=init_extr,
                    ).props("dense outlined").classes("flex-1")
                    core_center_sel = ui.select(
                        label="Center Mode",
                        options={
                            "centroid": "Weighted Centroid (Smooth)",
                            "peak": "Exact Peak / Min (Sub-grid)",
                        },
                        value=core_cfg.get("track_center", "centroid"),
                    ).props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full gap-2 mt-1"):
                    core_radius_in = ui.number(
                        label="Search Radius (km)",
                        value=float(core_cfg.get("search_radius_km", 600.0)),
                        min=50,
                        max=2500,
                        step=50,
                    ).props("dense outlined").classes("flex-1")
                    saved_thr = core_cfg.get("threshold")
                    core_thresh_in = ui.input(
                        label="Cutoff Threshold (optional)",
                        placeholder="e.g. 200 for IVT, blank = none",
                        value="" if saved_thr is None else str(saved_thr),
                    ).props("dense outlined").classes("flex-1")

                with ui.row().classes("w-full gap-2 mt-1"):
                    core_max_days_in = ui.number(
                        label="Max Days (0 = full file)",
                        value=float(core_cfg.get("max_days", 0.0)),
                        min=0,
                        max=60,
                        step=1,
                    ).props("dense outlined").classes("flex-1")
                    core_color_sel = ui.select(
                        label="Color Track By",
                        options={
                            "intensity": "Core Intensity (Peak Value)",
                            "speed": "Translation Speed (m/s)",
                            "time": "Elapsed Time",
                        },
                        value=core_cfg.get("color_mode", "intensity"),
                    ).props("dense outlined").classes("flex-1")

                core_prog_sw = ui.switch(
                    "Draw Line Over Time (animate core track progressively as time plays)",
                    value=bool(core_cfg.get("progressive_draw", False)),
                ).props("dense")

                core_trail_sel = ui.select(
                    label="Animated Trail Window",
                    options={
                        0: "Full Path (Keep Drawn)",
                        12: "Last 12 hours (Fading Tail)",
                        24: "Last 24 hours (Fading Tail)",
                        48: "Last 48 hours (Fading Tail)",
                        72: "Last 72 hours (Fading Tail)",
                    },
                    value=int(core_cfg.get("trail_hours", 0) or 0),
                ).props("dense outlined").classes("w-full")
                core_trail_sel.set_visibility(bool(core_prog_sw.value))
                core_prog_sw.on_value_change(lambda e: core_trail_sel.set_visibility(bool(e.value)))

                core_follow_sw = ui.switch(
                    "Follow-Cam Animation (keep map / 3D globe centered on core as time plays & exports)",
                    value=bool(ps.traj_follow_cam),
                ).props("dense")

                def _on_core_var_change(_=None):
                    _refresh_core_lvl()
                    vi_now = ctx.get_var_info(core_var_sel.value)
                    vn_now = str((vi_now or {}).get("var_name", "")).lower()
                    if vn_now in min_like_names:
                        core_extr_sel.set_value("min")
                    elif "ivt" in vn_now:
                        core_extr_sel.set_value("max")

                core_var_sel.on_value_change(_on_core_var_change)
                _refresh_core_lvl()

                def _start_core_pick():
                    raw_thr = str(core_thresh_in.value or "").strip()
                    parsed_thr: float | None = None
                    if raw_thr:
                        try:
                            parsed_thr = float(raw_thr)
                        except ValueError:
                            ui.notify(f"Invalid cutoff threshold '{raw_thr}'. Enter a number or leave blank.", type="warning")
                            return
                    ps.traj_follow_cam = bool(core_follow_sw.value)
                    ps.traj_cfg["tracker_tab"] = "core"
                    ps.core_track_cfg = {
                        "var_key": core_var_sel.value or "",
                        "direction": core_dir_sel.value or "both",
                        "dim_indices": dict(core_dim_state),
                        "extremum": core_extr_sel.value or "max",
                        "track_center": core_center_sel.value or "centroid",
                        "search_radius_km": float(core_radius_in.value or 600.0),
                        "threshold": parsed_thr,
                        "max_days": float(core_max_days_in.value or 0.0),
                        "color_mode": core_color_sel.value or "intensity",
                        "progressive_draw": bool(core_prog_sw.value),
                        "trail_hours": int(core_trail_sel.value or 0),
                    }
                    tdlg.close()
                    ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setTrajFollowCam', {json.dumps(ps.traj_follow_cam)})")
                    ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setAnalysisPickMode', 'core_track')")
                    ui.notify("Click on or near any feature core on the map to track it!", type="info")

                with ui.row().classes("w-full justify-between items-center mt-3"):
                    ui.button("Clear All", on_click=_clear_trajs, color="#3f3f46").props("dense")
                    with ui.row().classes("gap-2"):
                        ui.button("Cancel", on_click=tdlg.close, color="#27272a").props("dense")
                        ui.button("Click Core on Map", icon="gps_fixed", on_click=_start_core_pick, color="#ef4444").props("dense")
    tdlg.open()


async def open_diff_dialog(ctx: SimpleNamespace) -> None:
    ps = ctx.ps
    if not ps.meta or not ps.meta.get("variables"):
        ui.notify("Load (or + Merge) two models/variables first.", type="warning")
        return
    v_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
    keys = list(v_opts.keys())
    with ui.dialog() as ddlg, ui.card().style("min-width: 440px; max-width: 540px; padding: 18px;"):
        ui.label("Model / Run Difference (A − B)").style("font-size: 16px; font-weight: 700;")
        ui.label("Auto-regrids B onto A's lat/lon grid (even across different models/resolutions) and plots A − B.").style("font-size: 11px; color: #94a3b8;")
        va_sel = ui.select(label="Variable A (Target Grid)", options=v_opts, value=keys[0], with_input=True).props("dense outlined").classes("w-full")
        vb_sel = ui.select(label="Variable B (Subtracted)", options=v_opts, value=keys[min(1, len(keys) - 1)], with_input=True).props("dense outlined").classes("w-full")
        name_in = ui.input(label="Layer Name (optional)", placeholder="e.g. GFS − ECMWF 500hPa").props("dense outlined").classes("w-full")

        async def _run_diff():
            if not va_sel.value or not vb_sel.value:
                return
            ctx.set_busy("Computing auto-regridded Model Diff (A − B)...")
            try:
                vk, new_meta = await run_nc.io_bound(
                    dataset_mgr.add_diff_variable, va_sel.value, vb_sel.value, None, None, (name_in.value or "").strip() or None
                )
                ps.meta = new_meta
                ctx.refresh_var_dropdowns()
                ddlg.close()
                await ctx.add_scalar_layer_action(var_key=vk, mode=0, opacity=1.0, fit=False)
                lyr = ctx.active_layer()
                if lyr and lyr.get("type") == "scalar":
                    if "RdBu_r" in ctx.all_cmap_names():
                        lyr["cmapName"] = "RdBu_r"
                    lim = max(abs(float(lyr.get("vmin", -1))), abs(float(lyr.get("vmax", 1))), 1e-4)
                    lyr["vmin"] = round(-lim, 4)
                    lyr["vmax"] = round(lim, 4)
                    if (name_in.value or "").strip():
                        lyr["customName"] = name_in.value.strip()
                    ctx.populate_style_editor()
                    await ctx.push_layer_style(lyr)
                ui.notify("Added auto-regridded Model Diff (A − B) layer!", type="positive")
            except Exception as exc:
                ui.notify(f"Diff failed: {exc}", type="negative")
            finally:
                ctx.set_busy(None)

        with ui.row().classes("w-full justify-end gap-2 mt-2"):
            ui.button("Cancel", on_click=ddlg.close, color="#3f3f46").props("dense")
            ui.button("Compute A − B", icon="difference", on_click=_run_diff, color="#ef4444").props("dense")
    ddlg.open()


async def open_ensemble_dialog(ctx: SimpleNamespace) -> None:
    ps = ctx.ps
    if not ps.meta or not ps.meta.get("variables"):
        ui.notify("Load an ensemble dataset first.", type="warning")
        return
    v_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
    active = ctx.active_layer()
    default_vk = (active.get("varKey") if active and active.get("type") == "scalar" else None) or list(v_opts.keys())[0]

    with ui.dialog() as edlg, ui.card().style("min-width: 470px; max-width: 560px; padding: 18px;"):
        ui.label("Ensemble Statistics, Probability & Spaghetti").style("font-size: 16px; font-weight: 700;")
        ev_sel = ui.select(label="Ensemble Variable", options=v_opts, value=default_vk, with_input=True).props("dense outlined").classes("w-full")

        with ui.tabs().classes("w-full").props("dense active-color=red-5 indicator-color=red-5") as etabs:
            et_stat = ui.tab("Mean / Spread / Prob %")
            et_spag = ui.tab("Spaghetti Contours")

        with ui.tab_panels(etabs, value=et_stat).classes("w-full"):
            with ui.tab_panel(et_stat).style("padding: 8px 0;"):
                stat_sel = ui.select(
                    label="Statistic",
                    options={
                        "mean": "Ensemble Mean",
                        "std": "Ensemble Spread (Std Dev σ)",
                        "prob": "Exceedance Probability (%)",
                        "min": "Ensemble Min",
                        "max": "Ensemble Max",
                    },
                    value="mean",
                ).props("dense outlined").classes("w-full mb-2")
                with ui.row().classes("w-full gap-2 items-center") as prob_row:
                    op_sel = ui.select(label="Condition", options={">": ">", ">=": "≥", "<": "<", "<=": "≤"}, value=">").props("dense outlined").style("width: 96px;")
                    thr_in = ui.number(label="Threshold (scaled unit)", value=0.0, format="%.3f").props("dense outlined").classes("flex-1")
                prob_row.set_visibility(False)
                stat_sel.on_value_change(lambda e: prob_row.set_visibility(e.value == "prob"))
                ename_in = ui.input(label="Layer Name (optional)").props("dense outlined").classes("w-full mt-1")

                async def _run_ens_stat():
                    cur = ctx.active_layer()
                    sc = float(cur.get("scale", 1.0)) if (cur and cur.get("varKey") == ev_sel.value) else 1.0
                    off = float(cur.get("offset", 0.0)) if (cur and cur.get("varKey") == ev_sel.value) else 0.0
                    ctx.set_busy(f"Computing ensemble {stat_sel.value}...")
                    try:
                        vk, new_meta = await run_nc.io_bound(
                            dataset_mgr.add_ensemble_stat_variable,
                            ev_sel.value, stat_sel.value, None, float(thr_in.value or 0.0), op_sel.value or ">", sc, off,
                            (ename_in.value or "").strip() or None,
                        )
                        ps.meta = new_meta
                        ctx.refresh_var_dropdowns()
                        edlg.close()
                        await ctx.add_scalar_layer_action(var_key=vk, mode=0, opacity=1.0, fit=False)
                        if stat_sel.value == "prob":
                            lyr = ctx.active_layer()
                            if lyr:
                                lyr["vmin"], lyr["vmax"] = 0.0, 100.0
                                lyr["displayUnit"] = "%"
                                ctx.populate_style_editor()
                                await ctx.push_layer_style(lyr)
                        ui.notify("Added Ensemble statistic layer!", type="positive")
                    except Exception as exc:
                        ui.notify(f"Ensemble stat failed: {exc}", type="negative")
                    finally:
                        ctx.set_busy(None)

                ui.button("Add Ensemble Layer", icon="layers", on_click=_run_ens_stat, color="#ef4444").props("dense").classes("w-full mt-3")

            with ui.tab_panel(et_spag).style("padding: 8px 0;"):
                ui.label("Draws one iso-contour per ensemble member (color-coded) + a bold Ensemble Mean contour on top across all projections.").style("font-size: 11px; color: #94a3b8; margin-bottom: 6px;")
                iso_in = ui.number(label="Iso-Contour Value (e.g. 5520 gpm or 1000 hPa)", value=5520.0, format="%.2f").props("dense outlined").classes("w-full")

                async def _apply_spaghetti():
                    cur = ctx.active_layer()
                    sc = float(cur.get("scale", 1.0)) if (cur and cur.get("varKey") == ev_sel.value) else 1.0
                    off = float(cur.get("offset", 0.0)) if (cur and cur.get("varKey") == ev_sel.value) else 0.0
                    didx = dict(cur.get("dimIndices") or {}) if (cur and cur.get("varKey") == ev_sel.value) else {}
                    cfg = {"enabled": True, "varKey": ev_sel.value, "isoValue": float(iso_in.value or 0.0), "dimIndices": didx, "scale": sc, "offset": off}
                    ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setSpaghettiConfig', {json.dumps(cfg)})")
                    edlg.close()
                    ui.notify(f"Spaghetti overlay enabled @ {cfg['isoValue']:g}", type="positive")

                def _clear_spaghetti():
                    ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setSpaghettiConfig', {json.dumps({'enabled': False})})")
                    edlg.close()
                    ui.notify("Spaghetti overlay cleared.", type="info")

                with ui.row().classes("w-full gap-2 mt-3"):
                    ui.button("Clear Spaghetti", on_click=_clear_spaghetti, color="#3f3f46").props("dense").classes("flex-1")
                    ui.button("Draw Spaghetti", icon="ssid_chart", on_click=_apply_spaghetti, color="#ef4444").props("dense").classes("flex-1")

        with ui.row().classes("w-full justify-end mt-2"):
            ui.button("Close", on_click=edlg.close, color="#27272a").props("dense")
    edlg.open()
