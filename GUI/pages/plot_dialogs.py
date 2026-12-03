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
            options={"arrows": "Arrows", "barbs": "Wind Barbs (kt)", "streamlines": "Animated Streamlines"},
            value="arrows",
        ).classes("w-full")

        async def _confirm_wind():
            wl = ctx.make_wind_layer(u_sel.value, v_sel.value)
            wl["vectorStyle"] = style_sel.value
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

    var_hints = []
    for v in ps.meta["variables"]:
        dims = []
        if len(v.get("times") or []) > 1:
            dims.append(f"time({len(v['times'])})")
        for ed in v.get("extra_dims") or []:
            dims.append(f"{ed['dim']}({len(ed['values'])})")
        dim_s = f" [{', '.join(dims)}]" if dims else ""
        var_hints.append(f"{v['var_name']}{dim_s}")
    uid_hints = ", ".join(sorted(preset_store.unified_ids.keys()))

    with ui.dialog() as fdlg, ui.card().style("padding: 20px; width: 580px; max-width: 95vw;"):
        ui.label("Formula Builder & Saved Presets").style("font-size: 18px; font-weight: 700;")
        ui.label(f"Loaded vars: {', '.join(var_hints)}").style("font-size: 11px; color: #38bdf8; word-break: break-word;")
        ui.label(f"Unified IDs available in formulas: {uid_hints}").style("font-size: 11px; color: #a1a1aa; word-break: break-word;")
        ui.label(
            "Functions: sqrt, log10, exp, abs, clip, where, sum(x, dim='time'), mean(x, dim='number'), "
            "std, min, max, percentile(x, 90, dim='number'), prob(x > 10, dim='number'), diff(x, dim='time'), cumsum, sel, isel"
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

        async def _eval_and_add():
            nm = (f_name_in.value or "").strip()
            ex = (f_expr_in.value or "").strip()
            un = (f_units_in.value or "").strip()
            if not nm or not ex:
                ui.notify("Enter both a Name and Expression.", type="warning")
                return
            ctx.set_busy(f"Evaluating formula '{nm}'...")
            try:
                new_key, new_meta = await run_nc.io_bound(
                    dataset_mgr.add_formula_variable, nm, ex, un, preset_store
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
                ctx.set_busy(None)

        with ui.row().classes("w-full justify-between items-center mt-3"):
            ui.button("Save as Preset", icon="bookmark_add", on_click=_save_f_preset, color="#27272a").props("dense")
            with ui.row().classes("gap-2"):
                ui.button("Cancel", on_click=fdlg.close, color="#3f3f46").props("dense")
                ui.button("Evaluate & Add Layer", icon="functions", on_click=_eval_and_add, color="#ef4444").props("dense")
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

        include_hud_cb = ui.checkbox("Include Title, Timestamp & Colorbar HUD", value=True)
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
            try:
                opts = {"sessionId": sid, "startIdx": s_idx, "endIdx": e_idx, "includeHud": bool(include_hud_cb.value), "bbox": bbox, "subframes": subf}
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
    if not ps.meta or not ps.meta.get("variables"):
        ui.notify("Load a dataset with U and V wind components first.", type="warning")
        return
    v_opts = {v["key"]: v["label"] for v in ps.meta["variables"]}
    keys = list(v_opts.keys())
    auto_u = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("u", "u10", "u100", "ugrd", "u_10m")), keys[0])
    auto_v = next((v["key"] for v in ps.meta["variables"] if v["var_name"].lower() in ("v", "v10", "v100", "vgrd", "v_10m")), keys[min(1, len(keys) - 1)])

    with ui.dialog() as tdlg, ui.card().style("min-width: 440px; max-width: 520px; padding: 18px;"):
        ui.label("Air Parcel Trajectory Follower (RK4)").style("font-size: 16px; font-weight: 700;")
        ui.label(
            "Trace where an airmass travels (Forward) or came from (Backward) using 4th-order Runge-Kutta wind advection."
        ).style("font-size: 11px; color: #94a3b8; margin-bottom: 4px;")

        dir_sel = ui.select(
            label="Direction",
            options={"forward": "Forward (Where airmass goes →)", "backward": "Backward (Where airmass came from ←)", "both": "Both Forward & Backward (← →)"},
            value=ps.traj_cfg.get("direction", "forward"),
        ).props("dense outlined").classes("w-full")

        with ui.row().classes("w-full gap-2"):
            tu_sel = ui.select(label="U-Wind", options=v_opts, value=ps.traj_cfg.get("u_key") if ps.traj_cfg.get("u_key") in v_opts else auto_u, with_input=True).props("dense outlined").classes("flex-1")
            tv_sel = ui.select(label="V-Wind", options=v_opts, value=ps.traj_cfg.get("v_key") if ps.traj_cfg.get("v_key") in v_opts else auto_v, with_input=True).props("dense outlined").classes("flex-1")

        lvl_box = ui.column().classes("w-full gap-1")
        lvl_state = {"dim": None, "idx": 0}

        def _refresh_lvl():
            lvl_box.clear()
            vi = ctx.get_var_info(tu_sel.value)
            if vi and vi.get("extra_dims"):
                ed = vi["extra_dims"][0]
                lvl_state["dim"] = ed["dim"]
                opts = {i: f"{val} {ed.get('units', '')}".strip() for i, val in enumerate(ed["values"])}
                with lvl_box:
                    ui.select(
                        label=f"Level / {ed['dim']}",
                        options=opts,
                        value=0,
                        with_input=True,
                        on_change=lambda e: lvl_state.__setitem__("idx", int(e.value or 0)),
                    ).props("dense outlined").classes("w-full")
            else:
                lvl_state["dim"] = None

        tu_sel.on_value_change(lambda _: _refresh_lvl())
        _refresh_lvl()

        with ui.row().classes("w-full gap-2 items-center mt-1"):
            max_days_in = ui.number(label="Max Days (0 = full file)", value=float(ps.traj_cfg.get("max_days", 5.0)), min=0, max=60, step=1).props("dense outlined").classes("flex-1")
            clust_sw = ui.switch("5-Parcel Cluster (±0.6°)", value=bool(ps.traj_cfg.get("cluster", False))).props("dense")

        follow_dlg_sw = ui.switch(
            "Follow-Cam Animation (keep map / 3D globe centered on parcel as time plays & exports)",
            value=bool(ps.traj_follow_cam),
        ).props("dense")

        def _start_traj_pick():
            ps.traj_follow_cam = bool(follow_dlg_sw.value)
            ps.traj_cfg = {
                "u_key": tu_sel.value,
                "v_key": tv_sel.value,
                "direction": dir_sel.value or "forward",
                "dim_indices": ({lvl_state["dim"]: lvl_state["idx"]} if lvl_state["dim"] else {}),
                "cluster": bool(clust_sw.value),
                "max_days": float(max_days_in.value or 0.0),
            }
            tdlg.close()
            ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setTrajFollowCam', {json.dumps(ps.traj_follow_cam)})")
            ctx.run_js(f"window._metplotCallAll({ctx.mv_count()}, 'setAnalysisPickMode', 'trajectory')")
            ui.notify("Click anywhere on the map to launch the air parcel trajectory!", type="info")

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
            ui.notify("Cleared all trajectories.", type="info")

        with ui.row().classes("w-full justify-between items-center mt-3"):
            ui.button("Clear All", on_click=_clear_trajs, color="#3f3f46").props("dense")
            with ui.row().classes("gap-2"):
                ui.button("Cancel", on_click=tdlg.close, color="#27272a").props("dense")
                ui.button("Click Map to Trace", icon="near_me", on_click=_start_traj_pick, color="#ef4444").props("dense")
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
