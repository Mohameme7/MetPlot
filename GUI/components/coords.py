"""Bounding-box coordinate inputs, quick region presets, and Leaflet map sync."""

from __future__ import annotations

from typing import Callable

from nicegui import app, ui

from state import state


REGION_PRESETS: dict[str, tuple[float, float, float, float] | None] = {
    "Global": None,
    "N. America": (65.0, 15.0, -140.0, -52.0),
    "Europe": (72.0, 34.0, -15.0, 45.0),
    "MENA": (42.0, 10.0, 24.0, 65.0),
    "E. Asia": (55.0, 15.0, 95.0, 150.0),
    "Tropics": (25.0, -25.0, -180.0, 180.0),
    "S. America": (15.0, -56.0, -85.0, -32.0),
}


def update_bounding_box_from_inputs(refs: dict) -> None:
    """Sync the Leaflet rectangle on the embedded map from coordinate input fields."""
    vals = [str(refs[k].value or "").strip() for k in ("top", "bottom", "left", "right")]
    if all(v == "" for v in vals):
        ui.run_javascript("if (typeof clearBoundingBoxes === 'function') clearBoundingBoxes();")
        return
    if any(v == "" for v in vals):
        return
    try:
        top, bottom, left, right = (float(v) for v in vals)
        if bottom >= top:
            return
        ui.run_javascript(f"if (typeof updateBoundingBoxFromInputs === 'function') updateBoundingBoxFromInputs({top}, {bottom}, {left}, {right});")
    except (ValueError, KeyError, AttributeError):
        ui.notify("Please enter valid numeric coordinates.", type="warning")


def clear_subregion_inputs(
    refs: dict | None = None,
    on_change_cb: Callable[[], None] | None = None,
) -> None:
    """Clear all four subregion coordinate inputs and remove any drawn box on the map."""
    target = refs if refs is not None else state.inputs
    for key in ("top", "bottom", "left", "right"):
        if key in target and target[key] is not None:
            target[key].set_value("")
    ui.run_javascript("if (typeof clearBoundingBoxes === 'function') clearBoundingBoxes();")
    if on_change_cb is not None:
        on_change_cb()


def apply_region_preset(
    preset_name: str,
    refs: dict | None = None,
    on_change_cb: Callable[[], None] | None = None,
) -> None:
    """Apply a named geographic bounding-box preset or clear for Global."""
    target = refs if refs is not None else state.inputs
    bounds = REGION_PRESETS.get(preset_name)
    if bounds is None:
        clear_subregion_inputs(target, on_change_cb=on_change_cb)
        return
    top, bottom, left, right = bounds
    for key, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if key in target and target[key] is not None:
            target[key].set_value(f"{val:g}")
    update_bounding_box_from_inputs(target)
    if on_change_cb is not None:
        on_change_cb()


def render_region_presets(
    inputs_ref: dict | None = None,
    on_change_cb: Callable[[], None] | None = None,
) -> None:
    """Render a compact row of 1-click geographic region preset buttons."""
    with ui.row().classes("w-full items-center gap-1 flex-wrap"):
        ui.label("Quick Regions:").style("font-size: 11px; font-weight: 600; color: #94a3b8; margin-right: 2px;")
        for name in REGION_PRESETS:
            ui.button(
                name,
                on_click=lambda n=name: apply_region_preset(n, inputs_ref, on_change_cb=on_change_cb),
                color="#27272a",
            ).props("dense no-caps size=xs outline").style("color: #cbd5e1; border-color: #3f3f46;")


def initialize_coords(on_change_cb: Callable[[], None] | None = None) -> dict[str, ui.input]:
    """Render Top/Bottom/Left/Right coordinate inputs plus Clear button and map-draw sync."""
    fields = (
        ("top", "Top Lat (°N)", "e.g. 55"),
        ("bottom", "Bottom Lat (°N)", "e.g. 15"),
        ("left", "Left Lon (°E)", "e.g. -15"),
        ("right", "Right Lon (°E)", "e.g. 45"),
    )
    local_inputs: dict[str, ui.input] = {}

    def _on_any_change() -> None:
        update_bounding_box_from_inputs(local_inputs)
        if on_change_cb is not None:
            on_change_cb()

    with ui.row().classes("w-full items-center gap-2 flex-wrap"):
        for key, label, placeholder in fields:
            inp = ui.input(
                label=label,
                placeholder=placeholder,
                on_change=lambda _: _on_any_change(),
            ).props("dense outlined").style("flex: 1 1 105px; min-width: 96px;")
            local_inputs[key] = inp
            state.inputs[key] = inp

        ui.button(
            "Clear",
            icon="clear",
            on_click=lambda: clear_subregion_inputs(local_inputs, on_change_cb=on_change_cb),
            color="#3f3f46",
        ).props("dense outline size=sm no-caps").tooltip("Clear subregion coordinates & map box")

    def _on_coords_drawn(e) -> None:
        data = e.args or {}
        for key in ("top", "bottom", "left", "right"):
            if key in data and key in local_inputs:
                local_inputs[key].set_value(str(data[key]))
        if on_change_cb is not None:
            on_change_cb()

    ui.on("metplot_coords_drawn", _on_coords_drawn)
    return local_inputs


@app.get("/update_coordinates/{top}/{bottom}/{left}/{right}")
def update_coordinates(top: float, bottom: float, left: float, right: float) -> dict[str, str]:
    """Legacy GET endpoint keeping state.inputs synchronized with drawn map bounds."""
    if state.inputs:
        for key, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
            if key in state.inputs and state.inputs[key] is not None:
                state.inputs[key].value = str(val)
    return {"message": "ok"}
