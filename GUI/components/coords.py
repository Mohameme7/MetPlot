"""Bounding-box coordinate inputs and Leaflet sync route."""

from __future__ import annotations

from nicegui import app, ui

from state import state


def update_bounding_box_from_inputs(refs: dict) -> None:
    vals = [str(refs[k].value or "").strip() for k in ("top", "bottom", "left", "right")]
    if all(v == "" for v in vals):
        ui.run_javascript("if (typeof clearBoundingBoxes === 'function') clearBoundingBoxes();")
        return
    if any(v == "" for v in vals):
        return
    try:
        top, bottom, left, right = (float(v) for v in vals)
        ui.run_javascript(f"updateBoundingBoxFromInputs({top}, {bottom}, {left}, {right});")
    except (ValueError, KeyError, AttributeError):
        ui.notify("Please enter valid coordinates.")


def clear_subregion_inputs() -> None:
    for key in ("top", "bottom", "left", "right"):
        if key in state.inputs and state.inputs[key] is not None:
            state.inputs[key].set_value("")
    ui.run_javascript("if (typeof clearBoundingBoxes === 'function') clearBoundingBoxes();")


def initialize_coords() -> None:
    labels = ["Top Latitude", "Bottom Latitude", "Left Longitude", "Right Longitude"]
    for label in labels:
        with ui.column():
            ui.label(label)
            key = label.split()[0].lower()
            state.inputs[key] = ui.input(
                on_change=lambda: update_bounding_box_from_inputs(state.inputs)
            )
    with ui.column().style("justify-content: flex-end; padding-bottom: 4px;"):
        ui.button(
            "Clear Subregion",
            icon="clear",
            on_click=clear_subregion_inputs,
            color="#3f3f46",
        ).props("dense outline size=sm").tooltip("Clear Top/Bottom/Left/Right coordinates & map box")


@app.get("/update_coordinates/{top}/{bottom}/{left}/{right}")
def update_coordinates(top: float, bottom: float, left: float, right: float):
    if state.inputs:
        state.inputs["top"].value = str(top)
        state.inputs["bottom"].value = str(bottom)
        state.inputs["left"].value = str(left)
        state.inputs["right"].value = str(right)
    return {"message": "ok"}
