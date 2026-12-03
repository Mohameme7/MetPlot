"""Bounding-box coordinate inputs and Leaflet sync route."""

from __future__ import annotations

from nicegui import app, ui

from state import state


def update_bounding_box_from_inputs(refs: dict) -> None:
    try:
        top = float(refs["top"].value)
        bottom = float(refs["bottom"].value)
        left = float(refs["left"].value)
        right = float(refs["right"].value)
        ui.run_javascript(f"updateBoundingBoxFromInputs({top}, {bottom}, {left}, {right});")
    except (ValueError, KeyError, AttributeError):
        ui.notify("Please enter valid coordinates.")


def initialize_coords() -> None:
    labels = ["Top Latitude", "Bottom Latitude", "Left Longitude", "Right Longitude"]
    for label in labels:
        with ui.column():
            ui.label(label)
            key = label.split()[0].lower()
            state.inputs[key] = ui.input(
                on_change=lambda: update_bounding_box_from_inputs(state.inputs)
            )


@app.get("/update_coordinates/{top}/{bottom}/{left}/{right}")
def update_coordinates(top: float, bottom: float, left: float, right: float):
    if state.inputs:
        state.inputs["top"].value = str(top)
        state.inputs["bottom"].value = str(bottom)
        state.inputs["left"].value = str(left)
        state.inputs["right"].value = str(right)
    return {"message": "ok"}
