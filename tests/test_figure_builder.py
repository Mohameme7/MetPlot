"""Unit tests for Figure Builder per-file layout presets and live label formula evaluation."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import numpy as np
import xarray as xr

GUI_DIR = str(Path(__file__).resolve().parents[1] / "GUI")
if GUI_DIR not in sys.path:
    sys.path.insert(0, GUI_DIR)

from figure_builder import BUILTIN_FIGURE_LAYOUTS, FigureLayoutStore, LabelFormulaEngine
from plotting_backend import VariableEntry
from presets_and_formulas import PresetStore


class _StubDatasetManager:
    """Minimal DatasetManager stub backed by an in-memory xarray Dataset."""

    def __init__(self, ds: xr.Dataset) -> None:
        self._lock = threading.RLock()
        self.file_path = "sample_run.nc"
        self.datasets = [ds]
        self.variables = {
            "tp": VariableEntry(
                key="tp",
                var_name="tp",
                ds_index=0,
                group_name="",
                label="Total Precipitation",
                units="m",
                lat_dim="latitude",
                lon_dim="longitude",
                time_dim="time",
                level_dim=None,
                times=["2026-12-05 00:00 UTC", "2026-12-05 06:00 UTC"],
                levels=[],
                level_units="",
                extra_dims=[],
            )
        }

    @staticmethod
    def _slice_extra_dims(da: xr.DataArray, entry: VariableEntry, dim_indices=None, level_idx: int = 0) -> xr.DataArray:
        return da

    def resolve_var_for_preset(self, uid: str, preset_store: PresetStore):
        if uid == "tp":
            return "tp", {}
        return None, {}


def _make_sample_ds() -> xr.Dataset:
    lats = np.array([0.0, 10.0, 20.0, 30.0])
    lons = np.array([0.0, 10.0, 20.0, 30.0])
    step0 = np.array(
        [
            [1.0, 1.0, 2.0, 2.0],
            [1.0, 1.0, 2.0, 2.0],
            [10.0, 10.0, 20.0, 20.0],
            [10.0, 10.0, 20.0, 20.0],
        ],
        dtype=np.float32,
    )
    step1 = step0 * 2.0
    da = xr.DataArray(
        np.stack([step0, step1], axis=0),
        dims=("time", "latitude", "longitude"),
        coords={"time": [0, 1], "latitude": lats, "longitude": lons},
        name="tp",
    )
    return xr.Dataset({"tp": da})


def test_per_file_layout_store_and_sharing(tmp_path: Path) -> None:
    presets_file = tmp_path / "user_presets.json"
    layouts_dir = tmp_path / "figure_layouts"
    pstore = PresetStore(path=presets_file)
    lstore = FigureLayoutStore(pstore, layouts_dir=layouts_dir)

    names = [item["name"] for item in lstore.list_layouts()]
    assert "Dark Studio" in names
    assert "Publication Light" in names

    custom = BUILTIN_FIGURE_LAYOUTS["Dark Studio"]
    saved_path = lstore.save_layout("My Forecast Card", custom)
    assert saved_path.exists()
    assert saved_path.parent == layouts_dir
    assert "My Forecast Card" in pstore.figure_layouts
    raw_presets = json.loads(presets_file.read_text(encoding="utf-8"))
    assert raw_presets["figure_layouts"]["My Forecast Card"] == str(saved_path)

    loaded = lstore.load_layout("My Forecast Card")
    assert loaded["name"] == "My Forecast Card"
    assert len(loaded["widgets"]) == len(custom["widgets"])

    shared_path = tmp_path / "shared_from_friend.json"
    lstore.export_layout_to_file(loaded, shared_path)
    assert shared_path.exists()

    imp_name, imp_layout, imp_saved = lstore.import_layout_from_file(shared_path, name_override="Friend Theme")
    assert imp_name == "Friend Theme"
    assert imp_saved.exists()
    assert "Friend Theme" in pstore.figure_layouts
    assert imp_layout["figure"]["bgColor"] == custom["figure"]["bgColor"]

    assert lstore.delete_layout("Friend Theme") is True
    assert not imp_saved.exists()
    assert "Friend Theme" not in pstore.figure_layouts


def test_label_formula_viewport_raw_and_time_updates(tmp_path: Path) -> None:
    ds = _make_sample_ds()
    dm = _StubDatasetManager(ds)
    pstore = PresetStore(path=tmp_path / "user_presets.json")
    engine = LabelFormulaEngine()

    templates = {
        "title": "{var} ({units}) | {valid_time}",
        "mean_raw": "Mean: {mean(tp):.2f}",
        "mean_mm": "Mean mm: {mean(active) * 1000:.0f} mm",
        "full_vs_view": "Full: {mean(full_tp):.2f}",
        "point": "Pt: {at(tp, 20, 20):.1f}",
        "unsafe": "{__import__('os').system('echo hi')}",
    }

    south_west_bbox = [15.0, -5.0, -5.0, 15.0]
    out0 = engine.evaluate_templates(
        templates,
        dm,
        preset_store=pstore,
        active_var_key="tp",
        time_idx=0,
        bbox=south_west_bbox,
    )
    assert out0["title"] == "Total Precipitation (m) | 2026-12-05 00:00 UTC"
    assert out0["mean_raw"] == "Mean: 1.00"
    assert out0["mean_mm"] == "Mean mm: 1000 mm"
    assert out0["full_vs_view"] == "Full: 8.25"
    assert out0["unsafe"].startswith("[err:")

    north_east_bbox = [35.0, 15.0, 15.0, 35.0]
    out1 = engine.evaluate_templates(
        templates,
        dm,
        preset_store=pstore,
        active_var_key="tp",
        time_idx=1,
        bbox=north_east_bbox,
    )
    assert out1["title"] == "Total Precipitation (m) | 2026-12-05 06:00 UTC"
    assert out1["mean_raw"] == "Mean: 40.00"
    assert out1["point"] == "Pt: 40.0"
