"""Unit tests for GUI UX helpers: colormap gradients, recent files/projects, backups, and region presets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

GUI_DIR = str(Path(__file__).resolve().parents[1] / "GUI")
if GUI_DIR not in sys.path:
    sys.path.insert(0, GUI_DIR)

from plotting_backend import (
    BUILTIN_COLORMAPS,
    build_stops_from_editor,
    cmap_stops_to_css_gradient,
    generate_cpt_text,
    parse_cpt_text,
    reverse_cmap_stops,
    stops_to_editor_points,
)
from presets_and_formulas import PresetStore


def test_session_publication_survives_interruption_and_late_saves(tmp_path: Path, monkeypatch) -> None:
    store = PresetStore(tmp_path / "presets.json")
    path = tmp_path / "example.nc"
    path.touch()
    first = {"loaded_files": [str(path)], "time_float": 1.5}
    final = dict(first, time_float=7.25)
    store.persist_plot_session(first)

    def fail_replace(*args):
        raise OSError("Interrupted save")

    with monkeypatch.context() as ctx:
        ctx.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="Interrupted save"):
            store.persist_plot_session(final)
    assert store.load_last_session()["time_float"] == 1.5
    store.persist_plot_session(final, closing=True)
    store.persist_plot_session(first)
    assert store.load_last_session()["time_float"] == 7.25
    assert store.get_recent_session(str(path)) == final


def test_reverse_cmap_stops_symmetry_and_order() -> None:
    """Reversing colormap stops flips normalized positions and double-reversing restores original."""
    turbo = BUILTIN_COLORMAPS["Turbo"]
    rev = reverse_cmap_stops(turbo)
    assert len(rev) == len(turbo)
    assert rev[0][0] == pytest.approx(0.0)
    assert rev[-1][0] == pytest.approx(1.0)
    assert rev[0][1:] == turbo[-1][1:]
    assert rev[-1][1:] == turbo[0][1:]
    assert all(rev[i][0] <= rev[i + 1][0] for i in range(len(rev) - 1))

    roundtrip = reverse_cmap_stops(rev)
    for a, b in zip(turbo, roundtrip):
        assert a[0] == pytest.approx(b[0], abs=1e-5)
        assert a[1:] == b[1:]

    assert reverse_cmap_stops([]) == []


def test_cmap_stops_to_css_gradient() -> None:
    """CSS gradient generation produces valid linear-gradient syntax for normal, reversed, and empty stops."""
    stops = [[0.0, 10, 20, 30], [1.0, 200, 150, 100]]
    css = cmap_stops_to_css_gradient(stops, reverse=False)
    assert css.startswith("linear-gradient(90deg,")
    assert "rgb(10, 20, 30) 0.00%" in css
    assert "rgb(200, 150, 100) 100.00%" in css

    css_rev = cmap_stops_to_css_gradient(stops, reverse=True)
    assert "rgb(200, 150, 100) 0.00%" in css_rev
    assert "rgb(10, 20, 30) 100.00%" in css_rev

    fallback = cmap_stops_to_css_gradient([])
    assert fallback.startswith("linear-gradient(90deg,")


def test_preset_store_recent_files_and_projects(tmp_path: Path) -> None:
    """Recent files and projects maintain MRU order, deduplicate, cap length, and persist across reloads."""
    store_path = tmp_path / "user_presets.json"
    store = PresetStore(path=store_path)

    paths = [tmp_path / f"run_{i}.nc" for i in range(15)]
    for p in paths:
        store.add_recent_file(str(p))

    recent = store.get_recent_files()
    assert len(recent) == 12
    assert recent[0] == str(paths[-1].resolve())

    store.add_recent_file(str(paths[5]))
    recent_after = store.get_recent_files()
    assert recent_after[0] == str(paths[5].resolve())
    assert len(recent_after) == 12

    proj_a = tmp_path / "synoptic.metplot"
    proj_b = tmp_path / "convective.metplot"
    store.add_recent_project(str(proj_a))
    store.add_recent_project(str(proj_b))
    store.add_recent_project(str(proj_a))

    reloaded = PresetStore(path=store_path)
    assert reloaded.get_recent_files()[0] == str(paths[5].resolve())
    assert reloaded.get_recent_projects() == [str(proj_a.resolve()), str(proj_b.resolve())]

    reloaded.clear_recent_files()
    reloaded.clear_recent_projects()
    assert reloaded.get_recent_files() == []
    assert reloaded.get_recent_projects() == []


def test_preset_store_backup_export_and_import(tmp_path: Path) -> None:
    """Backup export/import supports both merge and replace modes and rejects non-object JSON."""
    src_store = PresetStore(path=tmp_path / "src_presets.json")
    src_store.upsert_formula("MyCustomIndex", "t2m - 273.15", "C", "Custom formula")
    src_store.upsert_plot_preset("MyStorm", [{"type": "scalar", "varSpec": "msl"}])

    backup_file = tmp_path / "backup.json"
    out = src_store.export_backup(backup_file)
    assert out.exists()

    dst_store = PresetStore(path=tmp_path / "dst_presets.json")
    dst_store.upsert_formula("KeepMe", "msl * 0.01", "hPa", "Existing formula")
    counts_merge = dst_store.import_backup(backup_file, merge=True)
    assert counts_merge["formulas"] >= 1
    assert "KeepMe" in dst_store.formulas
    assert "MyCustomIndex" in dst_store.formulas
    assert "MyStorm" in dst_store.plot_presets

    dst_store.import_backup(backup_file, merge=False)
    assert "KeepMe" not in dst_store.formulas
    assert "MyCustomIndex" in dst_store.formulas

    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError):
        dst_store.import_backup(bad_file)


def test_region_presets_bounds_validity() -> None:
    """All named region presets have valid latitude and longitude ordering."""
    from components.coords import REGION_PRESETS

    assert "Global" in REGION_PRESETS
    assert REGION_PRESETS["Global"] is None
    for name, bounds in REGION_PRESETS.items():
        if bounds is None:
            continue
        top, bottom, left, right = bounds
        assert -90.0 <= bottom < top <= 90.0, f"Invalid lat bounds for {name}"
        assert -180.0 <= left < right <= 180.0, f"Invalid lon bounds for {name}"


def test_colormap_editor_smooth_and_discrete_roundtrip() -> None:
    """Editor builders emit smooth or discrete stops and round-trip cleanly through CPT text."""
    pts = [
        {"value": -20.0, "color": "#0000ff"},
        {"value": 0.0, "color": "#00ff00"},
        {"value": 20.0, "color": "#ff0000"},
    ]

    sm_stops, sm_min, sm_max = build_stops_from_editor(pts, mode="smooth")
    assert (sm_min, sm_max) == (-20.0, 20.0)
    assert len(sm_stops) == 3
    sm_pts_back, sm_det = stops_to_editor_points(sm_stops, sm_min, sm_max)
    assert sm_det == "smooth"
    assert len(sm_pts_back) == 3

    disc_stops, d_min, d_max = build_stops_from_editor(pts, mode="discrete")
    assert (d_min, d_max) == (-20.0, 20.0)
    assert len(disc_stops) == 4
    assert disc_stops[0][1:] == disc_stops[1][1:]
    assert disc_stops[2][1:] == disc_stops[3][1:]
    disc_pts_back, disc_det = stops_to_editor_points(disc_stops, d_min, d_max)
    assert disc_det == "discrete"
    assert len(disc_pts_back) == 3

    cpt_disc = generate_cpt_text(pts, mode="discrete")
    parsed_disc = parse_cpt_text(cpt_disc, name="TestDisc")
    _, parsed_mode = stops_to_editor_points(parsed_disc["stops"], parsed_disc["vmin"], parsed_disc["vmax"])
    assert parsed_mode == "discrete"
    assert parsed_disc["vmin"] == pytest.approx(-20.0)
    assert parsed_disc["vmax"] == pytest.approx(20.0)


def test_preset_store_custom_colormaps_and_full_sessions(tmp_path: Path) -> None:
    """Custom colormaps and full plot sessions persist across PresetStore reloads."""
    store_path = tmp_path / "user_presets.json"
    store = PresetStore(path=store_path)

    stops, vmin, vmax = build_stops_from_editor(
        [{"value": 0.0, "color": "#112233"}, {"value": 10.0, "color": "#aabbcc"}],
        mode="discrete",
    )
    store.upsert_custom_colormap("StormBands", stops, vmin, vmax, mode="discrete")

    sample_file = tmp_path / "ecmwf_run.nc"
    sample_file.write_bytes(b"")
    store.add_recent_file(str(sample_file))

    snap = {
        "version": 4,
        "loaded_files": [str(sample_file.resolve())],
        "layers": [
            {"id": "layer_1", "type": "scalar", "customName": "2m Temp", "mode": 2, "cmapName": "StormBands"},
            {"id": "wind_2", "type": "wind", "customName": "10m Wind", "vectorStyle": "barbs"},
        ],
        "mv_layout": "1x2",
        "figure_studio": {"active": True, "template_name": "Dark Studio", "layout": {}},
    }
    store.save_last_session(snap)
    store.save_recent_session(str(sample_file), snap)

    reloaded = PresetStore(path=store_path)
    assert "StormBands" in reloaded.custom_colormaps
    assert reloaded.custom_colormaps["StormBands"]["mode"] == "discrete"

    last = reloaded.load_last_session()
    assert last is not None
    assert len(last["layers"]) == 2
    assert last["figure_studio"]["template_name"] == "Dark Studio"

    rec_snap = reloaded.get_recent_session(str(sample_file))
    assert rec_snap is not None
    assert rec_snap["mv_layout"] == "1x2"

    rec_sum = reloaded.get_recent_session_summary(str(sample_file))
    assert rec_sum is not None
    assert rec_sum["n_layers"] == 2
    assert rec_sum["studio_template"] == "Dark Studio"

    reloaded.delete_custom_colormap("StormBands")
    assert "StormBands" not in reloaded.custom_colormaps
    reloaded.clear_recent_files()
    assert reloaded.get_recent_session(str(sample_file)) is None
