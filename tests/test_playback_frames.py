"""Regression coverage for persistent playback frames and subsampled grid alignment."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import xarray as xr

from GUI.frame_worker import decode_netcdf_frame, pack_frame_fast
from GUI.playback_cache import PlaybackDiskCache
from GUI.plotting_backend import DatasetManager, normalize_longitude_axis


def test_disk_cache_reuses_frames_and_enforces_limit(tmp_path: Path) -> None:
    frame = (b"\x01\x00" * 10, {"width": 5, "height": 2, "dtype": "uint16"})
    cache = PlaybackDiskCache(tmp_path)
    cache.put("first", frame, cache.generation)
    cache.put("second", frame, cache.generation)
    limit = (tmp_path / "first.frame").stat().st_size
    os.utime(tmp_path / "first.frame", (1, 1))
    reopened = PlaybackDiskCache(tmp_path)
    assert reopened.get("second") == frame
    reopened.configure(limit)
    assert reopened.get("first") is None
    assert reopened.get("second") == frame
    reopened.configure(0)
    assert reopened.get("second") is None
    assert (tmp_path / "second.frame").exists()
    generation = reopened.generation
    reopened.clear()
    reopened.configure(limit)
    reopened.put("late", frame, generation)
    assert not list(tmp_path.glob("*.frame"))


def test_global_quarter_degree_stride_coordinates_and_disk_reuse(tmp_path: Path, monkeypatch) -> None:
    lats = np.linspace(-90, 90, 721)
    lons = np.arange(1440) * 0.25
    field = np.broadcast_to(np.arange(1440, dtype=np.float32), (2, lats.size, lons.size))
    path = tmp_path / "global.nc"
    dataset = xr.Dataset(
        {"u": (("time", "latitude", "longitude"), field)},
        coords={"time": np.arange(2), "latitude": lats, "longitude": lons},
    )
    dataset.to_netcdf(path, engine="netcdf4")
    manager = DatasetManager()
    manager.playback_disk_cache = PlaybackDiskCache(tmp_path / "frames")
    monkeypatch.setattr(manager, "_get_decode_pool", lambda: None)
    try:
        key = manager.load_file(path)["variables"][0]["key"]
        payload, meta = manager.get_frame(key, time_idx=1, stride=4)
        assert (meta["width"], meta["height"], meta["stride"]) == (360, 181, 4)
        assert (meta["lonMin"], meta["lonMax"]) == (-180, 179)
        assert (meta["latMin"], meta["latMax"]) == (-90, 90)
        assert len(payload) == 360 * 181 * 2
        assert len(list((tmp_path / "frames").glob("*.frame"))) == 1

        manager.close()
        key = manager.load_file(path)["variables"][0]["key"]
        with monkeypatch.context() as cache_hit:
            def unexpected_decode(*args, **kwargs):
                raise AssertionError("Frame should have been read from disk")

            cache_hit.setattr("GUI.plotting_backend.pack_frame_fast", unexpected_decode)
            assert manager.get_frame(key, time_idx=1, stride=4) == (payload, meta)
        manager.close()

        dataset["u"] = dataset["u"] + 10
        dataset.to_netcdf(path, engine="netcdf4")
        key = manager.load_file(path)["variables"][0]["key"]
        assert manager.get_frame(key, time_idx=1, stride=4)[1]["frameMin"] == meta["frameMin"] + 10
    finally:
        manager.close()


def test_netcdf_subsampling_matches_normalized_full_read(tmp_path: Path) -> None:
    path = tmp_path / "slice.nc"
    field = np.arange(11 * 12, dtype=np.float32).reshape(11, 12)
    xr.Dataset({"wind": (("lon", "lat"), field.T)}).to_netcdf(path, engine="netcdf4")
    for flip_lon, split, stride, crop in [(False, 5, 3, None), (True, None, 4, None), (True, None, 1, (1, 8, 2, 5))]:
        result = decode_netcdf_frame(
            str(path), None, "wind", (slice(None), slice(None)), True, True, flip_lon, split, None, True, stride, crop,
        )
        expected = pack_frame_fast(field.copy(), True, flip_lon, split, None, True, stride, crop)
        assert result == expected


def test_normalize_longitude_axis_preserves_regional_domains_and_global_wrap() -> None:
    east_west_0_360 = np.concatenate([np.arange(0.0, 180.25, 0.25), np.arange(320.0, 360.0, 0.25)])
    norm, split, order, flip = normalize_longitude_axis(east_west_0_360)
    assert (norm[0], norm[-1], norm.size) == (-40.0, 180.0, 881)
    assert np.allclose(np.diff(norm), 0.25)
    assert split == 721 and order is None and not flip

    already_gapped = np.concatenate([np.array([-180.0]), np.arange(-40.0, 180.0, 0.25)])
    norm_g, split_g, order_g, flip_g = normalize_longitude_axis(already_gapped)
    assert (norm_g[0], norm_g[-1], norm_g.size) == (-40.0, 180.0, 881)
    assert np.allclose(np.diff(norm_g), 0.25)
    assert split_g == 1 and order_g is None and not flip_g

    pacific = np.arange(140.0, 240.25, 0.25)
    norm_p, split_p, order_p, flip_p = normalize_longitude_axis(pacific)
    assert (norm_p[0], norm_p[-1]) == (140.0, 240.0)
    assert split_p is None and order_p is None and not flip_p

    americas_0_360 = np.arange(230.0, 310.25, 0.25)
    norm_a, split_a, order_a, flip_a = normalize_longitude_axis(americas_0_360)
    assert (norm_a[0], norm_a[-1]) == (-130.0, -50.0)
    assert split_a is None and order_a is None and not flip_a

    global_0_360 = np.arange(1440) * 0.25
    norm_w, split_w, order_w, flip_w = normalize_longitude_axis(global_0_360)
    assert (norm_w[0], norm_w[-1], split_w) == (-180.0, 179.75, 720)
    assert order_w is None and not flip_w


def test_regional_grid_touching_180_matches_uncropped_and_cropped_frames(tmp_path: Path, monkeypatch) -> None:
    lats = np.arange(-73.0, 81.75, 0.25)
    lons = np.concatenate([np.arange(0.0, 180.25, 0.25), np.arange(320.0, 360.0, 0.25)])
    true_lons = np.where(lons > 180.0, lons - 360.0, lons).astype(np.float32)
    field = np.broadcast_to(true_lons[None, None, :], (2, lats.size, lons.size)).copy()
    path = tmp_path / "regional_881x619.nc"
    xr.Dataset(
        {"diff_daily": (("time", "latitude", "longitude"), field)},
        coords={"time": np.arange(2), "latitude": lats, "longitude": lons},
    ).to_netcdf(path, engine="netcdf4")

    manager = DatasetManager()
    manager.playback_disk_cache = PlaybackDiskCache(tmp_path / "frames")
    monkeypatch.setattr(manager, "_get_decode_pool", lambda: None)
    try:
        key = manager.load_file(path)["variables"][0]["key"]
        raw_full, meta_full = manager.get_frame(key, time_idx=0, stride=1, crop_bbox=None)
        raw_crop, meta_crop = manager.get_frame(key, time_idx=0, stride=1, crop_bbox=(0.0, 40.0, 20.0, 80.0))

        assert (meta_full["lonMin"], meta_full["lonMax"]) == (-40.0, 180.0)
        assert (meta_full["width"], meta_full["height"]) == (881, 619)

        def _sample(raw: bytes, meta: dict, lon: float) -> float:
            arr = np.frombuffer(raw, dtype="<f4").reshape(meta["height"], meta["width"])
            col = round(((lon - meta["lonMin"]) / (meta["lonMax"] - meta["lonMin"])) * (meta["width"] - 1))
            return float(arr[0, col])

        for probe_lon in (35.0, 54.0, 75.0):
            assert abs(_sample(raw_full, meta_full, probe_lon) - probe_lon) < 1e-4
            assert abs(_sample(raw_crop, meta_crop, probe_lon) - probe_lon) < 1e-4
    finally:
        manager.close()


def test_wind_gpu_texture_binding_does_not_clobber_active_units() -> None:
    plot_html = (Path(__file__).resolve().parent.parent / "GUI" / "templates" / "PlotMAP.html").read_text(encoding="utf-8")
    wind_js = (Path(__file__).resolve().parent.parent / "GUI" / "templates" / "wind_glyphs.js").read_text(encoding="utf-8")

    acq_start = plot_html.index("function _acquireGpuTex(")
    acq_block = plot_html[acq_start : acq_start + 800]
    assert acq_block.index("gl.activeTexture(unit);") < acq_block.index("makeDataTex()")

    assert "const items = frames.map((frame, i) => acquireTexture(frame, gl.TEXTURE0 + i));" in wind_js
    assert wind_js.index("frames.map((frame, i) => acquireTexture") < wind_js.index("gl.bindTexture(gl.TEXTURE_2D, item.tex);")
