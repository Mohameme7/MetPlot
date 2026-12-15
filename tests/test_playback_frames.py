"""Regression coverage for persistent playback frames and subsampled grid alignment."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import xarray as xr

from GUI.frame_worker import decode_netcdf_frame, pack_frame_fast
from GUI.playback_cache import PlaybackDiskCache
from GUI.plotting_backend import DatasetManager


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
