"""Regression coverage for persistent playback frames and subsampled grid alignment."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from GUI import plotting_backend
from GUI.frame_worker import decode_netcdf_frame, pack_frame_fast
from GUI.playback_cache import PlaybackDiskCache
from GUI.plotting_backend import DatasetManager, normalize_longitude_axis


def test_grib_zoom_reuses_unpacked_values_and_preserves_output(tmp_path: Path, monkeypatch) -> None:
    import eccodes

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    path = tmp_path / "forecast.grib2"
    h, w = 1001, 1001
    lats = np.linspace(50, -50, h)
    lons = np.linspace(0, 100, w)
    values = 250 + lats[:, None] * 0.2 + np.sin(lons[None, :] / 10)
    values[280, 410] = 9999
    handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set_key_vals(handle, {
            "Ni": w, "Nj": h, "latitudeOfFirstGridPointInDegrees": lats[0],
            "latitudeOfLastGridPointInDegrees": lats[-1], "longitudeOfFirstGridPointInDegrees": lons[0],
            "longitudeOfLastGridPointInDegrees": lons[-1], "iDirectionIncrementInDegrees": 0.1,
            "jDirectionIncrementInDegrees": 0.1, "bitmapPresent": 1, "missingValue": 9999,
        })
        eccodes.codes_set_values(handle, values.ravel())
        with path.open("wb") as stream:
            eccodes.codes_write(handle, stream)
    finally:
        eccodes.codes_release(handle)

    manager, reference = DatasetManager(), DatasetManager()
    calls = []
    original = plotting_backend.decode_grib_into

    def record_decode(*args):
        calls.append(args[2])
        return original(*args)

    monkeypatch.setattr(plotting_backend, "decode_grib_into", record_decode)
    monkeypatch.setattr(reference, "_grib_values_limit", lambda: 0)
    with ThreadPoolExecutor(1) as decoder:
        monkeypatch.setattr(manager, "_get_decode_pool", lambda: decoder)
        monkeypatch.setattr(reference, "_get_decode_pool", lambda: decoder)
        try:
            key = manager.load_file(path)["variables"][0]["key"]
            ref_key = reference.load_file(path)["variables"][0]["key"]
            views = [(3, None), (1, (10, 35, 30, 60)), (1, (18, 27, 38, 50)), (1, None)]
            for stride, box in views:
                actual = manager.get_frame(key, stride=stride, crop_bbox=box)
                assert actual == reference.get_frame(ref_key, stride=stride, crop_bbox=box)
            assert len(calls) == 1
            assert manager.playback_memory(0)["gribValuesBytes"] == h * w * 4
            assert manager.playback_memory(3_000_000_000)["gribValuesBytes"] == 0
        finally:
            manager.close()
            reference.close()


@pytest.mark.parametrize("transpose", [True, False])
@pytest.mark.parametrize("flip", [True, False])
def test_native_netcdf_crop_across_longitude_seam(tmp_path: Path, transpose: bool, flip: bool) -> None:
    path = tmp_path / "wrapped.nc"
    data = np.arange(12 * 18, dtype=np.float32).reshape(12, 18)
    data[5, 0] = np.nan
    axes = ("lon", "lat") if transpose else ("lat", "lon")
    xr.Dataset({"v": (axes, data.T if transpose else data)}).to_netcdf(path, engine="netcdf4")
    expected = np.roll(data[::-1] if flip else data, -10, axis=1)
    for left, right in [(0, 8), (8, 14), (5, 12), (0, 18)]:
        raw, kind, lo, hi, w, h = decode_netcdf_frame(
            str(path), None, "v", (slice(None), slice(None)), transpose, flip, False, 10,
            None, False, crop_rc=(2, 9, left, right),
        )
        sub = expected[2:9, left:right]
        assert (kind, lo, hi) == ("float32", np.nanmin(sub), np.nanmax(sub))
        np.testing.assert_array_equal(np.frombuffer(raw, "<f4").reshape(h, w), np.nan_to_num(sub, nan=-9.99e30))


def test_forecast_selection_and_dataset_replacement(tmp_path: Path) -> None:
    path = tmp_path / "forecast.nc"
    data = np.arange(3 * 2 * 2 * 9 * 12, dtype=np.float32).reshape(3, 2, 2, 9, 12)
    data[1, 1, 0, 5, 0] = np.nan
    data[2, 1, 0, 0, 0] = np.inf
    data[0, 1, 0, 0, 0] = -np.inf
    data[:, 0, 0] = np.nan
    dates = np.array(["2026-01-01T00", "2026-01-01T03", "2026-01-01T12"], dtype="datetime64[ns]")
    xr.Dataset({"v": (("time", "member", "level", "lat", "lon"), data)},
               coords=dict(time=dates, member=[0, 1], level=[850, 500], lat=np.arange(9), lon=np.arange(12))
               ).to_netcdf(path, engine="netcdf4")
    manager = DatasetManager()
    try:
        meta = manager.load_file(path)
        key = meta["variables"][0]["key"]
        dims = {"member": 1, "level": 0}
        chosen = data[:, 1, 0]
        finite = chosen[np.isfinite(chosen)]
        assert manager.get_global_minmax(key, dim_indices=dims) == (finite.min(), finite.max())
        assert manager.get_global_minmax(key) == (0.0, 1.0)
        raw, frame = manager.get_frame(key, 1, dim_indices=dims)
        assert "03:00" in frame["timeLabel"]
        np.testing.assert_array_equal(np.frombuffer(raw, "<f4").reshape(9, 12),
                                      np.nan_to_num(chosen[1, ::-1], nan=-9.99e30))
        manager.load_file(path)
        with pytest.raises(KeyError, match="Dataset changed"):
            manager.get_frame(key, expected_generation=meta["frame_generation"])
    finally:
        manager.close()


def test_autoscale_yields_manager_lock_and_rejects_stale_result(tmp_path: Path, monkeypatch) -> None:
    manager = DatasetManager()
    path = tmp_path / "changing.nc"
    xr.Dataset({"v": (("time", "lat", "lon"), np.ones((2, 5, 5)))},
               coords={"lat": np.arange(5), "lon": np.arange(5)}).to_netcdf(path)
    key = manager.load_file(path)["variables"][0]["key"]
    entered, resume, closing = threading.Event(), threading.Event(), threading.Event()
    getter = xr.DataArray.values.fget

    class ObservedLock:
        lock = threading.Lock()

        def __enter__(self):
            if entered.is_set():
                closing.set()
            self.lock.acquire()

        def __exit__(self, *_):
            self.lock.release()

    manager._ds_locks[0] = ObservedLock()

    def delayed(array):
        if array.name == "v" and not entered.is_set():
            entered.set()
            assert resume.wait(10)
        return getter(array)

    monkeypatch.setattr(xr.DataArray, "values", property(delayed))
    with ThreadPoolExecutor(2) as pool:
        scan = pool.submit(manager.get_global_minmax, key)
        try:
            assert entered.wait(5)
            assert pool.submit(manager.get_metadata).result(timeout=3)["variables"]
            closed = pool.submit(manager.close)
            assert closing.wait(3)
        finally:
            resume.set()
        closed.result(timeout=5)
        with pytest.raises(KeyError, match="Dataset changed"):
            scan.result(timeout=5)
    assert not manager._global_minmax_cache


def test_cache_clear_invalidates_queued_writes(tmp_path: Path, monkeypatch) -> None:
    cache = PlaybackDiskCache(tmp_path, background_writes=True)
    entered, resume = threading.Event(), threading.Event()
    original = cache._write

    def delayed(*args):
        entered.set()
        resume.wait(5)
        original(*args)

    monkeypatch.setattr(cache, "_write", delayed)
    frame = (b"\x08\x00", {"width": 1, "height": 1, "dtype": "uint16"})
    try:
        cache.put("a", frame, cache.generation)
        assert entered.wait(3)
        cache.put("b", frame, cache.generation)
        cache.clear()
        cache.put("c", frame, cache.generation)
    finally:
        resume.set()
        cache._writer.shutdown()
    assert cache.get("a") is None and cache.get("b") is None
    assert cache.get("c") == frame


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
    templates_dir = Path(__file__).resolve().parent.parent / "GUI" / "templates"
    plot_sources = "\n".join(
        p.read_text(encoding="utf-8")
        for p in [templates_dir / "PlotMAP.html", *sorted((templates_dir / "plotmap").glob("*.js"))]
    )
    wind_js = (templates_dir / "wind_glyphs.js").read_text(encoding="utf-8")

    acq_start = plot_sources.index("function _acquireGpuTex(")
    acq_block = plot_sources[acq_start : acq_start + 800]
    assert acq_block.index("gl.activeTexture(unit);") < acq_block.index("makeDataTex()")

    assert "const items = frames.map((frame, i) => acquireTexture(frame, gl.TEXTURE0 + i));" in wind_js
    assert wind_js.index("frames.map((frame, i) => acquireTexture") < wind_js.index("gl.bindTexture(gl.TEXTURE_2D, item.tex);")
