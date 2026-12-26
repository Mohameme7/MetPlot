"""Tests for the direct GIL-free GRIB2 Section 5/6/7 fast decoder."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eccodes
import numpy as np
import pytest

from GUI import plotting_backend
from GUI.frame_worker import decode_grib_frame
from GUI.playback_cache import PlaybackDiskCache
from GUI.plotting_backend import DatasetManager
from MetPlot.utils.grib_fast import decode_grib2_packed, decode_grib2_values


def _write_grib2(
    path: Path,
    values: np.ndarray,
    packing_type: str,
    bpv: int = 12,
    bitmap: bool = False,
    steps: list[int] | None = None,
) -> None:
    """Write one or more synthetic regular lat/lon GRIB2 messages using ecCodes."""
    h, w = values.shape[-2], values.shape[-1]
    step_list = steps if steps is not None else [0]
    with path.open("wb") as stream:
        for idx, step in enumerate(step_list):
            field = values[idx] if values.ndim == 3 else values
            gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
            try:
                eccodes.codes_set_key_vals(
                    gid,
                    {
                        "Ni": w,
                        "Nj": h,
                        "latitudeOfFirstGridPointInDegrees": 30.0,
                        "latitudeOfLastGridPointInDegrees": -30.0,
                        "longitudeOfFirstGridPointInDegrees": 0.0,
                        "longitudeOfLastGridPointInDegrees": float(w - 1),
                        "iDirectionIncrementInDegrees": 1.0,
                        "jDirectionIncrementInDegrees": 1.0,
                        "step": int(step),
                        "bitsPerValue": int(bpv),
                        "bitmapPresent": 1 if bitmap else 0,
                        "missingValue": 9999.0,
                    },
                )
                eccodes.codes_set_values(gid, np.asarray(field, dtype=np.float64).ravel())
                eccodes.codes_set(gid, "packingType", packing_type)
                eccodes.codes_write(gid, stream)
            finally:
                eccodes.codes_release(gid)


@pytest.mark.parametrize("packing_type", ["grid_simple", "grid_ccsds", "grid_jpeg"])
@pytest.mark.parametrize("bitmap", [False, True])
def test_grib_fast_matches_eccodes_all_templates(
    tmp_path: Path,
    packing_type: str,
    bitmap: bool,
) -> None:
    h, w = 48, 72
    base = (
        np.sin(np.linspace(0.0, 5.0, h))[:, None]
        * np.cos(np.linspace(0.0, 7.0, w))[None, :]
        * 110.0
        + 265.0
    ).astype(np.float64)
    if bitmap:
        base[8:16, 20:30] = 9999.0
    path = tmp_path / f"{packing_type}_{int(bitmap)}.grib2"
    _write_grib2(path, base, packing_type, bpv=12, bitmap=bitmap)

    mv = float(np.finfo(np.float32).max) if bitmap else None
    for use_u16 in (True, False):
        for stride, crop in ((1, None), (2, None), (1, (4, 34, 12, 56))):
            fast = decode_grib2_packed(
                str(path), 0, (h, w), False, False, False, 36, None, use_u16, stride, crop
            )
            ref = decode_grib_frame(
                str(path), 0, (h, w), mv, False, False, False, 36, None, use_u16, stride, crop
            )
            assert fast is not None
            assert fast[1] == ref[1]
            assert fast[4:] == ref[4:]
            assert abs(fast[2] - ref[2]) < 1e-3
            assert abs(fast[3] - ref[3]) < 1e-3
            if use_u16:
                a = np.frombuffer(fast[0], "<u2")
                b = np.frombuffer(ref[0], "<u2")
                assert np.array_equal(a == 65535, b == 65535)
                valid = a != 65535
                assert int(np.max(np.abs(a[valid].astype(np.int32) - b[valid].astype(np.int32)))) <= 1
            else:
                a = np.frombuffer(fast[0], "<f4")
                b = np.frombuffer(ref[0], "<f4")
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("bpv", [0, 8, 16])
def test_grib_fast_simple_bit_widths(tmp_path: Path, bpv: int) -> None:
    h, w = 24, 36
    vals = np.full((h, w), 280.0, dtype=np.float64) if bpv == 0 else np.linspace(200.0, 320.0, h * w).reshape(h, w)
    path = tmp_path / f"simple_{bpv}.grib2"
    _write_grib2(path, vals, "grid_simple", bpv=bpv, bitmap=False)

    fast = decode_grib2_packed(str(path), 0, (h, w), False, False, False, None, None, True, 1, None)
    ref = decode_grib_frame(str(path), 0, (h, w), None, False, False, False, None, None, True, 1, None)
    assert fast is not None
    assert fast[1] == ref[1] and fast[4:] == ref[4:]
    assert abs(fast[2] - ref[2]) < 1e-3 and abs(fast[3] - ref[3]) < 1e-3
    a = np.frombuffer(fast[0], "<u2")
    b = np.frombuffer(ref[0], "<u2")
    assert int(np.max(np.abs(a.astype(np.int32) - b.astype(np.int32)))) <= 1


def test_grib_fast_returns_none_for_unsupported_inputs(tmp_path: Path) -> None:
    h, w = 16, 24
    vals = np.linspace(10.0, 50.0, h * w).reshape(h, w)
    path_24 = tmp_path / "bpv24.grib2"
    _write_grib2(path_24, vals, "grid_simple", bpv=24, bitmap=False)
    assert decode_grib2_packed(str(path_24), 0, (h, w), False, False, False, None, None, True) is None
    assert decode_grib2_packed(str(path_24), (0, 1), (h, w), False, False, False, None, None, True) is None


def test_dataset_manager_uses_grib_fast_multithreaded(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    h, w = 32, 48
    n_steps = 6
    grid = np.stack(
        [
            (np.sin(np.linspace(0, 4, h))[:, None] * (t + 1) + np.cos(np.linspace(0, 6, w))[None, :]) * 20.0 + 270.0
            for t in range(n_steps)
        ],
        axis=0,
    )
    path = tmp_path / "multi_ccsds.grib2"
    _write_grib2(path, grid, "grid_ccsds", bpv=12, bitmap=False, steps=[t * 3 for t in range(n_steps)])

    dm = DatasetManager()
    dm.playback_disk_cache.configure(0)
    try:
        key = dm.load_file(path)["variables"][0]["key"]
        with ThreadPoolExecutor(max_workers=4) as ex:
            fast_frames = list(ex.map(lambda ti: dm.get_frame(key, time_idx=ti, stride=1), range(n_steps)))

        dm._frame_cache.clear()
        dm._frame_cache_bytes = 0
        monkeypatch.setattr(plotting_backend, "decode_grib2_packed", lambda *a, **kw: None)
        ref_frames = [dm.get_frame(key, time_idx=ti, stride=1) for ti in range(n_steps)]

        for (fp, fm), (rp, rm) in zip(fast_frames, ref_frames):
            assert (fm["width"], fm["height"], fm["dtype"]) == (rm["width"], rm["height"], rm["dtype"])
            assert abs(fm["frameMin"] - rm["frameMin"]) < 1e-3
            assert abs(fm["frameMax"] - rm["frameMax"]) < 1e-3
            np.testing.assert_allclose(np.frombuffer(fp, "<f4"), np.frombuffer(rp, "<f4"), rtol=1e-5, atol=1e-4)
    finally:
        dm.close()


@pytest.mark.parametrize("packing_type", ["grid_simple", "grid_ccsds", "grid_jpeg"])
@pytest.mark.parametrize("bitmap", [False, True])
def test_decode_grib2_values_matches_eccodes(tmp_path: Path, packing_type: str, bitmap: bool) -> None:
    h, w = 32, 48
    base = (np.linspace(250.0, 310.0, h * w).reshape(h, w)).astype(np.float64)
    if bitmap:
        base[4:8, 10:15] = 9999.0
    path = tmp_path / f"vals_{packing_type}_{int(bitmap)}.grib2"
    _write_grib2(path, base, packing_type, bpv=12, bitmap=bitmap)

    fast = decode_grib2_values(str(path), 0, (h, w), transpose_hw=False)
    assert fast is not None
    assert fast.shape == (h, w) and fast.dtype == np.float32
    if bitmap:
        assert np.all(np.isnan(fast[4:8, 10:15]))
        valid = np.isfinite(fast)
        np.testing.assert_allclose(fast[valid], base[valid], rtol=1e-3, atol=0.1)
    else:
        np.testing.assert_allclose(fast, base, rtol=1e-3, atol=0.1)


def test_adaptive_prewarm_populates_disk_cache_and_respects_toggle(tmp_path: Path, monkeypatch) -> None:
    import time
    import xarray as xr

    path = tmp_path / "slow_big.nc"
    h, w, n_t = 510, 510, 4
    data = np.broadcast_to(np.arange(n_t, dtype=np.float32)[:, None, None], (n_t, h, w)).copy()
    xr.Dataset(
        {"t": (("time", "latitude", "longitude"), data)},
        coords={"time": np.arange(n_t), "latitude": np.linspace(50, -50, h), "longitude": np.linspace(0, 100, w)},
    ).to_netcdf(path, engine="netcdf4")

    dm = DatasetManager()
    dm.playback_disk_cache = PlaybackDiskCache(tmp_path / "cache")
    monkeypatch.setattr(dm, "_get_decode_pool", lambda: None)

    orig_pack = plotting_backend.pack_frame_fast

    def slow_pack(*args, **kwargs):
        time.sleep(0.05)
        return orig_pack(*args, **kwargs)

    monkeypatch.setattr(plotting_backend, "pack_frame_fast", slow_pack)
    try:
        key = dm.load_file(path)["variables"][0]["key"]
        dm.configure_playback("balanced", 1, prewarm_enabled=False)
        dm.get_frame(key, time_idx=0, stride=1)
        time.sleep(0.15)
        assert len(list((tmp_path / "cache").glob("*.frame"))) == 1

        dm.playback_disk_cache.clear()
        dm._frame_cache.clear()
        dm._frame_cache_bytes = 0
        dm.configure_playback("balanced", 1, prewarm_enabled=True)
        dm.get_frame(key, time_idx=0, stride=1)
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if len(list((tmp_path / "cache").glob("*.frame"))) >= n_t:
                break
            time.sleep(0.05)
        assert len(list((tmp_path / "cache").glob("*.frame"))) == n_t
    finally:
        dm.close()
