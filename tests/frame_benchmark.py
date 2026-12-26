"""Run `python tests/frame_benchmark.py [source_root]` to compare two checkouts.

Use the same Python environment for each run. The digest covers 12 direct
NetCDF crops and 60 packed frames with metadata. Timings are informational.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import xarray as xr


def measure(label: str, fn: Callable[[int], object], count: int) -> None:
    samples = []
    for step in range(count):
        start = perf_counter()
        fn(step)
        samples.append((perf_counter() - start) * 1000)
    print(f"{label}: {median(samples):.4f} ms median")


def run(directory: Path) -> None:
    from GUI.frame_worker import decode_netcdf_frame
    from GUI.plotting_backend import DatasetManager

    path = directory / "synthetic.nc"
    lat = np.linspace(-90, 90, 721)
    lon = np.arange(1440) / 4
    field = (np.sin(np.deg2rad(lon * 4))[None, :] * 20 + lat[:, None] * 0.1).astype("f4")
    field[10:20, 30:40] = np.nan
    data = np.array([field + i for i in range(12)])
    xr.Dataset(
        {"u": (("time", "lat", "lon"), data)},
        coords={"lat": lat, "lon": lon, "time": np.arange(12)},
    ).to_netcdf(path, engine="netcdf4")
    manager = DatasetManager()
    manager.playback_disk_cache.directory = directory / "cache"
    manager._decode_pool_disabled = True
    try:
        key = manager.load_file(path)["variables"][0]["key"]

        def scan(_: int) -> None:
            manager._global_minmax_cache.clear()
            manager.get_global_minmax(key)

        def crop(step: int) -> tuple:
            return decode_netcdf_frame(
                str(path), None, "u", (step % 12, slice(None), slice(None)), False, True,
                False, 720, None, True, 1, (100, 250, 820, 1020),
            )

        measure("New frame (in-process)", lambda i: manager.get_frame(key, i), 12)
        measure("Cached frame", lambda i: manager.get_frame(key, i % 12), 500)
        measure("Auto All", scan, 7)
        measure("Regional NetCDF", crop, 40)
        digest = hashlib.sha256()
        for i in range(12):
            digest.update(crop(i)[0])
            for stride, box in [(1, None), (2, None), (3, None), (4, None), (1, (-20, 70, -40, 30))]:
                payload, meta = manager.get_frame(key, i, stride=stride, crop_bbox=box)
                digest.update(payload)
                digest.update(json.dumps(meta, sort_keys=True).encode())
        print("SHA-256:", digest.hexdigest())
    finally:
        manager.close()
        writer = getattr(manager.playback_disk_cache, "_writer", None)
        if writer is not None:
            writer.shutdown()


if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[1]))
    with TemporaryDirectory() as tmp:
        run(Path(tmp))
