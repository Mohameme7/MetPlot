"""Frame extraction, GRIB/NetCDF fast decoding, caching, and prewarming mixin."""

from __future__ import annotations

import concurrent.futures
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from multiprocessing.shared_memory import SharedMemory
from typing import Any

import numpy as np
import xarray as xr

try:
    from frame_worker import decode_grib_frame, decode_grib_into, decode_netcdf_frame, pack_frame_fast
except ImportError:
    from GUI.frame_worker import decode_grib_frame, decode_grib_into, decode_netcdf_frame, pack_frame_fast

from MetPlot.utils.grib_fast import decode_grib2_packed, decode_grib2_values

from .coords import VariableEntry, _format_time_label, normalize_longitude_axis

logger = logging.getLogger(__name__)

_DEFAULT_PB_FNS = {
    "decode_grib2_packed": decode_grib2_packed,
    "decode_grib2_values": decode_grib2_values,
    "decode_grib_frame": decode_grib_frame,
    "decode_grib_into": decode_grib_into,
    "decode_netcdf_frame": decode_netcdf_frame,
    "pack_frame_fast": pack_frame_fast,
}


def _pb_fn(name: str):
    """Resolve decode/pack helper via plotting_backend facade if loaded so monkeypatches work."""
    for mod_name in ("GUI.plotting_backend", "plotting_backend"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            fn = getattr(mod, name, None)
            if fn is not None and fn is not _DEFAULT_PB_FNS[name]:
                return fn
    return _DEFAULT_PB_FNS[name]


class _FramesMixin:
    """Mixin providing frame decoding, caching, prewarming, and global min/max for DatasetManager."""

    @staticmethod
    def _extract_grib_locator(
        da: xr.DataArray,
        isel_dict: dict[str, int],
        lat_dim: str,
        lon_dim: str,
    ) -> tuple[str, int | tuple[int, int], tuple[int, int], float | None, bool] | None:
        """Resolve exact GRIB file path and message byte offset for lock-free multi-core decoding."""
        try:
            node = da._variable._data
            lazy_tuples: list[tuple[Any, ...]] = []
            while hasattr(node, "array"):
                if type(node).__name__ == "LazilyIndexedArray":
                    key = getattr(node, "key", None)
                    tup = getattr(key, "tuple", None)
                    if not isinstance(tup, tuple):
                        return None
                    for elem in tup:
                        if isinstance(elem, (int, np.integer)):
                            continue
                        if isinstance(elem, slice) and elem == slice(None):
                            continue
                        return None
                    lazy_tuples.append(tup)
                node = node.array

            if type(node).__name__ != "OnDiskArray" or getattr(node, "geo_ndim", 0) != 2:
                return None
            fieldset = getattr(getattr(node, "index", None), "fieldset", None)
            grib_path = getattr(fieldset, "path", None)
            if not isinstance(grib_path, str) or not os.path.isfile(grib_path):
                return None

            cur: list[Any] = [
                slice(None) if d in (lat_dim, lon_dim) else int(isel_dict[d])
                for d in da.dims
            ]
            for tup in reversed(lazy_tuples):
                expanded: list[Any] = []
                pos = 0
                for elem in tup:
                    if isinstance(elem, (int, np.integer)):
                        expanded.append(int(elem))
                    else:
                        if pos >= len(cur):
                            return None
                        expanded.append(cur[pos])
                        pos += 1
                if pos != len(cur):
                    return None
                cur = expanded

            if len(cur) != len(node.shape) or len(cur) < 2:
                return None
            if not (isinstance(cur[-2], slice) and isinstance(cur[-1], slice)):
                return None

            header_key = tuple(int(x) for x in cur[:-2])
            msg_ids = node.field_id_index.get(header_key)
            if not msg_ids:
                return None

            shape_hw = (int(node.shape[-2]), int(node.shape[-1]))
            mv = getattr(node, "missing_value", None)
            missing_val = float(mv) if mv is not None else None
            transpose_hw = da.dims.index(lat_dim) > da.dims.index(lon_dim)
            return grib_path, msg_ids[0], shape_hw, missing_val, transpose_hw
        except Exception:
            return None

    def _ensure_grid_geom(
        self,
        var_key: str,
        da: xr.DataArray,
        entry: VariableEntry,
        ds_lock: threading.Lock,
    ) -> tuple[float, float, float, float, bool, int | None, np.ndarray | None, bool, np.ndarray, np.ndarray]:
        """Compute and cache normalized lat/lon bounds, orientation params, and sorted 1D axes."""
        with self._lock:
            if self.variables.get(var_key) is not entry:
                raise KeyError(f"Dataset changed while reading {var_key}")
            geom = self._grid_geom_cache.get(var_key)
        if geom is not None:
            return geom
        with ds_lock:
            self._check_frame_entry(var_key, entry)
            lats = np.asarray(da.coords[entry.lat_dim].values, dtype=np.float64)
            lons = np.asarray(da.coords[entry.lon_dim].values, dtype=np.float64)
        lons, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons)
        flip_lat = bool(lats.size > 1 and lats[0] < lats[-1])
        if flip_lat:
            lats = lats[::-1]
        geom = (
            float(np.min(lats)),
            float(np.max(lats)),
            float(np.min(lons)),
            float(np.max(lons)),
            flip_lat,
            lon_split,
            lon_order,
            flip_lon,
            np.ascontiguousarray(lats, dtype=np.float64),
            np.ascontiguousarray(lons, dtype=np.float64),
        )
        with self._lock:
            if self.variables.get(var_key) is entry:
                self._grid_geom_cache[var_key] = geom
        return geom

    def _check_frame_entry(self, key: str, entry: VariableEntry) -> None:
        with self._lock:
            if self.variables.get(key) is not entry:
                raise KeyError(f"Dataset changed while reading {key}")

    def _get_grib_values(
        self, key: tuple, entry: VariableEntry, size: int, read: Callable[[], np.ndarray],
    ) -> np.ndarray | None:
        """Share immutable decoded values across crop and stride requests for the same field."""
        with self._lock:
            self._check_frame_entry(key[1], entry)
            if size > self._grib_values_limit():
                return None
            if key in self._grib_values:
                self._grib_values.move_to_end(key)
                return self._grib_values[key]
            pending = self._grib_reads.get(key)
            if pending is None:
                pending = self._grib_reads[key] = concurrent.futures.Future()
                read_here = True
            else:
                read_here = False
        if not read_here:
            return pending.result()

        try:
            values = read()
            values.flags.writeable = False
            with self._lock:
                self._check_frame_entry(key[1], entry)
                if values.nbytes <= self._grib_values_limit():
                    self._grib_values[key] = values
                    self._grib_values_bytes += values.nbytes
                    self._trim_grib_values()
            pending.set_result(values)
            return values
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        finally:
            with self._lock:
                del self._grib_reads[key]

    @staticmethod
    def _resolve_crop_rc(
        crop_bbox: tuple[float, float, float, float] | list[float] | None,
        lats_norm: np.ndarray,
        lons_norm: np.ndarray,
    ) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]] | None:
        """Convert (lat_s, lat_n, lon_w, lon_e) into exact grid pixel indices and boundary coords."""
        if not crop_bbox or len(crop_bbox) != 4:
            return None
        orig_h = int(lats_norm.size)
        orig_w = int(lons_norm.size)
        if orig_h < 8 or orig_w < 8:
            return None
        try:
            lat_s, lat_n, lon_w, lon_e = (float(v) for v in crop_bbox)
        except (TypeError, ValueError):
            return None
        if not (np.isfinite(lat_s) and np.isfinite(lat_n) and np.isfinite(lon_w) and np.isfinite(lon_e)):
            return None
        if lat_n <= lat_s or lon_e <= lon_w:
            return None

        neg_lats = -lats_norm
        r0 = max(0, int(np.searchsorted(neg_lats, -lat_n, side="left")) - 1)
        r1 = min(orig_h, int(np.searchsorted(neg_lats, -lat_s, side="right")) + 1)
        c0 = max(0, int(np.searchsorted(lons_norm, lon_w, side="left")) - 1)
        c1 = min(orig_w, int(np.searchsorted(lons_norm, lon_e, side="right")) + 1)

        if (r1 - r0) < 4 or (c1 - c0) < 4:
            return None
        if (r1 - r0) * (c1 - c0) >= int(0.70 * orig_h * orig_w):
            return None

        sub_bounds = (
            float(lats_norm[r1 - 1]),
            float(lats_norm[r0]),
            float(lons_norm[c0]),
            float(lons_norm[c1 - 1]),
        )
        return (r0, r1, c0, c1), sub_bounds

    @staticmethod
    def _unwrap_regridded_backend(da: xr.DataArray) -> Any:
        """Return the underlying RegriddedBackendArray if da is backed by one."""
        try:
            node = da._variable._data
            while hasattr(node, "array"):
                node = node.array
            if type(node).__name__ == "RegriddedBackendArray":
                return node
        except Exception:
            pass
        return None

    def _schedule_prewarm(
        self,
        entry: VariableEntry,
        var_key: str,
        start_idx: int,
        level_idx: int,
        dim_indices: dict[str, int],
        stride: int,
        expected_generation: int,
        disk_source: tuple[Any, ...],
        base_isel: dict[str, int],
    ) -> None:
        """Start a cancellable background pass that populates PlaybackDiskCache for slow timelines."""
        n_t = len(entry.times)
        if n_t <= 1 or not entry.time_dim:
            return
        dims_snap = dict(dim_indices)
        warm_sig = (id(entry), var_key, int(level_idx), tuple(sorted(dims_snap.items())), int(stride))
        with self._prewarm_lock:
            if self._prewarm_active_sig == warm_sig:
                return
            self._prewarm_gen += 1
            warm_gen = self._prewarm_gen
            self._prewarm_active_sig = warm_sig
            if self._prewarm_pool is None:
                self._prewarm_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="plot-prewarm",
                )
            pool = self._prewarm_pool

        order = list(range(start_idx + 1, n_t)) + list(range(0, start_idx))
        time_dim = entry.time_dim

        def _warm_one(ti: int) -> None:
            if warm_gen != self._prewarm_gen or not self._prewarm_enabled or self._memory_pressure > 0:
                return
            sel_map = dict(base_isel)
            sel_map[time_dim] = ti
            dkey = self.playback_disk_cache.key(
                disk_source, entry.var_name, tuple(sorted(sel_map.items())), stride
            )
            if self.playback_disk_cache.has(dkey):
                return
            try:
                self.get_frame(
                    var_key,
                    time_idx=ti,
                    level_idx=level_idx,
                    dim_indices=dims_snap,
                    stride=stride,
                    crop_bbox=None,
                    expected_generation=expected_generation,
                    _for_prewarm=True,
                )
            except Exception:
                pass

        for ti in order:
            try:
                pool.submit(_warm_one, ti)
            except RuntimeError:
                break

    def get_frame(
        self,
        var_key: str,
        time_idx: int = 0,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
        stride: int = 1,
        crop_bbox: tuple[float, float, float, float] | list[float] | None = None,
        expected_generation: int | None = None,
        _for_prewarm: bool = False,
    ) -> tuple[bytes, dict[str, Any]]:
        """Extract a 2D grid (North-to-South, West-to-East) + metadata using parallel multi-core decoding."""
        req_stride = max(1, min(4, int(stride)))
        wait_ev: threading.Event | None = None
        my_ev: threading.Event | None = None
        while True:
            with self._lock:
                if expected_generation is None:
                    expected_generation = self._frame_generation
                elif expected_generation != self._frame_generation:
                    raise KeyError("Dataset changed before frame delivery")
                if var_key not in self.variables:
                    raise KeyError(f"Unknown variable: {var_key}")
                entry = self.variables[var_key]
                ds = self.datasets[entry.ds_index]
                da = ds[entry.var_name]

                isel_dict: dict[str, int] = {}
                if entry.time_dim:
                    t_idx = max(0, min(time_idx, da.sizes[entry.time_dim] - 1))
                    isel_dict[entry.time_dim] = t_idx
                else:
                    t_idx = 0

                dim_indices = dim_indices or {}
                dim_labels: list[str] = []
                for i, ed in enumerate(entry.extra_dims):
                    dname = ed["dim"]
                    raw_i = dim_indices.get(dname, level_idx if i == 0 else 0)
                    idx_clamped = max(0, min(int(raw_i), da.sizes[dname] - 1))
                    isel_dict[dname] = idx_clamped
                    if idx_clamped < len(ed["values"]):
                        val_s = f"{ed['values'][idx_clamped]} {ed['units']}".strip()
                        dim_labels.append(f"{dname}={val_s}" if len(entry.extra_dims) > 1 else val_s)

                for d in da.dims:
                    if d not in (entry.lat_dim, entry.lon_dim, entry.channel_dim) and d not in isel_dict:
                        isel_dict[d] = 0

                orig_h = int(da.sizes[entry.lat_dim])
                orig_w = int(da.sizes[entry.lon_dim])
                eff_stride = min(req_stride, max(1, min(orig_w, orig_h) - 1))

                ds_lock = self._ds_locks.setdefault(entry.ds_index, threading.Lock())
                geom_cached = self._grid_geom_cache.get(var_key)
                nc_src = self._nc_sources.get(entry.ds_index)
                source = self._ds_sources.get(entry.ds_index, {})
                disk_source = source.get("playback_source")

            if geom_cached is None:
                geom_cached = self._ensure_grid_geom(var_key, da, entry, ds_lock)

            (
                orig_lat_min,
                orig_lat_max,
                orig_lon_min,
                orig_lon_max,
                flip_lat,
                lon_split,
                lon_order,
                flip_lon,
                lats_norm,
                lons_norm,
            ) = geom_cached

            crop_rc: tuple[int, int, int, int] | None = None
            lat_min, lat_max, lon_min, lon_max = orig_lat_min, orig_lat_max, orig_lon_min, orig_lon_max
            active_crop_meta: list[float] | None = None
            if eff_stride == 1 and crop_bbox is not None:
                resolved = self._resolve_crop_rc(crop_bbox, lats_norm, lons_norm)
                if resolved is not None:
                    crop_rc, (lat_min, lat_max, lon_min, lon_max) = resolved
                    active_crop_meta = [float(crop_bbox[0]), float(crop_bbox[1]), float(crop_bbox[2]), float(crop_bbox[3])]
            elif eff_stride > 1:
                lon_span = orig_lon_max - orig_lon_min
                closed_world = lon_span >= 359.95
                periodic_world = lon_span + lon_span / max(1, orig_w - 1) * 1.15 >= 359.5
                if periodic_world:
                    period_cols = orig_w - int(closed_world)
                    eff_stride = next(step for step in range(eff_stride, 0, -1) if period_cols % step == 0)
                lat_min = float(lats_norm[::eff_stride][-1])
                lon_max = float(lons_norm[::eff_stride][-1])

            selection = tuple(sorted(isel_dict.items()))
            cache_key = (id(entry), var_key, selection, eff_stride, crop_rc)
            with self._lock:
                if self.variables.get(var_key) is not entry:
                    continue
                cached = self._frame_cache.get(cache_key)
                if cached is not None:
                    self._frame_cache.move_to_end(cache_key)
                    return cached

                wait_ev = self._inflight_frames.get(cache_key)
                if wait_ev is None:
                    my_ev = threading.Event()
                    self._inflight_frames[cache_key] = my_ev
                    break

            wait_ev.wait(timeout=30.0)

        try:
            disk_key = None
            generation = self.playback_disk_cache.generation
            if disk_source and crop_rc is None and orig_h * orig_w >= 250_000 and entry.time_dim:
                try:
                    st = os.stat(disk_source[0])
                    if (st.st_size, st.st_mtime_ns, st.st_ctime_ns) == disk_source[1:4]:
                        disk_key = self.playback_disk_cache.key(disk_source, entry.var_name, selection, eff_stride)
                except OSError:
                    pass
            if disk_key:
                hit = self.playback_disk_cache.get(disk_key)
                if hit is not None:
                    payload, cached_meta = hit
                    meta = {**cached_meta, "label": entry.label}
                    if not _for_prewarm:
                        self._remember_frame(cache_key, entry, payload, meta)
                    return payload, meta

            t_decode_start = time.perf_counter()

            if entry.is_rgb and entry.channel_dim:
                with ds_lock:
                    self._check_frame_entry(var_key, entry)
                    slice_da = da.isel(isel_dict).transpose(entry.lat_dim, entry.lon_dim, entry.channel_dim)
                    rgb_arr = np.array(slice_da.values, copy=True)
                if rgb_arr.dtype != np.uint8:
                    rgb_arr = np.clip(np.nan_to_num(rgb_arr, nan=0.0), 0, 255).astype(np.uint8)
                if flip_lat:
                    rgb_arr = rgb_arr[::-1, :, :]
                if lon_split is not None or lon_order is not None:
                    order = lon_order
                    if order is None:
                        order = (np.arange(orig_w) + lon_split) % orig_w
                    if eff_stride > 1:
                        rgb_arr = rgb_arr[::eff_stride, order[::eff_stride], :]
                    else:
                        rgb_arr = rgb_arr[:, order, :]
                elif flip_lon:
                    rgb_arr = rgb_arr[:, ::-1, :]
                if crop_rc is not None:
                    r0, r1, c0, c1 = crop_rc
                    rgb_arr = rgb_arr[r0:r1, c0:c1, :]
                elif eff_stride > 1 and lon_split is None and lon_order is None:
                    rgb_arr = rgb_arr[::eff_stride, ::eff_stride, :]
                if rgb_arr.shape[2] == 3:
                    alpha = np.full((rgb_arr.shape[0], rgb_arr.shape[1], 1), 255, dtype=np.uint8)
                    rgb_arr = np.concatenate((rgb_arr, alpha), axis=2)
                height, width = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
                packed = (
                    np.ascontiguousarray(rgb_arr, dtype=np.uint8).tobytes(),
                    "rgba8",
                    0.0,
                    255.0,
                    width,
                    height,
                )
            else:
                use_uint16 = (orig_h * orig_w) > 1_000_000
                packed: tuple[bytes, str, float, float, int, int] | None = None
                grib_loc: tuple[str, int | tuple[int, int], tuple[int, int], float | None, bool] | None = None
                is_grib_src = source.get("kind") == "grib"
                if is_grib_src:
                    grib_loc = self._extract_grib_locator(da, isel_dict, entry.lat_dim, entry.lon_dim)
                    if grib_loc is not None:
                        grib_path, msg_offset, shape_hw, _missing_val, transpose_hw = grib_loc
                        try:
                            packed = _pb_fn("decode_grib2_packed")(
                                grib_path,
                                msg_offset,
                                shape_hw,
                                transpose_hw,
                                flip_lat,
                                flip_lon,
                                lon_split,
                                lon_order,
                                use_uint16,
                                eff_stride,
                                crop_rc,
                            )
                        except Exception as exc:
                            logger.debug("Direct GRIB2 fast decode fallback for %s: %s", var_key, exc)
                            packed = None

                if packed is None and orig_h * orig_w >= 250_000 and is_grib_src and (
                    crop_rc is not None or not entry.time_dim
                ):
                    shape = (orig_h, orig_w)
                    size = orig_h * orig_w * np.dtype(np.float32).itemsize

                    def read_grib() -> np.ndarray:
                        pool = self._get_decode_pool()
                        locator = grib_loc or self._extract_grib_locator(da, isel_dict, entry.lat_dim, entry.lon_dim)
                        if pool is not None and locator is not None:
                            try:
                                shared = SharedMemory(create=True, size=size)
                                try:
                                    pool.submit(_pb_fn("decode_grib_into"), shared.name, *locator).result()
                                    return np.ndarray(shape, dtype=np.float32, buffer=shared.buf).copy()
                                finally:
                                    shared.close()
                                    shared.unlink()
                            except Exception as exc:
                                logger.debug("Parallel GRIB decode fallback for %s: %s", var_key, exc)
                        with ds_lock:
                            self._check_frame_entry(var_key, entry)
                            frame = da.isel(isel_dict).transpose(entry.lat_dim, entry.lon_dim)
                            return np.array(frame.values, dtype=np.float32, copy=True)

                    data = self._get_grib_values(cache_key[:3], entry, size, read_grib)
                    if data is not None:
                        packed = _pb_fn("pack_frame_fast")(
                            data, flip_lat, flip_lon, lon_split, lon_order, use_uint16, eff_stride, crop_rc,
                        )
                if packed is None and orig_h * orig_w >= 250_000 and (nc_src is not None or disk_source):
                    pool = self._get_decode_pool()
                    if pool is not None:
                        grib_loc = self._extract_grib_locator(da, isel_dict, entry.lat_dim, entry.lon_dim)
                        if grib_loc is not None:
                            grib_path, msg_offset, shape_hw, missing_val, transpose_hw = grib_loc
                            try:
                                packed = pool.submit(
                                    _pb_fn("decode_grib_frame"),
                                    grib_path,
                                    msg_offset,
                                    shape_hw,
                                    missing_val,
                                    transpose_hw,
                                    flip_lat,
                                    flip_lon,
                                    lon_split,
                                    lon_order,
                                    use_uint16,
                                    eff_stride,
                                    crop_rc,
                                ).result()
                            except Exception as exc:
                                logger.debug("Parallel GRIB decode fallback for %s: %s", var_key, exc)
                                packed = None
                        elif nc_src is not None and os.path.isfile(nc_src[0]):
                            nc_path, grp_name = nc_src
                            try:
                                idx_tuple = tuple(
                                    slice(None) if d in (entry.lat_dim, entry.lon_dim) else int(isel_dict[d])
                                    for d in da.dims
                                )
                                transpose_hw = da.dims.index(entry.lat_dim) > da.dims.index(entry.lon_dim)
                                packed = pool.submit(
                                    _pb_fn("decode_netcdf_frame"),
                                    nc_path,
                                    grp_name,
                                    entry.var_name,
                                    idx_tuple,
                                    transpose_hw,
                                    flip_lat,
                                    flip_lon,
                                    lon_split,
                                    lon_order,
                                    use_uint16,
                                    eff_stride,
                                    crop_rc,
                                ).result()
                            except Exception as exc:
                                logger.debug("Parallel NetCDF decode fallback for %s: %s", var_key, exc)
                                packed = None

                if packed is None and source.get("kind") == "regridded":
                    regrid_backend = self._unwrap_regridded_backend(da)
                    if regrid_backend is not None and da.dims.index(entry.lat_dim) < da.dims.index(entry.lon_dim):
                        def _load_regrid_source(
                            src_da: xr.DataArray,
                            src_isel: dict[str, int],
                            sp_dims: tuple[str, ...],
                        ) -> np.ndarray | None:
                            loc = self._extract_grib_locator(src_da, src_isel, sp_dims[0], sp_dims[1])
                            if loc is not None:
                                g_path, m_off, s_hw, _mv, t_hw = loc
                                fast_vals = _pb_fn("decode_grib2_values")(g_path, m_off, s_hw, t_hw)
                                if fast_vals is not None:
                                    return fast_vals
                                pool = self._get_decode_pool()
                                if pool is not None:
                                    sh_size = int(s_hw[0]) * int(s_hw[1]) * np.dtype(np.float32).itemsize
                                    out_shape = (s_hw[1], s_hw[0]) if t_hw else s_hw
                                    try:
                                        shared = SharedMemory(create=True, size=sh_size)
                                        try:
                                            pool.submit(_pb_fn("decode_grib_into"), shared.name, *loc).result()
                                            return np.ndarray(out_shape, dtype=np.float32, buffer=shared.buf).copy()
                                        finally:
                                            shared.close()
                                            shared.unlink()
                                    except Exception:
                                        pass
                            with ds_lock:
                                self._check_frame_entry(var_key, entry)
                                sl = src_da.isel(src_isel) if src_isel else src_da
                                if tuple(sl.dims) != sp_dims:
                                    sl = sl.transpose(*sp_dims)
                                return np.array(sl.values, dtype=np.float32, copy=True)

                        lat_key = slice(None)
                        lon_key = slice(None)
                        pack_stride = eff_stride
                        pack_crop = crop_rc
                        if lon_split is None and lon_order is None:
                            if crop_rc is not None and eff_stride == 1:
                                r0, r1, c0, c1 = crop_rc
                                lat_key = slice(orig_h - r1, orig_h - r0) if flip_lat else slice(r0, r1)
                                lon_key = slice(orig_w - c1, orig_w - c0) if flip_lon else slice(c0, c1)
                                pack_crop = None
                            elif eff_stride > 1:
                                lat_key = slice((orig_h - 1) % eff_stride if flip_lat else 0, None, eff_stride)
                                lon_key = slice((orig_w - 1) % eff_stride if flip_lon else 0, None, eff_stride)
                                pack_stride = 1
                        try:
                            data = regrid_backend.read_2d_slice(
                                isel_dict,
                                lat_key=lat_key,
                                lon_key=lon_key,
                                source_loader=_load_regrid_source,
                            )
                            packed = _pb_fn("pack_frame_fast")(
                                data,
                                flip_lat,
                                flip_lon,
                                lon_split,
                                lon_order,
                                use_uint16,
                                stride=pack_stride,
                                crop_rc=pack_crop,
                            )
                        except Exception as exc:
                            logger.debug("Parallel regrid decode fallback for %s: %s", var_key, exc)
                            packed = None

                if packed is None:
                    with ds_lock:
                        self._check_frame_entry(var_key, entry)
                        slice_da = da.isel(isel_dict).transpose(entry.lat_dim, entry.lon_dim)
                        data = np.array(slice_da.values, dtype=np.float32, copy=True)
                    packed = _pb_fn("pack_frame_fast")(
                        data,
                        flip_lat,
                        flip_lon,
                        lon_split,
                        lon_order,
                        use_uint16,
                        stride=eff_stride,
                        crop_rc=crop_rc,
                    )

            payload, dtype_name, frame_min, frame_max, width, height = packed

            time_label = entry.times[t_idx] if t_idx < len(entry.times) else ""
            if entry.time_dim and "valid_time" in da.coords and da.coords["valid_time"].ndim >= 2:
                try:
                    with ds_lock:
                        self._check_frame_entry(var_key, entry)
                        vt_da = da.coords["valid_time"]
                        vt_isel = {k: v for k, v in isel_dict.items() if k in vt_da.dims}
                        if vt_isel:
                            time_label = _format_time_label(vt_da.isel(vt_isel).values)
                except Exception:
                    pass
            level_label = " • ".join(dim_labels)

            meta = {
                "width": int(width),
                "height": int(height),
                "origWidth": int(orig_w),
                "origHeight": int(orig_h),
                "stride": int(eff_stride),
                "crop": active_crop_meta,
                "dtype": dtype_name,
                "isRgb": bool(entry.is_rgb),
                "latMin": lat_min,
                "latMax": lat_max,
                "lonMin": lon_min,
                "lonMax": lon_max,
                "origLatMin": orig_lat_min,
                "origLatMax": orig_lat_max,
                "origLonMin": orig_lon_min,
                "origLonMax": orig_lon_max,
                "frameMin": frame_min,
                "frameMax": frame_max,
                "varName": entry.var_name,
                "label": entry.label,
                "units": entry.units,
                "timeIdx": t_idx,
                "timeLabel": time_label,
                "levelLabel": level_label,
            }
            decode_ms = (time.perf_counter() - t_decode_start) * 1000.0
            if not _for_prewarm:
                self._remember_frame(cache_key, entry, payload, meta)
            if disk_key:
                if _for_prewarm:
                    self.playback_disk_cache.put_sync(disk_key, (payload, meta), generation)
                else:
                    self.playback_disk_cache.put(disk_key, (payload, meta), generation)
                    if (
                        self._prewarm_enabled
                        and self._memory_pressure == 0
                        and decode_ms >= 40.0
                        and disk_source
                        and entry.time_dim
                        and len(entry.times) > 1
                    ):
                        self._schedule_prewarm(
                            entry,
                            var_key,
                            t_idx,
                            level_idx,
                            dim_indices,
                            eff_stride,
                            expected_generation,
                            disk_source,
                            isel_dict,
                        )
            return payload, meta
        finally:
            if my_ev is not None:
                with self._lock:
                    self._inflight_frames.pop(cache_key, None)
                my_ev.set()

    def _remember_frame(self, key: tuple, entry: VariableEntry, payload: bytes, meta: dict[str, Any]) -> None:
        with self._lock:
            self._check_frame_entry(key[1], entry)
            if len(payload) <= self._frame_cache_max_bytes:
                self._frame_cache[key] = (payload, meta)
                self._frame_cache_bytes += len(payload)
                self._trim_frame_cache()

    def get_global_minmax(
        self,
        var_key: str,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
    ) -> tuple[float, float]:
        """Compute min/max across timesteps lazily (one slice at a time to stay low-RAM on 1GB+ files)."""
        with self._lock:
            dim_indices = dim_indices or {}
            cache_key = (var_key, level_idx, tuple(sorted((str(k), int(v)) for k, v in dim_indices.items())))
            if cache_key in self._global_minmax_cache:
                return self._global_minmax_cache[cache_key]

            entry = self.variables[var_key]
            if entry.is_rgb:
                self._global_minmax_cache[cache_key] = (0.0, 255.0)
                return (0.0, 255.0)
            ds = self.datasets[entry.ds_index]
            da = ds[entry.var_name]
            sel_extra: dict[str, int] = {}
            for i, ed in enumerate(entry.extra_dims):
                dname = ed["dim"]
                raw_i = dim_indices.get(dname, level_idx if i == 0 else 0)
                sel_extra[dname] = max(0, min(int(raw_i), da.sizes[dname] - 1))
            if sel_extra:
                da = da.isel(sel_extra)

            ds_lock = self._ds_locks.setdefault(entry.ds_index, threading.Lock())

        n_t = da.sizes[entry.time_dim] if entry.time_dim else 1
        step_indices = (
            np.linspace(0, n_t - 1, 24, dtype=int)
            if n_t > 24 and da.sizes[entry.lat_dim] * da.sizes[entry.lon_dim] > 500_000
            else range(n_t)
        )
        gmin, gmax = float("inf"), float("-inf")
        for ti in step_indices:
            with ds_lock:
                self._check_frame_entry(var_key, entry)
                frame = da.isel({entry.time_dim: int(ti)}) if entry.time_dim else da
                vals = np.asarray(frame.values, dtype=np.float32)
            lo = float(np.fmin.reduce(vals, axis=None, initial=np.inf))
            hi = float(np.fmax.reduce(vals, axis=None, initial=-np.inf))
            if lo == -np.inf or hi == np.inf:
                mask = np.isfinite(vals)
                lo = float(np.min(vals, where=mask, initial=np.inf))
                hi = float(np.max(vals, where=mask, initial=-np.inf))
                del mask
            gmin, gmax = min(gmin, lo), max(gmax, hi)
            del vals, frame

        res = (0.0, 1.0) if not np.isfinite(gmin) else (gmin, gmax)
        with self._lock:
            self._check_frame_entry(var_key, entry)
            self._global_minmax_cache[cache_key] = res
            return res
