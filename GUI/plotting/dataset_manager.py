"""Core DatasetManager class coordinating GRIB/NetCDF loading, metadata, and playback."""

from __future__ import annotations

import atexit
import concurrent.futures
import logging
import os
import re
import sys
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

try:
    from playback_cache import GB, MIB, PROFILES, PlaybackDiskCache
except ImportError:
    from GUI.playback_cache import GB, MIB, PROFILES, PlaybackDiskCache

from .coords import (
    VariableEntry,
    _find_coord_name,
    _format_time_label,
    _resolve_time_labels,
    normalize_longitude_axis,
)
from .derived import _DerivedMixin
from .frames import _FramesMixin
from .trajectory import _TrajectoryMixin

logger = logging.getLogger(__name__)


class DatasetManager(_DerivedMixin, _TrajectoryMixin, _FramesMixin):
    """Manages loaded xarray datasets (NetCDF or GRIB via cfgrib) for WebGL plotting."""

    def __init__(self, *, enable_disk_cache: bool = True, register_atexit: bool = True) -> None:
        self._lock = threading.RLock()
        self.file_path: str | None = None
        self.datasets: list[xr.Dataset] = []
        self._ds_locks: dict[int, threading.Lock] = {}
        self.variables: dict[str, VariableEntry] = {}
        self._global_minmax_cache: dict[tuple, tuple[float, float]] = {}
        self._grid_geom_cache: dict[str, tuple[Any, ...]] = {}
        self._frame_cache: OrderedDict[tuple, tuple[bytes, dict[str, Any]]] = OrderedDict()
        self._frame_cache_bytes: int = 0
        self._frame_cache_max_bytes: int = 192 * 1024 * 1024
        self._grib_values: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._grib_values_bytes = 0
        self._grib_reads: dict[tuple, concurrent.futures.Future[np.ndarray]] = {}
        self._memory_pressure = 0
        self._frame_generation = 0
        self.playback_disk_cache = PlaybackDiskCache(
            Path.home() / ".metplot_cache" / "playback",
            background_writes=bool(enable_disk_cache),
        )
        if not enable_disk_cache:
            self.playback_disk_cache.configure(0)
        self.playback_profile = PROFILES["balanced"]
        self._nc_sources: dict[int, tuple[str, str | None]] = {}
        self._ds_sources: dict[int, dict[str, Any]] = {}
        self._inflight_frames: dict[tuple, threading.Event] = {}
        self._decode_pool: concurrent.futures.ProcessPoolExecutor | None = None
        self._decode_pool_disabled: bool = False
        self._decode_pool_lock = threading.Lock()
        self._atexit_cb = None
        if register_atexit:
            self_ref = weakref.ref(self)

            def _atexit_shutdown() -> None:
                inst = self_ref()
                if inst is not None:
                    inst._shutdown_decode_pool()

            self._atexit_cb = _atexit_shutdown
            atexit.register(_atexit_shutdown)
        self._prewarm_enabled: bool = bool(enable_disk_cache)
        self._prewarm_gen: int = 0
        self._prewarm_active_sig: tuple | None = None
        self._prewarm_lock = threading.Lock()
        self._prewarm_pool: concurrent.futures.ThreadPoolExecutor | None = None

    def _cancel_prewarm(self) -> None:
        """Invalidate any running or queued background timeline pre-warm jobs."""
        with self._prewarm_lock:
            self._prewarm_gen += 1
            self._prewarm_active_sig = None

    def configure_playback(
        self,
        profile: str,
        disk_gb: int,
        prewarm_enabled: bool | None = None,
    ) -> None:
        """Apply the selected cache and decoder budgets."""
        with self._decode_pool_lock:
            new_profile = PROFILES.get(profile, PROFILES["balanced"])
            if new_profile["workers"] != self.playback_profile["workers"]:
                self._shutdown_decode_pool(cancel_pending=False)
            self.playback_profile = new_profile
        if prewarm_enabled is not None:
            self._prewarm_enabled = bool(prewarm_enabled)
        if not self._prewarm_enabled or disk_gb <= 0:
            self._cancel_prewarm()
        with self._lock:
            self._memory_pressure = 0
            self._frame_cache_max_bytes = new_profile["pythonMiB"] * MIB
            self._trim_frame_cache()
            self._trim_grib_values()
        self.playback_disk_cache.configure(disk_gb * GB)

    def _trim_frame_cache(self) -> None:
        while self._frame_cache_bytes > self._frame_cache_max_bytes and self._frame_cache:
            _, (payload, _) = self._frame_cache.popitem(last=False)
            self._frame_cache_bytes -= len(payload)

    def _grib_values_limit(self) -> int:
        return 0 if self._memory_pressure == 2 else 2 * self._frame_cache_max_bytes

    def _trim_grib_values(self) -> None:
        while self._grib_values_bytes > self._grib_values_limit():
            _, values = self._grib_values.popitem(last=False)
            self._grib_values_bytes -= values.nbytes

    def playback_memory(self, rss: int) -> dict[str, int | float]:
        """Reduce packed frame retention under sustained process memory pressure."""
        with self._lock:
            profile = self.playback_profile
            ratio = rss / (profile["ramGB"] * GB)
            high = 0.90 if self._memory_pressure == 2 else 0.95
            moderate = 0.80 if self._memory_pressure else 0.85
            pressure = 2 if ratio >= high else 1 if ratio >= moderate else 0
            self._memory_pressure = pressure
            if pressure > 0:
                self._cancel_prewarm()
            self._frame_cache_max_bytes = (profile["pythonMiB"] * MIB) >> pressure
            self._trim_frame_cache()
            self._trim_grib_values()
            return {
                "rss": rss, "pressure": pressure, "pythonFrameBytes": self._frame_cache_bytes,
                "gribValuesBytes": self._grib_values_bytes,
            }

    def _get_decode_pool(self) -> concurrent.futures.ProcessPoolExecutor | None:
        """Lazily start a multi-core ProcessPoolExecutor for parallel GRIB/NetCDF decoding."""
        if self._decode_pool_disabled:
            return None
        if self._decode_pool is not None:
            return self._decode_pool
        with self._decode_pool_lock:
            if self._decode_pool is not None:
                return self._decode_pool
            if self._decode_pool_disabled:
                return None
            main_mod = sys.modules.get("__main__")
            main_file = getattr(main_mod, "__file__", None)
            if not main_file or str(main_file).startswith("<"):
                self._decode_pool_disabled = True
                return None
            try:
                gui_dir = str(Path(__file__).resolve().parent.parent)
                repo_root = str(Path(__file__).resolve().parent.parent.parent)
                cur_pp = os.environ.get("PYTHONPATH", "")
                pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
                for extra_dir in (repo_root, gui_dir):
                    if extra_dir not in pp_parts:
                        pp_parts.insert(0, extra_dir)
                os.environ["PYTHONPATH"] = os.pathsep.join(pp_parts)
                workers = min(self.playback_profile["workers"], os.cpu_count() or 1)
                self._decode_pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
                logger.info("Started multi-core frame decoder pool with %d worker processes", workers)
            except Exception as exc:
                logger.warning("Multi-core frame decoder pool unavailable (%s); using in-process fallback", exc)
                self._decode_pool_disabled = True
                return None
            return self._decode_pool

    def _shutdown_decode_pool(self, cancel_pending: bool = True) -> None:
        """Cleanly terminate worker processes on application exit."""
        pool = self._decode_pool
        self._decode_pool = None
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=cancel_pending)
            except Exception:
                pass

    def close(self) -> None:
        self._cancel_prewarm()
        self._shutdown_decode_pool()
        prewarm_pool = self._prewarm_pool
        self._prewarm_pool = None
        if prewarm_pool is not None:
            try:
                prewarm_pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        try:
            self.playback_disk_cache.shutdown()
        except Exception:
            pass
        if self._atexit_cb is not None:
            try:
                atexit.unregister(self._atexit_cb)
            except Exception:
                pass
            self._atexit_cb = None
        with self._lock:
            self._frame_generation += 1
            datasets, ds_locks = self.datasets, self._ds_locks
            self.datasets = []
            self._ds_locks = {}
            self.variables = {}
            self._global_minmax_cache = {}
            self._grid_geom_cache = {}
            self._frame_cache.clear()
            self._frame_cache_bytes = 0
            self._grib_values.clear()
            self._grib_values_bytes = 0
            self._nc_sources.clear()
            self._ds_sources.clear()
            self.file_path = None
        for index, ds in enumerate(datasets):
            with ds_locks.get(index, threading.Lock()):
                try:
                    ds.close()
                except Exception:
                    pass

    def _register_dataarray(
        self,
        ds_idx: int,
        gname: str,
        vname: str,
        da: xr.DataArray,
        multi_group: bool = False,
        suffix_note: str = "",
        key_override: str | None = None,
    ) -> str | None:
        lat_dim = _find_coord_name(da, ("latitude", "lat", "y"))
        lon_dim = _find_coord_name(da, ("longitude", "lon", "x"))
        if not lat_dim or not lon_dim:
            return None
        if da.sizes[lat_dim] < 2 or da.sizes[lon_dim] < 2:
            return None

        time_dim = _find_coord_name(da, ("valid_time", "step", "time", "forecast_time"))
        channel_dim: str | None = None
        is_rgb = False
        for d in da.dims:
            dstr = str(d)
            if dstr in (lat_dim, lon_dim, time_dim):
                continue
            if da.sizes[d] in (3, 4) and (
                bool(da.attrs.get("metplot_rgb"))
                or (dstr.lower() in ("channel", "band", "rgb", "rgba") and da.dtype == np.uint8)
            ):
                channel_dim = dstr
                is_rgb = True
                break
        other_dims = [str(d) for d in da.dims if d not in (lat_dim, lon_dim, time_dim, channel_dim)]

        times: list[str] = _resolve_time_labels(da, time_dim)

        # Dynamically capture ALL non-geo, non-time dimensions (ensembles, init runs, levels, depth, etc.)
        extra_dims: list[dict[str, Any]] = []
        for dim_name in other_dims:
            dcoord = da.coords[dim_name] if dim_name in da.coords else None
            dunits = ""
            if dcoord is not None:
                dunits = str(dcoord.attrs.get("units", ""))
                vals_arr = dcoord.values
                if np.issubdtype(vals_arr.dtype, np.datetime64) or np.issubdtype(vals_arr.dtype, np.timedelta64):
                    dvals = [_format_time_label(v) for v in vals_arr]
                    dunits = ""
                else:
                    dvals = [f"{v:g}" if isinstance(v, (float, np.floating)) else str(v) for v in vals_arr]
            else:
                dvals = [str(i) for i in range(da.sizes[dim_name])]
            extra_dims.append({
                "dim": dim_name,
                "units": dunits,
                "values": dvals,
            })

        level_dim = extra_dims[0]["dim"] if extra_dims else None
        levels = extra_dims[0]["values"] if extra_dims else []
        level_units = extra_dims[0]["units"] if extra_dims else ""

        long_name = str(da.attrs.get("long_name") or da.attrs.get("GRIB_name") or vname)
        units = str(da.attrs.get("units") or da.attrs.get("GRIB_units") or "")
        level_type = str(da.attrs.get("GRIB_typeOfLevel") or gname)
        key = key_override or f"{ds_idx}:{vname}"
        label = f"{vname} — {long_name}"
        if units:
            label += f" [{units}]"
        if multi_group and level_type and level_type != "root":
            label += f" ({level_type})"
        if extra_dims:
            dims_summary = ", ".join(f"{ed['dim']}({len(ed['values'])})" for ed in extra_dims)
            label += f" [{dims_summary}]"
        if suffix_note:
            label += suffix_note

        self.variables[key] = VariableEntry(
            key=key,
            var_name=str(vname),
            ds_index=ds_idx,
            group_name=gname,
            label=label,
            units=units,
            lat_dim=lat_dim,
            lon_dim=lon_dim,
            time_dim=time_dim,
            level_dim=level_dim,
            times=times,
            levels=levels,
            level_units=level_units,
            extra_dims=extra_dims,
            is_rgb=is_rgb,
            channel_dim=channel_dim,
        )
        return key

    def load_file(self, path: str | Path, append: bool = False) -> dict[str, Any]:
        path = Path(path)
        st = path.stat()
        disk_source = (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns)

        if not append:
            self.close()

        ext = path.suffix.lower()
        loaded: list[tuple[str, xr.Dataset]] = []
        grib_idx_path: str | None = None
        grib_consolidated = False

        if ext in (".grib", ".grib2", ".grb", ".grb2"):
            import hashlib
            import cfgrib
            from MetPlot.Interpolation import consolidate_grib_datasets
            from MetPlot.utils.grib64 import patch_cfgrib_64bit_offsets

            patch_cfgrib_64bit_offsets()

            # Cache the cfgrib index in ~/.metplot_cache/grib_idx so multi-hypercube
            # files (like ensembles with cf+pf) scan the GRIB once instead of N times
            # and never leave .idx files next to the user's GRIB file.
            sig = hashlib.md5(f"v2|{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()
            idx_dir = Path.home() / ".metplot_cache" / "grib_idx"
            idx_dir.mkdir(parents=True, exist_ok=True)
            idx_path = str(idx_dir / f"{sig}.idx")
            grib_idx_path = idx_path

            raw_dsets = cfgrib.open_datasets(
                str(path),
                backend_kwargs={"indexpath": idx_path},
            )
            # Only run eager consolidation if a variable is fragmented across multiple
            # 0D-step hypercubes (e.g. ECMWF tp); otherwise keep cfgrib datasets lazy (<0.5s open!).
            single_step_counts: dict[tuple[str, str], int] = {}
            for ds in raw_dsets:
                if "step" not in ds.dims and "valid_time" not in ds.dims and "time" not in ds.dims:
                    for vn, da in ds.data_vars.items():
                        dt = da.attrs.get("GRIB_dataType")
                        dt_key = str(dt) if dt in ("cf", "pf") else ""
                        sk = (str(vn), dt_key)
                        single_step_counts[sk] = single_step_counts.get(sk, 0) + 1
            needs_consolidation = any(c > 1 for c in single_step_counts.values())
            grib_consolidated = needs_consolidation
            dsets = consolidate_grib_datasets(raw_dsets) if needs_consolidation else raw_dsets
            for i, ds in enumerate(dsets):
                gname = self._infer_group_name(ds, i)
                loaded.append((gname, ds))
        else:
            root_ds = xr.open_dataset(str(path))
            if len(root_ds.data_vars) > 0:
                loaded.append(("root", root_ds))
            else:
                root_ds.close()
                try:
                    import netCDF4

                    with netCDF4.Dataset(str(path), "r") as nc:
                        groups = list(nc.groups.keys())
                    for g in groups:
                        gds = xr.open_dataset(str(path), group=g)
                        if len(gds.data_vars) > 0:
                            loaded.append((g, gds))
                        else:
                            gds.close()
                except Exception as exc:
                    raise RuntimeError(f"Could not read NetCDF groups from {path}: {exc}") from exc

        if not loaded:
            raise ValueError(f"No gridded variables found in {path.name}")

        from MetPlot.grids import SpectralGridError, normalize_dataset_grid

        normalized: list[tuple[str, xr.Dataset, bool]] = []
        spectral_error: SpectralGridError | None = None
        for gname, ds in loaded:
            try:
                norm_ds, was_regridded = normalize_dataset_grid(ds)
                normalized.append((gname, norm_ds, was_regridded))
            except SpectralGridError as exc:
                spectral_error = exc
                normalized.append((gname, ds, False))

        with self._lock:
            base_idx = len(self.datasets) if append else 0
            if not append or not self.file_path:
                self.file_path = str(path)
            else:
                self.file_path = f"{self.file_path} + {path.name}"
            self.datasets.extend([ds for _, ds, _ in normalized])
            if not append:
                self.variables = {}
                self._global_minmax_cache = {}

            for local_idx, (gname, ds, was_regridded) in enumerate(normalized):
                ds_idx = base_idx + local_idx
                if was_regridded:
                    self._ds_sources[ds_idx] = {"kind": "regridded"}
                elif ext not in (".grib", ".grib2", ".grb", ".grb2"):
                    grp = None if gname == "root" else gname
                    self._nc_sources[ds_idx] = (str(path.resolve()), grp)
                    self._ds_sources[ds_idx] = {"kind": "netcdf", "path": disk_source[0], "group": grp}
                elif not grib_consolidated:
                    self._ds_sources[ds_idx] = {
                        "kind": "grib",
                        "path": str(path.resolve()),
                        "idx_path": grib_idx_path or "",
                        "local_idx": local_idx,
                    }
                else:
                    self._ds_sources[ds_idx] = {"kind": "memory"}
                self._ds_sources[ds_idx]["playback_source"] = (*disk_source, local_idx)
                for vname, da in ds.data_vars.items():
                    self._register_dataarray(
                        ds_idx=ds_idx,
                        gname=gname,
                        vname=str(vname),
                        da=da,
                        multi_group=(len(normalized) > 1 or append),
                        suffix_note=(f" · {path.name}" if append else ""),
                    )

            if not self.variables:
                if spectral_error is not None:
                    raise ValueError(f"{path.name}: {spectral_error}") from spectral_error
                has_unstructured = any(
                    any(d in ds.dims for d in ("values", "ncells", "cell"))
                    for ds in self.datasets
                )
                if has_unstructured:
                    raise ValueError(
                        f"{path.name} is an unstructured ICON grid. Regrid it to 0.125° or 0.25° on the Process page first."
                    )
                raise ValueError(f"No 2D lat/lon variables found in {path.name}")

            return self.get_metadata()

    def _detect_model_hint(self) -> str | None:
        """Best-effort detection of which weather model produced the loaded dataset."""
        tokens: list[str] = []
        if self.file_path:
            tokens.append(Path(self.file_path).name.lower())
        for ds in self.datasets:
            for k in ("GRIB_centre", "centre", "institution", "source", "title", "model"):
                val = ds.attrs.get(k)
                if val:
                    tokens.append(str(val).lower())
            for v in ds.data_vars.values():
                for k in ("GRIB_centre", "GRIB_centreDescription"):
                    val = v.attrs.get(k)
                    if val:
                        tokens.append(str(val).lower())
                break
        blob = " ".join(tokens)
        if "aifs" in blob:
            return "ECMWF AIFS 0.25°"
        if "ecmwf" in blob or "ecmf" in blob or "ifs" in blob:
            if "0p1" in blob or "0.1" in blob:
                return "ECMWF IFS 0.1°"
            return "ECMWF IFS 0.25°"
        if "icon" in blob or "edzw" in blob or "dwd" in blob:
            return "ICON"
        if "geps" in blob:
            return "GEPS"
        if "gem" in blob or "cwao" in blob or "cmc" in blob:
            return "GEM"
        if "gfs" in blob or "kwbc" in blob or "ncep" in blob:
            return "GFS"
        return None

    def resolve_uid_extras(
        self,
        uid: str,
        preset_store: Any = None,
        matched_var_name: str = "",
    ) -> dict[str, Any]:
        """Return user-configured per-model extra options (scale, offset, unit) for a Unified ID."""
        if preset_store is None or uid not in preset_store.unified_ids:
            return {}
        models_map = preset_store.unified_ids[uid].get("models") or {}
        if not models_map:
            return {}

        def _extract(entry: dict) -> dict[str, Any]:
            out: dict[str, Any] = {}
            if entry.get("scale") is not None:
                out["scale"] = float(entry["scale"])
            if entry.get("offset") is not None:
                out["offset"] = float(entry["offset"])
            if entry.get("unit"):
                out["unit"] = str(entry["unit"])
            return out

        hint = self._detect_model_hint()
        if hint and hint in models_map:
            ex = _extract(models_map[hint])
            if ex:
                return ex
            # If ECMWF IFS 0.25° didn't have extras, check sibling ECMWF IFS 0.1°
            if hint.startswith("ECMWF IFS"):
                for alt in ("ECMWF IFS 0.1°", "ECMWF IFS 0.25°"):
                    if alt in models_map:
                        ex = _extract(models_map[alt])
                        if ex:
                            return ex

        # Fallback: match by model's plot_var or variable name if unique
        if matched_var_name:
            mv = matched_var_name.lower()
            for entry in models_map.values():
                pv = (entry.get("plot_var") or "").lower()
                vv = (entry.get("variable") or "").lower()
                if mv in (pv, vv):
                    ex = _extract(entry)
                    if ex:
                        return ex
        return {}

    def resolve_var_for_preset(
        self,
        var_or_uid: str,
        preset_store: Any = None,
    ) -> tuple[str | None, dict[str, int]]:
        """Resolve a variable name, key, or Unified Parameter ID into (var_key, dim_indices)."""
        with self._lock:
            if var_or_uid in self.variables:
                return var_or_uid, {}

            # Direct var_name match (case-insensitive)
            low = var_or_uid.lower()
            for key, e in self.variables.items():
                if e.var_name.lower() == low:
                    return key, {}

            # Unified ID match
            if preset_store is not None and var_or_uid in preset_store.unified_ids:
                uid_cfg = preset_store.unified_ids[var_or_uid]
                pm = uid_cfg.get("plot_match") or {}
                cand_names = [str(v).lower() for v in pm.get("vars", [])]
                for m_entry in (uid_cfg.get("models") or {}).values():
                    for fld in ("plot_var", "variable"):
                        val = (m_entry.get(fld) or "").strip().lower()
                        if val and val not in cand_names:
                            cand_names.append(val)
                target_lvl = pm.get("level_value")
                for key, e in self.variables.items():
                    if e.var_name.lower() in cand_names:
                        dim_indices: dict[str, int] = {}
                        if target_lvl is not None:
                            for ed in e.extra_dims:
                                if ed["dim"].lower() in ("isobaricinhpa", "level", "plev", "isobaric"):
                                    try:
                                        vals = [float(v) for v in ed["values"]]
                                        best_i = int(np.argmin([abs(v - float(target_lvl)) for v in vals]))
                                        dim_indices[ed["dim"]] = best_i
                                    except ValueError:
                                        pass
                        return key, dim_indices
            return None, {}

    @staticmethod
    def _infer_group_name(ds: xr.Dataset, fallback: int) -> str:
        for v in ds.data_vars.values():
            t = v.attrs.get("GRIB_typeOfLevel")
            dt = v.attrs.get("GRIB_dataType")
            if t:
                return f"{t}_{dt}" if dt in ("cf", "pf") else str(t)
        return f"group_{fallback}"

    def get_metadata(self) -> dict[str, Any]:
        with self._lock:
            totals: dict[str, int] = {}
            for e in self.variables.values():
                totals[e.var_name] = totals.get(e.var_name, 0) + 1

            seen: dict[str, int] = {}
            var_list: list[dict[str, Any]] = []
            for e in self.variables.values():
                idx = seen.get(e.var_name, 0) + 1
                seen[e.var_name] = idx
                is_dup = totals[e.var_name] > 1
                formula_name = f"{e.var_name}{idx}" if is_dup else e.var_name
                label = e.label
                if is_dup and label.startswith(f"{e.var_name} — "):
                    label = f"{formula_name} — {label[len(e.var_name) + 3:]}"
                elif is_dup:
                    label = f"{formula_name}: {label}"
                var_list.append(
                    {
                        "key": e.key,
                        "var_name": e.var_name,
                        "formula_name": formula_name,
                        "label": label,
                        "units": e.units,
                        "times": e.times,
                        "levels": e.levels,
                        "level_dim": e.level_dim,
                        "level_units": e.level_units,
                        "extra_dims": e.extra_dims,
                        "is_rgb": e.is_rgb,
                    }
                )
            return {
                "file_path": self.file_path,
                "file_name": Path(self.file_path).name if self.file_path else "",
                "frame_generation": self._frame_generation,
                "variables": var_list,
            }
