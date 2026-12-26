"""Derived variable computation mixin (formulas, scripts, diffs, ensembles, spaghetti)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from .coords import VariableEntry, _resolve_time_labels, normalize_longitude_axis

logger = logging.getLogger(__name__)


class _DerivedMixin:
    """Mixin providing derived-field, script, diff, ensemble, and spaghetti methods for DatasetManager."""

    def add_formula_variable(
        self,
        name: str,
        expression: str,
        units: str = "",
        preset_store: Any = None,
        progress_cb: Any = None,
    ) -> tuple[str, dict[str, Any]]:
        """Evaluate a mathematical/xarray formula and register the result as a live variable."""
        from presets_and_formulas import evaluate_formula, extract_formula_names

        safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_") or "formula_var"
        needed_names = extract_formula_names(expression)

        with self._lock:
            if not self.variables:
                raise ValueError("Load a NetCDF or GRIB file before evaluating formulas.")

            env_vars: dict[str, xr.DataArray] = {}
            var_counts: dict[str, int] = {}
            for key, entry in self.variables.items():
                da = self.datasets[entry.ds_index][entry.var_name]
                count = var_counts.get(entry.var_name, 0) + 1
                var_counts[entry.var_name] = count
                if entry.var_name not in env_vars:
                    env_vars[entry.var_name] = da
                numbered = f"{entry.var_name}{count}"
                if numbered not in env_vars:
                    env_vars[numbered] = da

            if preset_store is not None:
                for uid in needed_names:
                    if uid in env_vars or uid not in preset_store.unified_ids:
                        continue
                    vk, didx = self.resolve_var_for_preset(uid, preset_store)
                    if vk is not None:
                        entry = self.variables[vk]
                        da = self.datasets[entry.ds_index][entry.var_name]
                        if didx:
                            da = da.isel(didx)
                        extras = self.resolve_uid_extras(uid, preset_store, entry.var_name)
                        sc = extras.get("scale")
                        off = extras.get("offset")
                        if sc is not None and abs(sc - 1.0) > 1e-12:
                            da = da * sc
                        if off is not None and abs(off) > 1e-12:
                            da = da + off
                        env_vars[uid] = da

        result_da = evaluate_formula(expression, env_vars, progress_cb=progress_cb)
        result_da = result_da.rename(safe_name)
        result_da.attrs["long_name"] = f"{name} ({expression})"
        if units:
            result_da.attrs["units"] = units

        with self._lock:
            virt_ds = result_da.to_dataset(name=safe_name)
            key_override = f"formula:{safe_name}"
            ds_idx = self._alloc_derived_slot(key_override, virt_ds)
            key = self._register_dataarray(
                ds_idx=ds_idx,
                gname="formula",
                vname=safe_name,
                da=virt_ds[safe_name],
                multi_group=True,
                key_override=key_override,
            )
            if not key:
                raise ValueError("Formula result does not have 2D latitude/longitude dimensions.")
            self._evict_var_caches(key)
            return key, self.get_metadata()

    def _alloc_derived_slot(self, key_override: str, virt_ds: xr.Dataset) -> int:
        """Reuse the dataset slot when overwriting a derived variable exclusively backed by it."""
        prev = self.variables.get(key_override)
        if prev is not None and 0 <= prev.ds_index < len(self.datasets):
            old_idx = prev.ds_index
            shared = any(
                k != key_override and e.ds_index == old_idx
                for k, e in self.variables.items()
            )
            if not shared:
                old_ds = self.datasets[old_idx]
                self.datasets[old_idx] = virt_ds
                self._nc_sources.pop(old_idx, None)
                self._ds_sources.pop(old_idx, None)
                try:
                    old_ds.close()
                except Exception:
                    pass
                return old_idx
        ds_idx = len(self.datasets)
        self.datasets.append(virt_ds)
        return ds_idx

    def _evict_var_caches(self, key: str) -> None:
        """Evict geometry, global minmax, and packed frame cache entries for var_key."""
        self._frame_generation += 1
        self._grid_geom_cache.pop(key, None)
        self._global_minmax_cache = {k: v for k, v in self._global_minmax_cache.items() if k[0] != key}
        for ck in [k for k in self._frame_cache if (len(k) > 1 and k[1] == key) or k[0] == key]:
            old_payload, _ = self._frame_cache.pop(ck)
            self._frame_cache_bytes -= len(old_payload)

    def _register_derived(self, da: xr.DataArray, gname: str, safe_name: str, units: str = "") -> tuple[str, dict[str, Any]]:
        if units:
            da = da.assign_attrs({**da.attrs, "units": units})
        virt_ds = da.to_dataset(name=safe_name)
        key_override = f"{gname}:{safe_name}"
        ds_idx = self._alloc_derived_slot(key_override, virt_ds)
        key = self._register_dataarray(
            ds_idx=ds_idx,
            gname=gname,
            vname=safe_name,
            da=virt_ds[safe_name],
            multi_group=True,
            key_override=key_override,
        )
        if not key:
            raise ValueError("Derived result does not have 2D latitude/longitude dimensions.")
        self._evict_var_caches(key)
        return key, self.get_metadata()

    def build_script_job_inputs(
        self,
        job_dir: Path,
        preset_store: Any = None,
        need_netcdf_fallback: bool = False,
    ) -> dict[str, Any]:
        """Build a serializable source/variable/UID manifest for the isolated script worker."""
        with self._lock:
            if not self.variables:
                raise ValueError("Load a NetCDF or GRIB file before running a script.")

            datasets_snap = list(self.datasets)
            sources_snap = dict(self._ds_sources)
            nc_snap = dict(self._nc_sources)
            var_records = [
                {
                    "key": e.key,
                    "var_name": e.var_name,
                    "ds_index": e.ds_index,
                    "units": e.units,
                    "label": e.label,
                }
                for e in self.variables.values()
            ]
            uid_map: dict[str, dict[str, Any]] = {}
            if preset_store is not None:
                for uid in preset_store.unified_ids:
                    vk, didx = self.resolve_var_for_preset(uid, preset_store)
                    if vk is not None and vk in self.variables:
                        entry = self.variables[vk]
                        extras = self.resolve_uid_extras(uid, preset_store, entry.var_name)
                        uid_map[uid] = {
                            "var_key": vk,
                            "dim_indices": didx,
                            "scale": extras.get("scale"),
                            "offset": extras.get("offset"),
                        }
            file_path_snap = self.file_path

        out_sources: list[dict[str, Any]] = []
        for ds_idx, ds in enumerate(datasets_snap):
            src = sources_snap.get(ds_idx)
            if src is None and ds_idx in nc_snap:
                nc_p, grp = nc_snap[ds_idx]
                src = {"kind": "netcdf", "path": nc_p, "group": grp}

            use_disk = False
            if src is not None:
                kind = src.get("kind")
                if kind == "netcdf" and Path(str(src.get("path", ""))).is_file():
                    use_disk = True
                elif kind == "grib" and not need_netcdf_fallback and Path(str(src.get("path", ""))).is_file():
                    use_disk = True

            if use_disk and src is not None:
                out_sources.append(dict(src))
            else:
                mat_path = Path(job_dir) / f"input_ds_{ds_idx}.nc"
                clean_ds = ds.copy()
                for vn in list(clean_ds.data_vars) + list(clean_ds.coords):
                    clean_ds[vn].attrs = {
                        str(ak): av
                        for ak, av in clean_ds[vn].attrs.items()
                        if isinstance(av, (str, int, float, np.integer, np.floating))
                    }
                clean_ds.attrs = {
                    str(ak): av
                    for ak, av in clean_ds.attrs.items()
                    if isinstance(av, (str, int, float, np.integer, np.floating))
                }
                clean_ds.to_netcdf(str(mat_path))
                out_sources.append({"kind": "netcdf", "path": str(mat_path), "group": None})

        return {
            "file_path": file_path_snap,
            "sources": out_sources,
            "variables": var_records,
            "uid_map": uid_map,
        }

    def register_script_outputs(
        self,
        output_nc_path: str | Path,
        vars_meta: list[dict[str, Any]] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Lazily open a script worker's output NetCDF and register all gridded variables."""
        out_path = Path(output_nc_path).resolve()
        if not out_path.is_file():
            raise FileNotFoundError(f"Script output NetCDF not found: {out_path}")

        st = out_path.stat()
        disk_source = (str(out_path), st.st_size, st.st_mtime_ns, st.st_ctime_ns)

        raw_ds = xr.open_dataset(str(out_path))
        loaded_in_mem = st.st_size <= 128 * 1024 * 1024
        if loaded_in_mem:
            try:
                ds = raw_ds.load()
            finally:
                raw_ds.close()
        else:
            ds = raw_ds
        meta_by_name = {str(m.get("name")): m for m in (vars_meta or []) if isinstance(m, dict)}
        registered_keys: list[str] = []

        with self._lock:
            ds_idx = len(self.datasets)
            self.datasets.append(ds)
            if not loaded_in_mem:
                self._nc_sources[ds_idx] = (str(out_path), None)
                self._ds_sources[ds_idx] = {
                    "kind": "netcdf",
                    "path": str(out_path),
                    "group": None,
                    "playback_source": (*disk_source, 0),
                }

            for vname, da in ds.data_vars.items():
                vstr = str(vname)
                safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", vstr).strip("_") or "script_var"
                key_override = f"script:{safe_name}"
                key = self._register_dataarray(
                    ds_idx=ds_idx,
                    gname="script",
                    vname=vstr,
                    da=da,
                    multi_group=True,
                    key_override=key_override,
                )
                if not key:
                    continue
                m = meta_by_name.get(vstr)
                if m and m.get("units") and not self.variables[key].units:
                    self.variables[key].units = str(m["units"])
                self._evict_var_caches(key)
                registered_keys.append(key)

            if not registered_keys:
                raise ValueError("Script output NetCDF contained no valid 2D lat/lon variables.")

            return registered_keys, self.get_metadata()

    @staticmethod
    def _detect_ensemble_dim(da: xr.DataArray, entry: VariableEntry, ens_dim: str | None = None) -> str:
        """Find the ensemble/member dimension on a DataArray, or raise ValueError."""
        if ens_dim and ens_dim in da.dims:
            return ens_dim
        for cand in ("number", "member", "ensemble", "realization", "ens", "perturbation"):
            for d in da.dims:
                if d.lower() == cand:
                    return d
        for ed in entry.extra_dims:
            if ed["dim"] in da.dims and da.sizes[ed["dim"]] > 1:
                return ed["dim"]
        raise ValueError("This variable has no multi-member ensemble dimension.")

    @staticmethod
    def _slice_extra_dims(
        da: xr.DataArray,
        entry: VariableEntry,
        dim_indices: dict[str, int] | None = None,
        level_idx: int = 0,
        skip_dim: str | None = None,
    ) -> xr.DataArray:
        """Slice all non-geo, non-time extra dimensions (except skip_dim) to the selected indices."""
        dmap = dict(dim_indices or {})
        for ed in entry.extra_dims:
            dn = ed["dim"]
            if dn == skip_dim or dn not in da.dims:
                continue
            raw_i = dmap.get(dn, level_idx if dn == entry.level_dim else 0)
            idx = max(0, min(da.sizes[dn] - 1, int(raw_i)))
            da = da.isel({dn: idx}, drop=True)
        return da

    @staticmethod
    def _normalize_geo_array(
        arr: np.ndarray, lats: np.ndarray, lons: np.ndarray, lat_ascending: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize a (..., lat, lon) array so lons are contiguous ascending and lats are ordered."""
        lons_norm, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons)
        if lon_split is not None:
            ord_lon = (np.arange(lons_norm.size) + lon_split) % lons_norm.size
            arr = arr[..., :, ord_lon]
        elif lon_order is not None:
            arr = arr[..., :, lon_order]
        elif flip_lon:
            arr = arr[..., :, ::-1]
        lons = lons_norm
        if lats.size > 1 and ((lat_ascending and lats[0] > lats[-1]) or (not lat_ascending and lats[0] < lats[-1])):
            lats = lats[::-1]
            arr = arr[..., ::-1, :]
        return arr, lats, lons

    def add_diff_variable(
        self,
        var_key_a: str,
        var_key_b: str,
        dim_a: dict[str, int] | None = None,
        dim_b: dict[str, int] | None = None,
        custom_name: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Auto-regrid Model B onto Model A's lat/lon grid and register (A - B) as a live variable."""
        with self._lock:
            ea = self.variables.get(var_key_a)
            eb = self.variables.get(var_key_b)
            if ea is None or eb is None:
                raise ValueError("Both Variable A and Variable B must be loaded.")

            da_a = self._slice_extra_dims(self.datasets[ea.ds_index][ea.var_name], ea, dim_a)
            da_b = self._slice_extra_dims(self.datasets[eb.ds_index][eb.var_name], eb, dim_b)

            def _norm_geo(da: xr.DataArray, lat_d: str, lon_d: str) -> xr.DataArray:
                if lon_d in da.coords:
                    lons = np.asarray(da[lon_d].values, dtype=np.float64)
                    lons_norm, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons)
                    if lon_split is not None:
                        ord_lon = (np.arange(lons_norm.size) + lon_split) % lons_norm.size
                        da = da.isel({lon_d: ord_lon})
                    elif lon_order is not None:
                        da = da.isel({lon_d: lon_order})
                    elif flip_lon:
                        da = da.isel({lon_d: slice(None, None, -1)})
                    da = da.assign_coords({lon_d: lons_norm})
                if lat_d in da.coords:
                    da = da.sortby(lat_d)
                return da

            da_a = _norm_geo(da_a, ea.lat_dim, ea.lon_dim)
            da_b = _norm_geo(da_b, eb.lat_dim, eb.lon_dim)

            # Align time dimension if both have time
            if ea.time_dim and eb.time_dim and ea.time_dim in da_a.dims and eb.time_dim in da_b.dims:
                n_t = min(da_a.sizes[ea.time_dim], da_b.sizes[eb.time_dim])
                da_a = da_a.isel({ea.time_dim: slice(0, n_t)})
                da_b = da_b.isel({eb.time_dim: slice(0, n_t)})
                if eb.time_dim != ea.time_dim:
                    da_b = da_b.rename({eb.time_dim: ea.time_dim})
                da_b = da_b.assign_coords({ea.time_dim: da_a[ea.time_dim]})

            # Auto-regrid B onto A's spatial grid if dimensions or coordinates differ
            same_grid = (
                ea.lat_dim in da_a.coords and eb.lat_dim in da_b.coords
                and ea.lon_dim in da_a.coords and eb.lon_dim in da_b.coords
                and da_a.sizes[ea.lat_dim] == da_b.sizes[eb.lat_dim]
                and da_a.sizes[ea.lon_dim] == da_b.sizes[eb.lon_dim]
                and np.allclose(da_a[ea.lat_dim].values, da_b[eb.lat_dim].values, atol=1e-3)
                and np.allclose(da_a[ea.lon_dim].values, da_b[eb.lon_dim].values, atol=1e-3)
            )
            if not same_grid:
                da_b = da_b.interp(
                    {eb.lat_dim: da_a[ea.lat_dim].values, eb.lon_dim: da_a[ea.lon_dim].values},
                    method="linear",
                )
            if eb.lat_dim != ea.lat_dim:
                da_b = da_b.rename({eb.lat_dim: ea.lat_dim})
            if eb.lon_dim != ea.lon_dim:
                da_b = da_b.rename({eb.lon_dim: ea.lon_dim})
            da_b = da_b.assign_coords({ea.lat_dim: da_a[ea.lat_dim], ea.lon_dim: da_a[ea.lon_dim]})

            diff_da = (da_a.astype(np.float32) - da_b.astype(np.float32))
            diff_da.attrs = {"long_name": custom_name or f"{ea.var_name} - {eb.var_name}", "units": ea.units}
            base = custom_name or f"{ea.var_name}_minus_{eb.var_name}"
            safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", base.strip()).strip("_") or "model_diff"
            return self._register_derived(diff_da, "diff", safe_name, units=ea.units)

    def add_ensemble_stat_variable(
        self,
        var_key: str,
        stat_type: str = "mean",
        ens_dim: str | None = None,
        threshold: float = 0.0,
        op: str = ">",
        scale: float = 1.0,
        offset: float = 0.0,
        custom_name: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Compute Ensemble Mean, Spread (std), Min, Max, or Exceedance Probability (%) across an ensemble dim."""
        with self._lock:
            entry = self.variables.get(var_key)
            if entry is None:
                raise ValueError(f"Variable not found: {var_key}")
            da = self.datasets[entry.ds_index][entry.var_name]

            # Auto-detect ensemble dimension if not specified
            ens_dim = self._detect_ensemble_dim(da, entry, ens_dim)

            st = stat_type.lower().strip()
            units = entry.units
            if st == "mean":
                res = da.mean(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_mean"
            elif st == "std":
                res = da.std(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_spread"
            elif st == "min":
                res = da.min(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_min"
            elif st == "max":
                res = da.max(dim=ens_dim, skipna=True).astype(np.float32)
                default_nm = f"{entry.var_name}_ens_max"
            elif st == "prob":
                scaled = da.astype(np.float32) * float(scale) + float(offset)
                thr = float(threshold)
                if op == ">":
                    mask = scaled > thr
                elif op == ">=":
                    mask = scaled >= thr
                elif op == "<":
                    mask = scaled < thr
                else:
                    mask = scaled <= thr
                res = (mask.mean(dim=ens_dim, skipna=True) * 100.0).astype(np.float32)
                units = "%"
                default_nm = f"P_{entry.var_name}_{op}_{thr:g}"
            else:
                raise ValueError(f"Unknown ensemble statistic: {stat_type}")

            label_nm = custom_name or default_nm
            res.attrs = {"long_name": label_nm, "units": units}
            safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", label_nm.strip()).strip("_") or "ens_stat"
            return self._register_derived(res, "ens", safe_name, units=units)

    def compute_spaghetti_contours(
        self,
        var_key: str,
        iso_value: float,
        time_idx: int = 0,
        level_idx: int = 0,
        dim_indices: dict[str, int] | None = None,
        ens_dim: str | None = None,
        scale: float = 1.0,
        offset: float = 0.0,
    ) -> dict[str, Any]:
        """Extract iso-contour polylines for every ensemble member + ensemble mean (for Spaghetti overlays)."""
        import cv2

        with self._lock:
            entry = self.variables.get(var_key)
            if entry is None:
                raise ValueError(f"Variable not found: {var_key}")
            da = self.datasets[entry.ds_index][entry.var_name]

            ens_dim = self._detect_ensemble_dim(da, entry, ens_dim)

            if entry.time_dim and entry.time_dim in da.dims:
                ti = max(0, min(da.sizes[entry.time_dim] - 1, int(time_idx)))
                da = da.isel({entry.time_dim: ti})
            da = self._slice_extra_dims(da, entry, dim_indices, level_idx=level_idx, skip_dim=ens_dim)

            lats = np.asarray(da[entry.lat_dim].values, dtype=np.float64)
            lons = np.asarray(da[entry.lon_dim].values, dtype=np.float64)
            arr3d = np.asarray(
                da.transpose(ens_dim, entry.lat_dim, entry.lon_dim).values, dtype=np.float32
            )
            arr3d, lats, lons = self._normalize_geo_array(arr3d, lats, lons, lat_ascending=False)

            arr3d = arr3d * float(scale) + float(offset)
            h, w = arr3d.shape[1], arr3d.shape[2]
            thr = float(iso_value)

            def _extract_lines(grid2d: np.ndarray) -> list[list[list[float]]]:
                mask = np.where(np.isfinite(grid2d) & (grid2d >= thr), 255, 0).astype(np.uint8)
                cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                lines = []
                for c in cnts:
                    if len(c) < 4:
                        continue
                    pts = c[:, 0, :]  # (x=lon_idx, y=lat_idx)
                    # Subsample very dense contours gently for 60 FPS rendering
                    step = max(1, len(pts) // 220)
                    poly = []
                    for px, py in pts[::step]:
                        ix = max(0, min(w - 1, int(px)))
                        iy = max(0, min(h - 1, int(py)))
                        poly.append([round(float(lons[ix]), 3), round(float(lats[iy]), 3)])
                    if len(poly) >= 3:
                        lines.append(poly)
                return lines

            n_mem = arr3d.shape[0]
            members = [_extract_lines(arr3d[m]) for m in range(n_mem)]
            mean_grid = np.nanmean(arr3d, axis=0)
            mean_lines = _extract_lines(mean_grid)
            return {
                "iso_value": thr,
                "n_members": int(n_mem),
                "members": members,
                "mean": mean_lines,
            }
