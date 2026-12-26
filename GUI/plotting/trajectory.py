"""Air-parcel trajectory and core-tracking mixin for DatasetManager."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import xarray as xr

from .coords import VariableEntry, normalize_longitude_axis

logger = logging.getLogger(__name__)


class _TrajectoryMixin:
    """Mixin providing air trajectory and cyclone/core tracking methods for DatasetManager."""

    @staticmethod
    def _detect_pressure_dim(
        da: xr.DataArray,
        entry: VariableEntry,
        preferred: str | None = None,
    ) -> str | None:
        """Identify a multi-level vertical pressure dimension on a DataArray."""
        if preferred and preferred in da.dims and da.sizes[preferred] >= 2:
            return preferred
        if entry.level_dim and entry.level_dim in da.dims and da.sizes[entry.level_dim] >= 2:
            return entry.level_dim
        candidates = (
            "isobaricinhpa",
            "isobaricinpa",
            "plev",
            "pressure",
            "level",
            "pl",
            "pres",
            "lev",
        )
        for cand in candidates:
            for d in da.dims:
                if str(d).lower() == cand and da.sizes[d] >= 2:
                    return str(d)
        for ed in entry.extra_dims:
            dn = ed["dim"]
            units_l = str(ed.get("units", "")).lower()
            if dn in da.dims and da.sizes[dn] >= 2 and any(u in units_l for u in ("hpa", "pa", "mb")):
                return dn
        return None

    @staticmethod
    def _pressure_values_hpa(da: xr.DataArray, p_dim: str) -> np.ndarray:
        """Extract numeric pressure coordinate values normalized to hPa."""
        if p_dim not in da.coords:
            raise ValueError(f"Pressure dimension '{p_dim}' has no coordinate values.")
        coord = da.coords[p_dim]
        vals = np.asarray(coord.values, dtype=np.float64)
        if vals.ndim != 1 or vals.size < 2 or not np.all(np.isfinite(vals)):
            raise ValueError(f"Pressure coordinate '{p_dim}' must be 1D with finite numeric values.")
        units_l = str(coord.attrs.get("units", "")).strip().lower()
        is_pa = (
            ("pa" in units_l and "hpa" not in units_l and "mb" not in units_l)
            or float(np.nanmax(vals)) > 2000.0
        )
        if is_pa:
            vals = vals / 100.0
        return vals

    @staticmethod
    def _omega_to_hpa_per_sec(da: xr.DataArray, entry: VariableEntry) -> float:
        """Return multiplicative factor converting omega units to hPa/s."""
        units_l = (str(entry.units or "") or str(da.attrs.get("units", ""))).strip().lower()
        units_compact = units_l.replace(" ", "").replace("**", "^")
        if any(tok in units_compact for tok in ("hpa/h", "mb/h", "hpah^-1", "mbh^-1", "hpah-1", "mbh-1")):
            return 1.0 / 3600.0
        if any(tok in units_compact for tok in ("hpa/s", "mb/s", "hpas^-1", "mbs^-1", "hpas-1", "mbs-1")):
            return 1.0
        if any(tok in units_compact for tok in ("pa/h", "pah^-1", "pah-1")):
            return 1.0 / 360000.0
        return 0.01

    @staticmethod
    def _pressure_to_alt_km(p_hpa: float) -> float:
        """Convert pressure in hPa to standard-atmosphere altitude in km."""
        p_clamped = max(1.0, min(1100.0, float(p_hpa)))
        return 44.3308 * (1.0 - (p_clamped / 1013.25) ** 0.190263)

    @staticmethod
    def _parse_time_step_seconds(times_lbl: list[str]) -> list[float]:
        """Parse per-step time deltas in seconds from formatted time labels (UTC-safe)."""
        from datetime import datetime, timezone

        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        ts_secs: list[float] = []
        rel_re = re.compile(r"^[+-]?\s*(\d+(?:\.\d+)?)\s*(s|m|h|d)\b", re.IGNORECASE)
        unit_mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}

        for tl in times_lbl:
            parsed: float | None = None
            s = str(tl).strip()
            for fmt in (
                "%Y-%m-%d %H:%M UTC",
                "%Y-%m-%d %H:%M:%S UTC",
                "%Y-%m-%d %H:%M",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M",
            ):
                try:
                    dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
                    parsed = (dt - epoch).total_seconds()
                    break
                except ValueError:
                    pass
            if parsed is None:
                m = rel_re.match(s)
                if m:
                    sign_val = -1.0 if s.startswith("-") else 1.0
                    parsed = sign_val * float(m.group(1)) * unit_mult[m.group(2).lower()]
            ts_secs.append(parsed if parsed is not None else float("nan"))

        dt_steps: list[float] = []
        for i in range(max(0, len(times_lbl) - 1)):
            if np.isfinite(ts_secs[i]) and np.isfinite(ts_secs[i + 1]) and ts_secs[i + 1] > ts_secs[i]:
                dt_steps.append(ts_secs[i + 1] - ts_secs[i])
            else:
                dt_steps.append(21600.0)
        return dt_steps

    def compute_air_trajectory(
        self,
        u_key: str,
        v_key: str,
        start_lat: float,
        start_lon: float,
        start_time_idx: int = 0,
        direction: str = "forward",
        dim_indices: dict[str, int] | None = None,
        substeps_per_frame: int = 6,
        cluster: bool = False,
        max_days: float | None = None,
        w_key: str | None = None,
        start_pressure_hpa: float | None = None,
        level_dim: str | None = None,
        vertical_cluster: bool = False,
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        """Compute forward/backward 2D or 3D (Omega) air parcel trajectories via streaming 2D slabs."""
        R_EARTH = 6371000.0
        use_3d = bool(w_key and str(w_key).strip())

        def _report(done: int, total: int, detail: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(int(done), max(1, int(total)), str(detail))
                except Exception:
                    pass

        def _geo_norm_plan(
            lats_a: np.ndarray, lons_a: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, int | None, np.ndarray | None, bool, bool]:
            lons_a, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons_a)
            flip_lat = bool(lats_a.size > 1 and lats_a[0] > lats_a[-1])
            if flip_lat:
                lats_a = lats_a[::-1]
            return lats_a, lons_a, lon_split, lon_order, flip_lon, flip_lat

        class _SlabWindow:
            """On-demand 2D (lat, lon) slab loader retaining only the active time-step window."""

            def __init__(
                self,
                da: xr.DataArray,
                entry: VariableEntry,
                ds_lock: threading.Lock,
                lon_split: int | None,
                lon_order: np.ndarray | None,
                flip_lon: bool,
                flip_lat: bool,
                p_dim: str | None = None,
                ord_p: np.ndarray | None = None,
            ) -> None:
                self.da = da
                self.entry = entry
                self.ds_lock = ds_lock
                self.lon_split = lon_split
                self.lon_order = lon_order
                self.flip_lon = flip_lon
                self.flip_lat = flip_lat
                self.p_dim = p_dim
                self.ord_p = ord_p
                self.cache: dict[tuple[int, int], np.ndarray] = {}

            def get_slab(self, t_idx: int, p_idx: int = 0) -> np.ndarray:
                key = (int(t_idx), int(p_idx))
                cached = self.cache.get(key)
                if cached is not None:
                    return cached
                isel_map: dict[str, int] = {self.entry.time_dim: int(t_idx)}
                if self.p_dim is not None and self.ord_p is not None:
                    isel_map[self.p_dim] = int(self.ord_p[int(p_idx)])
                with self.ds_lock:
                    slab_da = self.da.isel(isel_map)
                    for d in slab_da.dims:
                        if d not in (self.entry.lat_dim, self.entry.lon_dim):
                            slab_da = slab_da.isel({d: 0})
                    slab = np.asarray(
                        slab_da.transpose(self.entry.lat_dim, self.entry.lon_dim).values,
                        dtype=np.float32,
                    )
                if self.lon_split is not None:
                    k0 = self.lon_split
                    slab = np.concatenate((slab[:, k0:], slab[:, :k0]), axis=1)
                elif self.lon_order is not None:
                    slab = slab[:, self.lon_order]
                elif self.flip_lon:
                    slab = slab[:, ::-1]
                if self.flip_lat:
                    slab = slab[::-1, :]
                self.cache[key] = slab
                return slab

            def retain_times(self, keep_times: set[int]) -> None:
                if not self.cache:
                    return
                stale = [k for k in self.cache if k[0] not in keep_times]
                for k in stale:
                    del self.cache[k]

            def clear(self) -> None:
                self.cache.clear()

        with self._lock:
            eu = self.variables.get(u_key)
            ev = self.variables.get(v_key)
            if eu is None or ev is None:
                raise ValueError("Both U-wind and V-wind variables must be selected.")
            ew = self.variables.get(w_key) if use_3d else None
            if use_3d and ew is None:
                raise ValueError(f"Selected Omega variable '{w_key}' was not found in dataset.")

            raw_u = self.datasets[eu.ds_index][eu.var_name]
            raw_v = self.datasets[ev.ds_index][ev.var_name]
            raw_w = self.datasets[ew.ds_index][ew.var_name] if ew is not None else None

            lock_u = self._ds_locks.setdefault(eu.ds_index, threading.Lock())
            lock_v = self._ds_locks.setdefault(ev.ds_index, threading.Lock())
            lock_w = self._ds_locks.setdefault(ew.ds_index, threading.Lock()) if ew is not None else None

            if use_3d and ew is not None and raw_w is not None:
                p_dim_u = self._detect_pressure_dim(raw_u, eu, preferred=level_dim)
                p_dim_v = self._detect_pressure_dim(raw_v, ev, preferred=level_dim)
                p_dim_w = self._detect_pressure_dim(raw_w, ew, preferred=level_dim)
                if not (p_dim_u and p_dim_v and p_dim_w):
                    raise ValueError(
                        "3D Omega trajectory requires U, V, and Omega to have at least 2 pressure levels."
                    )
                dau = self._slice_extra_dims(raw_u, eu, dim_indices, skip_dim=p_dim_u)
                dav = self._slice_extra_dims(raw_v, ev, dim_indices, skip_dim=p_dim_v)
                daw = self._slice_extra_dims(raw_w, ew, dim_indices, skip_dim=p_dim_w)
            else:
                p_dim_u = p_dim_v = p_dim_w = None
                dau = self._slice_extra_dims(raw_u, eu, dim_indices)
                dav = self._slice_extra_dims(raw_v, ev, dim_indices)
                daw = None

            if not eu.time_dim or eu.time_dim not in dau.dims or dau.sizes[eu.time_dim] < 2:
                raise ValueError("Wind variables need at least 2 time steps to compute a trajectory.")

            if use_3d and ew is not None and daw is not None:
                n_t = min(int(dau.sizes[eu.time_dim]), int(dav.sizes[ev.time_dim]), int(daw.sizes[ew.time_dim]))
            else:
                n_t = min(int(dau.sizes[eu.time_dim]), int(dav.sizes[ev.time_dim]))

            if n_t < 2:
                raise ValueError("Wind variables need at least 2 time steps to compute a trajectory.")

            times_lbl = list(eu.times[:n_t])

        def _build_window(
            da: xr.DataArray,
            e: VariableEntry,
            ds_lock: threading.Lock,
            p_dim: str | None = None,
        ) -> tuple[_SlabWindow, np.ndarray, np.ndarray, np.ndarray | None]:
            with ds_lock:
                lats_a = np.asarray(da[e.lat_dim].values, dtype=np.float64)
                lons_a = np.asarray(da[e.lon_dim].values, dtype=np.float64)
                p_raw = self._pressure_values_hpa(da, p_dim) if p_dim is not None else None
            lats_n, lons_n, lon_split, lon_order, flip_lon, flip_lat = _geo_norm_plan(lats_a, lons_a)
            ord_p: np.ndarray | None = None
            p_sorted: np.ndarray | None = None
            if p_raw is not None:
                ord_p = np.argsort(p_raw)
                p_sorted = p_raw[ord_p]
            win = _SlabWindow(
                da=da,
                entry=e,
                ds_lock=ds_lock,
                lon_split=lon_split,
                lon_order=lon_order,
                flip_lon=flip_lon,
                flip_lat=flip_lat,
                p_dim=p_dim,
                ord_p=ord_p,
            )
            return win, lats_n, lons_n, p_sorted

        if use_3d and ew is not None and daw is not None and lock_w is not None and p_dim_u and p_dim_v and p_dim_w:
            u_win, lats, lons, p_u = _build_window(dau, eu, lock_u, p_dim_u)
            v_win, _, _, p_v = _build_window(dav, ev, lock_v, p_dim_v)
            w_win, _, _, p_w = _build_window(daw, ew, lock_w, p_dim_w)
            assert p_u is not None and p_v is not None and p_w is not None
            omega_to_hpa_s = self._omega_to_hpa_per_sec(daw, ew)
            p_min = float(max(p_u[0], p_v[0], p_w[0]))
            p_max = float(min(p_u[-1], p_v[-1], p_w[-1]))
            if p_max <= p_min:
                p_min = float(min(p_u[0], p_v[0], p_w[0]))
                p_max = float(max(p_u[-1], p_v[-1], p_w[-1]))
            if start_pressure_hpa is not None and np.isfinite(start_pressure_hpa):
                p0_init = float(start_pressure_hpa)
            elif dim_indices and p_dim_u in dim_indices:
                with lock_u:
                    raw_p = self._pressure_values_hpa(raw_u, p_dim_u)
                idx_p = max(0, min(len(raw_p) - 1, int(dim_indices[p_dim_u])))
                p0_init = float(raw_p[idx_p])
            else:
                p0_init = float(np.clip(700.0, p_min, p_max))
            p0_init = float(np.clip(p0_init, p_min, p_max))
        else:
            u_win, lats, lons, _ = _build_window(dau, eu, lock_u, None)
            v_win, _, _, _ = _build_window(dav, ev, lock_v, None)
            w_win = None
            p_u = p_v = p_w = None
            omega_to_hpa_s = 0.01
            p_min = p_max = p0_init = None

        dt_steps = self._parse_time_step_seconds(times_lbl)

        lat_min, lat_max = float(lats[0]), float(lats[-1])
        lon_min, lon_max = float(lons[0]), float(lons[-1])
        is_global_lon = (lon_max - lon_min) >= 350.0
        n_lat, n_lon = len(lats), len(lons)
        seam_dlon = max(1e-9, (lon_min + 360.0) - lon_max) if is_global_lon else 1.0

        log_p_u = np.log(np.maximum(p_u, 1e-3)) if p_u is not None else None
        log_p_v = np.log(np.maximum(p_v, 1e-3)) if p_v is not None else None
        log_p_w = np.log(np.maximum(p_w, 1e-3)) if p_w is not None else None

        def _lon_bracket(lo: float) -> tuple[int, int, float] | None:
            if is_global_lon:
                lo = ((lo + 180.0) % 360.0) - 180.0
                if lo >= lon_max or lo < lon_min:
                    fx = ((lo - lon_max) % 360.0) / seam_dlon
                    return n_lon - 1, 0, max(0.0, min(1.0, fx))
            elif lo < lon_min or lo > lon_max:
                return None
            ix0 = int(np.searchsorted(lons, lo)) - 1
            ix0 = max(0, min(n_lon - 2, ix0))
            ix1 = ix0 + 1
            fx = (lo - lons[ix0]) / max(1e-9, lons[ix1] - lons[ix0])
            return ix0, ix1, max(0.0, min(1.0, fx))

        def _bilinear(grid2d: np.ndarray, la: float, lo: float) -> float | None:
            if la < lat_min or la > lat_max:
                return None
            lb = _lon_bracket(lo)
            if lb is None:
                return None
            ix0, ix1, fx = lb
            iy = int(np.searchsorted(lats, la)) - 1
            iy = max(0, min(n_lat - 2, iy))
            fy = (la - lats[iy]) / max(1e-9, lats[iy + 1] - lats[iy])
            fy = max(0.0, min(1.0, fy))
            v00 = float(grid2d[iy, ix0])
            v01 = float(grid2d[iy, ix1])
            v10 = float(grid2d[iy + 1, ix0])
            v11 = float(grid2d[iy + 1, ix1])
            if not (np.isfinite(v00) and np.isfinite(v01) and np.isfinite(v10) and np.isfinite(v11)):
                return None
            return (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy

        def _trilinear(
            win: _SlabWindow,
            t_idx: int,
            log_p_axis: np.ndarray,
            p_hpa: float,
            la: float,
            lo: float,
        ) -> float | None:
            if la < lat_min or la > lat_max:
                return None
            if not is_global_lon and (lo < lon_min or lo > lon_max):
                return None
            lp = float(np.log(max(1e-3, p_hpa)))
            lp = max(float(log_p_axis[0]), min(float(log_p_axis[-1]), lp))
            n_p = len(log_p_axis)
            iz0 = int(np.searchsorted(log_p_axis, lp)) - 1
            iz0 = max(0, min(n_p - 2, iz0))
            iz1 = iz0 + 1
            fp = (lp - float(log_p_axis[iz0])) / max(1e-9, float(log_p_axis[iz1] - log_p_axis[iz0]))
            fp = max(0.0, min(1.0, fp))
            if fp < 1e-9:
                val0 = _bilinear(win.get_slab(t_idx, iz0), la, lo)
                if val0 is not None:
                    return val0
                return _bilinear(win.get_slab(t_idx, iz1), la, lo)
            if fp > 1.0 - 1e-9:
                val1 = _bilinear(win.get_slab(t_idx, iz1), la, lo)
                if val1 is not None:
                    return val1
                return _bilinear(win.get_slab(t_idx, iz0), la, lo)
            val0 = _bilinear(win.get_slab(t_idx, iz0), la, lo)
            val1 = _bilinear(win.get_slab(t_idx, iz1), la, lo)
            if val0 is None and val1 is None:
                return None
            if val0 is None:
                return val1
            if val1 is None:
                return val0
            return val0 * (1.0 - fp) + val1 * fp

        def _sample_2d(tf: float, la: float, lo: float) -> tuple[float, float] | None:
            tf = max(0.0, min(float(n_t - 1), tf))
            i0 = int(np.floor(tf))
            i1 = min(n_t - 1, i0 + 1)
            frac = tf - i0
            if i1 != i0 and frac > 1.0 - 1e-6:
                i0 = i1
                frac = 0.0
            u0 = _bilinear(u_win.get_slab(i0), la, lo)
            v0 = _bilinear(v_win.get_slab(i0), la, lo)
            if u0 is None or v0 is None:
                return None
            if i1 == i0 or frac < 1e-6:
                return u0, v0
            u1 = _bilinear(u_win.get_slab(i1), la, lo)
            v1 = _bilinear(v_win.get_slab(i1), la, lo)
            if u1 is None or v1 is None:
                return u0, v0
            return u0 * (1.0 - frac) + u1 * frac, v0 * (1.0 - frac) + v1 * frac

        def _sample_3d(tf: float, la: float, lo: float, p_hpa: float) -> tuple[float, float, float] | None:
            assert w_win is not None and log_p_u is not None and log_p_v is not None and log_p_w is not None
            tf = max(0.0, min(float(n_t - 1), tf))
            i0 = int(np.floor(tf))
            i1 = min(n_t - 1, i0 + 1)
            frac = tf - i0
            if i1 != i0 and frac > 1.0 - 1e-6:
                i0 = i1
                frac = 0.0
            u0 = _trilinear(u_win, i0, log_p_u, p_hpa, la, lo)
            v0 = _trilinear(v_win, i0, log_p_v, p_hpa, la, lo)
            w0 = _trilinear(w_win, i0, log_p_w, p_hpa, la, lo)
            if u0 is None or v0 is None:
                return None
            w0_val = 0.0 if w0 is None else w0
            if i1 == i0 or frac < 1e-6:
                return u0, v0, w0_val
            u1 = _trilinear(u_win, i1, log_p_u, p_hpa, la, lo)
            v1 = _trilinear(v_win, i1, log_p_v, p_hpa, la, lo)
            w1 = _trilinear(w_win, i1, log_p_w, p_hpa, la, lo)
            if u1 is None or v1 is None:
                return u0, v0, w0_val
            w1_val = w0_val if w1 is None else w1
            return (
                u0 * (1.0 - frac) + u1 * frac,
                v0 * (1.0 - frac) + v1 * frac,
                w0_val * (1.0 - frac) + w1_val * frac,
            )

        def _deriv(
            tf: float, la: float, lo: float, p_hpa: float | None, sign: float
        ) -> tuple[float, float, float] | None:
            if use_3d and p_hpa is not None:
                uvw = _sample_3d(tf, la, lo, p_hpa)
                if uvw is None:
                    return None
                u_val, v_val, w_val = uvw[0] * sign, uvw[1] * sign, uvw[2] * sign
                dp_dt = w_val * omega_to_hpa_s
            else:
                uv = _sample_2d(tf, la, lo)
                if uv is None:
                    return None
                u_val, v_val = uv[0] * sign, uv[1] * sign
                dp_dt = 0.0
            dlat = float(np.rad2deg(v_val / R_EARTH))
            cos_lat = max(0.04, float(np.cos(np.deg2rad(la))))
            dlon = float(np.rad2deg(u_val / (R_EARTH * cos_lat)))
            return dlat, dlon, dp_dt

        def _clamp_p(val: float | None) -> float | None:
            if val is None or p_min is None or p_max is None:
                return val
            return max(p_min, min(p_max, val))

        def _make_point(
            la: float,
            lo: float,
            tf: float,
            hrs: float,
            day_bucket: int,
            is_day: bool,
            spd: float,
            p_val: float | None,
            omega_raw: float | None,
        ) -> dict[str, Any]:
            tl_i = max(0, min(n_t - 1, int(round(tf))))
            pt: dict[str, Any] = {
                "lat": round(la, 4),
                "lon": round(lo, 4),
                "t": round(tf, 4),
                "hours": round(hrs, 1),
                "day": day_bucket,
                "timeLabel": times_lbl[tl_i],
                "speed": round(spd, 2),
                "isDayMark": is_day,
            }
            if use_3d and p_val is not None:
                omega_pas = (omega_raw or 0.0) * (omega_to_hpa_s * 100.0)
                pt["pressure"] = round(p_val, 1)
                pt["omega"] = round(omega_pas, 3)
                pt["altKm"] = round(self._pressure_to_alt_km(p_val), 2)
            return pt

        seeds: list[tuple[float, float, float | None, bool]] = [(start_lat, start_lon, p0_init, True)]
        if cluster:
            d_deg = 0.6
            seeds.extend([
                (start_lat + d_deg, start_lon, p0_init, False),
                (start_lat - d_deg, start_lon, p0_init, False),
                (start_lat, start_lon + d_deg, p0_init, False),
                (start_lat, start_lon - d_deg, p0_init, False),
            ])
        if use_3d and vertical_cluster and p0_init is not None and p_min is not None and p_max is not None:
            for dp in (-75.0, 75.0):
                p_off = float(np.clip(p0_init + dp, p_min, p_max))
                if abs(p_off - p0_init) >= 15.0:
                    seeds.append((start_lat, start_lon, p_off, False))

        dirs = ["forward", "backward"] if direction == "both" else [direction]
        steps = max(2, int(substeps_per_frame))
        max_sec = float(max_days) * 86400.0 if (max_days is not None and float(max_days) > 0) else None
        start_idx = max(0, min(n_t - 1, int(start_time_idx)))

        def _count_dir_steps(dir_mode: str) -> int:
            idx = start_idx
            acc = 0.0
            cnt = 0
            while True:
                if dir_mode == "forward":
                    if idx >= n_t - 1:
                        break
                    fdt = dt_steps[idx]
                    idx += 1
                else:
                    if idx <= 0:
                        break
                    fdt = dt_steps[idx - 1]
                    idx -= 1
                cnt += 1
                acc += fdt
                if max_sec is not None and acc >= max_sec - 1e-3:
                    break
            return cnt

        dir_step_counts = {dm: _count_dir_steps(dm) for dm in dirs}
        total_steps = max(1, sum(dir_step_counts.values()))
        steps_done = 0

        def _retain_all(keep: set[int]) -> None:
            u_win.retain_times(keep)
            v_win.retain_times(keep)
            if w_win is not None:
                w_win.retain_times(keep)

        def _clear_all() -> None:
            u_win.clear()
            v_win.clear()
            if w_win is not None:
                w_win.clear()

        _report(0, total_steps, "Initializing air parcel trajectory...")
        tracks: list[dict[str, Any]] = []
        try:
            for d_mode in dirs:
                sign = 1.0 if d_mode == "forward" else -1.0
                dir_lbl = "Forward" if d_mode == "forward" else "Backward"
                cur_idx = start_idx
                _retain_all({cur_idx})

                parcels: list[dict[str, Any]] = []
                for la0, lo0, p0_s, is_p in seeds:
                    la = float(la0)
                    lo = float(lo0)
                    p_cur = _clamp_p(p0_s)
                    if is_global_lon:
                        lo = ((lo + 180.0) % 360.0) - 180.0
                    tf = float(cur_idx)
                    if use_3d and p_cur is not None:
                        s0 = _sample_3d(tf, la, lo, p_cur)
                        spd0 = float(np.hypot(s0[0], s0[1])) if s0 else 0.0
                        w0_init = s0[2] if s0 else 0.0
                    else:
                        s0_2d = _sample_2d(tf, la, lo)
                        spd0 = float(np.hypot(s0_2d[0], s0_2d[1])) if s0_2d else 0.0
                        w0_init = None
                    parcels.append({
                        "la0": float(la0),
                        "lo0": float(lo0),
                        "p0_s": p0_s,
                        "is_primary": is_p,
                        "la": la,
                        "lo": lo,
                        "p_cur": p_cur,
                        "tf": tf,
                        "elapsed_sec": 0.0,
                        "last_day_bucket": 0,
                        "active": True,
                        "pts": [_make_point(la, lo, tf, 0.0, 0, True, spd0, p_cur, w0_init)],
                    })

                dir_steps_done = 0
                while any(p["active"] for p in parcels):
                    if d_mode == "forward":
                        if cur_idx >= n_t - 1:
                            break
                        frame_dt = dt_steps[cur_idx]
                        next_idx = cur_idx + 1
                    else:
                        if cur_idx <= 0:
                            break
                        frame_dt = dt_steps[cur_idx - 1]
                        next_idx = cur_idx - 1

                    dt_sub = frame_dt / steps
                    dt_t = (1.0 / steps) * sign

                    for p in parcels:
                        if not p["active"]:
                            continue
                        la = p["la"]
                        lo = p["lo"]
                        p_cur = p["p_cur"]
                        tf = p["tf"]
                        elapsed_sec = p["elapsed_sec"]
                        last_day_bucket = p["last_day_bucket"]
                        pts = p["pts"]
                        stopped = False

                        for s in range(steps):
                            k1 = _deriv(tf, la, lo, p_cur, sign)
                            if k1 is None:
                                stopped = True
                                break
                            p2 = _clamp_p(p_cur + 0.5 * dt_sub * k1[2]) if p_cur is not None else None
                            k2 = _deriv(tf + 0.5 * dt_t, la + 0.5 * dt_sub * k1[0], lo + 0.5 * dt_sub * k1[1], p2, sign)
                            if k2 is None:
                                stopped = True
                                break
                            p3 = _clamp_p(p_cur + 0.5 * dt_sub * k2[2]) if p_cur is not None else None
                            k3 = _deriv(tf + 0.5 * dt_t, la + 0.5 * dt_sub * k2[0], lo + 0.5 * dt_sub * k2[1], p3, sign)
                            if k3 is None:
                                stopped = True
                                break
                            p4 = _clamp_p(p_cur + dt_sub * k3[2]) if p_cur is not None else None
                            k4 = _deriv(tf + dt_t, la + dt_sub * k3[0], lo + dt_sub * k3[1], p4, sign)
                            if k4 is None:
                                stopped = True
                                break

                            la += (dt_sub / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
                            lo += (dt_sub / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
                            if p_cur is not None:
                                p_cur = _clamp_p(p_cur + (dt_sub / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]))
                            la = max(-89.5, min(89.5, la))
                            if is_global_lon:
                                lo = ((lo + 180.0) % 360.0) - 180.0
                            tf = float(next_idx) if s == steps - 1 else (tf + dt_t)
                            elapsed_sec += dt_sub * sign
                            hit_limit = max_sec is not None and abs(elapsed_sec) >= max_sec - 1e-3

                            hrs = elapsed_sec / 3600.0
                            day_bucket = (
                                int((hrs + 1e-6) // 24.0)
                                if d_mode == "forward"
                                else int(-(((-hrs) + 1e-6) // 24.0))
                            )
                            is_day = day_bucket != last_day_bucket
                            if is_day:
                                last_day_bucket = day_bucket

                            if s == steps - 1 or is_day or hit_limit or (s % 2 == 1):
                                if use_3d and p_cur is not None:
                                    sn = _sample_3d(tf, la, lo, p_cur)
                                    spd = float(np.hypot(sn[0], sn[1])) if sn else 0.0
                                    w_now = sn[2] if sn else 0.0
                                else:
                                    sn2 = _sample_2d(tf, la, lo)
                                    spd = float(np.hypot(sn2[0], sn2[1])) if sn2 else 0.0
                                    w_now = None
                                pts.append(_make_point(la, lo, tf, hrs, day_bucket, is_day, spd, p_cur, w_now))
                            if hit_limit:
                                stopped = True
                                break

                        p["la"] = la
                        p["lo"] = lo
                        p["p_cur"] = p_cur
                        p["tf"] = tf
                        p["elapsed_sec"] = elapsed_sec
                        p["last_day_bucket"] = last_day_bucket
                        if stopped:
                            p["active"] = False

                    cur_idx = next_idx
                    _retain_all({cur_idx})
                    dir_steps_done += 1
                    steps_done += 1
                    t_lbl = times_lbl[cur_idx] if 0 <= cur_idx < len(times_lbl) else ""
                    _report(min(steps_done, total_steps), total_steps, f"{dir_lbl} • {t_lbl}")

                remaining = max(0, dir_step_counts[d_mode] - dir_steps_done)
                if remaining:
                    steps_done += remaining
                    _report(min(steps_done, total_steps), total_steps, f"{dir_lbl} complete")

                for p in parcels:
                    out_tr: dict[str, Any] = {
                        "direction": d_mode,
                        "isPrimary": p["is_primary"],
                        "startLat": round(float(p["la0"]), 4),
                        "startLon": round(float(p["lo0"]), 4),
                        "points": p["pts"],
                    }
                    if use_3d and p["p0_s"] is not None:
                        out_tr["startPressure"] = round(float(_clamp_p(p["p0_s"]) or p["p0_s"]), 1)
                    tracks.append(out_tr)
        finally:
            _clear_all()

        _report(total_steps, total_steps, "Finalizing trajectory...")

        result: dict[str, Any] = {
            "startLat": round(float(start_lat), 4),
            "startLon": round(float(start_lon), 4),
            "startTimeIdx": int(start_time_idx),
            "direction": direction,
            "is3D": use_3d,
            "tracks": tracks,
        }
        if use_3d and p0_init is not None and p_min is not None and p_max is not None:
            pri_pts = [pt for tr in tracks if tr.get("isPrimary") for pt in tr.get("points", []) if "pressure" in pt]
            p_vals = [float(pt["pressure"]) for pt in pri_pts]
            w_vals = [float(pt.get("omega", 0.0)) for pt in pri_pts]
            result["startPressure"] = round(float(p0_init), 1)
            result["pMin"] = round(float(p_min), 1)
            result["pMax"] = round(float(p_max), 1)
            if p_vals:
                result["minPressure"] = round(min(p_vals), 1)
                result["maxPressure"] = round(max(p_vals), 1)
                result["deltaPressure"] = round(p_vals[-1] - p_vals[0], 1)
            if w_vals:
                result["maxAscentOmega"] = round(min(w_vals), 3)
                result["maxDescentOmega"] = round(max(w_vals), 3)
        return result

    def compute_core_track(
        self,
        var_key: str,
        start_lat: float,
        start_lon: float,
        start_time_idx: int = 0,
        direction: str = "both",
        dim_indices: dict[str, int] | None = None,
        extremum: str = "max",
        track_center: str = "centroid",
        search_radius_km: float = 600.0,
        threshold: float | None = None,
        max_days: float | None = None,
        progress_cb: Any = None,
    ) -> dict[str, Any]:
        """Track a local scalar feature core (maximum or minimum) forward and/or backward via streaming 2D slabs."""
        R_EARTH_KM = 6371.0
        sign_pol = -1.0 if str(extremum).lower() == "min" else 1.0
        extr_norm = "min" if sign_pol < 0.0 else "max"
        center_norm = "peak" if str(track_center).lower() == "peak" else "centroid"
        r_search = max(50.0, float(search_radius_km))
        thresh_val = float(threshold) if threshold is not None else None

        def _report(done: int, total: int, detail: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(int(done), max(1, int(total)), str(detail))
                except Exception:
                    pass

        with self._lock:
            entry = self.variables.get(var_key)
            if entry is None:
                raise ValueError(f"Selected variable '{var_key}' was not found in dataset.")
            raw_da = self.datasets[entry.ds_index][entry.var_name]
            ds_lock = self._ds_locks.setdefault(entry.ds_index, threading.Lock())
            da = self._slice_extra_dims(raw_da, entry, dim_indices)
            if not entry.time_dim or entry.time_dim not in da.dims or da.sizes[entry.time_dim] < 2:
                raise ValueError("Selected variable needs at least 2 time steps to track a core.")
            n_t = int(da.sizes[entry.time_dim])
            times_lbl = list(entry.times[:n_t])
            var_label = str(entry.label or entry.var_name)
            units = str(entry.units or "")

        with ds_lock:
            lats_a = np.asarray(da[entry.lat_dim].values, dtype=np.float64)
            lons_a = np.asarray(da[entry.lon_dim].values, dtype=np.float64)

        lons, lon_split, lon_order, flip_lon = normalize_longitude_axis(lons_a)
        flip_lat = bool(lats_a.size > 1 and lats_a[0] > lats_a[-1])
        lats = lats_a[::-1] if flip_lat else lats_a
        n_lat, n_lon = len(lats), len(lons)
        if n_lat < 2 or n_lon < 2:
            raise ValueError("Selected variable grid is too small for core tracking.")

        lat_min, lat_max = float(lats[0]), float(lats[-1])
        lon_min, lon_max = float(lons[0]), float(lons[-1])
        is_global_lon = (lon_max - lon_min) >= 350.0
        seam_dlon = max(1e-9, (lon_min + 360.0) - lon_max) if is_global_lon else 1.0

        slab_cache: dict[int, np.ndarray] = {}

        def _get_slab(t_idx: int) -> np.ndarray:
            key = int(t_idx)
            cached = slab_cache.get(key)
            if cached is not None:
                return cached
            with ds_lock:
                slab_da = da.isel({entry.time_dim: key})
                for d in slab_da.dims:
                    if d not in (entry.lat_dim, entry.lon_dim):
                        slab_da = slab_da.isel({d: 0})
                slab = np.asarray(
                    slab_da.transpose(entry.lat_dim, entry.lon_dim).values,
                    dtype=np.float32,
                )
            if lon_split is not None:
                slab = np.concatenate((slab[:, lon_split:], slab[:, :lon_split]), axis=1)
            elif lon_order is not None:
                slab = slab[:, lon_order]
            elif flip_lon:
                slab = slab[:, ::-1]
            if flip_lat:
                slab = slab[::-1, :]
            slab_cache[key] = slab
            return slab

        def _retain_times(keep: set[int]) -> None:
            stale = [k for k in slab_cache if k not in keep]
            for k in stale:
                del slab_cache[k]

        def _wrap_lon(lo: float) -> float:
            if is_global_lon:
                return ((lo + 180.0) % 360.0) - 180.0
            if lon_min >= 0.0 and lo < 0.0 and (lo + 360.0) <= lon_max + 1.0:
                return lo + 360.0
            return lo

        def _haversine_km(la1: float, lo1: float, la2: Any, lo2: Any) -> Any:
            dlat = np.deg2rad(la2 - la1)
            dlon = np.deg2rad(((lo2 - lo1 + 180.0) % 360.0) - 180.0)
            a = (
                np.sin(0.5 * dlat) ** 2
                + np.cos(np.deg2rad(la1)) * np.cos(np.deg2rad(la2)) * (np.sin(0.5 * dlon) ** 2)
            )
            return 2.0 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

        def _locate_core(
            slab: np.ndarray,
            pred_lat: float,
            pred_lon: float,
            anchor_lat: float,
            anchor_lon: float,
            apply_continuity_penalty: bool,
        ) -> tuple[float, float, float] | None:
            dlat_deg = (r_search / 111.0) + 2.0
            lo_lat = min(pred_lat, anchor_lat) - dlat_deg
            hi_lat = max(pred_lat, anchor_lat) + dlat_deg
            iy0 = max(0, int(np.searchsorted(lats, lo_lat, side="left")) - 1)
            iy1 = min(n_lat, int(np.searchsorted(lats, hi_lat, side="right")) + 1)
            if iy1 <= iy0:
                return None

            band = slab[iy0:iy1, :]
            lat_sub = lats[iy0:iy1, None]
            lon_sub = lons[None, :]
            dist_pred = _haversine_km(pred_lat, pred_lon, lat_sub, lon_sub)
            if apply_continuity_penalty:
                dist_anc = _haversine_km(anchor_lat, anchor_lon, lat_sub, lon_sub)
                mask = np.isfinite(band) & ((dist_pred <= r_search) | (dist_anc <= 0.65 * r_search))
            else:
                mask = np.isfinite(band) & (dist_pred <= r_search)
            if not np.any(mask):
                return None

            f_band = sign_pol * band.astype(np.float64)
            if apply_continuity_penalty:
                vals_valid = f_band[mask]
                spread = max(1e-6, float(np.max(vals_valid) - np.median(vals_valid)))
                score = np.where(mask, f_band - 0.22 * spread * np.square(dist_pred / r_search), -np.inf)
            else:
                score = np.where(mask, f_band, -np.inf)

            flat_best = int(np.argmax(score))
            iy_rel, ix = divmod(flat_best, n_lon)
            iy = iy0 + iy_rel
            raw_peak = float(slab[iy, ix])
            if not np.isfinite(raw_peak):
                return None

            peak_lat = float(lats[iy])
            peak_lon = float(lons[ix])
            f0 = sign_pol * raw_peak
            df_y = 0.0
            df_x = 0.0

            if 0 < iy < n_lat - 1:
                ym_raw = float(slab[iy - 1, ix])
                yp_raw = float(slab[iy + 1, ix])
                if np.isfinite(ym_raw) and np.isfinite(yp_raw):
                    f_ym = sign_pol * ym_raw
                    f_yp = sign_pol * yp_raw
                    dy_den = f_ym - 2.0 * f0 + f_yp
                    if dy_den < -1e-9:
                        dy = float(np.clip(0.5 * (f_ym - f_yp) / dy_den, -0.5, 0.5))
                        step_lat = float(lats[iy + 1] - lats[iy]) if dy >= 0.0 else float(lats[iy] - lats[iy - 1])
                        peak_lat = float(np.clip(peak_lat + dy * step_lat, lat_min, lat_max))
                        df_y = float(
                            np.clip(-0.125 * ((f_ym - f_yp) ** 2) / dy_den, 0.0, 0.25 * max(0.0, f0 - min(f_ym, f_yp)))
                        )

            if (0 < ix < n_lon - 1) or is_global_lon:
                ix_m = (ix - 1) % n_lon
                ix_p = (ix + 1) % n_lon
                xm_raw = float(slab[iy, ix_m])
                xp_raw = float(slab[iy, ix_p])
                if np.isfinite(xm_raw) and np.isfinite(xp_raw):
                    f_xm = sign_pol * xm_raw
                    f_xp = sign_pol * xp_raw
                    dx_den = f_xm - 2.0 * f0 + f_xp
                    if dx_den < -1e-9:
                        dx = float(np.clip(0.5 * (f_xm - f_xp) / dx_den, -0.5, 0.5))
                        if dx >= 0.0:
                            step_lon = seam_dlon if ix == n_lon - 1 else float(lons[ix_p] - lons[ix])
                        else:
                            step_lon = seam_dlon if ix == 0 else float(lons[ix] - lons[ix_m])
                        peak_lon = _wrap_lon(peak_lon + dx * step_lon)
                        df_x = float(
                            np.clip(-0.125 * ((f_xm - f_xp) ** 2) / dx_den, 0.0, 0.25 * max(0.0, f0 - min(f_xm, f_xp)))
                        )

            peak_intensity = raw_peak + sign_pol * (df_y + df_x)
            if thresh_val is not None:
                if sign_pol > 0.0 and peak_intensity < thresh_val:
                    return None
                if sign_pol < 0.0 and peak_intensity > thresh_val:
                    return None

            peak_lon = _wrap_lon(peak_lon)
            if center_norm == "peak":
                return peak_lat, peak_lon, peak_intensity

            dlat_local = abs(float(lats[min(n_lat - 1, iy + 1)] - lats[max(0, iy - 1)])) * 0.5
            grid_km = max(15.0, 111.0 * dlat_local)
            r_core = max(2.5 * grid_km, min(r_search * 0.55, 350.0))
            cdlat = (r_core / 111.0) + 1.5
            cy0 = max(0, int(np.searchsorted(lats, peak_lat - cdlat, side="left")) - 1)
            cy1 = min(n_lat, int(np.searchsorted(lats, peak_lat + cdlat, side="right")) + 1)
            c_band = slab[cy0:cy1, :]
            c_lat = lats[cy0:cy1, None]
            c_lon = lons[None, :]
            dist_core = _haversine_km(peak_lat, peak_lon, c_lat, c_lon)
            core_mask = np.isfinite(c_band) & (dist_core <= r_core)
            if not np.any(core_mask):
                return peak_lat, peak_lon, peak_intensity

            fc = sign_pol * c_band.astype(np.float64)
            f_hi = float(np.max(fc[core_mask]))
            f_lo = float(np.min(fc[core_mask]))
            f_cut = f_hi - 0.35 * max(1e-6, f_hi - f_lo)
            if thresh_val is not None:
                f_cut = max(f_cut, sign_pol * thresh_val)
            w = np.where(core_mask & (fc > f_cut), np.square(fc - f_cut) * np.cos(np.deg2rad(c_lat)), 0.0)
            w_sum = float(np.sum(w))
            if w_sum > 1e-12:
                c_lat_out = float(np.sum(w * c_lat) / w_sum)
                lon_rad = np.deg2rad(c_lon)
                c_lon_out = float(np.rad2deg(np.arctan2(np.sum(w * np.sin(lon_rad)), np.sum(w * np.cos(lon_rad)))))
                c_lon_out = _wrap_lon(c_lon_out)
                return c_lat_out, c_lon_out, peak_intensity
            return peak_lat, peak_lon, peak_intensity

        dt_steps = self._parse_time_step_seconds(times_lbl)
        start_idx = max(0, min(n_t - 1, int(start_time_idx)))
        dirs = ["forward", "backward"] if direction == "both" else [direction]
        if direction == "forward" and start_idx >= n_t - 1:
            raise ValueError("Already at the last time step; use Backward or Both direction.")
        if direction == "backward" and start_idx <= 0:
            raise ValueError("Already at the first time step; use Forward or Both direction.")

        max_sec = float(max_days) * 86400.0 if (max_days is not None and float(max_days) > 0.0) else None

        def _count_dir_steps(dir_mode: str) -> int:
            idx = start_idx
            acc = 0.0
            cnt = 0
            while True:
                if dir_mode == "forward":
                    if idx >= n_t - 1:
                        break
                    fdt = dt_steps[idx]
                    idx += 1
                else:
                    if idx <= 0:
                        break
                    fdt = dt_steps[idx - 1]
                    idx -= 1
                cnt += 1
                acc += fdt
                if max_sec is not None and acc >= max_sec - 1e-3:
                    break
            return cnt

        dir_step_counts = {dm: _count_dir_steps(dm) for dm in dirs}
        total_steps = max(1, sum(dir_step_counts.values()))
        steps_done = 0

        _report(0, total_steps, "Locating initial feature core...")
        tracks: list[dict[str, Any]] = []
        try:
            init_slab = _get_slab(start_idx)
            snapped = _locate_core(
                init_slab,
                float(start_lat),
                _wrap_lon(float(start_lon)),
                float(start_lat),
                _wrap_lon(float(start_lon)),
                apply_continuity_penalty=False,
            )
            if snapped is None:
                thresh_hint = f" meeting threshold {thresh_val:g}" if thresh_val is not None else ""
                raise ValueError(
                    f"No {extr_norm} core{thresh_hint} found within {r_search:.0f} km of "
                    f"({start_lat:.2f}°, {start_lon:.2f}°) at {times_lbl[start_idx]}."
                )
            lat0, lon0, val0 = snapped

            for d_mode in dirs:
                sign_t = 1.0 if d_mode == "forward" else -1.0
                dir_lbl = "Forward" if d_mode == "forward" else "Backward"
                cur_idx = start_idx
                cur_lat, cur_lon, cur_val = lat0, lon0, val0
                prev_dlat, prev_dlon = 0.0, 0.0
                elapsed_sec = 0.0
                last_day_bucket = 0
                dir_steps_done = 0

                pts: list[dict[str, Any]] = [
                    {
                        "lat": round(cur_lat, 4),
                        "lon": round(cur_lon, 4),
                        "t": float(cur_idx),
                        "hours": 0.0,
                        "day": 0,
                        "timeLabel": times_lbl[cur_idx],
                        "speed": 0.0,
                        "intensity": round(cur_val, 3),
                        "isDayMark": True,
                    }
                ]

                while True:
                    if d_mode == "forward":
                        if cur_idx >= n_t - 1:
                            break
                        frame_dt = dt_steps[cur_idx]
                        next_idx = cur_idx + 1
                    else:
                        if cur_idx <= 0:
                            break
                        frame_dt = dt_steps[cur_idx - 1]
                        next_idx = cur_idx - 1

                    max_pred_km = 45.0 * max(1.0, frame_dt) / 1000.0
                    prev_step_km = float(_haversine_km(cur_lat, cur_lon, cur_lat + prev_dlat, cur_lon + prev_dlon))
                    pred_scale = 0.65 * min(1.0, max_pred_km / max(1e-6, prev_step_km)) if prev_step_km > 1e-6 else 0.0
                    pred_lat = float(np.clip(cur_lat + pred_scale * prev_dlat, -89.5, 89.5))
                    pred_lon = _wrap_lon(cur_lon + pred_scale * prev_dlon)

                    next_slab = _get_slab(next_idx)
                    found = _locate_core(
                        next_slab,
                        pred_lat,
                        pred_lon,
                        cur_lat,
                        cur_lon,
                        apply_continuity_penalty=True,
                    )
                    if found is None:
                        break

                    new_lat, new_lon, new_val = found
                    step_km = float(_haversine_km(cur_lat, cur_lon, new_lat, new_lon))
                    spd_ms = (step_km * 1000.0) / max(1.0, frame_dt)
                    if len(pts) == 1:
                        pts[0]["speed"] = round(spd_ms, 2)

                    prev_dlat = new_lat - cur_lat
                    prev_dlon = ((new_lon - cur_lon + 180.0) % 360.0) - 180.0
                    cur_lat, cur_lon, cur_val = new_lat, new_lon, new_val
                    cur_idx = next_idx
                    elapsed_sec += frame_dt * sign_t
                    hrs = elapsed_sec / 3600.0
                    day_bucket = (
                        int((hrs + 1e-6) // 24.0)
                        if d_mode == "forward"
                        else int(-(((-hrs) + 1e-6) // 24.0))
                    )
                    is_day = day_bucket != last_day_bucket
                    if is_day:
                        last_day_bucket = day_bucket

                    pts.append(
                        {
                            "lat": round(cur_lat, 4),
                            "lon": round(cur_lon, 4),
                            "t": float(cur_idx),
                            "hours": round(hrs, 1),
                            "day": day_bucket,
                            "timeLabel": times_lbl[cur_idx],
                            "speed": round(spd_ms, 2),
                            "intensity": round(cur_val, 3),
                            "isDayMark": is_day,
                        }
                    )

                    _retain_times({start_idx, cur_idx})
                    dir_steps_done += 1
                    steps_done += 1
                    _report(min(steps_done, total_steps), total_steps, f"{dir_lbl} • {times_lbl[cur_idx]}")

                    if max_sec is not None and abs(elapsed_sec) >= max_sec - 1e-3:
                        break

                remaining = max(0, dir_step_counts[d_mode] - dir_steps_done)
                if remaining:
                    steps_done += remaining
                    _report(min(steps_done, total_steps), total_steps, f"{dir_lbl} complete")

                tracks.append(
                    {
                        "direction": d_mode,
                        "isPrimary": True,
                        "startLat": round(lat0, 4),
                        "startLon": round(lon0, 4),
                        "points": pts,
                    }
                )
        finally:
            slab_cache.clear()

        if max((len(tr["points"]) for tr in tracks), default=0) < 2:
            raise ValueError(
                "Core did not persist beyond the initial time step under the current threshold / search radius."
            )

        all_pts = [pt for tr in tracks for pt in tr.get("points", [])]
        intensities = [float(pt["intensity"]) for pt in all_pts if "intensity" in pt]
        speeds = [float(pt["speed"]) for pt in all_pts if "speed" in pt]
        min_int = min(intensities) if intensities else val0
        max_int = max(intensities) if intensities else val0
        peak_int = max_int if sign_pol > 0.0 else min_int
        mean_spd = float(np.mean(speeds)) if speeds else 0.0

        _report(total_steps, total_steps, "Finalizing core track...")
        return {
            "startLat": round(lat0, 4),
            "startLon": round(lon0, 4),
            "startTimeIdx": int(start_idx),
            "direction": direction,
            "is3D": False,
            "isCoreTrack": True,
            "extremum": extr_norm,
            "trackCenter": center_norm,
            "varKey": var_key,
            "varLabel": var_label,
            "units": units,
            "threshold": thresh_val,
            "searchRadiusKm": round(r_search, 1),
            "startIntensity": round(val0, 3),
            "minIntensity": round(min_int, 3),
            "maxIntensity": round(max_int, 3),
            "peakIntensity": round(peak_int, 3),
            "meanSpeed": round(mean_spd, 2),
            "tracks": tracks,
        }
