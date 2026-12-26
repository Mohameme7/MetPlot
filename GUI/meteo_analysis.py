"""Pure-NumPy meteorological analysis backend for MetPlot:
- Point Meteograms & Ensemble Spaghetti / Plumes
- Great-Circle Vertical Cross-Sections (Distance vs. Pressure)
- Sounding Extraction, Parcel Ascent (CAPE/CIN/LCL/LFC/EL), Hodograph Kinematics,
  and Severe Weather Composite Indices (STP, SHIP, SCP, EHI).
"""

from __future__ import annotations

import math
import threading
from contextlib import ExitStack
from typing import Any

import numpy as np
import xarray as xr

# Physical constants
RD = 287.058       # Dry air gas constant (J / kg / K)
RV = 461.5         # Water vapor gas constant (J / kg / K)
CP = 1004.67       # Specific heat of dry air at constant pressure (J / kg / K)
G = 9.80665        # Gravity (m / s^2)
LV = 2.501e6       # Latent heat of vaporization (J / kg)
EPS = RD / RV      # 0.62197
KAPPA = RD / CP    # 0.28571


# ---------------- Thermo Helpers (Pure NumPy) ----------------
def sat_vapor_pressure_hpa(t_c: np.ndarray | float) -> np.ndarray | float:
    """Bolton (1980) saturation vapor pressure (hPa) from temperature (°C)."""
    return 6.112 * np.exp((17.67 * t_c) / (t_c + 243.5))


def dewpoint_from_rh(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Compute dewpoint (°C) from temperature (°C) and relative humidity (%)."""
    rh = np.clip(rh_pct, 0.5, 100.0)
    es = sat_vapor_pressure_hpa(t_c)
    e = es * (rh / 100.0)
    ln_e = np.log(np.maximum(e / 6.112, 1e-9))
    return (243.5 * ln_e) / (17.67 - ln_e)


def dewpoint_from_q(p_hpa: np.ndarray, q_kgkg: np.ndarray) -> np.ndarray:
    """Compute dewpoint (°C) from pressure (hPa) and specific humidity (kg/kg)."""
    q = np.clip(q_kgkg, 1e-7, 0.1)
    w = q / (1.0 - q)
    e = (p_hpa * w) / (EPS + w)
    ln_e = np.log(np.maximum(e / 6.112, 1e-9))
    return (243.5 * ln_e) / (17.67 - ln_e)


def mixing_ratio_gkg(p_hpa: np.ndarray | float, td_c: np.ndarray | float) -> np.ndarray | float:
    """Mixing ratio (g/kg) from pressure (hPa) and dewpoint (°C)."""
    e = sat_vapor_pressure_hpa(td_c)
    denom = np.maximum(p_hpa - e, 1.0)
    return 1000.0 * EPS * e / denom


def lcl_pressure_temp(p_hpa: float, t_c: float, td_c: float) -> tuple[float, float]:
    """Bolton (1980) LCL temperature (°C) and pressure (hPa)."""
    tk = t_c + 273.15
    tdk = min(td_c + 273.15, tk)
    t_lcl_k = 1.0 / (1.0 / (tdk - 56.0) + math.log(tk / tdk) / 800.0) + 56.0
    p_lcl = p_hpa * ((t_lcl_k / tk) ** (1.0 / KAPPA))
    return float(p_lcl), float(t_lcl_k - 273.15)


def moist_lapse_dT_dp(p_hpa: float, t_k: float) -> float:
    """Moist adiabatic lapse rate dT/dp (K / hPa) using saturation mixing ratio."""
    es = float(sat_vapor_pressure_hpa(t_k - 273.15))
    rs = EPS * es / max(p_hpa - es, 1.0)
    num = (RD * t_k + LV * rs) / (p_hpa * 100.0)
    den = CP + (LV * LV * rs * EPS) / (RD * t_k * t_k)
    return (num / den) * 100.0  # K per hPa


def lift_parcel_profile(p_levels: np.ndarray, p_start: float, t_start_c: float, td_start_c: float) -> np.ndarray:
    """Compute parcel temperature (°C) at each pressure in p_levels (descending hPa, e.g. 1000 -> 100)."""
    p_lcl, t_lcl_c = lcl_pressure_temp(p_start, t_start_c, td_start_c)
    t_start_k = t_start_c + 273.15
    out = np.empty_like(p_levels, dtype=np.float64)

    # Dry adiabat below LCL
    for i, p in enumerate(p_levels):
        if p >= p_lcl:
            out[i] = t_start_k * ((p / p_start) ** KAPPA) - 273.15
        else:
            out[i] = np.nan

    # RK2 integration along moist adiabat from LCL upward
    p_cur = p_lcl
    t_cur_k = t_lcl_c + 273.15
    for i, p_target in enumerate(p_levels):
        if p_target >= p_lcl:
            continue
        # Integrate in <= 10 hPa substeps for accuracy
        n_sub = max(1, int(math.ceil(abs(p_cur - p_target) / 10.0)))
        dp = (p_target - p_cur) / n_sub
        for _ in range(n_sub):
            k1 = moist_lapse_dT_dp(p_cur, t_cur_k)
            k2 = moist_lapse_dT_dp(p_cur + 0.5 * dp, t_cur_k + 0.5 * dp * k1)
            t_cur_k += dp * k2
            p_cur += dp
        out[i] = t_cur_k - 273.15
    return out


def compute_cape_cin(
    p_hpa: np.ndarray,
    t_env_c: np.ndarray,
    td_env_c: np.ndarray,
    p_start: float,
    t_start_c: float,
    td_start_c: float,
) -> dict[str, Any]:
    """Compute CAPE, CIN (J/kg), LCL, LFC, EL, and parcel profile on a dense log-P grid."""
    p_top = max(float(np.min(p_hpa)), 20.0)
    if p_start <= p_top + 10.0:
        return {
            "cape": 0.0, "cin": 0.0, "lcl_hpa": p_start, "lfc_hpa": None, "el_hpa": None,
            "parcel_p": p_hpa.tolist(), "parcel_t": t_env_c.tolist(),
        }

    p_dense = np.geomspace(p_start, p_top, 200)
    t_env_d = np.interp(p_dense, p_hpa[::-1], t_env_c[::-1])
    td_env_d = np.interp(p_dense, p_hpa[::-1], td_env_c[::-1])
    t_par_d = lift_parcel_profile(p_dense, p_start, t_start_c, td_start_c)

    p_lcl, t_lcl_c = lcl_pressure_temp(p_start, t_start_c, td_start_c)

    r_env = mixing_ratio_gkg(p_dense, td_env_d) * 1e-3
    r_par_s = mixing_ratio_gkg(p_dense, np.minimum(t_par_d, td_start_c)) * 1e-3
    r_par_0 = float(mixing_ratio_gkg(p_start, td_start_c)) * 1e-3
    r_par = np.where(p_dense >= p_lcl, r_par_0, r_par_s)

    tv_env = (t_env_d + 273.15) * (1.0 + 0.61 * r_env)
    tv_par = (t_par_d + 273.15) * (1.0 + 0.61 * r_par)
    buoy = tv_par - tv_env

    dlnp = np.abs(np.diff(np.log(p_dense)))
    buoy_mid = 0.5 * (buoy[:-1] + buoy[1:])
    p_mid = 0.5 * (p_dense[:-1] + p_dense[1:])

    pos_mask = buoy_mid > 0.0
    lfc_hpa = None
    el_hpa = None
    cape = 0.0
    cin = 0.0
    if np.any(pos_mask):
        segments: list[tuple[int, int, float]] = []
        n_mid = len(buoy_mid)
        i = 0
        while i < n_mid:
            if not pos_mask[i]:
                i += 1
                continue
            j = i
            while j + 1 < n_mid and pos_mask[j + 1]:
                j += 1
            if p_mid[j] <= p_lcl + 25.0:
                seg_cape = float(np.sum(RD * buoy_mid[i : j + 1] * dlnp[i : j + 1]))
                segments.append((i, j, seg_cape))
            i = j + 1

        if segments:
            main_seg = max(segments, key=lambda s: s[2])
            chosen_idx = 0
            for idx_s, (s_start, s_end, s_cape) in enumerate(segments):
                if s_start >= main_seg[0]:
                    chosen_idx = idx_s
                    break
                neg_above = buoy_mid[s_end + 1 : main_seg[0]]
                neg_dlnp = dlnp[s_end + 1 : main_seg[0]]
                cap_cin = float(np.sum(RD * neg_above[neg_above < 0.0] * neg_dlnp[neg_above < 0.0])) if np.any(neg_above < 0.0) else 0.0
                if s_cape >= 15.0 or cap_cin > -5.0:
                    chosen_idx = idx_s
                    break
            first_pos = segments[chosen_idx][0]
            last_pos = segments[-1][1]
            lfc_hpa = float(p_mid[first_pos])
            el_hpa = float(p_mid[last_pos])
            pos_slice = buoy_mid[first_pos : last_pos + 1]
            pos_dlnp = dlnp[first_pos : last_pos + 1]
            pos_keep = pos_slice > 0.0
            cape = float(np.sum(RD * pos_slice[pos_keep] * pos_dlnp[pos_keep]))
            cin_slice = buoy_mid[:first_pos]
            cin_dlnp = dlnp[:first_pos]
            neg = cin_slice < 0.0
            cin = float(np.sum(RD * cin_slice[neg] * cin_dlnp[neg])) if np.any(neg) else 0.0

    step = max(1, len(p_dense) // 45)
    return {
        "cape": round(max(0.0, cape), 1),
        "cin": round(min(0.0, cin), 1),
        "lcl_hpa": round(p_lcl, 1),
        "lcl_t_c": round(t_lcl_c, 1),
        "lfc_hpa": round(lfc_hpa, 1) if lfc_hpa is not None else None,
        "el_hpa": round(el_hpa, 1) if el_hpa is not None else None,
        "parcel_p": [round(float(x), 1) for x in p_dense[::step]],
        "parcel_t": [round(float(x), 2) for x in t_par_d[::step]],
    }


def _interp_at_height(z_agl: np.ndarray, vals: np.ndarray, target_m: float) -> float | None:
    if z_agl.size < 2 or target_m > float(np.max(z_agl)):
        return None
    return float(np.interp(target_m, z_agl, vals))


def compute_hodograph_and_severe(
    p_hpa: np.ndarray,
    t_c: np.ndarray,
    td_c: np.ndarray | None,
    z_m: np.ndarray,
    u_ms: np.ndarray | None,
    v_ms: np.ndarray | None,
) -> dict[str, Any]:
    """Compute SBCAPE, MUCAPE, MLCAPE, LCL AGL, 700-500 LR, Shear, SRH, Bunkers RM, STP, SHIP, SCP, EHI."""
    z_agl = z_m - z_m[0]

    sb: dict[str, Any] | None = None
    best_mu: dict[str, Any] | None = None
    ml: dict[str, Any] | None = None
    sb_lcl_m: float | None = None
    ml_lcl_m: float | None = None
    mu_p = float(p_hpa[0])
    mu_td = float(td_c[0]) if td_c is not None else None

    if td_c is not None:
        sb = compute_cape_cin(p_hpa, t_c, td_c, float(p_hpa[0]), float(t_c[0]), float(td_c[0]))

        low_mask = p_hpa >= (p_hpa[0] - 300.0)
        low_idx = np.where(low_mask)[0]
        best_mu = sb
        mu_p, mu_t, mu_td = float(p_hpa[0]), float(t_c[0]), float(td_c[0])
        best_te = -1e9
        for idx in low_idx:
            tk = float(t_c[idx]) + 273.15
            r_g = float(mixing_ratio_gkg(float(p_hpa[idx]), float(td_c[idx])))
            theta_e = tk * ((1000.0 / float(p_hpa[idx])) ** KAPPA) * math.exp((2.67 * r_g) / max(tk, 200.0))
            if theta_e > best_te:
                best_te = theta_e
                mu_p, mu_t, mu_td = float(p_hpa[idx]), float(t_c[idx]), float(td_c[idx])
        if mu_p != float(p_hpa[0]):
            best_mu = compute_cape_cin(p_hpa, t_c, td_c, mu_p, mu_t, mu_td)

        p0 = float(p_hpa[0])
        p_bot_top = max(float(np.min(p_hpa)), p0 - 100.0)
        if p0 - p_bot_top >= 20.0:
            p_ml = np.linspace(p0, p_bot_top, 25)
            t_ml_prof = np.interp(p_ml, p_hpa[::-1], t_c[::-1])
            td_ml_prof = np.interp(p_ml, p_hpa[::-1], td_c[::-1])
            theta_k = (t_ml_prof + 273.15) * ((1000.0 / p_ml) ** KAPPA)
            r_gkg = mixing_ratio_gkg(p_ml, td_ml_prof)
            mean_theta_k = float(np.mean(theta_k))
            mean_r_gkg = float(np.mean(r_gkg))
            ml_t = mean_theta_k * ((p0 / 1000.0) ** KAPPA) - 273.15
            r_ml_kg = mean_r_gkg * 1e-3
            e_ml = (p0 * r_ml_kg) / (EPS + r_ml_kg)
            ln_e = math.log(max(e_ml / 6.112, 1e-9))
            ml_td = min(ml_t, (243.5 * ln_e) / (17.67 - ln_e))
            ml = compute_cape_cin(p_hpa, t_c, td_c, p0, ml_t, ml_td)
        else:
            ml = sb

        sb_lcl_m = float(np.interp(sb["lcl_hpa"], p_hpa[::-1], z_agl[::-1])) if sb["lcl_hpa"] <= p_hpa[0] else 0.0
        ml_lcl_m = float(np.interp(ml["lcl_hpa"], p_hpa[::-1], z_agl[::-1])) if ml["lcl_hpa"] <= p_hpa[0] else 0.0

    # 700-500 hPa Lapse Rate (°C / km) and T500 (°C)
    lr_700_500 = None
    t500 = None
    if float(np.min(p_hpa)) <= 500.0 and float(np.max(p_hpa)) >= 700.0:
        t700 = float(np.interp(700.0, p_hpa[::-1], t_c[::-1]))
        t500 = float(np.interp(500.0, p_hpa[::-1], t_c[::-1]))
        z700 = float(np.interp(700.0, p_hpa[::-1], z_m[::-1]))
        z500 = float(np.interp(500.0, p_hpa[::-1], z_m[::-1]))
        dz_km = (z500 - z700) / 1000.0
        if dz_km > 0.5:
            lr_700_500 = round((t700 - t500) / dz_km, 2)

    # Kinematics (Shear, Bunkers RM, SRH)
    shear_01_ms = shear_03_ms = shear_06_ms = None
    srh_01 = srh_03 = None
    bunkers_rm = None
    if u_ms is not None and v_ms is not None and u_ms.size == z_agl.size:
        u0, v0 = float(u_ms[0]), float(v_ms[0])
        for target_m, attr in ((1000.0, "01"), (3000.0, "03"), (6000.0, "06")):
            ut = _interp_at_height(z_agl, u_ms, target_m)
            vt = _interp_at_height(z_agl, v_ms, target_m)
            if ut is not None and vt is not None:
                mag = math.hypot(ut - u0, vt - v0)
                if attr == "01":
                    shear_01_ms = mag
                elif attr == "03":
                    shear_03_ms = mag
                else:
                    shear_06_ms = mag

        # Bunkers Right-Mover (0-6 km mean wind + 7.5 m/s perpendicular right of 0-6 km shear)
        if float(np.max(z_agl)) >= 6000.0:
            z_6 = np.linspace(0.0, 6000.0, 25)
            u_6 = np.interp(z_6, z_agl, u_ms)
            v_6 = np.interp(z_6, z_agl, v_ms)
            u_mean, v_mean = float(np.mean(u_6)), float(np.mean(v_6))
            # 0-500m vs 5500-6000m shear vector
            u_low = float(np.mean(u_6[:3]))
            v_low = float(np.mean(v_6[:3]))
            u_hi = float(np.mean(u_6[-3:]))
            v_hi = float(np.mean(v_6[-3:]))
            du, dv = u_hi - u_low, v_hi - v_low
            smag = math.hypot(du, dv)
            if smag > 0.5:
                # 90° right of shear vector: (dv, -du)
                cx = u_mean + 7.5 * (dv / smag)
                cy = v_mean + 7.5 * (-du / smag)
            else:
                cx, cy = u_mean, v_mean
            bunkers_rm = [round(cx, 2), round(cy, 2)]

            def _calc_srh(top_m: float) -> float:
                zs = np.linspace(0.0, top_m, 20)
                us = np.interp(zs, z_agl, u_ms) - cx
                vs = np.interp(zs, z_agl, v_ms) - cy
                # SRH = sum((u_{i+1}*v_i - u_i*v_{i+1}))
                return float(np.sum(us[1:] * vs[:-1] - us[:-1] * vs[1:]))

            srh_01 = round(_calc_srh(1000.0), 1)
            srh_03 = round(_calc_srh(3000.0), 1)

    stp = None
    if ml is not None and ml_lcl_m is not None and shear_06_ms is not None and srh_01 is not None:
        lcl_term = 0.0 if ml_lcl_m > 2000.0 else (1.0 if ml_lcl_m < 1000.0 else (2000.0 - ml_lcl_m) / 1000.0)
        shr_term = 0.0 if shear_06_ms < 12.5 else min(1.5, shear_06_ms / 20.0)
        srh_term = max(0.0, srh_01) / 150.0
        cin_term = 0.0 if ml["cin"] < -200.0 else (1.0 if ml["cin"] > -50.0 else (200.0 + ml["cin"]) / 150.0)
        stp = round((ml["cape"] / 1500.0) * lcl_term * srh_term * shr_term * cin_term, 2)

    ship = None
    if best_mu is not None and mu_td is not None and shear_06_ms is not None and lr_700_500 is not None and t500 is not None:
        mr_mu = float(mixing_ratio_gkg(mu_p, mu_td))
        shr_c = min(max(shear_06_ms, 7.0), 27.0)
        t500_c = min(t500, -5.5)
        raw_ship = (best_mu["cape"] * mr_mu * max(0.0, lr_700_500) * (-t500_c) * shr_c) / 42_000_000.0
        if best_mu["cape"] < 1300.0:
            raw_ship *= best_mu["cape"] / 1300.0
        if lr_700_500 < 5.8:
            raw_ship *= max(0.0, lr_700_500) / 5.8
        ship = round(max(0.0, raw_ship), 2)

    scp = None
    if best_mu is not None and shear_06_ms is not None and srh_03 is not None:
        shr_term = 0.0 if shear_06_ms < 10.0 else min(1.0, shear_06_ms / 20.0)
        scp = round((best_mu["cape"] / 1000.0) * (max(0.0, srh_03) / 50.0) * shr_term, 2)

    ehi_01 = round((sb["cape"] * srh_01) / 160_000.0, 2) if (sb is not None and srh_01 is not None) else None
    ehi_03 = round((sb["cape"] * srh_03) / 160_000.0, 2) if (sb is not None and srh_03 is not None) else None

    MS_TO_KT = 1.943844
    return {
        "sb": sb,
        "mu": best_mu,
        "ml": ml,
        "indices": {
            "SBCAPE": sb["cape"] if sb is not None else None,
            "MUCAPE": best_mu["cape"] if best_mu is not None else None,
            "MLCAPE": ml["cape"] if ml is not None else None,
            "SBCIN": sb["cin"] if sb is not None else None,
            "MLCIN": ml["cin"] if ml is not None else None,
            "SBLCL_m": round(sb_lcl_m) if sb_lcl_m is not None else None,
            "MLLCL_m": round(ml_lcl_m) if ml_lcl_m is not None else None,
            "LFC_hPa": sb["lfc_hpa"] if sb is not None else None,
            "EL_hPa": sb["el_hpa"] if sb is not None else None,
            "LR_700_500": lr_700_500,
            "T500_C": round(t500, 1) if t500 is not None else None,
            "Shear_0_1_kt": round(shear_01_ms * MS_TO_KT, 1) if shear_01_ms is not None else None,
            "Shear_0_3_kt": round(shear_03_ms * MS_TO_KT, 1) if shear_03_ms is not None else None,
            "Shear_0_6_kt": round(shear_06_ms * MS_TO_KT, 1) if shear_06_ms is not None else None,
            "SRH_0_1": srh_01,
            "SRH_0_3": srh_03,
            "Bunkers_RM": bunkers_rm,
            "STP": stp,
            "SHIP": ship,
            "SCP": scp,
            "EHI_0_1": ehi_01,
            "EHI_0_3": ehi_03,
        },
    }


# ---------------- Dataset Extraction Helpers ----------------
def _normalize_lon_for_da(da: xr.DataArray, lon_dim: str, lon: float) -> float:
    """Wrap longitude into the DataArray's native [0, 360) or [-180, 180] convention."""
    lons = np.asarray(da.coords[lon_dim].values, dtype=np.float64)
    if lons.size > 0 and float(np.nanmax(lons)) > 180.0:
        return float(lon % 360.0)
    return float(((lon + 180.0) % 360.0) - 180.0)


def _great_circle_waypoints(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    n_pts: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spherical great-circle (slerp) waypoints in degrees (-180, 180]."""
    p1 = math.radians(lat1)
    l1 = math.radians(lon1)
    p2 = math.radians(lat2)
    l2 = math.radians(lon2)
    v1 = np.array([math.cos(p1) * math.cos(l1), math.cos(p1) * math.sin(l1), math.sin(p1)], dtype=np.float64)
    v2 = np.array([math.cos(p2) * math.cos(l2), math.cos(p2) * math.sin(l2), math.sin(p2)], dtype=np.float64)
    dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    omega = math.acos(dot)
    t = np.linspace(0.0, 1.0, max(2, int(n_pts)), dtype=np.float64)
    if omega < 1e-6:
        lats = np.full_like(t, lat1)
        lons = np.full_like(t, ((lon1 + 180.0) % 360.0) - 180.0)
        return lats, lons
    sin_o = math.sin(omega)
    if sin_o < 1e-6:
        pts = (1.0 - t)[:, None] * v1[None, :] + t[:, None] * v2[None, :]
        norms = np.linalg.norm(pts, axis=1, keepdims=True)
        pts = pts / np.maximum(norms, 1e-12)
    else:
        w1 = np.sin((1.0 - t) * omega) / sin_o
        w2 = np.sin(t * omega) / sin_o
        pts = w1[:, None] * v1[None, :] + w2[:, None] * v2[None, :]
    lats = np.rad2deg(np.arcsin(np.clip(pts[:, 2], -1.0, 1.0)))
    lons = np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0]))
    return lats, lons


def _get_ds_lock(dataset_mgr: Any, ds_index: int) -> threading.Lock:
    ds_locks = getattr(dataset_mgr, "_ds_locks", None)
    if isinstance(ds_locks, dict) and ds_index in ds_locks:
        return ds_locks[ds_index]
    return threading.Lock()


def extract_point_meteogram(
    dataset_mgr: Any,
    var_key: str,
    lat: float,
    lon: float,
    dim_indices: dict[str, int] | None = None,
    scale: float = 1.0,
    offset: float = 0.0,
) -> dict[str, Any]:
    """Extract time series at (lat, lon). If an ensemble 'number'/'member' dim exists, returns all members + mean + p10/p90."""
    with dataset_mgr._lock:
        if var_key not in dataset_mgr.variables:
            raise KeyError(f"Unknown variable: {var_key}")
        entry = dataset_mgr.variables[var_key]
        ds = dataset_mgr.datasets[entry.ds_index]
        ds_lock = _get_ds_lock(dataset_mgr, entry.ds_index)

    with ds_lock:
        da = ds[entry.var_name]
        qlon = _normalize_lon_for_da(da, entry.lon_dim, lon)
        pt = da.sel({entry.lat_dim: lat, entry.lon_dim: qlon}, method="nearest")
        actual_lat = float(pt.coords[entry.lat_dim].values)
        actual_lon = float(pt.coords[entry.lon_dim].values)
        if actual_lon > 180.0:
            actual_lon -= 360.0

        ens_dim = None
        for ed in entry.extra_dims:
            if ed["dim"].lower() in ("number", "member", "ens", "perturbation"):
                ens_dim = ed["dim"]
                break

        dim_indices = dim_indices or {}
        isel_other: dict[str, int] = {}
        for ed in entry.extra_dims:
            dn = ed["dim"]
            if dn == ens_dim:
                continue
            idx = max(0, min(int(dim_indices.get(dn, 0)), pt.sizes[dn] - 1))
            isel_other[dn] = idx
        if isel_other:
            pt = pt.isel(isel_other)

        times = list(entry.times)
        if ens_dim and ens_dim in pt.dims:
            if entry.time_dim and entry.time_dim in pt.dims:
                arr = np.asarray(pt.transpose(ens_dim, entry.time_dim).values, dtype=np.float64)
            else:
                arr = np.asarray(pt.values, dtype=np.float64)[:, None]
        else:
            arr = None
            vals = np.asarray(pt.values, dtype=np.float64).ravel()

    if arr is not None:
        arr = arr * scale + offset
        with np.errstate(all="ignore"):
            mean_vals = np.nanmean(arr, axis=0)
            p10 = np.nanpercentile(arr, 10, axis=0)
            p90 = np.nanpercentile(arr, 90, axis=0)
            vmin = float(np.nanmin(arr))
            vmax = float(np.nanmax(arr))
        members = [
            [None if not np.isfinite(x) else round(float(x), 4) for x in row]
            for row in arr
        ]
        return {
            "var_name": entry.var_name,
            "label": entry.label,
            "units": entry.units,
            "lat": round(actual_lat, 3),
            "lon": round(actual_lon, 3),
            "times": times,
            "is_ensemble": True,
            "ens_dim": ens_dim,
            "members": members,
            "mean": [None if not np.isfinite(x) else round(float(x), 4) for x in mean_vals],
            "p10": [None if not np.isfinite(x) else round(float(x), 4) for x in p10],
            "p90": [None if not np.isfinite(x) else round(float(x), 4) for x in p90],
            "vmin": round(vmin, 4) if np.isfinite(vmin) else 0.0,
            "vmax": round(vmax, 4) if np.isfinite(vmax) else 1.0,
        }

    vals = vals * scale + offset
    with np.errstate(all="ignore"):
        vmin = float(np.nanmin(vals))
        vmax = float(np.nanmax(vals))
    return {
        "var_name": entry.var_name,
        "label": entry.label,
        "units": entry.units,
        "lat": round(actual_lat, 3),
        "lon": round(actual_lon, 3),
        "times": times,
        "is_ensemble": False,
        "values": [None if not np.isfinite(x) else round(float(x), 4) for x in vals],
        "vmin": round(vmin, 4) if np.isfinite(vmin) else 0.0,
        "vmax": round(vmax, 4) if np.isfinite(vmax) else 1.0,
    }


def _find_pressure_dim(entry: Any) -> str | None:
    for ed in entry.extra_dims:
        if ed["dim"].lower() in ("isobaricinhpa", "level", "plev", "pressure", "isobaric"):
            return ed["dim"]
    return None


def extract_cross_section(
    dataset_mgr: Any,
    var_key: str,
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    time_idx: int = 0,
    dim_indices: dict[str, int] | None = None,
    n_pts: int = 100,
    contour_var_key: str | None = None,
) -> dict[str, Any]:
    """Sample a vertical cross-section along A(lat1, lon1) -> B(lat2, lon2) vs pressure (hPa)."""
    with dataset_mgr._lock:
        if var_key not in dataset_mgr.variables:
            raise KeyError(f"Unknown variable: {var_key}")
        entry = dataset_mgr.variables[var_key]
        p_dim = _find_pressure_dim(entry)
        if not p_dim:
            raise ValueError(f"Variable '{entry.var_name}' has no vertical pressure dimension (e.g. isobaricInhPa).")
        ds_main = dataset_mgr.datasets[entry.ds_index]

        ce = None
        cp_dim = None
        ds_contour = None
        if contour_var_key and contour_var_key in dataset_mgr.variables:
            cand = dataset_mgr.variables[contour_var_key]
            cpd = _find_pressure_dim(cand)
            if cpd:
                ce, cp_dim = cand, cpd
                ds_contour = dataset_mgr.datasets[ce.ds_index]

        terrain_candidates: list[tuple[Any, Any]] = []
        for _, te in dataset_mgr.variables.items():
            if _find_pressure_dim(te):
                continue
            if te.var_name.lower() in ("sp", "ps", "pres", "surface_air_pressure", "orog", "hgt", "z"):
                terrain_candidates.append((te, dataset_mgr.datasets[te.ds_index]))

        needed_indices = {entry.ds_index}
        if ce is not None:
            needed_indices.add(ce.ds_index)
        for te, _ in terrain_candidates:
            needed_indices.add(te.ds_index)
        lock_map = {idx: _get_ds_lock(dataset_mgr, idx) for idx in sorted(needed_indices)}

    dim_indices = dim_indices or {}
    lats_line, lons_line = _great_circle_waypoints(lat1, lon1, lat2, lon2, n_pts)
    lat_da = xr.DataArray(lats_line, dims="pts")

    def _slice_3d(e, arr_da, pd):
        isel = {}
        if e.time_dim and e.time_dim in arr_da.dims:
            isel[e.time_dim] = max(0, min(int(time_idx), arr_da.sizes[e.time_dim] - 1))
        for ed in e.extra_dims:
            dn = ed["dim"]
            if dn == pd:
                continue
            isel[dn] = max(0, min(int(dim_indices.get(dn, 0)), arr_da.sizes[dn] - 1))
        return arr_da.isel(isel) if isel else arr_da

    with ExitStack() as stack:
        for idx in sorted(lock_map):
            stack.enter_context(lock_map[idx])

        da3 = _slice_3d(entry, ds_main[entry.var_name], p_dim)
        p_vals = np.asarray(da3.coords[p_dim].values, dtype=np.float64)
        if float(np.nanmax(p_vals)) > 2000.0:
            p_vals = p_vals / 100.0
        p_order = np.argsort(p_vals)[::-1]
        p_sorted = p_vals[p_order]
        da3 = da3.isel({p_dim: p_order})

        lons_q = np.array([_normalize_lon_for_da(da3, entry.lon_dim, x) for x in lons_line])
        lon_da = xr.DataArray(lons_q, dims="pts")
        sec = da3.interp({entry.lat_dim: lat_da, entry.lon_dim: lon_da})
        grid = np.asarray(sec.transpose(p_dim, "pts").values, dtype=np.float64)

        contour_grid = None
        contour_meta = None
        if ce is not None and cp_dim is not None and ds_contour is not None:
            cda3 = _slice_3d(ce, ds_contour[ce.var_name], cp_dim)
            cp_vals = np.asarray(cda3.coords[cp_dim].values, dtype=np.float64)
            if float(np.nanmax(cp_vals)) > 2000.0:
                cp_vals = cp_vals / 100.0
            cp_ord = np.argsort(cp_vals)[::-1]
            cda3 = cda3.isel({cp_dim: cp_ord})
            clons_q = np.array([_normalize_lon_for_da(cda3, ce.lon_dim, x) for x in lons_line])
            csec = cda3.interp({ce.lat_dim: lat_da, ce.lon_dim: xr.DataArray(clons_q, dims="pts")})
            cgrid = np.asarray(csec.transpose(cp_dim, "pts").values, dtype=np.float64)
            if cgrid.shape == grid.shape:
                contour_grid = [[None if not np.isfinite(v) else round(float(v), 3) for v in row] for row in cgrid]
                with np.errstate(all="ignore"):
                    cmin, cmax = float(np.nanmin(cgrid)), float(np.nanmax(cgrid))
                contour_meta = {"name": ce.var_name, "units": ce.units, "min": cmin, "max": cmax}

        terrain_p = None
        for te, tds in terrain_candidates:
            vn = te.var_name.lower()
            tda = tds[te.var_name]
            tisel = {}
            if te.time_dim and te.time_dim in tda.dims:
                tisel[te.time_dim] = max(0, min(int(time_idx), tda.sizes[te.time_dim] - 1))
            for ed in te.extra_dims:
                dn = ed["dim"]
                tisel[dn] = max(0, min(int(dim_indices.get(dn, 0)), tda.sizes[dn] - 1))
            if tisel:
                tda = tda.isel(tisel)
            tlons_q = np.array([_normalize_lon_for_da(tda, te.lon_dim, x) for x in lons_line])
            tvals = np.asarray(tda.interp({te.lat_dim: lat_da, te.lon_dim: xr.DataArray(tlons_q, dims="pts")}).values, dtype=np.float64).ravel()
            if np.any(np.isfinite(tvals)):
                if vn in ("sp", "ps", "pres", "surface_air_pressure"):
                    tp_arr = tvals / 100.0 if float(np.nanmax(tvals)) > 2000.0 else tvals
                else:
                    elev = tvals / G if float(np.nanmax(tvals)) > 20000.0 else tvals
                    tp_arr = 1013.25 * np.power(np.clip(1.0 - 2.25577e-5 * np.maximum(elev, 0.0), 0.1, 1.0), 5.25588)
                terrain_p = [None if not np.isfinite(x) else round(float(x), 1) for x in tp_arr]
                break

    r_earth = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a_h = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    total_km = 2 * r_earth * math.asin(min(1.0, math.sqrt(a_h)))

    with np.errstate(all="ignore"):
        vmin = float(np.nanmin(grid))
        vmax = float(np.nanmax(grid))
    if not (np.isfinite(vmin) and np.isfinite(vmax)):
        vmin, vmax = 0.0, 1.0

    t_lbl = entry.times[min(int(time_idx), len(entry.times) - 1)] if entry.times else ""
    return {
        "var_name": entry.var_name,
        "label": entry.label,
        "units": entry.units,
        "time_label": t_lbl,
        "lat1": round(lat1, 3), "lon1": round(lon1, 3),
        "lat2": round(lat2, 3), "lon2": round(lon2, 3),
        "lats": [round(float(x), 3) for x in lats_line],
        "lons": [round(float(x), 3) for x in lons_line],
        "total_km": round(total_km, 1),
        "pressures": [round(float(p), 1) for p in p_sorted],
        "grid": [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in grid],
        "vmin": round(vmin, 4),
        "vmax": round(vmax, 4),
        "contour_grid": contour_grid,
        "contour_meta": contour_meta,
        "terrain_p": terrain_p,
    }


def extract_sounding(
    dataset_mgr: Any,
    lat: float,
    lon: float,
    time_idx: int = 0,
    dim_indices: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Auto-locate multi-level T, moisture (RH/q/Td), U, V, GH at (lat, lon) and compute Skew-T + Severe Indices."""
    with dataset_mgr._lock:
        if not dataset_mgr.variables:
            raise ValueError("No dataset loaded.")

        def _find_pl_var(candidates: tuple[str, ...]):
            for _, e in dataset_mgr.variables.items():
                if _find_pressure_dim(e) and e.var_name.lower() in candidates:
                    return e
            return None

        t_entry = _find_pl_var(("t", "tmp", "temperature", "ta", "airtemp", "temperature_on_pressure_levels"))
        if t_entry is None:
            raise ValueError("Skew-T requires a multi-level Temperature variable (e.g. 't' or 'TMP' on pressure levels).")

        rh_entry = _find_pl_var(("r", "rh", "hur", "relhum", "relativehumidity", "relative_humidity", "relative_humidity_on_pressure_levels"))
        q_entry = _find_pl_var(("q", "sh", "spfh", "hus", "specifichumidity", "specific_humidity", "specific_humidity_on_pressure_levels"))
        td_entry = _find_pl_var(("dpt", "td", "dewpoint", "dwpt", "dew_point_temperature"))
        u_entry = _find_pl_var(("u", "ugrd", "ua", "windu", "u_component_of_wind", "x_wind", "eastward_wind"))
        v_entry = _find_pl_var(("v", "vgrd", "va", "windv", "v_component_of_wind", "y_wind", "northward_wind"))
        gh_entry = _find_pl_var(("gh", "z", "hgt", "zg", "fi", "geopotentialheight", "geopotential_height", "geopotential_height_on_pressure_levels", "geopotential"))

        sfc_entry = None
        for _, se in dataset_mgr.variables.items():
            if _find_pressure_dim(se):
                continue
            if se.var_name.lower() in ("sp", "ps", "pres", "surface_air_pressure", "orog", "hgt", "z"):
                sfc_entry = se
                break

        entries_used = [e for e in (t_entry, rh_entry, q_entry, td_entry, u_entry, v_entry, gh_entry, sfc_entry) if e is not None]
        ds_map = {e.ds_index: dataset_mgr.datasets[e.ds_index] for e in entries_used}
        lock_map = {idx: _get_ds_lock(dataset_mgr, idx) for idx in sorted(ds_map)}

    dim_indices = dim_indices or {}

    def _sample_profile(e):
        if e is None:
            return None, None
        pd = _find_pressure_dim(e)
        da = ds_map[e.ds_index][e.var_name]
        isel = {}
        if e.time_dim and e.time_dim in da.dims:
            isel[e.time_dim] = max(0, min(int(time_idx), da.sizes[e.time_dim] - 1))
        for ed in e.extra_dims:
            dn = ed["dim"]
            if dn == pd:
                continue
            isel[dn] = max(0, min(int(dim_indices.get(dn, 0)), da.sizes[dn] - 1))
        if isel:
            da = da.isel(isel)
        qlon = _normalize_lon_for_da(da, e.lon_dim, lon)
        prof = da.sel({e.lat_dim: lat, e.lon_dim: qlon}, method="nearest")
        p_vals = np.asarray(prof.coords[pd].values, dtype=np.float64)
        if float(np.nanmax(p_vals)) > 2000.0:
            p_vals = p_vals / 100.0
        vals = np.asarray(prof.values, dtype=np.float64).ravel()
        order = np.argsort(p_vals)[::-1]
        return p_vals[order], vals[order]

    p_sfc_hpa: float | None = None
    ens_t_profiles = None

    with ExitStack() as stack:
        for idx in sorted(lock_map):
            stack.enter_context(lock_map[idx])

        p_hpa_raw, t_raw = _sample_profile(t_entry)
        if sfc_entry is not None:
            sda = ds_map[sfc_entry.ds_index][sfc_entry.var_name]
            sisel = {}
            if sfc_entry.time_dim and sfc_entry.time_dim in sda.dims:
                sisel[sfc_entry.time_dim] = max(0, min(int(time_idx), sda.sizes[sfc_entry.time_dim] - 1))
            for ed in sfc_entry.extra_dims:
                dn = ed["dim"]
                sisel[dn] = max(0, min(int(dim_indices.get(dn, 0)), sda.sizes[dn] - 1))
            if sisel:
                sda = sda.isel(sisel)
            sqlon = _normalize_lon_for_da(sda, sfc_entry.lon_dim, lon)
            sval = float(np.asarray(sda.sel({sfc_entry.lat_dim: lat, sfc_entry.lon_dim: sqlon}, method="nearest").values).ravel()[0])
            if np.isfinite(sval):
                vn = sfc_entry.var_name.lower()
                if vn in ("sp", "ps", "pres", "surface_air_pressure"):
                    p_sfc_hpa = sval / 100.0 if sval > 2000.0 else sval
                else:
                    elev = sval / G if sval > 20000.0 else sval
                    p_sfc_hpa = float(1013.25 * (max(0.1, min(1.0, 1.0 - 2.25577e-5 * max(elev, 0.0))) ** 5.25588))

        td_pair = _sample_profile(td_entry)
        rh_pair = _sample_profile(rh_entry)
        q_pair = _sample_profile(q_entry)
        gh_pair = _sample_profile(gh_entry)
        u_pair = _sample_profile(u_entry)
        v_pair = _sample_profile(v_entry)

        ens_dim = next((ed["dim"] for ed in t_entry.extra_dims if ed["dim"].lower() in ("number", "member", "ens")), None)
        e_vals_raw = None
        if ens_dim:
            pd_t = _find_pressure_dim(t_entry)
            tda_all = ds_map[t_entry.ds_index][t_entry.var_name]
            isel_e = {}
            if t_entry.time_dim and t_entry.time_dim in tda_all.dims:
                isel_e[t_entry.time_dim] = max(0, min(int(time_idx), tda_all.sizes[t_entry.time_dim] - 1))
            for ed in t_entry.extra_dims:
                dn = ed["dim"]
                if dn not in (pd_t, ens_dim):
                    isel_e[dn] = max(0, min(int(dim_indices.get(dn, 0)), tda_all.sizes[dn] - 1))
            if isel_e:
                tda_all = tda_all.isel(isel_e)
            qlon_e = _normalize_lon_for_da(tda_all, t_entry.lon_dim, lon)
            e_prof = tda_all.sel({t_entry.lat_dim: lat, t_entry.lon_dim: qlon_e}, method="nearest")
            p_raw_e = np.asarray(e_prof.coords[pd_t].values, dtype=np.float64)
            if float(np.nanmax(p_raw_e)) > 2000.0:
                p_raw_e = p_raw_e / 100.0
            ord_e = np.argsort(p_raw_e)[::-1]
            e_vals_raw = np.asarray(e_prof.transpose(ens_dim, pd_t).values[:, ord_e], dtype=np.float64)

    valid = np.isfinite(p_hpa_raw) & np.isfinite(t_raw) & (p_hpa_raw > 10.0)
    if p_sfc_hpa is not None:
        above_sfc = valid & (p_hpa_raw <= p_sfc_hpa + 5.0)
        if int(np.sum(above_sfc)) >= 3:
            valid = above_sfc
    p_hpa = p_hpa_raw[valid]
    t_c = t_raw[valid] - 273.15 if float(np.nanmean(t_raw[valid])) > 120.0 else t_raw[valid]
    if p_hpa.size < 3:
        raise ValueError("Sounding needs at least 3 valid pressure levels.")

    def _align_pair(pair: tuple[np.ndarray | None, np.ndarray | None]) -> np.ndarray | None:
        px, vx = pair
        if px is None or vx is None:
            return None
        ok = np.isfinite(px) & np.isfinite(vx)
        if int(np.sum(ok)) < 2:
            return None
        return np.interp(p_hpa, px[ok][::-1], vx[ok][::-1])

    td_c: np.ndarray | None = None
    if td_entry is not None:
        td_raw = _align_pair(td_pair)
        if td_raw is not None:
            td_c = td_raw - 273.15 if float(np.nanmean(td_raw)) > 120.0 else td_raw
    if td_c is None and rh_entry is not None:
        rh_raw = _align_pair(rh_pair)
        if rh_raw is not None:
            if float(np.nanmax(rh_raw)) <= 1.5:
                rh_raw = rh_raw * 100.0
            td_c = dewpoint_from_rh(t_c, rh_raw)
    if td_c is None and q_entry is not None:
        q_raw = _align_pair(q_pair)
        if q_raw is not None:
            td_c = dewpoint_from_q(p_hpa, q_raw)

    has_moisture = td_c is not None
    if td_c is not None:
        td_c = np.minimum(td_c, t_c)

    gh_raw = _align_pair(gh_pair)
    if gh_raw is not None:
        z_m = gh_raw / G if float(np.nanmax(gh_raw)) > 50_000.0 else gh_raw
    else:
        z_m = np.zeros_like(p_hpa)
        for i in range(1, len(p_hpa)):
            tm = 0.5 * (t_c[i - 1] + t_c[i]) + 273.15
            z_m[i] = z_m[i - 1] + (RD * tm / G) * math.log(p_hpa[i - 1] / p_hpa[i])

    u_ms = _align_pair(u_pair)
    v_ms = _align_pair(v_pair)

    thermo = compute_hodograph_and_severe(p_hpa, t_c, td_c, z_m, u_ms, v_ms)
    t_lbl = t_entry.times[min(int(time_idx), len(t_entry.times) - 1)] if t_entry.times else ""

    if e_vals_raw is not None:
        if float(np.nanmean(e_vals_raw)) > 120.0:
            e_vals_raw = e_vals_raw - 273.15
        ens_t_profiles = [
            [round(float(x), 2) for x in row[valid]]
            for row in e_vals_raw[:30]
        ]

    return {
        "lat": round(lat, 3),
        "lon": round(lon, 3),
        "time_label": t_lbl,
        "has_moisture": has_moisture,
        "has_wind": (u_ms is not None and v_ms is not None),
        "p_hpa": [round(float(x), 1) for x in p_hpa],
        "t_c": [round(float(x), 2) for x in t_c],
        "td_c": [round(float(x), 2) for x in td_c] if td_c is not None else None,
        "z_m": [round(float(x), 1) for x in z_m],
        "u_ms": [round(float(x), 2) for x in u_ms] if u_ms is not None else None,
        "v_ms": [round(float(x), 2) for x in v_ms] if v_ms is not None else None,
        "ens_t_profiles": ens_t_profiles,
        **thermo,
    }
