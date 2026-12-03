"""Pure-NumPy meteorological analysis backend for MetPlot:
- Point Meteograms & Ensemble Spaghetti / Plumes
- Great-Circle Vertical Cross-Sections (Distance vs. Pressure)
- Sounding Extraction, Parcel Ascent (CAPE/CIN/LCL/LFC/EL), Hodograph Kinematics,
  and Severe Weather Composite Indices (STP, SHIP, SCP, EHI).
"""

from __future__ import annotations

import math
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
    # Dense integration grid from p_start down to top of sounding
    p_top = max(float(np.min(p_hpa)), 100.0)
    if p_start <= p_top + 10.0:
        return {
            "cape": 0.0, "cin": 0.0, "lcl_hpa": p_start, "lfc_hpa": None, "el_hpa": None,
            "parcel_p": p_hpa.tolist(), "parcel_t": t_env_c.tolist(),
        }

    p_dense = np.linspace(p_start, p_top, 180)
    # np.interp requires ascending x, so invert p_hpa (which is descending)
    t_env_d = np.interp(p_dense, p_hpa[::-1], t_env_c[::-1])
    td_env_d = np.interp(p_dense, p_hpa[::-1], td_env_c[::-1])
    t_par_d = lift_parcel_profile(p_dense, p_start, t_start_c, td_start_c)

    p_lcl, t_lcl_c = lcl_pressure_temp(p_start, t_start_c, td_start_c)

    # Virtual temperature correction
    r_env = mixing_ratio_gkg(p_dense, td_env_d) * 1e-3
    r_par_s = mixing_ratio_gkg(p_dense, np.minimum(t_par_d, td_start_c)) * 1e-3
    r_par_0 = float(mixing_ratio_gkg(p_start, td_start_c)) * 1e-3
    r_par = np.where(p_dense >= p_lcl, r_par_0, r_par_s)

    tv_env = (t_env_d + 273.15) * (1.0 + 0.61 * r_env)
    tv_par = (t_par_d + 273.15) * (1.0 + 0.61 * r_par)
    buoy = tv_par - tv_env  # K

    # Integrate Rd * (Tv_par - Tv_env) * d(ln p)
    dlnp = np.abs(np.diff(np.log(p_dense)))
    buoy_mid = 0.5 * (buoy[:-1] + buoy[1:])
    p_mid = 0.5 * (p_dense[:-1] + p_dense[1:])

    pos_mask = buoy_mid > 0.0
    lfc_hpa = None
    el_hpa = None
    if np.any(pos_mask):
        pos_idx = np.where(pos_mask)[0]
        # Highest-pressure (lowest altitude) positive buoyancy near/above LCL
        above_lcl = [idx for idx in pos_idx if p_mid[idx] <= p_lcl + 25.0]
        if above_lcl:
            first_pos = above_lcl[0]
            last_pos = above_lcl[-1]
            lfc_hpa = float(p_mid[first_pos])
            el_hpa = float(p_mid[last_pos])
            cape = float(np.sum(RD * buoy_mid[first_pos : last_pos + 1][buoy_mid[first_pos : last_pos + 1] > 0] * dlnp[first_pos : last_pos + 1][buoy_mid[first_pos : last_pos + 1] > 0]))
            cin_slice = buoy_mid[:first_pos]
            cin_dlnp = dlnp[:first_pos]
            neg = cin_slice < 0.0
            cin = float(np.sum(RD * cin_slice[neg] * cin_dlnp[neg])) if np.any(neg) else 0.0
        else:
            cape, cin = 0.0, 0.0
    else:
        cape, cin = 0.0, 0.0

    # Downsample parcel curve to ~45 points for clean frontend drawing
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
    td_c: np.ndarray,
    z_m: np.ndarray,
    u_ms: np.ndarray | None,
    v_ms: np.ndarray | None,
) -> dict[str, Any]:
    """Compute SBCAPE, MUCAPE, MLCAPE, LCL AGL, 700-500 LR, Shear, SRH, Bunkers RM, STP, SHIP, SCP, EHI."""
    z_agl = z_m - z_m[0]

    # 1. Surface-Based (SB) parcel
    sb = compute_cape_cin(p_hpa, t_c, td_c, float(p_hpa[0]), float(t_c[0]), float(td_c[0]))

    # 2. Most-Unstable (MU) parcel (highest theta-e in lowest 300 hPa)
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

    # 3. Mixed-Layer (ML) parcel (mean in lowest 100 hPa)
    ml_mask = p_hpa >= (p_hpa[0] - 100.0)
    if np.sum(ml_mask) >= 2:
        ml_t = float(np.mean(t_c[ml_mask]))
        ml_td = float(np.mean(td_c[ml_mask]))
        ml = compute_cape_cin(p_hpa, t_c, td_c, float(p_hpa[0]), ml_t, ml_td)
    else:
        ml = sb

    # LCL height AGL (meters)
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

    # Composite Severe Indices (SPC standard formulas)
    stp = None
    if shear_06_ms is not None and srh_01 is not None:
        # STP (fixed-layer): (MLCAPE/1500) * ((2000-MLLCL)/1000) * (SRH01/150) * (Shear06/20)
        lcl_term = 0.0 if ml_lcl_m > 2000.0 else (1.0 if ml_lcl_m < 1000.0 else (2000.0 - ml_lcl_m) / 1000.0)
        shr_term = 0.0 if shear_06_ms < 12.5 else min(1.5, shear_06_ms / 20.0)
        srh_term = max(0.0, srh_01) / 150.0
        cin_term = 0.0 if ml["cin"] < -200.0 else (1.0 if ml["cin"] > -50.0 else (200.0 + ml["cin"]) / 150.0)
        stp = round((ml["cape"] / 1500.0) * lcl_term * srh_term * shr_term * cin_term, 2)

    ship = None
    if shear_06_ms is not None and lr_700_500 is not None and t500 is not None:
        # SHIP (SPC): (MUCAPE * MR_mu * LR_700_500 * (-T500) * Shear06) / 42_000_000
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
    if shear_06_ms is not None and srh_03 is not None:
        shr_term = 0.0 if shear_06_ms < 10.0 else min(1.0, shear_06_ms / 20.0)
        scp = round((best_mu["cape"] / 1000.0) * (max(0.0, srh_03) / 50.0) * shr_term, 2)

    ehi_01 = round((sb["cape"] * srh_01) / 160_000.0, 2) if srh_01 is not None else None
    ehi_03 = round((sb["cape"] * srh_03) / 160_000.0, 2) if srh_03 is not None else None

    MS_TO_KT = 1.943844
    return {
        "sb": sb,
        "mu": best_mu,
        "ml": ml,
        "indices": {
            "SBCAPE": sb["cape"],
            "MUCAPE": best_mu["cape"],
            "MLCAPE": ml["cape"],
            "SBCIN": sb["cin"],
            "MLCIN": ml["cin"],
            "SBLCL_m": round(sb_lcl_m),
            "MLLCL_m": round(ml_lcl_m),
            "LFC_hPa": sb["lfc_hpa"],
            "EL_hPa": sb["el_hpa"],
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
    lons = np.asarray(da.coords[lon_dim].values, dtype=np.float64)
    if lons.size > 0 and float(np.nanmax(lons)) > 180.0 and lon < 0.0:
        return lon + 360.0
    return lon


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
        da = ds[entry.var_name]

        qlon = _normalize_lon_for_da(da, entry.lon_dim, lon)
        # Select nearest grid point
        pt = da.sel({entry.lat_dim: lat, entry.lon_dim: qlon}, method="nearest")
        actual_lat = float(pt.coords[entry.lat_dim].values)
        actual_lon = float(pt.coords[entry.lon_dim].values)
        if actual_lon > 180.0:
            actual_lon -= 360.0

        # Detect ensemble dimension if present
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
        else:
            vals = np.asarray(pt.values, dtype=np.float64).ravel() * scale + offset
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

        ds = dataset_mgr.datasets[entry.ds_index]
        da = ds[entry.var_name]
        dim_indices = dim_indices or {}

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

        da3 = _slice_3d(entry, da, p_dim)
        # Ensure pressure descending (1000 -> 100 hPa)
        p_vals = np.asarray(da3.coords[p_dim].values, dtype=np.float64)
        # Convert Pa -> hPa if needed
        if float(np.nanmax(p_vals)) > 2000.0:
            p_vals = p_vals / 100.0
        p_order = np.argsort(p_vals)[::-1]
        p_sorted = p_vals[p_order]
        da3 = da3.isel({p_dim: p_order})

        # Great-circle-like linear sampling in lat/lon + haversine distance
        lats_line = np.linspace(lat1, lat2, n_pts)
        lons_line = np.linspace(lon1, lon2, n_pts)
        lons_q = np.array([_normalize_lon_for_da(da3, entry.lon_dim, x) for x in lons_line])

        lat_da = xr.DataArray(lats_line, dims="pts")
        lon_da = xr.DataArray(lons_q, dims="pts")
        sec = da3.interp({entry.lat_dim: lat_da, entry.lon_dim: lon_da})
        grid = np.asarray(sec.transpose(p_dim, "pts").values, dtype=np.float64)

        # Haversine distance along section (km)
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

        # Optional contour overlay variable
        contour_grid = None
        contour_meta = None
        if contour_var_key and contour_var_key in dataset_mgr.variables:
            ce = dataset_mgr.variables[contour_var_key]
            cp_dim = _find_pressure_dim(ce)
            if cp_dim:
                cda3 = _slice_3d(ce, dataset_mgr.datasets[ce.ds_index][ce.var_name], cp_dim)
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

        # Optional surface terrain silhouette (from 'sp' surface pressure or 'orog' elevation)
        terrain_p = None
        for _, te in dataset_mgr.variables.items():
            if _find_pressure_dim(te):
                continue
            vn = te.var_name.lower()
            if vn in ("sp", "ps", "pres", "orog", "hgt", "z"):
                tda = dataset_mgr.datasets[te.ds_index][te.var_name]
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
                    if vn in ("sp", "ps", "pres"):
                        tp_arr = tvals / 100.0 if float(np.nanmax(tvals)) > 2000.0 else tvals
                    else:
                        # Elevation (m) -> approx surface pressure (hPa)
                        elev = tvals / G if float(np.nanmax(tvals)) > 20000.0 else tvals
                        tp_arr = 1013.25 * np.power(np.clip(1.0 - 2.25577e-5 * np.maximum(elev, 0.0), 0.1, 1.0), 5.25588)
                    terrain_p = [None if not np.isfinite(x) else round(float(x), 1) for x in tp_arr]
                    break

        t_lbl = entry.times[min(int(time_idx), len(entry.times) - 1)] if entry.times else ""
        return {
            "var_name": entry.var_name,
            "label": entry.label,
            "units": entry.units,
            "time_label": t_lbl,
            "lat1": round(lat1, 3), "lon1": round(lon1, 3),
            "lat2": round(lat2, 3), "lon2": round(lon2, 3),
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

        dim_indices = dim_indices or {}

        def _find_pl_var(candidates: tuple[str, ...]):
            for key, e in dataset_mgr.variables.items():
                if _find_pressure_dim(e) and e.var_name.lower() in candidates:
                    return e
            return None

        t_entry = _find_pl_var(("t", "tmp", "temperature", "ta"))
        if t_entry is None:
            raise ValueError("Skew-T requires a multi-level Temperature variable (e.g. 't' or 'TMP' on pressure levels).")

        rh_entry = _find_pl_var(("r", "rh", "hur", "relhum"))
        q_entry = _find_pl_var(("q", "sh", "spfh", "hus"))
        td_entry = _find_pl_var(("dpt", "td", "dewpoint"))
        u_entry = _find_pl_var(("u", "ugrd", "ua"))
        v_entry = _find_pl_var(("v", "vgrd", "va"))
        gh_entry = _find_pl_var(("gh", "z", "hgt", "zg", "fi"))

        def _sample_profile(e):
            if e is None:
                return None, None
            pd = _find_pressure_dim(e)
            da = dataset_mgr.datasets[e.ds_index][e.var_name]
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

        p_hpa, t_raw = _sample_profile(t_entry)
        valid = np.isfinite(p_hpa) & np.isfinite(t_raw) & (p_hpa > 10.0)
        p_hpa = p_hpa[valid]
        t_c = t_raw[valid] - 273.15 if float(np.nanmean(t_raw[valid])) > 120.0 else t_raw[valid]
        if p_hpa.size < 3:
            raise ValueError("Sounding needs at least 3 valid pressure levels.")

        def _align(entry_opt):
            if entry_opt is None:
                return None
            px, vx = _sample_profile(entry_opt)
            if px is None:
                return None
            ok = np.isfinite(px) & np.isfinite(vx)
            if np.sum(ok) < 2:
                return None
            return np.interp(p_hpa, px[ok][::-1], vx[ok][::-1])

        # Moisture -> Td (°C)
        td_c = None
        if td_entry is not None:
            td_raw = _align(td_entry)
            if td_raw is not None:
                td_c = td_raw - 273.15 if float(np.nanmean(td_raw)) > 120.0 else td_raw
        if td_c is None and rh_entry is not None:
            rh_raw = _align(rh_entry)
            if rh_raw is not None:
                if float(np.nanmax(rh_raw)) <= 1.5:
                    rh_raw = rh_raw * 100.0
                td_c = dewpoint_from_rh(t_c, rh_raw)
        if td_c is None and q_entry is not None:
            q_raw = _align(q_entry)
            if q_raw is not None:
                td_c = dewpoint_from_q(p_hpa, q_raw)
        if td_c is None:
            # Fallback if no moisture variable in file: assume 50% RH so Skew-T still renders T + wind
            td_c = dewpoint_from_rh(t_c, np.full_like(t_c, 50.0))

        td_c = np.minimum(td_c, t_c)

        # Heights (meters) from GH or hypsometric approximation
        gh_raw = _align(gh_entry)
        if gh_raw is not None:
            # Geopotential (m2/s2) -> geopotential height (m) if values are > 50,000
            z_m = gh_raw / G if float(np.nanmax(gh_raw)) > 50_000.0 else gh_raw
        else:
            # Standard atmosphere / hypsometric estimate
            z_m = np.zeros_like(p_hpa)
            for i in range(1, len(p_hpa)):
                tm = 0.5 * (t_c[i - 1] + t_c[i]) + 273.15
                z_m[i] = z_m[i - 1] + (RD * tm / G) * math.log(p_hpa[i - 1] / p_hpa[i])

        u_ms = _align(u_entry)
        v_ms = _align(v_entry)

        thermo = compute_hodograph_and_severe(p_hpa, t_c, td_c, z_m, u_ms, v_ms)
        t_lbl = t_entry.times[min(int(time_idx), len(t_entry.times) - 1)] if t_entry.times else ""

        # Optional ensemble temperature spread profiles behind the selected member
        ens_t_profiles = None
        ens_dim = next((ed["dim"] for ed in t_entry.extra_dims if ed["dim"].lower() in ("number", "member", "ens")), None)
        if ens_dim:
            pd_t = _find_pressure_dim(t_entry)
            tda_all = dataset_mgr.datasets[t_entry.ds_index][t_entry.var_name]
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
            e_vals = np.asarray(e_prof.transpose(ens_dim, pd_t).values[:, ord_e], dtype=np.float64)
            if float(np.nanmean(e_vals)) > 120.0:
                e_vals = e_vals - 273.15
            ens_t_profiles = [
                [round(float(x), 2) for x in row[valid]]
                for row in e_vals[:30]
            ]

        return {
            "lat": round(lat, 3),
            "lon": round(lon, 3),
            "time_label": t_lbl,
            "has_moisture": (td_entry is not None or rh_entry is not None or q_entry is not None),
            "has_wind": (u_ms is not None and v_ms is not None),
            "p_hpa": [round(float(x), 1) for x in p_hpa],
            "t_c": [round(float(x), 2) for x in t_c],
            "td_c": [round(float(x), 2) for x in td_c],
            "z_m": [round(float(x), 1) for x in z_m],
            "u_ms": [round(float(x), 2) for x in u_ms] if u_ms is not None else None,
            "v_ms": [round(float(x), 2) for x in v_ms] if v_ms is not None else None,
            "ens_t_profiles": ens_t_profiles,
            **thermo,
        }
