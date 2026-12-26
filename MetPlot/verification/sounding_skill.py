"""Vertical sounding alignment and forecast skill scoring against radiosondes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
from typing import Any

import numpy as np

STANDARD_LEVELS_HPA = [1000.0, 925.0, 850.0, 700.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0]
G = 9.80665
EPS = 0.62197


@dataclass
class SoundingProfile:
    """Vertical atmospheric profile ordered from high pressure (surface) to low pressure (top)."""

    source: str
    station_id: str
    station_name: str
    lat: float
    lon: float
    valid_time: str
    init_time: str | None
    p_hpa: list[float]
    t_c: list[float]
    td_c: list[float]
    z_m: list[float]
    u_ms: list[float] | None = None
    v_ms: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SoundingProfile:
        """Reconstruct a SoundingProfile from a serialized dictionary."""
        return cls(
            source=str(data.get("source", "")),
            station_id=str(data.get("station_id", "")),
            station_name=str(data.get("station_name", "")),
            lat=float(data.get("lat", 0.0)),
            lon=float(data.get("lon", 0.0)),
            valid_time=str(data.get("valid_time", "")),
            init_time=data.get("init_time"),
            p_hpa=[float(x) for x in data.get("p_hpa", [])],
            t_c=[float(x) for x in data.get("t_c", [])],
            td_c=[float(x) for x in data.get("td_c", [])],
            z_m=[float(x) for x in data.get("z_m", [])],
            u_ms=[float(x) for x in data["u_ms"]] if data.get("u_ms") is not None else None,
            v_ms=[float(x) for x in data["v_ms"]] if data.get("v_ms") is not None else None,
        )


def _parse_iso_dt(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a datetime, returning None on failure."""
    if not value:
        return None
    cleaned = value.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(cleaned)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M"):
            try:
                return datetime.strptime(value.strip(), fmt)
            except ValueError:
                continue
        return None


def _interp_in_logp(
    target_p: np.ndarray,
    src_p: np.ndarray,
    src_v: np.ndarray,
) -> np.ndarray:
    """Interpolate a vertical variable linearly in ln(P), returning NaN outside source bounds."""
    valid = np.isfinite(src_p) & np.isfinite(src_v) & (src_p > 0.0)
    if np.sum(valid) < 2:
        return np.full_like(target_p, np.nan, dtype=np.float64)
    p_ok = src_p[valid]
    v_ok = src_v[valid]
    order = np.argsort(p_ok)
    p_asc = p_ok[order]
    v_asc = v_ok[order]
    uniq_p, uniq_idx = np.unique(p_asc, return_index=True)
    if uniq_p.size < 2:
        return np.full_like(target_p, np.nan, dtype=np.float64)
    v_uniq = v_asc[uniq_idx]
    log_src = np.log(uniq_p)
    log_tgt = np.log(target_p)
    out = np.interp(log_tgt, log_src, v_uniq, left=np.nan, right=np.nan)
    return out


def _estimate_pwat_mm(p_hpa: np.ndarray, td_c: np.ndarray) -> float | None:
    """Estimate precipitable water (mm) by integrating specific humidity over pressure."""
    valid = np.isfinite(p_hpa) & np.isfinite(td_c) & (p_hpa > 50.0)
    if np.sum(valid) < 2:
        return None
    p = p_hpa[valid]
    td = td_c[valid]
    order = np.argsort(p)[::-1]
    p = p[order]
    td = td[order]
    e = 6.112 * np.exp((17.67 * td) / (td + 243.5))
    q = (EPS * e) / np.maximum(p - (1.0 - EPS) * e, 1.0)
    dp_pa = -np.diff(p) * 100.0
    q_mid = 0.5 * (q[:-1] + q[1:])
    pwat = float(np.sum(q_mid * dp_pa) / G)
    return round(max(pwat, 0.0), 1)


def _to_utc_naive(dt: datetime | None) -> datetime | None:
    """Normalize aware/naive datetimes to naive UTC for safe subtraction."""
    if dt is None:
        return None
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _bulk_shear_0_6km_ms(
    z_m: np.ndarray,
    u_ms: np.ndarray | None,
    v_ms: np.ndarray | None,
    p_hpa: np.ndarray | None = None,
) -> float | None:
    """Compute 0-6 km AGL bulk wind shear magnitude (m/s), filling missing heights in ln(P) when available."""
    if u_ms is None or v_ms is None:
        return None
    z_eff = np.asarray(z_m, dtype=np.float64).copy()
    if p_hpa is not None and np.any(~np.isfinite(z_eff)):
        filled = _interp_in_logp(np.asarray(p_hpa, dtype=np.float64), np.asarray(p_hpa, dtype=np.float64), z_eff)
        z_eff = np.where(np.isfinite(z_eff), z_eff, filled)
    valid = np.isfinite(z_eff) & np.isfinite(u_ms) & np.isfinite(v_ms)
    if np.sum(valid) < 2:
        return None
    z = z_eff[valid]
    u = u_ms[valid]
    v = v_ms[valid]
    order = np.argsort(z)
    z = z[order]
    u = u[order]
    v = v[order]
    z_agl = z - z[0]
    if z_agl[-1] < 4500.0:
        return None
    target_top = min(6000.0, float(z_agl[-1]))
    u_top = float(np.interp(target_top, z_agl, u))
    v_top = float(np.interp(target_top, z_agl, v))
    return round(math.hypot(u_top - float(u[0]), v_top - float(v[0])), 2)


def _pressure_weights(p_hpa: np.ndarray) -> np.ndarray:
    """Compute layer thickness weights (hPa) for mass-weighted vertical statistics."""
    n = p_hpa.size
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)
    edges = np.empty(n + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (p_hpa[:-1] + p_hpa[1:])
    edges[0] = p_hpa[0] + 0.5 * (p_hpa[0] - p_hpa[1])
    edges[-1] = max(10.0, p_hpa[-1] - 0.5 * (p_hpa[-2] - p_hpa[-1]))
    weights = np.abs(np.diff(edges))
    return np.maximum(weights, 1.0)


def _weighted_stats(
    diff: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float | None]:
    """Compute mass-weighted Bias, MAE, and RMSE for a residual array."""
    valid = np.isfinite(diff) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(valid):
        return {"bias": None, "mae": None, "rmse": None}
    d = diff[valid]
    w = weights[valid]
    w_sum = float(np.sum(w))
    bias = float(np.sum(w * d) / w_sum)
    mae = float(np.sum(w * np.abs(d)) / w_sum)
    rmse = math.sqrt(float(np.sum(w * d * d) / w_sum))
    return {
        "bias": round(bias, 3),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
    }


def align_profiles_logp(
    obs: SoundingProfile,
    fcst: SoundingProfile,
    target_levels_hpa: list[float] | None = None,
) -> dict[str, np.ndarray | None]:
    """Align observed and forecast soundings onto common pressure levels in ln(P)."""
    obs_p = np.asarray(obs.p_hpa, dtype=np.float64)
    fcst_p = np.asarray(fcst.p_hpa, dtype=np.float64)
    if obs_p.size < 2 or fcst_p.size < 2:
        raise ValueError("Both observed and forecast soundings require at least 2 pressure levels.")

    p_max = min(float(np.nanmax(obs_p)), float(np.nanmax(fcst_p)))
    p_min = max(float(np.nanmin(obs_p)), float(np.nanmin(fcst_p)), 100.0)
    if p_max <= p_min + 20.0:
        raise ValueError("Observed and forecast soundings do not overlap sufficiently in pressure.")

    if target_levels_hpa is None:
        base_levels = sorted(set(STANDARD_LEVELS_HPA) | {round(float(p), 1) for p in fcst_p}, reverse=True)
    else:
        base_levels = sorted(target_levels_hpa, reverse=True)

    levels = np.array([p for p in base_levels if p_min <= p <= p_max], dtype=np.float64)
    if levels.size < 2:
        levels = np.linspace(p_max, p_min, 8, dtype=np.float64)

    obs_t = _interp_in_logp(levels, obs_p, np.asarray(obs.t_c, dtype=np.float64))
    fcst_t = _interp_in_logp(levels, fcst_p, np.asarray(fcst.t_c, dtype=np.float64))
    obs_td = _interp_in_logp(levels, obs_p, np.asarray(obs.td_c, dtype=np.float64))
    fcst_td = _interp_in_logp(levels, fcst_p, np.asarray(fcst.td_c, dtype=np.float64))
    obs_z = _interp_in_logp(levels, obs_p, np.asarray(obs.z_m, dtype=np.float64))
    fcst_z = _interp_in_logp(levels, fcst_p, np.asarray(fcst.z_m, dtype=np.float64))

    has_wind = (
        obs.u_ms is not None
        and obs.v_ms is not None
        and fcst.u_ms is not None
        and fcst.v_ms is not None
    )
    if has_wind:
        obs_u = _interp_in_logp(levels, obs_p, np.asarray(obs.u_ms, dtype=np.float64))
        obs_v = _interp_in_logp(levels, obs_p, np.asarray(obs.v_ms, dtype=np.float64))
        fcst_u = _interp_in_logp(levels, fcst_p, np.asarray(fcst.u_ms, dtype=np.float64))
        fcst_v = _interp_in_logp(levels, fcst_p, np.asarray(fcst.v_ms, dtype=np.float64))
    else:
        obs_u = obs_v = fcst_u = fcst_v = None

    return {
        "p_hpa": levels,
        "obs_t": obs_t,
        "fcst_t": fcst_t,
        "obs_td": obs_td,
        "fcst_td": fcst_td,
        "obs_z": obs_z,
        "fcst_z": fcst_z,
        "obs_u": obs_u,
        "obs_v": obs_v,
        "fcst_u": fcst_u,
        "fcst_v": fcst_v,
    }


def _score_to_grade(score: float) -> str:
    """Convert a 0-100 composite skill score to a readable letter grade."""
    if score >= 92.0:
        return "A+"
    if score >= 85.0:
        return "A"
    if score >= 78.0:
        return "B+"
    if score >= 70.0:
        return "B"
    if score >= 60.0:
        return "C"
    if score >= 45.0:
        return "D"
    return "F"


def compute_sounding_skill(
    obs: SoundingProfile,
    fcst: SoundingProfile,
    persistence: SoundingProfile | None = None,
    target_levels_hpa: list[float] | None = None,
) -> dict[str, Any]:
    """Score a forecast sounding against an observed balloon sounding."""
    aligned = align_profiles_logp(obs, fcst, target_levels_hpa=target_levels_hpa)
    p = aligned["p_hpa"]
    assert p is not None
    weights = _pressure_weights(p)

    dt = aligned["fcst_t"] - aligned["obs_t"]
    dtd = aligned["fcst_td"] - aligned["obs_td"]
    dz = aligned["fcst_z"] - aligned["obs_z"]

    t_stats = _weighted_stats(dt, weights)
    td_stats = _weighted_stats(dtd, weights)
    z_stats = _weighted_stats(dz, weights)

    vec_err: np.ndarray | None = None
    dspd: np.ndarray | None = None
    wind_stats: dict[str, float | None] = {"rmsve_ms": None, "speed_bias_ms": None, "speed_mae_ms": None}
    if aligned["obs_u"] is not None and aligned["fcst_u"] is not None:
        du = aligned["fcst_u"] - aligned["obs_u"]
        dv = aligned["fcst_v"] - aligned["obs_v"]
        vec_err = np.hypot(du, dv)
        obs_spd = np.hypot(aligned["obs_u"], aligned["obs_v"])
        fcst_spd = np.hypot(aligned["fcst_u"], aligned["fcst_v"])
        dspd = fcst_spd - obs_spd
        valid_w = np.isfinite(vec_err) & np.isfinite(weights) & (weights > 0.0)
        if np.any(valid_w):
            w_sub = weights[valid_w]
            rmsve = math.sqrt(float(np.sum(w_sub * (vec_err[valid_w] ** 2)) / np.sum(w_sub)))
            spd_s = _weighted_stats(dspd, weights)
            wind_stats = {
                "rmsve_ms": round(rmsve, 3),
                "speed_bias_ms": spd_s["bias"],
                "speed_mae_ms": spd_s["mae"],
            }

    norm_terms: list[tuple[float, float]] = []
    if t_stats["rmse"] is not None:
        norm_terms.append((0.35, t_stats["rmse"] / 2.5))
    if td_stats["rmse"] is not None:
        norm_terms.append((0.25, td_stats["rmse"] / 4.0))
    if wind_stats["rmsve_ms"] is not None:
        norm_terms.append((0.25, wind_stats["rmsve_ms"] / 6.0))
    if z_stats["rmse"] is not None:
        norm_terms.append((0.15, z_stats["rmse"] / 30.0))

    if norm_terms:
        total_w = sum(w for w, _ in norm_terms)
        weighted_err = sum(w * val for w, val in norm_terms) / total_w
        composite_score = round(100.0 * math.exp(-0.55 * weighted_err), 1)
    else:
        composite_score = 0.0

    persistence_ss: float | None = None
    if persistence is not None:
        try:
            p_aligned = align_profiles_logp(obs, persistence, target_levels_hpa=p.tolist())
            p_dt = p_aligned["fcst_t"] - p_aligned["obs_t"]
            p_dtd = p_aligned["fcst_td"] - p_aligned["obs_td"]
            p_t_stats = _weighted_stats(p_dt, weights)
            p_td_stats = _weighted_stats(p_dtd, weights)
            if (
                t_stats["rmse"] is not None
                and p_t_stats["rmse"] is not None
                and p_t_stats["rmse"] > 0.05
            ):
                mse_f = (t_stats["rmse"] / 2.5) ** 2
                mse_p = (p_t_stats["rmse"] / 2.5) ** 2
                if td_stats["rmse"] is not None and p_td_stats["rmse"] is not None:
                    mse_f += 0.5 * ((td_stats["rmse"] / 4.0) ** 2)
                    mse_p += 0.5 * ((p_td_stats["rmse"] / 4.0) ** 2)
                persistence_ss = round(1.0 - (mse_f / max(mse_p, 1e-6)), 3)
        except ValueError:
            persistence_ss = None

    obs_valid_dt = _to_utc_naive(_parse_iso_dt(obs.valid_time))
    fcst_valid_dt = _to_utc_naive(_parse_iso_dt(fcst.valid_time))
    valid_dt = fcst_valid_dt or obs_valid_dt
    init_dt = _to_utc_naive(_parse_iso_dt(fcst.init_time))
    lead_hours: float | None = None
    if valid_dt is not None and init_dt is not None:
        lead_hours = round((valid_dt - init_dt).total_seconds() / 3600.0, 1)

    time_mismatch_hours: float | None = None
    if obs_valid_dt is not None and fcst_valid_dt is not None:
        time_mismatch_hours = round((fcst_valid_dt - obs_valid_dt).total_seconds() / 3600.0, 2)

    is_analysis = lead_hours is not None and abs(lead_hours) < 1.0
    warnings: list[str] = []
    if time_mismatch_hours is not None and abs(time_mismatch_hours) > 1.5:
        warnings.append(
            f"Valid-time mismatch of {time_mismatch_hours:+.1f}h "
            f"(Model valid {fcst.valid_time} vs. Balloon {obs.valid_time})."
        )
    if is_analysis:
        warnings.append(
            "0h Analysis detected: global NWP models assimilate this balloon into initial conditions, "
            "so this measures analysis fit rather than independent forecast skill."
        )
    elif lead_hours is not None and lead_hours < 0:
        warnings.append("Forecast init time is after the balloon observation time.")
    lead_warning: str | None = " ".join(warnings) if warnings else None

    obs_pwat = _estimate_pwat_mm(np.asarray(obs.p_hpa, dtype=np.float64), np.asarray(obs.td_c, dtype=np.float64))
    fcst_pwat = _estimate_pwat_mm(np.asarray(fcst.p_hpa, dtype=np.float64), np.asarray(fcst.td_c, dtype=np.float64))
    obs_shear = _bulk_shear_0_6km_ms(
        np.asarray(obs.z_m, dtype=np.float64),
        np.asarray(obs.u_ms, dtype=np.float64) if obs.u_ms is not None else None,
        np.asarray(obs.v_ms, dtype=np.float64) if obs.v_ms is not None else None,
        p_hpa=np.asarray(obs.p_hpa, dtype=np.float64),
    )
    fcst_shear = _bulk_shear_0_6km_ms(
        np.asarray(fcst.z_m, dtype=np.float64),
        np.asarray(fcst.u_ms, dtype=np.float64) if fcst.u_ms is not None else None,
        np.asarray(fcst.v_ms, dtype=np.float64) if fcst.v_ms is not None else None,
        p_hpa=np.asarray(fcst.p_hpa, dtype=np.float64),
    )

    def _safe_round(val: float | None, digits: int = 2) -> float | None:
        if val is None or not np.isfinite(val):
            return None
        return round(float(val), digits)

    levels_table: list[dict[str, Any]] = []
    for i in range(p.size):
        row = {
            "p_hpa": round(float(p[i]), 1),
            "obs_t": _safe_round(aligned["obs_t"][i], 2),
            "fcst_t": _safe_round(aligned["fcst_t"][i], 2),
            "dt_c": _safe_round(dt[i], 2),
            "obs_td": _safe_round(aligned["obs_td"][i], 2),
            "fcst_td": _safe_round(aligned["fcst_td"][i], 2),
            "dtd_c": _safe_round(dtd[i], 2),
            "obs_z": _safe_round(aligned["obs_z"][i], 1),
            "fcst_z": _safe_round(aligned["fcst_z"][i], 1),
            "dz_m": _safe_round(dz[i], 1),
            "vec_err_ms": _safe_round(vec_err[i], 2) if vec_err is not None else None,
            "dspd_ms": _safe_round(dspd[i], 2) if dspd is not None else None,
        }
        levels_table.append(row)

    return {
        "composite_score": composite_score,
        "grade": _score_to_grade(composite_score),
        "lead_hours": lead_hours,
        "time_mismatch_hours": time_mismatch_hours,
        "is_analysis": is_analysis,
        "lead_warning": lead_warning,
        "persistence_skill_score": persistence_ss,
        "n_levels": int(p.size),
        "temperature": t_stats,
        "dewpoint": td_stats,
        "height": z_stats,
        "wind": wind_stats,
        "derived": {
            "obs_pwat_mm": obs_pwat,
            "fcst_pwat_mm": fcst_pwat,
            "dpwat_mm": round(fcst_pwat - obs_pwat, 1) if (obs_pwat is not None and fcst_pwat is not None) else None,
            "obs_shear_0_6km_ms": obs_shear,
            "fcst_shear_0_6km_ms": fcst_shear,
            "dshear_0_6km_ms": round(fcst_shear - obs_shear, 2) if (obs_shear is not None and fcst_shear is not None) else None,
        },
        "levels": levels_table,
    }
