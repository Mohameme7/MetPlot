"""Radiosonde Forecast Skill Verification Demo Page (/verify)."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import uuid

from nicegui import run as run_nc, ui
import numpy as np

from components.navbar import global_navbar
from meteo_analysis import extract_sounding
from MetPlot.verification import (
    DEMO_SCENARIOS,
    WMO_STATIONS,
    SoundingProfile,
    compute_sounding_skill,
    fetch_wyoming_sounding,
    make_demo_scenario,
)
from plotting_backend import DatasetManager
from state import dataset_mgr, file_select_open, file_select_save

MODEL_PALETTE = [
    ("#fb923c", "#38bdf8"),
    ("#e879f9", "#a3e635"),
    ("#facc15", "#2dd4bf"),
    ("#f43f5e", "#818cf8"),
    ("#fb7185", "#67e8f9"),
]

SKILL_GUIDE_ROWS = [
    {
        "metric": "Composite Skill Score (0–100)",
        "measures": "Weighted combination of Temp, Dewpoint, Vector Wind, and Height RMSEs.",
        "excellent": "80–90+ (A/A+) — ~80–85 is the realistic ceiling for 0.25° global models",
        "good": "70–79 (B/B+) — strong operational +12h to +48h forecast",
        "poor": "< 60 (D/F) — major airmass, timing, or inversion miss",
    },
    {
        "metric": "Temperature RMSE (°C)",
        "measures": "Mass-weighted root-mean-square error of column temperature (always ≥ 0).",
        "excellent": "< 1.0 °C",
        "good": "1.0 – 1.5 °C",
        "poor": "> 2.5 °C",
    },
    {
        "metric": "Temperature Bias (°C)",
        "measures": "Mean (Forecast − Balloon); shows systematic warm (+) or cold (−) error.",
        "excellent": "Within ±0.3 °C",
        "good": "±0.3 – ±0.8 °C",
        "poor": "> ±1.5 °C",
    },
    {
        "metric": "Dewpoint RMSE (°C)",
        "measures": "Moisture profile error; sensitive to sharp inversions & dry upper levels.",
        "excellent": "< 3.0 °C",
        "good": "3.0 – 5.0 °C",
        "poor": "> 7.0 °C (check if caused by a single-level inversion cliff)",
    },
    {
        "metric": "Vector Wind RMSE (RMSVE, m/s)",
        "measures": "Combined wind speed + direction error: √mean(Δu² + Δv²).",
        "excellent": "< 2.5 m/s",
        "good": "2.5 – 4.5 m/s",
        "poor": "> 6.5 m/s",
    },
    {
        "metric": "Geopotential Height RMSE (m)",
        "measures": "Synoptic pressure-surface / trough-ridge depth accuracy.",
        "excellent": "< 12 m",
        "good": "12 – 25 m",
        "poor": "> 40 m",
    },
    {
        "metric": "ΔPWAT (mm) & Δ0–6 km Shear (m/s)",
        "measures": "Total column water vapor error and deep-layer convective wind shear error.",
        "excellent": "|ΔPWAT| < 2 mm, |ΔShear| < 2 m/s",
        "good": "|ΔPWAT| 2–5 mm, |ΔShear| 2–4 m/s",
        "poor": "|ΔPWAT| > 8 mm or |ΔShear| > 6 m/s",
    },
    {
        "metric": "Persistence Skill Score (SS)",
        "measures": "1 − (MSE_model / MSE_persistence); compares model against yesterday's balloon.",
        "excellent": "> 0.70 (strongly beats persistence)",
        "good": "0.30 – 0.70 (useful skill)",
        "poor": "≤ 0.0 (no better than assuming weather didn't change)",
    },
    {
        "metric": "Lead Time (0h vs +12h..+72h)",
        "measures": "Hours between model init time and balloon valid time.",
        "excellent": "+12h to +72h: true independent forecast skill",
        "good": "+6h: shortest independent lead time",
        "poor": "0h Analysis: balloon was assimilated (measures analysis fit, not skill)",
    },
]


def _grade_color(grade: str) -> str:
    """Return a hex accent color matching the verification letter grade."""
    if grade in ("A+", "A"):
        return "#22c55e"
    if grade in ("B+", "B"):
        return "#38bdf8"
    if grade == "C":
        return "#f59e0b"
    return "#ef4444"


def _fmt_num(val: float | None, unit: str = "", signed: bool = False, digits: int = 2) -> str:
    """Format an optional metric value cleanly for KPI cards and tables."""
    if val is None:
        return "—"
    sign = "+" if signed and val > 0 else ""
    return f"{sign}{val:.{digits}f}{unit}"


def _extract_times_from_dm(dm: DatasetManager, time_idx: int) -> tuple[str | None, str | None]:
    """Read init_time and valid_time ISO strings from the first DatasetManager dataset."""
    for ds in dm.datasets:
        init_iso = None
        valid_iso = None
        if "time" in ds.coords:
            t_arr = ds.coords["time"].values
            if np.ndim(t_arr) == 0:
                init_iso = str(t_arr)[:19] + "Z"
            elif len(t_arr) > 0:
                idx = max(0, min(int(time_idx), len(t_arr) - 1))
                init_iso = str(t_arr[idx])[:19] + "Z"
        if "valid_time" in ds.coords:
            vt_arr = ds.coords["valid_time"].values
            if np.ndim(vt_arr) == 0:
                valid_iso = str(vt_arr)[:19] + "Z"
            elif len(vt_arr) > 0:
                idx = max(0, min(int(time_idx), len(vt_arr) - 1))
                valid_iso = str(vt_arr[idx])[:19] + "Z"
        if init_iso or valid_iso:
            return init_iso, valid_iso
    return None, None


def _build_perturbed_forecast(obs: SoundingProfile, lead_hours: int) -> SoundingProfile:
    """Create a synthetic forecast from a live balloon to test scoring without a GRIB file."""
    scale = 0.08 if lead_hours == 0 else min(1.8, 0.35 + 0.025 * lead_hours)
    rng = np.random.default_rng(seed=int(abs(hash((obs.station_id, obs.valid_time, lead_hours))) % (2**31)))
    n = len(obs.p_hpa)
    dt = rng.normal(0.25 * scale, 0.9 * scale, size=n)
    dtd = rng.normal(-0.5 * scale, 1.5 * scale, size=n)
    dz = np.linspace(2.0, 18.0, n) * scale + rng.normal(0.0, 4.0 * scale, size=n)

    t_fcst = [round(float(t + e), 2) for t, e in zip(obs.t_c, dt)]
    td_fcst = [round(float(min(td + e, tf)), 2) for td, e, tf in zip(obs.td_c, dtd, t_fcst)]
    z_fcst = [round(float(z + e), 1) for z, e in zip(obs.z_m, dz)]

    u_fcst = None
    v_fcst = None
    if obs.u_ms is not None and obs.v_ms is not None:
        du = rng.normal(0.4 * scale, 2.0 * scale, size=n)
        dv = rng.normal(-0.4 * scale, 2.0 * scale, size=n)
        u_fcst = [round(float(u + e), 2) if np.isfinite(u) else float("nan") for u, e in zip(obs.u_ms, du)]
        v_fcst = [round(float(v + e), 2) if np.isfinite(v) else float("nan") for v, e in zip(obs.v_ms, dv)]

    try:
        vdt = datetime.fromisoformat(obs.valid_time.replace("Z", "+00:00"))
        init_iso = (vdt - timedelta(hours=lead_hours)).strftime("%Y-%m-%dT%H:00Z")
    except ValueError:
        init_iso = None

    label = "Simulated 0h Analysis" if lead_hours == 0 else f"Simulated Model (+{lead_hours}h)"
    return SoundingProfile(
        source=label,
        station_id=obs.station_id,
        station_name=obs.station_name,
        lat=obs.lat,
        lon=obs.lon,
        valid_time=obs.valid_time,
        init_time=init_iso,
        p_hpa=list(obs.p_hpa),
        t_c=t_fcst,
        td_c=td_fcst,
        z_m=z_fcst,
        u_ms=u_fcst,
        v_ms=v_fcst,
    )


def _extract_sounding_from_dm(
    dm: DatasetManager,
    source_label: str,
    obs: SoundingProfile,
    time_idx: int,
    fallback_init_iso: str | None = None,
) -> SoundingProfile:
    """Sample a DatasetManager at the observed balloon's coordinates and auto-read GRIB/NC times."""
    raw = extract_sounding(dm, float(obs.lat), float(obs.lon), time_idx=time_idx)
    init_iso, valid_iso = _extract_times_from_dm(dm, time_idx)
    raw_td = raw.get("td_c")
    td_vals = [float(x) for x in raw_td] if raw_td is not None else [float("nan")] * len(raw["p_hpa"])
    return SoundingProfile(
        source=source_label,
        station_id=obs.station_id,
        station_name=obs.station_name,
        lat=obs.lat,
        lon=obs.lon,
        valid_time=valid_iso or str(raw.get("time_label") or obs.valid_time),
        init_time=init_iso or fallback_init_iso,
        p_hpa=[float(x) for x in raw["p_hpa"]],
        t_c=[float(x) for x in raw["t_c"]],
        td_c=td_vals,
        z_m=[float(x) for x in raw["z_m"]],
        u_ms=[float(x) for x in raw["u_ms"]] if raw.get("u_ms") is not None else None,
        v_ms=[float(x) for x in raw["v_ms"]] if raw.get("v_ms") is not None else None,
    )


def _sanitize_json_numbers(obj: Any) -> Any:
    """Replace NaN/Inf floats with None recursively so json.dumps emits strict valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


def _load_and_extract_model_file(
    file_path: str,
    label: str,
    obs: SoundingProfile,
    time_idx: int,
) -> SoundingProfile:
    """Load an independent GRIB/NetCDF file into a local DatasetManager and extract its sounding."""
    local_dm = DatasetManager(enable_disk_cache=False, register_atexit=False)
    try:
        local_dm.load_file(file_path)
        return _extract_sounding_from_dm(local_dm, label, obs, time_idx=time_idx)
    finally:
        local_dm.close()


def _render_canvases_js(
    skewt_id: str,
    err_id: str,
    obs: SoundingProfile,
    entries: list[dict[str, Any]],
) -> str:
    """Build JavaScript to render single- or multi-model Skew-T Log-P and Vertical Error Profile."""
    models_payload = []
    for idx, item in enumerate(entries):
        t_col, td_col = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
        models_payload.append(
            {
                "label": item["fcst"].source,
                "fcst": item["fcst"].to_dict(),
                "levels": item["result"]["levels"],
                "t_color": t_col,
                "td_color": td_col,
            }
        )
    payload = json.dumps(_sanitize_json_numbers({"obs": obs.to_dict(), "models": models_payload}))
    return f"""
    (() => {{
      const data = {payload};
      const models = data.models || [];
      const isMulti = models.length > 1;

      const interpAtP = (pArr, vArr, targetP) => {{
        if (!pArr || !vArr || pArr.length === 0) return null;
        let best = null, bestDiff = 1e9;
        for (let i = 0; i < pArr.length; i++) {{
          const p = pArr[i], v = vArr[i];
          if (!Number.isFinite(p) || !Number.isFinite(v)) continue;
          const d = Math.abs(p - targetP);
          if (d < bestDiff) {{ bestDiff = d; best = v; }}
          if (i + 1 < pArr.length) {{
            const p2 = pArr[i + 1], v2 = vArr[i + 1];
            if (Number.isFinite(p2) && Number.isFinite(v2) && ((p >= targetP && p2 <= targetP) || (p <= targetP && p2 >= targetP)) && p !== p2) {{
              const f = (Math.log(targetP) - Math.log(p)) / (Math.log(p2) - Math.log(p));
              return v + f * (v2 - v);
            }}
          }}
        }}
        return bestDiff <= 45 ? best : null;
      }};

      const nearestLevelRow = (lvls, targetP) => {{
        if (!lvls || lvls.length === 0) return null;
        let best = null, bestDiff = 1e9;
        for (const r of lvls) {{
          const d = Math.abs(r.p_hpa - targetP);
          if (d < bestDiff) {{ bestDiff = d; best = r; }}
        }}
        return bestDiff <= 60 ? best : null;
      }};

      const drawTooltipBox = (ctx, W, H, xCursor, yCursor, lines) => {{
        ctx.save();
        ctx.font = '11px ui-monospace, Consolas, monospace';
        let maxW = 0;
        for (const item of lines) {{
          maxW = Math.max(maxW, ctx.measureText(item.text).width);
        }}
        const padX = 10, padY = 8, lineH = 16;
        const boxW = Math.ceil(maxW + padX * 2);
        const boxH = Math.ceil(lines.length * lineH + padY * 2 - 3);
        let bx = xCursor + 14;
        if (bx + boxW > W - 8) bx = Math.max(8, xCursor - boxW - 14);
        let by = Math.max(46, Math.min(H - boxH - 12, yCursor - boxH / 2));

        ctx.fillStyle = 'rgba(15, 23, 42, 0.93)';
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(bx, by, boxW, boxH, 6);
        ctx.fill();
        ctx.stroke();

        ctx.textAlign = 'left';
        let ty = by + padY + 11;
        for (const item of lines) {{
          ctx.fillStyle = item.color || '#e2e8f0';
          ctx.fillText(item.text, bx + padX, ty);
          ty += lineH;
        }}
        ctx.restore();
      }};

      const drawSkewT = (hoverP = null, hoverX = null) => {{
        const cv = document.getElementById({json.dumps(skewt_id)});
        if (!cv) return;
        const ctx = cv.getContext('2d');
        const W = cv.width, H = cv.height;
        ctx.clearRect(0, 0, W, H);
        ctx.fillStyle = '#0b1120';
        ctx.fillRect(0, 0, W, H);

        const padL = 54, padR = 96, padT = 44, padB = 38;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;
        const pBot = 1050, pTop = 100;
        const tMin = -45, tMax = 45;
        const skewFactor = 0.85;

        const yOfP = (p) => padT + plotH * (Math.log(p) - Math.log(pTop)) / (Math.log(pBot) - Math.log(pTop));
        const xOfTP = (t, p) => {{
          const yFrac = (Math.log(pBot) - Math.log(p)) / (Math.log(pBot) - Math.log(pTop));
          const tShifted = t + skewFactor * 42 * yFrac;
          return padL + plotW * (tShifted - tMin) / (tMax - tMin);
        }};

        ctx.save();
        ctx.beginPath();
        ctx.rect(padL, padT, plotW, plotH);
        ctx.clip();

        ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
        ctx.lineWidth = 1;
        for (const p of [1000, 925, 850, 700, 500, 400, 300, 250, 200, 150, 100]) {{
          const y = yOfP(p);
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(padL + plotW, y);
          ctx.stroke();
        }}

        for (let t = -80; t <= 50; t += 10) {{
          ctx.strokeStyle = t === 0 ? 'rgba(56, 189, 248, 0.45)' : 'rgba(148, 163, 184, 0.14)';
          ctx.lineWidth = t === 0 ? 1.5 : 1;
          ctx.beginPath();
          ctx.moveTo(xOfTP(t, pBot), yOfP(pBot));
          ctx.lineTo(xOfTP(t, pTop), yOfP(pTop));
          ctx.stroke();
        }}

        const plotCurve = (pArr, vArr, color, dashed, width) => {{
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.setLineDash(dashed ? [7, 5] : []);
          ctx.beginPath();
          let started = false;
          for (let i = 0; i < pArr.length; i++) {{
            const p = pArr[i], v = vArr[i];
            if (!Number.isFinite(p) || !Number.isFinite(v) || p < pTop || p > pBot) continue;
            const x = xOfTP(v, p), y = yOfP(p);
            if (!started) {{ ctx.moveTo(x, y); started = true; }}
            else ctx.lineTo(x, y);
          }}
          ctx.stroke();
          ctx.restore();
        }};

        if (!isMulti && models.length === 1 && models[0].levels && models[0].levels.length >= 2) {{
          ctx.fillStyle = 'rgba(251, 146, 60, 0.16)';
          ctx.beginPath();
          const validT = models[0].levels.filter(r => r.obs_t !== null && r.fcst_t !== null);
          if (validT.length >= 2) {{
            validT.forEach((r, idx) => {{
              const x = xOfTP(r.obs_t, r.p_hpa), y = yOfP(r.p_hpa);
              if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            }});
            for (let i = validT.length - 1; i >= 0; i--) {{
              const r = validT[i];
              ctx.lineTo(xOfTP(r.fcst_t, r.p_hpa), yOfP(r.p_hpa));
            }}
            ctx.closePath();
            ctx.fill();
          }}
        }}

        plotCurve(data.obs.p_hpa, data.obs.t_c, '#ef4444', false, 2.7);
        plotCurve(data.obs.p_hpa, data.obs.td_c, '#22c55e', false, 2.3);
        for (const m of models) {{
          plotCurve(m.fcst.p_hpa, m.fcst.t_c, m.t_color, true, 2.2);
          plotCurve(m.fcst.p_hpa, m.fcst.td_c, m.td_color, true, 1.9);
        }}
        ctx.restore();

        ctx.strokeStyle = '#334155';
        ctx.lineWidth = 1.2;
        ctx.strokeRect(padL, padT, plotW, plotH);

        ctx.fillStyle = '#94a3b8';
        ctx.font = '11px system-ui, sans-serif';
        ctx.textAlign = 'right';
        for (const p of [1000, 850, 700, 500, 300, 200, 100]) {{
          ctx.fillText(String(p), padL - 6, yOfP(p) + 4);
        }}
        ctx.textAlign = 'center';
        for (let t = -40; t <= 40; t += 10) {{
          const x = xOfTP(t, pBot);
          if (x >= padL && x <= padL + plotW) {{
            ctx.fillText(t + '°C', x, H - 14);
          }}
        }}

        const drawWindColumn = (prof, xCol, color, label) => {{
          ctx.fillStyle = color;
          ctx.font = 'bold 10px system-ui, sans-serif';
          ctx.textAlign = 'center';
          ctx.fillText(label, xCol, padT - 10);
          if (!prof.u_ms || !prof.v_ms) return;
          let lastY = -999;
          for (let i = 0; i < prof.p_hpa.length; i++) {{
            const p = prof.p_hpa[i], u = prof.u_ms[i], v = prof.v_ms[i];
            if (!Number.isFinite(p) || !Number.isFinite(u) || !Number.isFinite(v)) continue;
            if (p < pTop || p > pBot) continue;
            const y = yOfP(p);
            if (Math.abs(y - lastY) < 20) continue;
            lastY = y;
            const spd = Math.hypot(u, v);
            if (spd < 0.5) continue;
            const len = Math.min(20, 6 + spd * 0.35);
            const ux = u / spd, vy = -v / spd;
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(xCol, y);
            ctx.lineTo(xCol - ux * len, y - vy * len);
            ctx.stroke();
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(xCol, y, 2.2, 0, Math.PI * 2);
            ctx.fill();
          }}
        }};

        drawWindColumn(data.obs, padL + plotW + 26, '#e2e8f0', 'OBS');
        if (models.length > 0) {{
          drawWindColumn(models[0].fcst, padL + plotW + 68, models[0].t_color, isMulti ? '#1' : 'FCST');
        }}

        ctx.fillStyle = '#e2e8f0';
        ctx.font = 'bold 12px system-ui, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText('Skew-T Log-P: Balloon (solid) vs. Model Forecasts (dashed)', padL, 18);

        ctx.font = '10px system-ui, sans-serif';
        let lx = padL;
        ctx.fillStyle = '#ef4444'; ctx.fillText('━ Obs T', lx, 34); lx += 56;
        ctx.fillStyle = '#22c55e'; ctx.fillText('━ Obs Td', lx, 34); lx += 62;
        for (const m of models.slice(0, 4)) {{
          const shortLbl = m.label.length > 16 ? m.label.slice(0, 15) + '…' : m.label;
          ctx.fillStyle = m.t_color;
          ctx.fillText('┄ ' + shortLbl, lx, 34);
          lx += Math.min(130, shortLbl.length * 6.5 + 22);
        }}

        if (hoverP !== null && hoverP >= pTop && hoverP <= pBot) {{
          const hy = yOfP(hoverP);
          ctx.save();
          ctx.strokeStyle = 'rgba(248, 250, 252, 0.65)';
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(padL, hy);
          ctx.lineTo(padL + plotW, hy);
          ctx.stroke();
          ctx.restore();

          if (hoverX !== null) {{
            const oT = interpAtP(data.obs.p_hpa, data.obs.t_c, hoverP);
            const oTd = interpAtP(data.obs.p_hpa, data.obs.td_c, hoverP);
            const fmt = (v) => (v === null || v === undefined ? '—' : v.toFixed(1) + '°C');
            const lines = [
              {{ text: `P = ${{Math.round(hoverP)}} hPa`, color: '#f8fafc' }},
              {{ text: `Obs: T ${{fmt(oT)}}  Td ${{fmt(oTd)}}`, color: '#fca5a5' }},
            ];
            for (const m of models.slice(0, 4)) {{
              const mT = interpAtP(m.fcst.p_hpa, m.fcst.t_c, hoverP);
              const dt = (mT !== null && oT !== null) ? (mT - oT) : null;
              const dtStr = dt === null ? '' : ` (Δ${{dt >= 0 ? '+' : ''}}${{dt.toFixed(1)}})`;
              const shortLbl = m.label.length > 14 ? m.label.slice(0, 13) + '…' : m.label;
              lines.push({{ text: `${{shortLbl}}: T ${{fmt(mT)}}${{dtStr}}`, color: m.t_color }});
            }}
            drawTooltipBox(ctx, W, H, hoverX, hy, lines);
          }}
        }}
      }};

      const drawErrorProfile = (hoverP = null, hoverX = null) => {{
        const cv = document.getElementById({json.dumps(err_id)});
        if (!cv) return;
        const ctx = cv.getContext('2d');
        const W = cv.width, H = cv.height;
        ctx.clearRect(0, 0, W, H);
        ctx.fillStyle = '#0b1120';
        ctx.fillRect(0, 0, W, H);

        const padL = 54, padR = 24, padT = 44, padB = 42;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;
        const pBot = 1050, pTop = 100;
        const yOfP = (p) => padT + plotH * (Math.log(p) - Math.log(pTop)) / (Math.log(pBot) - Math.log(pTop));

        let maxAbs = 3.0;
        for (const m of models) {{
          for (const r of (m.levels || [])) {{
            if (r.dt_c !== null) maxAbs = Math.max(maxAbs, Math.abs(r.dt_c));
            if (!isMulti && r.dtd_c !== null) maxAbs = Math.max(maxAbs, Math.abs(r.dtd_c));
            if (r.vec_err_ms !== null) maxAbs = Math.max(maxAbs, Math.abs(r.vec_err_ms));
          }}
        }}
        maxAbs = Math.ceil(maxAbs + 0.5);
        const xOfVal = (v) => padL + plotW * (v + maxAbs) / (2 * maxAbs);

        ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
        ctx.lineWidth = 1;
        for (const p of [1000, 850, 700, 500, 300, 200, 100]) {{
          const y = yOfP(p);
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(padL + plotW, y);
          ctx.stroke();
        }}

        const x0 = xOfVal(0);
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.55)';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(x0, padT);
        ctx.lineTo(x0, padT + plotH);
        ctx.stroke();
        ctx.setLineDash([]);

        const drawSeries = (lvls, key, color, width, dashed) => {{
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.setLineDash(dashed ? [5, 4] : []);
          ctx.beginPath();
          let started = false;
          for (const r of lvls) {{
            if (r[key] === null || r[key] === undefined) continue;
            const x = xOfVal(r[key]), y = yOfP(r.p_hpa);
            if (!started) {{ ctx.moveTo(x, y); started = true; }}
            else ctx.lineTo(x, y);
          }}
          ctx.stroke();
          ctx.restore();
          ctx.fillStyle = color;
          for (const r of lvls) {{
            if (r[key] === null || r[key] === undefined) continue;
            ctx.beginPath();
            ctx.arc(xOfVal(r[key]), yOfP(r.p_hpa), 2.8, 0, Math.PI * 2);
            ctx.fill();
          }}
        }};

        if (isMulti) {{
          for (const m of models) {{
            drawSeries(m.levels || [], 'dt_c', m.t_color, 2.3, false);
            drawSeries(m.levels || [], 'vec_err_ms', m.t_color, 1.7, true);
          }}
        }} else if (models.length === 1) {{
          const lvls = models[0].levels || [];
          drawSeries(lvls, 'dt_c', '#fb923c', 2.4, false);
          drawSeries(lvls, 'dtd_c', '#38bdf8', 2.2, false);
          drawSeries(lvls, 'vec_err_ms', '#a855f7', 2.2, false);
        }}

        ctx.strokeStyle = '#334155';
        ctx.lineWidth = 1.2;
        ctx.strokeRect(padL, padT, plotW, plotH);

        ctx.fillStyle = '#94a3b8';
        ctx.font = '11px system-ui, sans-serif';
        ctx.textAlign = 'right';
        for (const p of [1000, 850, 700, 500, 300, 200, 100]) {{
          ctx.fillText(String(p), padL - 6, yOfP(p) + 4);
        }}

        ctx.textAlign = 'center';
        const ticks = [-maxAbs, -maxAbs / 2, 0, maxAbs / 2, maxAbs];
        for (const tk of ticks) {{
          ctx.fillText(tk.toFixed(1), xOfVal(tk), H - 18);
        }}

        ctx.fillStyle = '#e2e8f0';
        ctx.font = 'bold 12px system-ui, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText(isMulti ? 'Multi-Model Error Profile (solid ΔT, dashed Wind Err)' : 'Vertical Error Profile (Fcst − Obs)', padL, 18);

        const legY = H - 4;
        ctx.font = '10px system-ui, sans-serif';
        if (isMulti) {{
          let lx = padL;
          for (const m of models.slice(0, 4)) {{
            const shortLbl = m.label.length > 14 ? m.label.slice(0, 13) + '…' : m.label;
            ctx.fillStyle = m.t_color;
            ctx.fillText('■ ' + shortLbl, lx, legY);
            lx += Math.min(115, shortLbl.length * 6.5 + 18);
          }}
        }} else {{
          ctx.fillStyle = '#fb923c'; ctx.fillText('■ ΔT (°C)', padL, legY);
          ctx.fillStyle = '#38bdf8'; ctx.fillText('■ ΔTd (°C)', padL + 68, legY);
          ctx.fillStyle = '#a855f7'; ctx.fillText('■ Vector Wind Err (m/s)', padL + 142, legY);
        }}

        if (hoverP !== null && hoverP >= pTop && hoverP <= pBot) {{
          const hy = yOfP(hoverP);
          ctx.save();
          ctx.strokeStyle = 'rgba(248, 250, 252, 0.65)';
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(padL, hy);
          ctx.lineTo(padL + plotW, hy);
          ctx.stroke();
          ctx.restore();

          if (hoverX !== null) {{
            const lines = [{{ text: `P ≈ ${{Math.round(hoverP)}} hPa (nearest level)`, color: '#f8fafc' }}];
            for (const m of models.slice(0, 4)) {{
              const row = nearestLevelRow(m.levels || [], hoverP);
              if (!row) continue;
              const dtS = row.dt_c === null ? '—' : `${{row.dt_c >= 0 ? '+' : ''}}${{row.dt_c.toFixed(1)}}°C`;
              const dtdS = row.dtd_c === null ? '—' : `${{row.dtd_c >= 0 ? '+' : ''}}${{row.dtd_c.toFixed(1)}}°C`;
              const wS = row.vec_err_ms === null ? '—' : `${{row.vec_err_ms.toFixed(1)}} m/s`;
              const shortLbl = m.label.length > 12 ? m.label.slice(0, 11) + '…' : m.label;
              lines.push({{ text: `${{shortLbl}} (${{Math.round(row.p_hpa)}}): ΔT ${{dtS}} | ΔTd ${{dtdS}} | W ${{wS}}`, color: m.t_color }});
            }}
            if (lines.length > 1) drawTooltipBox(ctx, W, H, hoverX, hy, lines);
          }}
        }}
      }};

      const bindHover = (canvasId, isSkew) => {{
        const cv = document.getElementById(canvasId);
        if (!cv) return;
        const padT = 44, padB = isSkew ? 38 : 42;
        const pBot = 1050, pTop = 100;
        cv.onmousemove = (ev) => {{
          const rect = cv.getBoundingClientRect();
          const mx = (ev.clientX - rect.left) * (cv.width / Math.max(1, rect.width));
          const my = (ev.clientY - rect.top) * (cv.height / Math.max(1, rect.height));
          const plotH = cv.height - padT - padB;
          if (my < padT || my > padT + plotH) {{
            drawSkewT(null, null);
            drawErrorProfile(null, null);
            return;
          }}
          const frac = (my - padT) / plotH;
          const pHover = Math.exp(Math.log(pTop) + frac * (Math.log(pBot) - Math.log(pTop)));
          drawSkewT(pHover, isSkew ? mx : null);
          drawErrorProfile(pHover, isSkew ? null : mx);
        }};
        cv.onmouseleave = () => {{
          drawSkewT(null, null);
          drawErrorProfile(null, null);
        }};
      }};

      drawSkewT(null, null);
      drawErrorProfile(null, null);
      bindHover({json.dumps(skewt_id)}, true);
      bindHover({json.dumps(err_id)}, false);
    }})();
    """


@ui.page("/verify")
def verify_page() -> None:
    """Interactive Radiosonde Verification & Multi-Model Forecast Skill Page."""
    global_navbar("/verify")

    uid = uuid.uuid4().hex[:8]
    skewt_canvas_id = f"verify-skewt-{uid}"
    err_canvas_id = f"verify-err-{uid}"

    page_state = SimpleNamespace(
        obs=None,
        entries=[],
        selected_idx=0,
        model_files=[],
    )

    station_options = {
        s["stnm"]: f"{s['stnm']} — {s['name']} ({s['region']})"
        for s in WMO_STATIONS
    }
    demo_options = {k: v["label"] for k, v in DEMO_SCENARIOS.items()}
    default_date = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")

    with ui.column().style(
        "margin-top: 56px; padding: 20px 28px 48px 28px; width: 100%; max-width: 1480px; margin-left: auto; margin-right: auto; gap: 16px;"
    ):
        with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
            with ui.column().style("gap: 2px;"):
                ui.label("Balloon Forecast Skill Verification").style(
                    "font-size: 22px; font-weight: 700; color: #f8fafc;"
                )
                ui.label(
                    "Compare one or multiple NWP models against University of Wyoming upper-air radiosondes (curated or any custom WMO station ID)."
                ).style("font-size: 13px; color: #94a3b8;")
            status_badge = ui.label("Ready").style(
                "font-size: 12px; padding: 4px 10px; border-radius: 6px; "
                "background: #1e293b; color: #cbd5e1; border: 1px solid #334155;"
            )

        with ui.row().classes("w-full gap-4 flex-wrap"):
            with ui.card().style(
                "flex: 1 1 360px; padding: 16px; background: #18181b; border: 1px solid #27272a; gap: 10px;"
            ):
                ui.label("1. OFFLINE DEMO SCENARIOS").style(
                    "font-size: 11px; font-weight: 700; color: #f87171; letter-spacing: 0.5px;"
                )
                demo_select = ui.select(
                    options=demo_options,
                    value="plains_24h",
                    label="Choose a verification case",
                ).classes("w-full").props("dense outlined")
                demo_desc = ui.label(DEMO_SCENARIOS["plains_24h"]["description"]).style(
                    "font-size: 12px; color: #94a3b8;"
                )
                with ui.row().classes("w-full items-center gap-2"):
                    run_demo_btn = ui.button(
                        "Run Demo Scenario",
                        icon="play_arrow",
                        color="#ef4444",
                    ).props("dense")

            with ui.card().style(
                "flex: 2 1 660px; padding: 16px; background: #18181b; border: 1px solid #27272a; gap: 10px;"
            ):
                ui.label("2. LIVE WYOMING BALLOON & MULTI-MODEL COMPARISON").style(
                    "font-size: 11px; font-weight: 700; color: #38bdf8; letter-spacing: 0.5px;"
                )
                with ui.row().classes("w-full gap-2 flex-wrap"):
                    station_select = ui.select(
                        options=station_options,
                        value="41217",
                        label="Curated WMO Station",
                        with_input=True,
                    ).style("flex: 1.8 1 220px;").props("dense outlined")
                    custom_stnm_input = ui.input(
                        label="Or Custom WMO ID",
                        placeholder="e.g. 40437, 10868",
                    ).style("flex: 1 1 140px;").props("dense outlined clearable")
                    date_input = ui.input(
                        label="Balloon Date (UTC)",
                        value=default_date,
                    ).style("flex: 0.9 1 125px;").props("dense outlined")
                    hour_select = ui.select(
                        options={"00": "00Z", "12": "12Z"},
                        value="12",
                        label="Hour",
                    ).style("flex: 0.55 1 80px;").props("dense outlined")

                with ui.row().classes("w-full gap-2 flex-wrap items-center"):
                    add_model_btn = ui.button(
                        "Add Model File...",
                        icon="add",
                        color="#27272a",
                    ).props("dense")
                    clear_models_btn = ui.button(
                        "Clear Models",
                        icon="delete_sweep",
                        color="#27272a",
                    ).props("dense")
                    fallback_mode = ui.select(
                        options={
                            "simulated": "Fallback: Simulated Forecast",
                            "loaded": "Fallback: Currently Loaded Plot Dataset",
                        },
                        value="loaded" if dataset_mgr.variables else "simulated",
                        label="When No Model Files Queued",
                    ).style("flex: 1.3 1 220px;").props("dense outlined")
                    lead_select = ui.select(
                        options={0: "0h (Analysis)", 12: "+12h", 24: "+24h", 48: "+48h", 72: "+72h"},
                        value=24,
                        label="Fallback Lead",
                    ).style("flex: 0.7 1 115px;").props("dense outlined")
                    fetch_live_btn = ui.button(
                        "Fetch Balloon & Score All",
                        icon="cloud_download",
                        color="#2563eb",
                    ).props("dense")

                models_queue_container = ui.column().classes("w-full").style("gap: 6px;")

        warning_banner = ui.row().classes("w-full items-center gap-2").style(
            "display: none; padding: 10px 14px; border-radius: 8px; "
            "background: rgba(245, 158, 11, 0.14); border: 1px solid #f59e0b; color: #fde68a; font-size: 13px;"
        )
        with warning_banner:
            ui.icon("warning", color="#f59e0b")
            warning_text = ui.label("")

        leaderboard_card = ui.card().style(
            "display: none; width: 100%; padding: 14px; background: #18181b; border: 1px solid #27272a; gap: 8px;"
        )
        with leaderboard_card:
            ui.label("MULTI-MODEL HEAD-TO-HEAD LEADERBOARD (RANKED BY SKILL)").style(
                "font-size: 11px; font-weight: 700; color: #22c55e; letter-spacing: 0.5px;"
            )
            leaderboard_container = ui.column().classes("w-full")

        scorecard_row = ui.row().classes("w-full gap-3 flex-wrap")

        async def _save_canvas_png(canvas_id: str, default_name: str) -> None:
            out_path = await file_select_save(
                save_filename=default_name,
                file_types=("PNG Image (*.png)", "All files (*.*)"),
            )
            if not out_path:
                return
            if not out_path.lower().endswith(".png"):
                out_path += ".png"
            try:
                data_url = await ui.run_javascript(
                    f"(() => {{ const c = document.getElementById({json.dumps(canvas_id)}); return c ? c.toDataURL('image/png') : ''; }})()",
                    timeout=10.0,
                )
                if not data_url or "," not in data_url:
                    raise ValueError("Chart canvas is empty.")
                raw_bytes = base64.b64decode(data_url.split(",", 1)[1])

                def _write_png(p: str, b: bytes) -> None:
                    Path(p).parent.mkdir(parents=True, exist_ok=True)
                    Path(p).write_bytes(b)

                await run_nc.io_bound(_write_png, out_path, raw_bytes)
                ui.notify(f"Saved chart PNG to: {Path(out_path).name}", type="positive")
            except Exception as exc:
                ui.notify(f"Failed to export PNG: {exc}", type="negative")

        with ui.row().classes("w-full gap-4 flex-wrap"):
            with ui.card().style(
                "flex: 1.25 1 620px; padding: 12px; background: #0f172a; border: 1px solid #1e293b; gap: 6px;"
            ):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Skew-T Log-P (Hover to inspect pressure levels)").style(
                        "font-size: 11px; font-weight: 700; color: #94a3b8;"
                    )
                    ui.button(
                        "Save PNG",
                        icon="photo_camera",
                        on_click=lambda: _save_canvas_png(skewt_canvas_id, "verify_skewt.png"),
                        color="#27272a",
                    ).props("dense no-caps size=xs")
                ui.html(
                    f'<canvas id="{skewt_canvas_id}" width="720" height="480" '
                    'style="width: 100%; height: auto; border-radius: 6px; display: block; cursor: crosshair;"></canvas>'
                )
            with ui.card().style(
                "flex: 0.85 1 420px; padding: 12px; background: #0f172a; border: 1px solid #1e293b; gap: 6px;"
            ):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("Vertical Error Profile (Synced crosshair)").style(
                        "font-size: 11px; font-weight: 700; color: #94a3b8;"
                    )
                    ui.button(
                        "Save PNG",
                        icon="photo_camera",
                        on_click=lambda: _save_canvas_png(err_canvas_id, "verify_error_profile.png"),
                        color="#27272a",
                    ).props("dense no-caps size=xs")
                ui.html(
                    f'<canvas id="{err_canvas_id}" width="500" height="480" '
                    'style="width: 100%; height: auto; border-radius: 6px; display: block; cursor: crosshair;"></canvas>'
                )

        table_card = ui.card().style(
            "width: 100%; padding: 14px; background: #18181b; border: 1px solid #27272a; gap: 8px;"
        )
        with table_card:
            with ui.row().classes("w-full items-center justify-between flex-wrap gap-2"):
                ui.label("MANDATORY & ALIGNED LEVEL BREAKDOWN (FCST − OBS)").style(
                    "font-size: 11px; font-weight: 700; color: #f87171; letter-spacing: 0.5px;"
                )
                detail_model_select = ui.select(
                    options={},
                    label="Inspect Model",
                ).style("min-width: 240px; display: none;").props("dense outlined")
            level_table_container = ui.column().classes("w-full")

        with ui.card().style(
            "width: 100%; padding: 6px 12px; background: #18181b; border: 1px solid #27272a;"
        ):
            with ui.expansion(
                "Forecast Skill Metrics Guide — What the Values Mean",
                icon="menu_book",
                value=False,
            ).classes("w-full"):
                guide_cols = [
                    {"name": "metric", "label": "Metric", "field": "metric", "align": "left"},
                    {"name": "measures", "label": "What It Measures", "field": "measures", "align": "left"},
                    {"name": "excellent", "label": "Excellent", "field": "excellent", "align": "left"},
                    {"name": "good", "label": "Good / Typical", "field": "good", "align": "left"},
                    {"name": "poor", "label": "Poor / Caution", "field": "poor", "align": "left"},
                ]
                ui.table(columns=guide_cols, rows=SKILL_GUIDE_ROWS, row_key="metric").classes("w-full").props(
                    "dense flat bordered dark wrap-cells"
                )

    def _render_model_queue() -> None:
        models_queue_container.clear()
        if not page_state.model_files:
            with models_queue_container:
                ui.label(
                    "No model files queued — click 'Add Model File...' to compare 1 or multiple GRIB/NetCDF runs (e.g. GFS + ECMWF + ICON)."
                ).style("font-size: 12px; color: #94a3b8;")
            return

        with models_queue_container:
            for idx, item in enumerate(page_state.model_files):
                t_col, _ = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
                with ui.row().classes("w-full items-center gap-2").style(
                    "padding: 6px 10px; border-radius: 6px; background: #0f172a; border: 1px solid #1e293b;"
                ):
                    ui.label("●").style(f"color: {t_col}; font-size: 14px;")
                    lbl_in = ui.input(value=item["label"]).style("flex: 1.2 1 180px;").props("dense borderless")
                    lbl_in.on_value_change(lambda e, it=item: it.__setitem__("label", str(e.value or it["label"])))
                    ui.label(os.path.basename(item["path"])).style("font-size: 11px; color: #94a3b8; flex: 1 1 140px;")
                    tidx_in = ui.number(label="Time Idx", value=item["time_idx"], min=0, step=1).style(
                        "width: 85px;"
                    ).props("dense outlined")
                    tidx_in.on_value_change(lambda e, it=item: it.__setitem__("time_idx", int(e.value or 0)))

                    def _remove(i: int = idx) -> None:
                        page_state.model_files.pop(i)
                        _render_model_queue()

                    ui.button(icon="close", on_click=_remove, color="#27272a").props("dense flat round size=sm")

    def _render_level_table() -> None:
        level_table_container.clear()
        if not page_state.entries:
            return
        idx = max(0, min(int(page_state.selected_idx), len(page_state.entries) - 1))
        res = page_state.entries[idx]["result"]
        columns = [
            {"name": "p_hpa", "label": "P (hPa)", "field": "p_hpa", "align": "right"},
            {"name": "obs_t", "label": "Obs T (°C)", "field": "obs_t", "align": "right"},
            {"name": "fcst_t", "label": "Fcst T (°C)", "field": "fcst_t", "align": "right"},
            {"name": "dt_c", "label": "ΔT (°C)", "field": "dt_c", "align": "right"},
            {"name": "obs_td", "label": "Obs Td (°C)", "field": "obs_td", "align": "right"},
            {"name": "fcst_td", "label": "Fcst Td (°C)", "field": "fcst_td", "align": "right"},
            {"name": "dtd_c", "label": "ΔTd (°C)", "field": "dtd_c", "align": "right"},
            {"name": "vec_err_ms", "label": "Vec Wind Err (m/s)", "field": "vec_err_ms", "align": "right"},
            {"name": "dz_m", "label": "ΔZ (m)", "field": "dz_m", "align": "right"},
        ]
        rows = [
            {
                "p_hpa": f"{r['p_hpa']:.0f}",
                "obs_t": _fmt_num(r["obs_t"], digits=1),
                "fcst_t": _fmt_num(r["fcst_t"], digits=1),
                "dt_c": _fmt_num(r["dt_c"], signed=True, digits=2),
                "obs_td": _fmt_num(r["obs_td"], digits=1),
                "fcst_td": _fmt_num(r["fcst_td"], digits=1),
                "dtd_c": _fmt_num(r["dtd_c"], signed=True, digits=2),
                "vec_err_ms": _fmt_num(r["vec_err_ms"], digits=2),
                "dz_m": _fmt_num(r["dz_m"], signed=True, digits=1),
            }
            for r in res["levels"]
        ]
        with level_table_container:
            ui.table(columns=columns, rows=rows, row_key="p_hpa").classes("w-full").props(
                "dense flat bordered dark"
            )

    async def _render_results() -> None:
        obs = page_state.obs
        entries = page_state.entries
        if obs is None or not entries:
            return

        all_warnings = []
        for item in entries:
            w = item["result"].get("lead_warning")
            if w:
                all_warnings.append(f"[{item['fcst'].source}] {w}")
        if all_warnings:
            warning_text.set_text("  |  ".join(all_warnings))
            warning_banner.style(remove="display: none;")
        else:
            warning_banner.style(add="display: none;")

        if len(entries) > 1:
            leaderboard_card.style(remove="display: none;")
            leaderboard_container.clear()
            lb_cols = [
                {"name": "rank", "label": "#", "field": "rank", "align": "center"},
                {"name": "model", "label": "Model", "field": "model", "align": "left"},
                {"name": "lead", "label": "Lead", "field": "lead", "align": "right"},
                {"name": "score", "label": "Skill Score", "field": "score", "align": "right"},
                {"name": "t_rmse", "label": "T RMSE (Bias)", "field": "t_rmse", "align": "right"},
                {"name": "td_rmse", "label": "Td RMSE (Bias)", "field": "td_rmse", "align": "right"},
                {"name": "wind", "label": "Vec Wind RMSE", "field": "wind", "align": "right"},
                {"name": "height", "label": "Z RMSE", "field": "height", "align": "right"},
                {"name": "pwat", "label": "ΔPWAT", "field": "pwat", "align": "right"},
                {"name": "shear", "label": "Δ0–6km Shear", "field": "shear", "align": "right"},
            ]
            lb_rows = []
            for rank_i, item in enumerate(entries, start=1):
                r = item["result"]
                lh = r.get("lead_hours")
                lead_txt = "0h (Analysis)" if r.get("is_analysis") else (f"+{int(round(lh))}h" if lh is not None else "—")
                lb_rows.append(
                    {
                        "rank": f"#{rank_i}",
                        "model": item["fcst"].source,
                        "lead": lead_txt,
                        "score": f"{r['composite_score']:.1f} ({r['grade']})",
                        "t_rmse": f"{_fmt_num(r['temperature']['rmse'], '°C')} ({_fmt_num(r['temperature']['bias'], '', signed=True)})",
                        "td_rmse": f"{_fmt_num(r['dewpoint']['rmse'], '°C')} ({_fmt_num(r['dewpoint']['bias'], '', signed=True)})",
                        "wind": _fmt_num(r["wind"]["rmsve_ms"], " m/s"),
                        "height": _fmt_num(r["height"]["rmse"], " m", digits=1),
                        "pwat": _fmt_num(r["derived"]["dpwat_mm"], " mm", signed=True, digits=1),
                        "shear": _fmt_num(r["derived"]["dshear_0_6km_ms"], " m/s", signed=True, digits=1),
                    }
                )
            with leaderboard_container:
                ui.table(columns=lb_cols, rows=lb_rows, row_key="model").classes("w-full").props(
                    "dense flat bordered dark"
                )
            detail_opts = {i: f"#{i + 1} {it['fcst'].source} ({it['result']['composite_score']:.1f})" for i, it in enumerate(entries)}
            detail_model_select.set_options(detail_opts, value=0)
            detail_model_select.style(remove="display: none;")
        else:
            leaderboard_card.style(add="display: none;")
            detail_model_select.style(add="display: none;")

        top_item = entries[0]
        fcst = top_item["fcst"]
        res = top_item["result"]

        scorecard_row.clear()
        grade = res["grade"]
        g_color = _grade_color(grade)
        lead_h = res.get("lead_hours")
        lead_str = "0h Analysis" if res.get("is_analysis") else (f"+{int(round(lead_h))}h" if lead_h is not None else "Unknown")
        lead_bg = "#78350f" if res.get("is_analysis") else "#1e293b"
        lead_fg = "#fde68a" if res.get("is_analysis") else "#38bdf8"

        def _kpi_card(title: str, primary: str, sub: str, accent: str = "#cbd5e1") -> None:
            with ui.card().style(
                "flex: 1 1 180px; padding: 12px 14px; background: #18181b; "
                "border: 1px solid #27272a; gap: 2px;"
            ):
                ui.label(title).style("font-size: 11px; font-weight: 700; color: #94a3b8; text-transform: uppercase;")
                ui.label(primary).style(f"font-size: 22px; font-weight: 800; color: {accent};")
                ui.label(sub).style("font-size: 11px; color: #94a3b8;")

        with scorecard_row:
            with ui.card().style(
                f"flex: 1.2 1 240px; padding: 12px 16px; background: #18181b; border: 1px solid {g_color}; gap: 4px;"
            ):
                with ui.row().classes("w-full items-center justify-between"):
                    ui.label("TOP SKILL RATING" if len(entries) > 1 else "SKILL RATING").style(
                        "font-size: 11px; font-weight: 700; color: #94a3b8;"
                    )
                    ui.label(lead_str).style(
                        f"font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; "
                        f"background: {lead_bg}; color: {lead_fg};"
                    )
                with ui.row().classes("items-baseline gap-3"):
                    ui.label(f"{res['composite_score']:.1f}").style(
                        f"font-size: 32px; font-weight: 800; color: {g_color}; line-height: 1.1;"
                    )
                    ui.label(f"/ 100  ({grade})").style("font-size: 15px; font-weight: 700; color: #e2e8f0;")
                ui.label(
                    f"{fcst.source} vs. {obs.station_name} ({obs.lat:.2f}°, {obs.lon:.2f}° | {obs.valid_time})"
                ).style("font-size: 11px; color: #94a3b8;")

            t_s = res["temperature"]
            td_s = res["dewpoint"]
            w_s = res["wind"]
            z_s = res["height"]
            der = res["derived"]

            _kpi_card(
                "Temp RMSE",
                _fmt_num(t_s["rmse"], " °C"),
                f"Bias: {_fmt_num(t_s['bias'], ' °C', signed=True)}  |  MAE: {_fmt_num(t_s['mae'], ' °C')}",
                "#fb923c",
            )
            _kpi_card(
                "Dewpoint RMSE",
                _fmt_num(td_s["rmse"], " °C"),
                f"Bias: {_fmt_num(td_s['bias'], ' °C', signed=True)}  |  ΔPWAT: {_fmt_num(der['dpwat_mm'], ' mm', signed=True, digits=1)}",
                "#38bdf8",
            )
            _kpi_card(
                "Vector Wind RMSE",
                _fmt_num(w_s["rmsve_ms"], " m/s"),
                f"Spd Bias: {_fmt_num(w_s['speed_bias_ms'], ' m/s', signed=True)}  |  Δ0-6km: {_fmt_num(der['dshear_0_6km_ms'], ' m/s', signed=True, digits=1)}",
                "#c084fc",
            )
            pss = res.get("persistence_skill_score")
            _kpi_card(
                "Height RMSE / SS",
                _fmt_num(z_s["rmse"], " m", digits=1),
                f"Z Bias: {_fmt_num(z_s['bias'], ' m', signed=True, digits=1)}  |  vs Persist SS: {_fmt_num(pss, '', signed=True, digits=2)}",
                "#34d399",
            )

        page_state.selected_idx = 0
        _render_level_table()
        await ui.run_javascript(_render_canvases_js(skewt_canvas_id, err_canvas_id, obs, entries))

    async def add_model_file() -> None:
        files = await file_select_open(
            file_types=("Weather Files (*.grib;*.grib2;*.grb;*.grb2;*.nc;*.nc4)", "All files (*.*)")
        )
        if not files:
            return
        file_list = list(files) if isinstance(files, (list, tuple)) else [files]
        for path in file_list:
            base = os.path.splitext(os.path.basename(path))[0]
            page_state.model_files.append({"path": path, "label": base, "time_idx": 0})
        _render_model_queue()
        ui.notify(f"Added {len(file_list)} model file(s) to comparison queue.", type="positive")

    def clear_model_files() -> None:
        page_state.model_files.clear()
        _render_model_queue()

    async def run_demo_scenario() -> None:
        sid = str(demo_select.value or "plains_24h")
        demo_desc.set_text(DEMO_SCENARIOS.get(sid, {}).get("description", ""))
        status_badge.set_text("Scoring demo...")
        obs, fcst, persistence = await run_nc.io_bound(make_demo_scenario, sid)
        res = await run_nc.io_bound(compute_sounding_skill, obs, fcst, persistence)
        page_state.obs = obs
        page_state.entries = [{"fcst": fcst, "result": res}]
        await _render_results()
        status_badge.set_text(f"Demo loaded: {obs.station_id} ({res['n_levels']} levels)")

    async def fetch_and_score_live() -> None:
        custom_id = str(custom_stnm_input.value or "").strip()
        stnm = custom_id if custom_id else str(station_select.value or "41217").strip()
        station = next((s for s in WMO_STATIONS if s["stnm"] == stnm), None)
        if station is None:
            station = {"stnm": stnm, "name": f"WMO {stnm}", "region": "naconf", "lat": 0.0, "lon": 0.0}

        try:
            date_str = str(date_input.value or default_date).strip()
            hour_int = int(str(hour_select.value or "12"))
            valid_dt = datetime.strptime(date_str, "%Y-%m-%d").replace(hour=hour_int, tzinfo=timezone.utc)
        except ValueError:
            ui.notify("Enter a valid date as YYYY-MM-DD.", type="negative")
            return

        status_badge.set_text(f"Fetching WMO {stnm}...")
        fetch_live_btn.disable()
        try:
            obs = await run_nc.io_bound(
                fetch_wyoming_sounding,
                stnm,
                valid_dt,
                station["region"],
                station["name"],
                float(station["lat"]),
                float(station["lon"]),
            )
            scored_entries: list[dict[str, Any]] = []
            if page_state.model_files:
                for item in page_state.model_files:
                    status_badge.set_text(f"Scoring {item['label']}...")
                    fcst = await run_nc.io_bound(
                        _load_and_extract_model_file,
                        item["path"],
                        item["label"],
                        obs,
                        int(item["time_idx"]),
                    )
                    res = await run_nc.io_bound(compute_sounding_skill, obs, fcst, None)
                    scored_entries.append({"fcst": fcst, "result": res})
                scored_entries.sort(key=lambda x: x["result"]["composite_score"], reverse=True)
            else:
                lead_h = int(lead_select.value or 24)
                init_iso = (valid_dt - timedelta(hours=lead_h)).strftime("%Y-%m-%dT%H:00Z")
                if fallback_mode.value == "loaded":
                    if not dataset_mgr.variables:
                        ui.notify(
                            "No dataset loaded — add model file(s) above or switch fallback to Simulated Forecast.",
                            type="warning",
                        )
                        return
                    fcst = await run_nc.io_bound(
                        _extract_sounding_from_dm,
                        dataset_mgr,
                        "Loaded MetPlot Dataset",
                        obs,
                        0,
                        init_iso,
                    )
                else:
                    fcst = await run_nc.io_bound(_build_perturbed_forecast, obs, lead_h)
                res = await run_nc.io_bound(compute_sounding_skill, obs, fcst, None)
                scored_entries.append({"fcst": fcst, "result": res})

            page_state.obs = obs
            page_state.entries = scored_entries
            await _render_results()
            status_badge.set_text(
                f"WMO {obs.station_id} ({obs.lat:.2f}°, {obs.lon:.2f}°) | {len(scored_entries)} model(s) scored"
            )
            ui.notify(
                f"Scored {len(scored_entries)} model(s) against WMO {obs.station_id} ({len(obs.p_hpa)} obs levels)",
                type="positive",
            )
        except Exception as exc:
            status_badge.set_text("Verification failed")
            ui.notify(f"Verification failed: {exc}", type="negative")
        finally:
            fetch_live_btn.enable()

    def _on_detail_model_change(e: Any) -> None:
        if e.value is None:
            return
        page_state.selected_idx = int(e.value)
        _render_level_table()

    demo_select.on_value_change(lambda e: demo_desc.set_text(DEMO_SCENARIOS.get(str(e.value), {}).get("description", "")))
    detail_model_select.on_value_change(_on_detail_model_change)
    run_demo_btn.on_click(run_demo_scenario)
    add_model_btn.on_click(add_model_file)
    clear_models_btn.on_click(clear_model_files)
    fetch_live_btn.on_click(fetch_and_score_live)

    _render_model_queue()
    ui.timer(0.15, run_demo_scenario, once=True)
