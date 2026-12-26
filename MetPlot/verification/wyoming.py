"""University of Wyoming (and IEM RAOB fallback) radiosonde fetcher, parser, and demo scenarios."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import httpx
import numpy as np

from .sounding_skill import SoundingProfile

KT_TO_MS = 0.514444
DEFAULT_CACHE_DIR = Path.home() / ".metplot_cache" / "radiosondes"

WMO_STATIONS: list[dict[str, Any]] = [
    {"stnm": "72357", "icao": "KOUN", "name": "Norman, OK (OUN)", "region": "naconf", "lat": 35.18, "lon": -97.44, "elev_m": 362},
    {"stnm": "72451", "icao": "KDDC", "name": "Dodge City, KS (DDC)", "region": "naconf", "lat": 37.76, "lon": -99.97, "elev_m": 790},
    {"stnm": "72476", "icao": "KGJT", "name": "Grand Junction, CO (GJT)", "region": "naconf", "lat": 39.12, "lon": -108.53, "elev_m": 1475},
    {"stnm": "72797", "icao": "KUIL", "name": "Quillayute, WA (UIL)", "region": "naconf", "lat": 47.95, "lon": -124.55, "elev_m": 62},
    {"stnm": "72202", "icao": "KMFL", "name": "Miami, FL (MFL)", "region": "naconf", "lat": 25.75, "lon": -80.38, "elev_m": 4},
    {"stnm": "72501", "icao": "KOKX", "name": "New York / Upton, NY (OKX)", "region": "naconf", "lat": 40.87, "lon": -72.87, "elev_m": 20},
    {"stnm": "72572", "icao": "KSLC", "name": "Salt Lake City, UT (SLC)", "region": "naconf", "lat": 40.77, "lon": -111.97, "elev_m": 1289},
    {"stnm": "10393", "name": "Lindenberg, Germany", "region": "europe", "lat": 52.21, "lon": 14.12, "elev_m": 115},
    {"stnm": "03808", "name": "Camborne, UK", "region": "europe", "lat": 50.22, "lon": -5.32, "elev_m": 88},
    {"stnm": "07145", "name": "Trappes (Paris), France", "region": "europe", "lat": 48.77, "lon": 2.01, "elev_m": 168},
    {"stnm": "06610", "name": "Payerne, Switzerland", "region": "europe", "lat": 46.82, "lon": 6.95, "elev_m": 491},
    {"stnm": "16245", "name": "Pratica di Mare (Rome), Italy", "region": "europe", "lat": 41.65, "lon": 12.43, "elev_m": 32},
    {"stnm": "08023", "name": "Santander, Spain", "region": "europe", "lat": 43.49, "lon": -3.80, "elev_m": 59},
    {"stnm": "41217", "name": "Abu Dhabi Intl, UAE", "region": "mideast", "lat": 24.43, "lon": 54.65, "elev_m": 27},
    {"stnm": "40437", "name": "Riyadh (King Khalid), KSA", "region": "mideast", "lat": 24.93, "lon": 46.72, "elev_m": 612},
    {"stnm": "47646", "name": "Tateno (Tsukuba), Japan", "region": "seasia", "lat": 36.05, "lon": 140.13, "elev_m": 31},
    {"stnm": "45004", "name": "King's Park, Hong Kong", "region": "seasia", "lat": 22.31, "lon": 114.17, "elev_m": 66},
    {"stnm": "42182", "name": "New Delhi / Safdarjung, India", "region": "seasia", "lat": 28.58, "lon": 77.20, "elev_m": 216},
    {"stnm": "54511", "name": "Beijing, China", "region": "seasia", "lat": 39.93, "lon": 116.28, "elev_m": 55},
    {"stnm": "94610", "name": "Perth Airport, Australia", "region": "pac", "lat": -31.93, "lon": 115.98, "elev_m": 20},
    {"stnm": "93112", "name": "Whenuapai (Auckland), NZ", "region": "pac", "lat": -36.78, "lon": 174.63, "elev_m": 27},
    {"stnm": "83779", "name": "Sao Paulo (Marte), Brazil", "region": "samer", "lat": -23.52, "lon": -46.63, "elev_m": 722},
    {"stnm": "68816", "name": "Cape Town Intl, South Africa", "region": "africa", "lat": -33.97, "lon": 18.60, "elev_m": 42},
]

DEMO_SCENARIOS: dict[str, dict[str, str]] = {
    "plains_24h": {
        "label": "Plains Severe Warm Sector — GFS +24h vs. Norman (72357)",
        "description": "Strong cap & moist boundary layer; model is slightly too dry at 850 hPa and under-predicts low-level jet.",
    },
    "europe_48h": {
        "label": "Winter Frontal Inversion — IFS +48h vs. Lindenberg (10393)",
        "description": "Sharp shallow inversion near 900 hPa; 48h forecast smooths the inversion and has a slight warm bias aloft.",
    },
    "desert_12h": {
        "label": "Desert Deep Mixing — ICON +12h vs. Abu Dhabi (41217)",
        "description": "Hot dry mixed layer up to 600 hPa with tight agreement across temperature and wind.",
    },
    "analysis_0h": {
        "label": "Assimilation Trap Demo — GFS 0h Analysis (f000) vs. Grand Junction (72476)",
        "description": "Demonstrates why 0h analysis scores artificially high because the balloon was assimilated into initial conditions.",
    },
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two lat/lon points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def find_nearest_station(lat: float, lon: float) -> dict[str, Any]:
    """Return the nearest curated WMO upper-air station with distance_km attached."""
    best = min(WMO_STATIONS, key=lambda s: _haversine_km(lat, lon, s["lat"], s["lon"]))
    out = dict(best)
    out["distance_km"] = round(_haversine_km(lat, lon, best["lat"], best["lon"]), 1)
    return out


def _wind_dir_spd_to_uv(drct_deg: float, sknt: float) -> tuple[float, float]:
    """Convert meteorological wind direction (degrees from) and speed (knots) to (u, v) in m/s."""
    spd = sknt * KT_TO_MS
    rad = math.radians(drct_deg)
    u = -spd * math.sin(rad)
    v = -spd * math.cos(rad)
    return u, v


def _parse_float_token(raw: str) -> float | None:
    """Parse a fixed-width numeric slice, returning None if blank or invalid."""
    txt = raw.strip()
    if not txt:
        return None
    try:
        val = float(txt)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def parse_wyoming_text(
    text: str,
    station_id: str = "",
    station_name: str = "",
    valid_time: str = "",
    lat: float | None = None,
    lon: float | None = None,
) -> SoundingProfile:
    """Parse a University of Wyoming TEXT:LIST sounding response into a SoundingProfile."""
    pre_blocks = re.findall(r"<PRE>(.*?)</PRE>", text, flags=re.IGNORECASE | re.DOTALL)
    body = pre_blocks[0] if pre_blocks else text
    meta_block = pre_blocks[1] if len(pre_blocks) > 1 else text

    if not station_id:
        m_id = re.search(r"Station number:\s*(\d+)", meta_block)
        if m_id:
            station_id = m_id.group(1)
    if lat is None:
        m_lat = re.search(r"Station latitude:\s*([-\d.]+)", meta_block)
        if m_lat:
            lat = float(m_lat.group(1))
    if lon is None:
        m_lon = re.search(r"Station longitude:\s*([-\d.]+)", meta_block)
        if m_lon:
            lon = float(m_lon.group(1))

    p_list: list[float] = []
    z_list: list[float] = []
    t_list: list[float] = []
    td_list: list[float] = []
    u_list: list[float] = []
    v_list: list[float] = []

    in_table = False
    for line in body.splitlines():
        if "----" in line:
            in_table = not in_table if in_table else True
            continue
        if not in_table:
            if "PRES" in line and "TEMP" in line and "DWPT" in line:
                continue
            if not re.match(r"^\s*\d+\.\d\s+\d+", line):
                continue

        if len(line) < 28:
            continue
        pres = _parse_float_token(line[0:7])
        hght = _parse_float_token(line[7:14])
        temp = _parse_float_token(line[14:21])
        dwpt = _parse_float_token(line[21:28])
        drct = _parse_float_token(line[42:49]) if len(line) >= 49 else None
        sknt = _parse_float_token(line[49:56]) if len(line) >= 56 else None

        if pres is None or temp is None or pres <= 10.0 or pres > 1100.0:
            continue
        hght_val = float(hght) if hght is not None else float("nan")
        dwpt_val = min(float(dwpt), float(temp)) if dwpt is not None else float("nan")
        if drct is not None and sknt is not None and 0.0 <= drct <= 360.0 and 0.0 <= sknt <= 400.0:
            u, v = _wind_dir_spd_to_uv(drct, sknt)
        else:
            u, v = float("nan"), float("nan")

        p_list.append(pres)
        z_list.append(hght_val)
        t_list.append(temp)
        td_list.append(dwpt_val)
        u_list.append(u)
        v_list.append(v)

    if len(p_list) < 3:
        raise ValueError("Wyoming response did not contain a valid radiosonde profile.")

    p_arr = np.asarray(p_list, dtype=np.float64)
    order = np.argsort(p_arr)[::-1]
    _, uniq_idx = np.unique(p_arr[order], return_index=True)
    idx = order[np.sort(uniq_idx)]

    u_arr = np.asarray(u_list, dtype=np.float64)[idx]
    v_arr = np.asarray(v_list, dtype=np.float64)[idx]
    has_wind = int(np.sum(np.isfinite(u_arr) & np.isfinite(v_arr))) >= 2

    return SoundingProfile(
        source="Wyoming Radiosonde",
        station_id=station_id or "UNKNOWN",
        station_name=station_name or f"WMO {station_id}",
        lat=0.0 if lat is None else float(lat),
        lon=0.0 if lon is None else float(lon),
        valid_time=valid_time,
        init_time=None,
        p_hpa=[round(float(p_arr[i]), 1) for i in idx],
        t_c=[round(float(t_list[i]), 2) for i in idx],
        td_c=[round(float(td_list[i]), 2) if np.isfinite(td_list[i]) else float("nan") for i in idx],
        z_m=[round(float(z_list[i]), 1) if np.isfinite(z_list[i]) else float("nan") for i in idx],
        u_ms=[round(float(x), 2) if np.isfinite(x) else float("nan") for x in u_arr] if has_wind else None,
        v_ms=[round(float(x), 2) if np.isfinite(x) else float("nan") for x in v_arr] if has_wind else None,
    )


def parse_iem_json(
    payload: dict[str, Any],
    station_id: str = "",
    station_name: str = "",
    valid_time: str = "",
    lat: float = 0.0,
    lon: float = 0.0,
) -> SoundingProfile:
    """Parse an Iowa Environmental Mesonet (IEM) RAOB JSON payload into a SoundingProfile."""
    profiles = payload.get("profiles") or []
    if not profiles:
        raise ValueError("IEM RAOB response contained no profiles.")
    prof_rows = profiles[0].get("profile") or []
    p_list, z_list, t_list, td_list, u_list, v_list = [], [], [], [], [], []
    for row in prof_rows:
        pres = row.get("pres")
        temp = row.get("tmpc")
        dwpt = row.get("dwpc")
        hght = row.get("hght")
        drct = row.get("drct")
        sknt = row.get("sknt")
        if pres is None or temp is None or pres <= 10.0 or pres > 1100.0:
            continue
        dwpt_val = min(float(dwpt), float(temp)) if dwpt is not None else float("nan")
        if drct is not None and sknt is not None:
            u, v = _wind_dir_spd_to_uv(float(drct), float(sknt))
        else:
            u, v = float("nan"), float("nan")
        p_list.append(float(pres))
        z_list.append(float(hght) if hght is not None else float("nan"))
        t_list.append(float(temp))
        td_list.append(dwpt_val)
        u_list.append(u)
        v_list.append(v)

    if len(p_list) < 3:
        raise ValueError("IEM RAOB profile had fewer than 3 valid levels.")

    p_arr = np.asarray(p_list, dtype=np.float64)
    order = np.argsort(p_arr)[::-1]
    _, uniq_idx = np.unique(p_arr[order], return_index=True)
    idx = order[np.sort(uniq_idx)]
    u_arr = np.asarray(u_list, dtype=np.float64)[idx]
    v_arr = np.asarray(v_list, dtype=np.float64)[idx]
    has_wind = int(np.sum(np.isfinite(u_arr) & np.isfinite(v_arr))) >= 2

    return SoundingProfile(
        source="IEM RAOB (Wyoming Mirror)",
        station_id=station_id or str(profiles[0].get("station", "UNKNOWN")),
        station_name=station_name or f"WMO {station_id}",
        lat=lat,
        lon=lon,
        valid_time=valid_time or str(profiles[0].get("valid", "")),
        init_time=None,
        p_hpa=[round(float(p_arr[i]), 1) for i in idx],
        t_c=[round(float(t_list[i]), 2) for i in idx],
        td_c=[round(float(td_list[i]), 2) if np.isfinite(td_list[i]) else float("nan") for i in idx],
        z_m=[round(float(z_list[i]), 1) if np.isfinite(z_list[i]) else float("nan") for i in idx],
        u_ms=[round(float(x), 2) if np.isfinite(x) else float("nan") for x in u_arr] if has_wind else None,
        v_ms=[round(float(x), 2) if np.isfinite(x) else float("nan") for x in v_arr] if has_wind else None,
    )


def _wind_dir_spd_ms_to_uv(drct_deg: float, spd_ms: float) -> tuple[float, float]:
    """Convert meteorological wind direction (degrees from) and speed (m/s) to (u, v) in m/s."""
    rad = math.radians(drct_deg)
    return -spd_ms * math.sin(rad), -spd_ms * math.cos(rad)


def parse_wyoming_csv(
    csv_text: str,
    station_id: str = "",
    station_name: str = "",
    valid_time: str = "",
    lat: float | None = None,
    lon: float | None = None,
) -> SoundingProfile:
    """Parse a University of Wyoming WSGI TEXT:CSV response into a SoundingProfile."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("Wyoming CSV response had no header row.")

    p_list: list[float] = []
    z_list: list[float] = []
    t_list: list[float] = []
    td_list: list[float] = []
    u_list: list[float] = []
    v_list: list[float] = []

    for row in reader:
        norm = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in row.items() if k}
        pres = _parse_float_token(norm.get("pressure_hpa", ""))
        temp = _parse_float_token(norm.get("temperature_c", ""))
        if pres is None or temp is None or pres <= 10.0 or pres > 1100.0:
            continue

        if lat is None:
            row_lat = _parse_float_token(norm.get("latitude", ""))
            if row_lat is not None:
                lat = row_lat
        if lon is None:
            row_lon = _parse_float_token(norm.get("longitude", ""))
            if row_lon is not None:
                lon = row_lon

        hght = _parse_float_token(norm.get("geopotential height_m", ""))
        dwpt = _parse_float_token(norm.get("dew point temperature_c", ""))
        drct = _parse_float_token(norm.get("wind direction_degree", ""))
        spd_ms = _parse_float_token(norm.get("wind speed_m/s", ""))

        hght_val = float(hght) if hght is not None else float("nan")
        dwpt_val = min(float(dwpt), float(temp)) if dwpt is not None else float("nan")
        if drct is not None and spd_ms is not None and 0.0 <= drct <= 360.0 and 0.0 <= spd_ms <= 200.0:
            u, v = _wind_dir_spd_ms_to_uv(drct, spd_ms)
        else:
            u, v = float("nan"), float("nan")

        p_list.append(pres)
        z_list.append(hght_val)
        t_list.append(temp)
        td_list.append(dwpt_val)
        u_list.append(u)
        v_list.append(v)

    if len(p_list) < 3:
        raise ValueError("Wyoming CSV response contained fewer than 3 valid levels.")

    p_arr = np.asarray(p_list, dtype=np.float64)
    order = np.argsort(p_arr)[::-1]
    _, uniq_idx = np.unique(p_arr[order], return_index=True)
    idx = order[np.sort(uniq_idx)]
    u_arr = np.asarray(u_list, dtype=np.float64)[idx]
    v_arr = np.asarray(v_list, dtype=np.float64)[idx]
    has_wind = int(np.sum(np.isfinite(u_arr) & np.isfinite(v_arr))) >= 2

    return SoundingProfile(
        source="Wyoming Radiosonde (CSV)",
        station_id=station_id or "UNKNOWN",
        station_name=station_name or f"WMO {station_id}",
        lat=0.0 if lat is None else float(lat),
        lon=0.0 if lon is None else float(lon),
        valid_time=valid_time,
        init_time=None,
        p_hpa=[round(float(p_arr[i]), 1) for i in idx],
        t_c=[round(float(t_list[i]), 2) for i in idx],
        td_c=[round(float(td_list[i]), 2) if np.isfinite(td_list[i]) else float("nan") for i in idx],
        z_m=[round(float(z_list[i]), 1) if np.isfinite(z_list[i]) else float("nan") for i in idx],
        u_ms=[round(float(x), 2) if np.isfinite(x) else float("nan") for x in u_arr] if has_wind else None,
        v_ms=[round(float(x), 2) if np.isfinite(x) else float("nan") for x in v_arr] if has_wind else None,
    )


def fetch_wyoming_sounding(
    stnm: str,
    valid_dt: datetime,
    region: str = "naconf",
    station_name: str = "",
    lat: float | None = None,
    lon: float | None = None,
    cache_dir: Path | None = None,
    timeout: float = 20.0,
    use_cache: bool = True,
) -> SoundingProfile:
    """Fetch a radiosonde profile from University of Wyoming WSGI CSV API with cache and IEM fallback."""
    if valid_dt.tzinfo is None:
        valid_dt = valid_dt.replace(tzinfo=timezone.utc)
    else:
        valid_dt = valid_dt.astimezone(timezone.utc)

    stnm_clean = stnm.strip()
    stamp = valid_dt.strftime("%Y%m%d%H")
    valid_iso = valid_dt.strftime("%Y-%m-%dT%H:00Z")
    cdir = cache_dir or DEFAULT_CACHE_DIR
    cache_file = cdir / f"{stnm_clean}_{stamp}.json"

    if use_cache and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            return SoundingProfile.from_dict(cached)
        except Exception:
            pass

    station_meta = next((s for s in WMO_STATIONS if s["stnm"] == stnm_clean), None)
    icao_code: str | None = None
    if station_meta:
        station_name = station_name or station_meta["name"]
        region = region or station_meta["region"]
        if lat is None:
            lat = float(station_meta["lat"])
        if lon is None:
            lon = float(station_meta["lon"])
        icao_code = station_meta.get("icao")

    wyoming_url = "https://weather.uwyo.edu/wsgi/sounding"
    dt_param = valid_dt.strftime("%Y-%m-%d %H:00:00")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    last_err: Exception | None = None
    profile: SoundingProfile | None = None

    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for src_opt in ("FM35", "BUFR"):
            if profile is not None:
                break
            params = {
                "datetime": dt_param,
                "id": stnm_clean,
                "src": src_opt,
                "type": "TEXT:CSV",
            }
            got_not_found = False
            for attempt in range(4):
                try:
                    resp = client.get(wyoming_url, params=params)
                    if resp.status_code == 200 and "pressure_hPa" in resp.text:
                        try:
                            profile = parse_wyoming_csv(
                                resp.text,
                                station_id=stnm_clean,
                                station_name=station_name,
                                valid_time=valid_iso,
                                lat=lat,
                                lon=lon,
                            )
                            break
                        except ValueError as exc:
                            last_err = exc
                            got_not_found = True
                            break
                    if resp.status_code == 503 and attempt < 3:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    last_err = RuntimeError(f"Wyoming ({src_opt}) HTTP {resp.status_code}: {resp.text[:120].strip()}")
                    if resp.status_code in (200, 400, 404):
                        got_not_found = True
                    break
                except Exception as exc:
                    last_err = exc
                    break
            if not got_not_found:
                break

        if profile is None and icao_code:
            try:
                iem_url = "https://mesonet.agron.iastate.edu/json/raob.py"
                iem_resp = client.get(
                    iem_url,
                    params={"ts": valid_iso, "station": icao_code},
                )
                if iem_resp.status_code == 200:
                    profile = parse_iem_json(
                        iem_resp.json(),
                        station_id=stnm_clean,
                        station_name=station_name,
                        valid_time=valid_iso,
                        lat=lat,
                        lon=lon,
                    )
            except Exception as exc:
                last_err = exc

    if profile is None:
        raise RuntimeError(
            f"Could not fetch radiosonde for WMO {stnm_clean} at {valid_iso}: {last_err}"
        )

    try:
        cdir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    except Exception:
        pass

    return profile


def make_demo_scenario(
    scenario_id: str = "plains_24h",
) -> tuple[SoundingProfile, SoundingProfile, SoundingProfile]:
    """Build a realistic offline (observed, forecast, persistence) sounding triplet for demos."""
    p_obs = [
        975.0, 950.0, 925.0, 880.0, 850.0, 800.0, 750.0, 700.0,
        600.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0,
    ]
    p_fcst = [975.0, 925.0, 850.0, 700.0, 600.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0]

    valid_dt = datetime(2026, 5, 18, 12, 0, tzinfo=timezone.utc)
    valid_iso = valid_dt.strftime("%Y-%m-%dT%H:00Z")

    def _station_by_id(stnm: str) -> dict[str, Any]:
        return next(s for s in WMO_STATIONS if s["stnm"] == stnm)

    if scenario_id == "europe_48h":
        st = _station_by_id("10393")
        init_iso = (valid_dt - timedelta(hours=48)).strftime("%Y-%m-%dT%H:00Z")
        t_obs = [1.5, 0.2, 2.8, 3.6, 2.1, -0.8, -4.2, -8.1, -16.4, -25.8, -37.2, -50.1, -56.4, -58.0, -56.2, -55.8]
        td_obs = [0.6, -0.5, -2.0, -5.5, -6.4, -9.2, -13.0, -17.5, -26.0, -35.5, -47.0, -60.0, -66.0, -68.0, -69.0, -70.0]
        z_obs = [310, 520, 740, 1140, 1420, 1910, 2430, 2970, 4170, 5510, 7110, 9060, 10240, 11660, 13470, 16050]
        u_obs = [3.0, 5.5, 9.0, 12.0, 14.5, 16.5, 19.0, 22.0, 27.5, 34.0, 42.0, 49.0, 46.0, 36.0, 24.0, 15.0]
        v_obs = [-2.0, -3.0, -4.5, -5.0, -4.0, -3.0, -1.5, 0.5, 3.0, 5.5, 7.0, 6.0, 4.0, 2.0, 1.0, 0.0]
        fcst_dt_bias = [0.9, -1.4, -0.5, 0.8, 1.1, 1.3, 1.0, 0.6, 0.4, 0.5, 0.2, -0.1]
        fcst_dtd_bias = [0.4, 1.6, 1.9, 1.5, 1.1, 0.9, 0.7, 0.5, 0.4, 0.2, 0.1, 0.0]
        fcst_du = [-0.8, -1.8, -2.5, -2.0, -1.5, -2.2, -3.1, -3.8, -2.6, -1.4, -0.8, -0.5]
        fcst_dv = [0.6, 1.2, 1.8, 1.4, 1.0, 1.5, 2.0, 2.5, 1.8, 1.0, 0.5, 0.2]
        fcst_dz = [4, 7, 10, 14, 18, 24, 28, 30, 26, 20, 15, 10]
        fcst_name = "ECMWF IFS (+48h)"
    elif scenario_id == "desert_12h":
        st = _station_by_id("41217")
        init_iso = (valid_dt - timedelta(hours=12)).strftime("%Y-%m-%dT%H:00Z")
        t_obs = [38.2, 35.8, 33.4, 29.2, 26.5, 21.6, 16.5, 11.4, 1.2, -8.5, -20.4, -35.8, -44.2, -54.1, -66.5, -76.2]
        td_obs = [18.5, 14.0, 8.5, 3.0, 0.5, -4.0, -8.5, -13.0, -21.0, -29.5, -39.0, -50.0, -57.0, -65.0, -76.0, -84.0]
        z_obs = [280, 515, 760, 1210, 1520, 2060, 2630, 3230, 4550, 6030, 7770, 9870, 11140, 12650, 14510, 16920]
        u_obs = [-4.0, -3.5, -2.0, 0.5, 2.5, 5.0, 8.0, 11.5, 16.0, 21.0, 26.5, 31.0, 29.0, 22.0, 14.0, 6.0]
        v_obs = [3.0, 2.5, 1.5, 0.5, -0.5, -1.0, -1.5, -2.0, -2.5, -2.0, -1.0, 0.5, 1.0, 0.5, 0.0, -0.5]
        fcst_dt_bias = [-0.5, -0.4, -0.3, 0.2, 0.3, 0.4, 0.3, 0.2, 0.1, -0.2, -0.3, -0.2]
        fcst_dtd_bias = [-1.1, -0.8, -0.6, 0.5, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0]
        fcst_du = [0.5, 0.6, 0.8, 0.9, 1.1, 1.3, 1.4, 1.6, 1.2, 0.9, 0.6, 0.3]
        fcst_dv = [-0.4, -0.5, -0.6, -0.7, -0.6, -0.5, -0.4, -0.6, -0.5, -0.4, -0.2, -0.1]
        fcst_dz = [-2, -3, -4, -3, -2, 3, 5, 6, 5, 4, 3, 2]
        fcst_name = "ICON Global (+12h)"
    elif scenario_id == "analysis_0h":
        st = _station_by_id("72476")
        init_iso = valid_iso
        t_obs = [14.0, 12.2, 10.5, 7.8, 5.6, 1.8, -2.1, -6.4, -14.8, -24.2, -35.8, -48.6, -55.2, -57.8, -56.4, -55.9]
        td_obs = [2.5, 1.0, -0.5, -2.8, -4.5, -7.8, -11.4, -15.6, -24.0, -33.0, -44.5, -57.0, -64.0, -67.0, -68.0, -69.0]
        z_obs = [310, 530, 760, 1180, 1475, 1980, 2515, 3075, 4300, 5675, 7305, 9290, 10490, 11930, 13760, 16320]
        u_obs = [2.0, 3.5, 5.5, 8.0, 10.5, 13.0, 16.5, 20.0, 25.0, 31.0, 38.0, 44.0, 41.0, 32.0, 21.0, 12.0]
        v_obs = [1.5, 2.0, 2.5, 3.0, 3.2, 2.8, 2.0, 1.0, -0.5, -1.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.0]
        fcst_dt_bias = [0.15, 0.12, -0.1, 0.08, 0.1, 0.12, 0.09, -0.05, 0.06, 0.08, 0.05, 0.04]
        fcst_dtd_bias = [0.25, -0.2, 0.18, 0.22, 0.15, 0.1, 0.12, 0.08, 0.05, 0.04, 0.03, 0.02]
        fcst_du = [0.2, 0.25, -0.2, 0.3, 0.25, 0.35, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1]
        fcst_dv = [-0.15, 0.1, 0.2, -0.15, 0.2, 0.25, 0.2, 0.15, 0.1, 0.1, 0.05, 0.05]
        fcst_dz = [1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 1, 1]
        fcst_name = "GFS 0h Analysis (f000)"
    else:
        st = _station_by_id("72357")
        init_iso = (valid_dt - timedelta(hours=24)).strftime("%Y-%m-%dT%H:00Z")
        t_obs = [24.8, 22.6, 20.4, 19.2, 18.6, 14.5, 10.2, 5.8, -3.6, -13.5, -25.4, -40.2, -48.6, -56.4, -63.0, -66.5]
        td_obs = [19.6, 18.4, 17.2, 14.5, 10.4, 2.5, -4.0, -9.5, -18.0, -27.5, -39.0, -52.0, -59.5, -66.0, -72.0, -75.0]
        z_obs = [362, 590, 825, 1265, 1560, 2080, 2635, 3220, 4510, 5950, 7650, 9700, 10940, 12420, 14280, 16780]
        u_obs = [-3.0, -1.5, 1.0, 5.0, 8.5, 12.5, 16.5, 20.5, 26.0, 32.0, 38.5, 45.0, 42.0, 34.0, 23.0, 14.0]
        v_obs = [7.5, 11.0, 14.5, 16.0, 14.0, 10.5, 7.5, 5.5, 3.5, 2.0, 1.5, 2.0, 1.5, 0.5, 0.0, -0.5]
        fcst_dt_bias = [0.6, 0.9, -0.8, -0.4, 0.5, 0.7, 0.6, 0.4, 0.3, 0.2, -0.2, -0.3]
        fcst_dtd_bias = [-1.2, -1.8, -2.6, -1.4, -0.8, -0.5, -0.4, -0.2, -0.1, 0.0, 0.0, 0.0]
        fcst_du = [0.8, 1.4, 2.2, 1.6, 1.2, 1.8, 2.5, 3.1, 2.4, 1.5, 0.9, 0.5]
        fcst_dv = [-1.4, -2.8, -3.5, -2.2, -1.5, -1.2, -1.0, -1.2, -0.9, -0.6, -0.4, -0.2]
        fcst_dz = [3, 5, 8, 10, 12, 16, 19, 21, 18, 14, 10, 7]
        fcst_name = "GFS 0.25° (+24h)"

    obs = SoundingProfile(
        source="Wyoming Radiosonde (Demo)",
        station_id=st["stnm"],
        station_name=st["name"],
        lat=st["lat"],
        lon=st["lon"],
        valid_time=valid_iso,
        init_time=None,
        p_hpa=p_obs,
        t_c=t_obs,
        td_c=td_obs,
        z_m=z_obs,
        u_ms=u_obs,
        v_ms=v_obs,
    )

    log_obs = np.log(np.asarray(p_obs, dtype=np.float64)[::-1])
    log_fcst = np.log(np.asarray(p_fcst, dtype=np.float64))

    def _interp_obs(arr: list[float]) -> np.ndarray:
        return np.interp(log_fcst, log_obs, np.asarray(arr, dtype=np.float64)[::-1])

    t_fcst = (_interp_obs(t_obs) + np.asarray(fcst_dt_bias)).tolist()
    td_fcst = np.minimum(_interp_obs(td_obs) + np.asarray(fcst_dtd_bias), np.asarray(t_fcst)).tolist()
    z_fcst = (_interp_obs(z_obs) + np.asarray(fcst_dz)).tolist()
    u_fcst = (_interp_obs(u_obs) + np.asarray(fcst_du)).tolist()
    v_fcst = (_interp_obs(v_obs) + np.asarray(fcst_dv)).tolist()

    fcst = SoundingProfile(
        source=fcst_name,
        station_id=st["stnm"],
        station_name=st["name"],
        lat=st["lat"],
        lon=st["lon"],
        valid_time=valid_iso,
        init_time=init_iso,
        p_hpa=p_fcst,
        t_c=[round(float(x), 2) for x in t_fcst],
        td_c=[round(float(x), 2) for x in td_fcst],
        z_m=[round(float(x), 1) for x in z_fcst],
        u_ms=[round(float(x), 2) for x in u_fcst],
        v_ms=[round(float(x), 2) for x in v_fcst],
    )

    p_bias_t = np.linspace(-3.2, 1.8, len(p_fcst))
    p_bias_td = np.linspace(-4.5, 2.2, len(p_fcst))
    persistence = SoundingProfile(
        source="Persistence (Previous 24h Balloon)",
        station_id=st["stnm"],
        station_name=st["name"],
        lat=st["lat"],
        lon=st["lon"],
        valid_time=valid_iso,
        init_time=(valid_dt - timedelta(hours=24)).strftime("%Y-%m-%dT%H:00Z"),
        p_hpa=p_fcst,
        t_c=[round(float(x), 2) for x in (_interp_obs(t_obs) + p_bias_t)],
        td_c=[round(float(x), 2) for x in np.minimum(_interp_obs(td_obs) + p_bias_td, _interp_obs(t_obs) + p_bias_t)],
        z_m=[round(float(x), 1) for x in (_interp_obs(z_obs) + np.linspace(-25, 45, len(p_fcst)))],
        u_ms=[round(float(x), 2) for x in (_interp_obs(u_obs) - 4.0)],
        v_ms=[round(float(x), 2) for x in (_interp_obs(v_obs) + 3.5)],
    )

    return obs, fcst, persistence
