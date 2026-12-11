"""Unit tests for Wyoming radiosonde parsing and vertical forecast skill scoring."""

from __future__ import annotations

import math

import pytest

from MetPlot.verification import (
    DEMO_SCENARIOS,
    SoundingProfile,
    compute_sounding_skill,
    find_nearest_station,
    make_demo_scenario,
    parse_iem_json,
    parse_wyoming_csv,
    parse_wyoming_text,
)

SAMPLE_WYOMING_CSV = """time,longitude,latitude,pressure_hPa,geopotential height_m,temperature_C,dew point temperature_C,ice point temperature_C,relative humidity_%,humidity wrt ice_%,mixing ratio_g/kg,wind direction_degree,wind speed_m/s
2026-12-05 23:34:00, 54.6500,24.4300,1013.0,   27, 20.8, 16.8, 16.8, 78, 78,11.96,180, 1.5
2026-12-05 23:34:00, 54.6500,24.4300, 850.0, 1520, 14.2,  4.0,  4.0, 50, 50, 5.90,270, 8.0
2026-12-05 23:34:00, 54.6500,24.4300, 500.0, 5880, -9.5,-24.0,-22.0, 30, 35, 1.10,270,22.0
"""

SAMPLE_WYOMING_HTML = """
<H2>72357 OUN Norman Observations at 12Z 18 May 2026</H2>
<PRE>
-----------------------------------------------------------------------------
   PRES   HGHT   TEMP   DWPT   RELH   MIXR   DRCT   SKNT   THTA   THTE   THTV
    hPa     m      C      C      %    g/kg    deg   knot     K      K      K
-----------------------------------------------------------------------------
  975.0    362   24.0   19.0     74  14.20    180     10  299.3  341.0  301.8
  850.0   1560   18.0   10.0     59   9.10    210     25  305.0  332.0  306.7
  700.0   3220    6.0   -9.0     33   2.80    250     35  309.5  318.2  310.0
  500.0   5950  -13.5  -27.5     30   0.80    270     50  316.8  319.5  316.9
  300.0   9700  -40.0  -52.0     28   0.10    270     70  328.9  329.3  328.9
</PRE>
<PRE>
Station information and sounding indices
Station number: 72357
Station latitude: 35.18
Station longitude: -97.44
</PRE>
"""


def test_parse_wyoming_csv_extracts_levels_and_wind_ms() -> None:
    prof = parse_wyoming_csv(SAMPLE_WYOMING_CSV, station_id="41217", valid_time="2026-12-06T00:00Z")
    assert prof.station_id == "41217"
    assert math.isclose(prof.lat, 24.43, abs_tol=1e-2)
    assert math.isclose(prof.lon, 54.65, abs_tol=1e-2)
    assert prof.p_hpa == [1013.0, 850.0, 500.0]
    assert prof.t_c[0] == 20.8
    assert prof.u_ms is not None and prof.v_ms is not None
    assert math.isclose(prof.v_ms[0], 1.5, abs_tol=0.05)
    assert math.isclose(prof.u_ms[1], 8.0, abs_tol=0.05)


def test_parse_wyoming_text_extracts_levels_and_metadata() -> None:
    prof = parse_wyoming_text(SAMPLE_WYOMING_HTML, valid_time="2026-05-18T12:00Z")
    assert prof.station_id == "72357"
    assert math.isclose(prof.lat, 35.18, abs_tol=1e-2)
    assert math.isclose(prof.lon, -97.44, abs_tol=1e-2)
    assert prof.p_hpa == [975.0, 850.0, 700.0, 500.0, 300.0]
    assert prof.t_c[0] == 24.0
    assert prof.td_c[1] == 10.0
    assert prof.u_ms is not None and prof.v_ms is not None
    assert math.isclose(prof.u_ms[0], 0.0, abs_tol=0.05)
    assert prof.v_ms[0] > 5.0


def test_parse_iem_json_extracts_profile() -> None:
    payload = {
        "profiles": [
            {
                "station": "72357",
                "valid": "2026-05-18T12:00:00Z",
                "profile": [
                    {"pres": 500.0, "hght": 5950.0, "tmpc": -13.5, "dwpc": -27.5, "drct": 270, "sknt": 50},
                    {"pres": 850.0, "hght": 1560.0, "tmpc": 18.0, "dwpc": 10.0, "drct": 180, "sknt": 20},
                    {"pres": 975.0, "hght": 362.0, "tmpc": 24.0, "dwpc": 19.0, "drct": 180, "sknt": 10},
                ],
            }
        ]
    }
    prof = parse_iem_json(payload)
    assert prof.p_hpa == [975.0, 850.0, 500.0]
    assert prof.u_ms is not None and prof.v_ms is not None


def test_find_nearest_station_matches_norman() -> None:
    nearest = find_nearest_station(35.2, -97.4)
    assert nearest["stnm"] == "72357"
    assert nearest["distance_km"] < 15.0


def test_compute_sounding_skill_perfect_match_scores_100() -> None:
    obs, _, _ = make_demo_scenario("plains_24h")
    perfect_fcst = SoundingProfile(
        source="Perfect Model (+24h)",
        station_id=obs.station_id,
        station_name=obs.station_name,
        lat=obs.lat,
        lon=obs.lon,
        valid_time="2026-05-18T12:00Z",
        init_time="2026-05-17T12:00Z",
        p_hpa=list(obs.p_hpa),
        t_c=list(obs.t_c),
        td_c=list(obs.td_c),
        z_m=list(obs.z_m),
        u_ms=list(obs.u_ms or []),
        v_ms=list(obs.v_ms or []),
    )
    res = compute_sounding_skill(obs, perfect_fcst)
    assert res["composite_score"] == 100.0
    assert res["grade"] == "A+"
    assert res["temperature"]["rmse"] == 0.0
    assert res["wind"]["rmsve_ms"] == 0.0
    assert res["lead_hours"] == 24.0
    assert res["is_analysis"] is False


@pytest.mark.parametrize("scenario_id", list(DEMO_SCENARIOS.keys()))
def test_all_demo_scenarios_score_cleanly(scenario_id: str) -> None:
    obs, fcst, persistence = make_demo_scenario(scenario_id)
    res = compute_sounding_skill(obs, fcst, persistence=persistence)
    assert 0.0 <= res["composite_score"] <= 100.0
    assert res["n_levels"] >= 8
    assert res["temperature"]["rmse"] is not None
    assert res["wind"]["rmsve_ms"] is not None
    assert res["time_mismatch_hours"] == 0.0
    if scenario_id == "analysis_0h":
        assert res["is_analysis"] is True
        assert res["lead_warning"] is not None
    else:
        assert res["is_analysis"] is False
        assert res["lead_hours"] > 0


def test_time_mismatch_triggers_warning() -> None:
    obs, fcst, _ = make_demo_scenario("plains_24h")
    fcst.valid_time = "2026-05-18T18:00Z"
    res = compute_sounding_skill(obs, fcst)
    assert res["time_mismatch_hours"] == 6.0
    assert res["lead_warning"] is not None
    assert "mismatch" in res["lead_warning"].lower()
