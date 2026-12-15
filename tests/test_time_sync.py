"""Unit tests for timestamp-based multi-layer timeline synchronization."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from GUI.time_sync import (
    build_layer_time_map,
    parse_time_label_ms,
    resolve_master_timeline,
)


def _hourly_labels(start: datetime, count: int, step_hours: int) -> list[str]:
    return [
        (start + timedelta(hours=i * step_hours)).strftime("%Y-%m-%d %H:%M UTC")
        for i in range(count)
    ]


def test_parse_time_label_ms_handles_standard_and_non_calendar_formats():
    t1 = parse_time_label_ms("2026-12-05 00:00 UTC")
    t2 = parse_time_label_ms("2026-12-05")
    t3 = parse_time_label_ms("2026-12-05T00:00:00Z")
    assert t1 is not None and t1 == t2 == t3
    assert parse_time_label_ms("Single Frame") is None
    assert parse_time_label_ms("+6h") is None
    assert parse_time_label_ms("") is None


def test_daily_mean_under_3hourly_gpm_holds_matching_day():
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    gpm_3h = _hourly_labels(start, 208, 3)
    daily_17 = _hourly_labels(start, 17, 24)

    tmap = build_layer_time_map(gpm_3h, daily_17, mode="auto")
    assert tmap is not None
    assert len(tmap) == 208
    assert tmap[0:8] == [0] * 8
    assert tmap[8:16] == [1] * 8
    assert tmap[16:24] == [2] * 8
    assert tmap[128:136] == [16] * 8
    assert tmap[-1] == 16


def test_3hourly_gpm_under_daily_mean_clock_picks_matching_day():
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    gpm_3h = _hourly_labels(start, 208, 3)
    daily_17 = _hourly_labels(start, 17, 24)

    tmap = build_layer_time_map(daily_17, gpm_3h, mode="auto")
    assert tmap == [i * 8 for i in range(17)]


def test_identical_timelines_return_none_and_index_mode_clamps():
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    times = _hourly_labels(start, 10, 6)
    assert build_layer_time_map(times, list(times), mode="auto") is None

    daily = _hourly_labels(start, 3, 24)
    assert build_layer_time_map(times, daily, mode="index") == [0, 1, 2, 2, 2, 2, 2, 2, 2, 2]


def test_nearest_mode_picks_closest_timestamp():
    master = ["2026-12-01 00:00 UTC", "2026-12-01 10:00 UTC", "2026-12-01 15:00 UTC"]
    layer = ["2026-12-01 00:00 UTC", "2026-12-02 00:00 UTC"]
    assert build_layer_time_map(master, layer, mode="nearest") == [0, 0, 1]
    assert build_layer_time_map(master, layer, mode="floor") == [0, 0, 0]


def test_non_calendar_labels_fall_back_to_clamped_index():
    master = [f"+{i}h" for i in range(5)]
    layer = ["+0h", "+24h"]
    assert build_layer_time_map(master, layer, mode="auto") == [0, 1, 1, 1, 1]


def test_resolve_master_timeline_detects_mismatch_and_honors_clock_id():
    start = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    times_by_var = {
        "gh500": _hourly_labels(start, 208, 3),
        "t2m_daily_diff": _hourly_labels(start, 17, 24),
    }
    layers = [
        {"id": "L1", "type": "scalar", "varKey": "t2m_daily_diff"},
        {"id": "L2", "type": "scalar", "varKey": "gh500"},
    ]

    cid, mtimes, mismatch = resolve_master_timeline(layers, lambda k: times_by_var.get(k, []), clock_id="auto")
    assert cid == "L2"
    assert len(mtimes) == 208
    assert mismatch is True

    cid2, mtimes2, mismatch2 = resolve_master_timeline(layers, lambda k: times_by_var.get(k, []), clock_id="L1")
    assert cid2 == "L1"
    assert len(mtimes2) == 17
    assert mismatch2 is True
