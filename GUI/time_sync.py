"""Timestamp-based multi-layer time synchronization for MetPlot."""

from __future__ import annotations

import bisect
from datetime import datetime, timezone
from typing import Any, Callable


TIME_MATCH_OPTIONS: dict[str, str] = {
    "auto": "Auto (Hold coarser / Nearest finer)",
    "floor": "Step / Hold (Floor)",
    "nearest": "Nearest Timestamp",
    "index": "Raw Step Index",
}

_TIME_LABEL_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M UTC",
    "%Y-%m-%d %H:%M:%S UTC",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%d",
)


def parse_time_label_ms(label: str) -> int | None:
    """Parse a calendar time label into UTC epoch milliseconds, or None if non-calendar."""
    text = str(label or "").strip()
    if not text or text == "Single Frame":
        return None
    clean = text[:-1] if text.endswith("Z") else text
    for fmt in _TIME_LABEL_FORMATS:
        try:
            dt = datetime.strptime(clean, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    try:
        iso_clean = clean.replace(" UTC", "").replace(" ", "T")
        dt = datetime.fromisoformat(iso_clean)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return None


def build_layer_time_map(
    master_times: list[str],
    layer_times: list[str],
    mode: str = "auto",
) -> list[int] | None:
    """Map each master timeline step to a matching layer time index by calendar timestamp.

    Returns None when the mapping is the exact identity [0..M-1] so callers can omit redundant maps.
    """
    m_len = len(master_times)
    l_len = len(layer_times)
    if m_len == 0:
        return None
    if l_len <= 1:
        return None if m_len == 1 else [0] * m_len
    if master_times == layer_times:
        return None

    mode_norm = str(mode or "auto").strip().lower()
    if mode_norm == "index":
        mapped = [min(i, l_len - 1) for i in range(m_len)]
        return None if mapped == list(range(m_len)) else mapped

    master_ms = [parse_time_label_ms(t) for t in master_times]
    layer_ms = [parse_time_label_ms(t) for t in layer_times]
    if any(t is None for t in master_ms) or any(t is None for t in layer_ms):
        mapped = [min(i, l_len - 1) for i in range(m_len)]
        return None if mapped == list(range(m_len)) else mapped

    eff_mode = ("floor" if l_len < m_len else "nearest") if mode_norm == "auto" else mode_norm
    pairs = sorted((int(ms), idx) for idx, ms in enumerate(layer_ms))
    sorted_ms = [p[0] for p in pairs]
    sorted_idx = [p[1] for p in pairs]

    mapped: list[int] = []
    if eff_mode == "floor":
        for t in master_ms:
            pos = bisect.bisect_right(sorted_ms, int(t)) - 1
            pos = max(0, min(l_len - 1, pos))
            mapped.append(sorted_idx[pos])
    else:
        for t in master_ms:
            t_i = int(t)
            pos = bisect.bisect_left(sorted_ms, t_i)
            if pos <= 0:
                mapped.append(sorted_idx[0])
            elif pos >= l_len:
                mapped.append(sorted_idx[l_len - 1])
            else:
                prev_ms = sorted_ms[pos - 1]
                next_ms = sorted_ms[pos]
                if (t_i - prev_ms) <= (next_ms - t_i):
                    mapped.append(sorted_idx[pos - 1])
                else:
                    mapped.append(sorted_idx[pos])

    return None if mapped == list(range(m_len)) else mapped


def resolve_master_timeline(
    layers: list[dict[str, Any]],
    var_times_lookup: Callable[[str | None], list[str]],
    clock_id: str = "auto",
) -> tuple[str | None, list[str], bool]:
    """Select the master clock layer and its time labels, plus whether layers have mismatched timelines."""
    candidates: list[tuple[str, list[str]]] = []
    for layer in layers:
        if layer.get("type") == "trajectory":
            continue
        vk = layer.get("varKey") if layer.get("type") == "scalar" else layer.get("uVarKey")
        times = list(var_times_lookup(vk) or [])
        if times:
            candidates.append((str(layer["id"]), times))

    if not candidates:
        return (None, [], False)

    first_times = candidates[0][1]
    has_mismatch = any(t != first_times for _, t in candidates[1:])

    if clock_id and clock_id != "auto":
        for lid, times in candidates:
            if lid == clock_id:
                return (lid, times, has_mismatch)

    best_id, best_times = max(candidates, key=lambda item: len(item[1]))
    return (best_id, best_times, has_mismatch)
