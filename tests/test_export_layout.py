"""Unit tests for single- and multi-view export layout calculations."""

from __future__ import annotations

import sys
from pathlib import Path

GUI_DIR = str(Path(__file__).resolve().parent.parent / "GUI")
if GUI_DIR not in sys.path:
    sys.path.insert(0, GUI_DIR)

from pages.plot_dialogs import compute_multiview_export_layout  # noqa: E402


def test_side_by_side_fill_and_padded_aspect():
    fill = compute_multiview_export_layout(1920, 1080, view_count=2, cols=2, gap=8, pane_fit="fill")
    assert (fill["total_w"], fill["total_h"]) == (1920, 1080)
    assert (fill["pane_w"], fill["pane_h"]) == (956, 1080)
    assert fill["gap"] == 8

    pad_16_9 = compute_multiview_export_layout(1920, 1080, view_count=2, cols=2, gap=8, pane_fit="pad_16_9")
    assert (pad_16_9["total_w"], pad_16_9["total_h"]) == (1920, 1080)
    assert pad_16_9["pane_w"] == 956
    assert pad_16_9["pane_h"] == 538
    assert 1.75 <= pad_16_9["aspect"] <= 1.80

    pad_4_3 = compute_multiview_export_layout(1920, 1080, view_count=2, cols=2, gap=8, pane_fit="pad_4_3")
    assert pad_4_3["pane_w"] == 956
    assert pad_4_3["pane_h"] == 716
    assert 1.32 <= pad_4_3["aspect"] <= 1.35


def test_stacked_2x1_tall_and_padded_1080p():
    tall = compute_multiview_export_layout(1280, 1440, view_count=2, cols=1, gap=8, pane_fit="fill")
    assert (tall["total_w"], tall["total_h"]) == (1280, 1440)
    assert (tall["pane_w"], tall["pane_h"]) == (1280, 716)

    padded = compute_multiview_export_layout(1920, 1080, view_count=2, cols=1, gap=8, pane_fit="pad_16_9")
    assert padded["pane_h"] == 536
    assert padded["pane_w"] == 952
    assert 1.75 <= padded["aspect"] <= 1.80


def test_odd_custom_dimensions_round_to_even_pixels():
    info = compute_multiview_export_layout(1921, 1081, view_count=1, cols=1, gap=8, pane_fit="pad_16_9")
    assert info["total_w"] == 1920 and info["total_h"] == 1080
    assert info["pane_w"] % 2 == 0 and info["pane_h"] % 2 == 0
    assert info["gap"] == 0


def test_window_mode_returns_zero_dimensions():
    info = compute_multiview_export_layout(0, 0, view_count=2, cols=2, gap=8, pane_fit="fill")
    assert info["total_w"] == 0 and info["total_h"] == 0
    assert info["pane_w"] == 0 and info["pane_h"] == 0
    assert info["gap"] == 8
