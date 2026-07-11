"""Unit tests for analytics: zones, line-crossing, dwell and heatmap."""

from __future__ import annotations

import numpy as np
import pytest

from percepta.analytics import (
    DwellTracker,
    Heatmap,
    LineCrossingCounter,
    ZoneCounter,
    point_in_polygon,
    points_in_polygon,
)

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


# --------------------------------------------------------------------------
# point in polygon
# --------------------------------------------------------------------------
def test_point_inside_square():
    assert point_in_polygon((5, 5), SQUARE) is True


def test_point_outside_square():
    assert point_in_polygon((15, 5), SQUARE) is False
    assert point_in_polygon((-1, 5), SQUARE) is False


def test_point_in_concave_polygon():
    # A square with a V-notch cut into the bottom edge (peak at (4, 4)).
    poly = [(0, 0), (4, 4), (8, 0), (8, 8), (0, 8)]
    assert point_in_polygon((4, 6), poly) is True     # in the body -> inside
    assert point_in_polygon((4, 2), poly) is False    # inside the notch -> outside


def test_degenerate_polygon_is_outside():
    assert point_in_polygon((0, 0), [(0, 0), (1, 1)]) is False


def test_points_in_polygon_matches_scalar():
    pts = np.array([[5, 5], [15, 5], [1, 1], [9, 9], [-2, -2]], dtype=float)
    vec = points_in_polygon(pts, SQUARE)
    scalar = np.array([point_in_polygon(p, SQUARE) for p in pts])
    np.testing.assert_array_equal(vec, scalar)


def test_points_in_polygon_empty():
    assert points_in_polygon(np.zeros((0, 2)), SQUARE).shape == (0,)


# --------------------------------------------------------------------------
# ZoneCounter
# --------------------------------------------------------------------------
def test_zone_counter_counts_inside_only():
    zc = ZoneCounter({"z": SQUARE})
    counts = zc.update([(1, 5, 5), (2, 50, 50), (3, 2, 2)])
    assert counts["z"] == 2


def test_zone_counter_tracks_unique_ids():
    zc = ZoneCounter({"z": SQUARE})
    zc.update([(1, 5, 5)])
    zc.update([(1, 5, 5)])   # same id again
    zc.update([(2, 6, 6)])
    assert zc.unique_count("z") == 2
    # last_counts reflects only the most recent frame.
    assert zc.last_counts["z"] == 1


def test_zone_counter_multiple_zones():
    zones = {"left": [(0, 0), (5, 0), (5, 10), (0, 10)],
             "right": [(5, 0), (10, 0), (10, 10), (5, 10)]}
    zc = ZoneCounter(zones)
    counts = zc.update([(1, 2, 5), (2, 8, 5), (3, 9, 1)])
    assert counts == {"left": 1, "right": 2}


# --------------------------------------------------------------------------
# LineCrossingCounter
# --------------------------------------------------------------------------
def test_line_crossing_ab_direction():
    # Horizontal line a->b pointing +x; positive (left) side is y > 0.
    lc = LineCrossingCounter((0, 0), (10, 0))
    assert lc.update(1, (5, -5)) is None       # first observation, negative side
    assert lc.update(1, (5, 5)) == "ab"        # negative -> positive
    assert lc.count_ab == 1
    assert lc.count_ba == 0


def test_line_crossing_ba_direction():
    lc = LineCrossingCounter((0, 0), (10, 0))
    lc.update(1, (5, 5))       # start on the positive side
    assert lc.update(1, (5, -5)) == "ba"       # positive -> negative
    assert lc.count_ba == 1
    assert lc.count_ab == 0


def test_line_crossing_no_double_count_when_stationary():
    lc = LineCrossingCounter((0, 0), (0, 10))
    lc.update(1, (-5, 5))
    lc.update(1, (5, 5))       # crossing
    lc.update(1, (6, 5))       # stays on same side
    lc.update(1, (7, 5))
    assert lc.total == 1


def test_line_crossing_independent_per_track():
    lc = LineCrossingCounter((0, 0), (0, 10))
    lc.update(1, (-5, 5))
    lc.update(2, (5, 5))
    lc.update(1, (5, 5))       # track 1 crosses ab
    lc.update(2, (-5, 5))      # track 2 crosses ba
    assert lc.count_ab == 1
    assert lc.count_ba == 1


def test_line_crossing_point_on_line_does_not_reset():
    lc = LineCrossingCounter((0, 0), (10, 0))
    lc.update(1, (5, -5))      # negative side
    lc.update(1, (5, 0))       # exactly on the line -> ignored
    assert lc.update(1, (5, 5)) == "ab"  # still detected as a full crossing
    assert lc.total == 1


# --------------------------------------------------------------------------
# DwellTracker
# --------------------------------------------------------------------------
def test_dwell_accumulates_frames_and_seconds():
    dw = DwellTracker()
    dw.update([1, 2], dt=0.5)
    dw.update([1], dt=0.5)
    dw.update([1], dt=0.5)
    assert dw.dwell_frames(1) == 3
    assert dw.dwell_frames(2) == 1
    assert dw.dwell_seconds(1) == pytest.approx(1.5)
    assert dw.dwell_seconds(2) == pytest.approx(0.5)


def test_dwell_first_and_last_seen():
    dw = DwellTracker()
    dw.update([1])          # frame 0
    dw.update([2])          # frame 1
    dw.update([1])          # frame 2
    assert dw.first_seen[1] == 0
    assert dw.last_seen[1] == 2
    assert dw.first_seen[2] == 1


def test_dwell_active_over_threshold():
    dw = DwellTracker()
    for _ in range(5):
        dw.update([1], dt=1.0)
    dw.update([2], dt=1.0)
    assert dw.active_over(3.0) == [1]


def test_dwell_unknown_id_is_zero():
    dw = DwellTracker()
    assert dw.dwell_frames(99) == 0
    assert dw.dwell_seconds(99) == 0.0


# --------------------------------------------------------------------------
# Heatmap
# --------------------------------------------------------------------------
def test_heatmap_add_point_increments_cell():
    hm = Heatmap(20, 20)
    hm.add_point(5, 7, weight=2.0)
    assert hm.grid[7, 5] == pytest.approx(2.0)
    assert hm.total == pytest.approx(2.0)


def test_heatmap_ignores_out_of_bounds():
    hm = Heatmap(10, 10)
    hm.add_point(-1, 5)
    hm.add_point(5, 100)
    assert hm.total == 0.0


def test_heatmap_gaussian_splat_peaks_at_center():
    hm = Heatmap(30, 30)
    hm.add_point(15, 15, weight=1.0, radius=4)
    assert hm.total > 1.0                       # splat covers many cells
    assert hm.grid[15, 15] == pytest.approx(hm.grid.max())


def test_heatmap_add_box_uses_center():
    hm = Heatmap(40, 40)
    hm.add_box([10, 10, 20, 20])
    assert hm.grid[15, 15] == pytest.approx(1.0)


def test_heatmap_decay_reduces_grid():
    hm = Heatmap(10, 10, decay=0.5)
    hm.add_point(5, 5, weight=4.0)
    hm.decay_step()
    assert hm.grid[5, 5] == pytest.approx(2.0)


def test_heatmap_normalized_range():
    hm = Heatmap(10, 10)
    hm.add_point(5, 5, weight=3.0)
    hm.add_point(2, 2, weight=1.0)
    norm = hm.normalized()
    assert norm.max() == pytest.approx(1.0)
    assert norm[5, 5] == pytest.approx(1.0)
    assert norm[2, 2] == pytest.approx(1.0 / 3.0)


def test_heatmap_normalized_empty_is_zero():
    hm = Heatmap(5, 5)
    assert hm.normalized().max() == 0.0


def test_heatmap_invalid_size_raises():
    with pytest.raises(ValueError):
        Heatmap(0, 10)
