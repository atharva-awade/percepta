"""Unit tests for the tracker: IoU, association, lifecycle and end-to-end."""

from __future__ import annotations

import numpy as np
import pytest

from percepta.track import (
    Track,
    TrackState,
    Tracker,
    greedy_match,
    hungarian_match,
    iou_matrix,
)


# --------------------------------------------------------------------------
# IoU
# --------------------------------------------------------------------------
def test_iou_identical_boxes_is_one():
    box = np.array([[0, 0, 10, 10]], dtype=float)
    assert iou_matrix(box, box)[0, 0] == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[20, 20, 30, 30]], dtype=float)
    assert iou_matrix(a, b)[0, 0] == pytest.approx(0.0)


def test_iou_half_overlap_value():
    # Two 10x10 boxes overlapping in a 5x10 strip.
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[5, 0, 15, 10]], dtype=float)
    # intersection = 5*10 = 50, union = 100 + 100 - 50 = 150 -> 1/3
    assert iou_matrix(a, b)[0, 0] == pytest.approx(50.0 / 150.0)


def test_iou_matrix_shape_and_empty():
    a = np.zeros((3, 4))
    b = np.zeros((2, 4))
    assert iou_matrix(a, b).shape == (3, 2)
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 2)
    assert iou_matrix(a, np.zeros((0, 4))).shape == (3, 0)


def test_iou_contained_box():
    outer = np.array([[0, 0, 10, 10]], dtype=float)
    inner = np.array([[0, 0, 5, 5]], dtype=float)
    # inter = 25, union = 100 -> 0.25
    assert iou_matrix(outer, inner)[0, 0] == pytest.approx(0.25)


# --------------------------------------------------------------------------
# Association
# --------------------------------------------------------------------------
@pytest.mark.parametrize("matcher", [greedy_match, hungarian_match])
def test_association_basic_match(matcher):
    iou = np.array([[0.9, 0.1], [0.2, 0.8]])
    matches, un_r, un_c = matcher(iou, 0.3)
    assert sorted(matches) == [(0, 0), (1, 1)]
    assert un_r == [] and un_c == []


@pytest.mark.parametrize("matcher", [greedy_match, hungarian_match])
def test_association_respects_threshold(matcher):
    iou = np.array([[0.2, 0.1], [0.15, 0.05]])
    matches, un_r, un_c = matcher(iou, 0.3)
    assert matches == []
    assert sorted(un_r) == [0, 1]
    assert sorted(un_c) == [0, 1]


@pytest.mark.parametrize("matcher", [greedy_match, hungarian_match])
def test_association_unmatched_extra_detection(matcher):
    # 1 track, 2 detections -> one detection stays unmatched.
    iou = np.array([[0.7, 0.6]])
    matches, un_r, un_c = matcher(iou, 0.3)
    assert len(matches) == 1
    assert matches[0][0] == 0
    assert un_r == []
    assert len(un_c) == 1


def test_hungarian_finds_optimal_over_greedy():
    # Greedy would grab (0,0)=0.6 first and be forced into (1,1)=0.1,
    # total 0.7. Optimal is (0,1)+(1,0) = 0.5+0.55 = 1.05.
    iou = np.array([[0.6, 0.5], [0.55, 0.1]])
    matches, _, _ = hungarian_match(iou, 0.05)
    total = sum(iou[r, c] for r, c in matches)
    assert total == pytest.approx(1.05)
    assert sorted(matches) == [(0, 1), (1, 0)]


def test_association_empty_inputs():
    for matcher in (greedy_match, hungarian_match):
        m, ur, uc = matcher(np.zeros((0, 3)), 0.3)
        assert m == [] and ur == [] and uc == [0, 1, 2]
        m, ur, uc = matcher(np.zeros((2, 0)), 0.3)
        assert m == [] and ur == [0, 1] and uc == []


# --------------------------------------------------------------------------
# Track lifecycle
# --------------------------------------------------------------------------
def test_track_starts_tentative_and_confirms_after_n_init():
    box = np.array([0, 0, 10, 10], dtype=float)
    tr = Track(box, track_id=1, n_init=3, max_age=5)
    assert tr.lifecycle is TrackState.TENTATIVE
    assert not tr.is_confirmed

    tr.update(box)  # hits = 2
    assert tr.lifecycle is TrackState.TENTATIVE
    tr.update(box)  # hits = 3 -> confirmed
    assert tr.lifecycle is TrackState.CONFIRMED
    assert tr.is_confirmed


def test_tentative_track_deleted_on_first_miss():
    tr = Track(np.array([0, 0, 10, 10], float), track_id=1, n_init=3, max_age=5)
    tr.predict()
    tr.mark_missed()
    assert tr.is_deleted


def test_confirmed_track_survives_until_max_age():
    tr = Track(np.array([0, 0, 10, 10], float), track_id=1, n_init=1, max_age=3)
    assert tr.is_confirmed  # n_init == 1 confirms immediately
    for _ in range(3):
        tr.predict()
        tr.mark_missed()
        assert not tr.is_deleted
    tr.predict()  # time_since_update now 4 > max_age 3
    tr.mark_missed()
    assert tr.is_deleted


def test_track_constant_velocity_prediction():
    # Move the box +10 in x each update, then predict should extrapolate.
    tr = Track(np.array([0, 0, 10, 10], float), track_id=1, n_init=1, vel_smooth=1.0)
    tr.update(np.array([10, 0, 20, 10], float))  # center moved +10 in x
    cx_before = tr.center[0]
    tr.predict()
    # vel_smooth=1.0 -> velocity == full displacement (10), predict advances +10.
    assert tr.center[0] == pytest.approx(cx_before + 10.0)


def test_track_to_xyxy_roundtrip():
    box = np.array([4, 6, 24, 46], float)
    tr = Track(box, track_id=1)
    np.testing.assert_allclose(tr.to_xyxy(), box)


# --------------------------------------------------------------------------
# Tracker end-to-end
# --------------------------------------------------------------------------
def test_tracker_maintains_stable_id_across_frames():
    tracker = Tracker(iou_threshold=0.3, n_init=3, max_age=5)
    box = np.array([[100, 100, 140, 180, 0.9, 0]], dtype=float)
    ids = set()
    for step in range(6):
        # Drift the box slightly each frame so IoU stays high.
        moving = box.copy()
        moving[0, 0] += step * 2
        moving[0, 2] += step * 2
        confirmed = tracker.update(moving)
        if confirmed:
            ids.update(t.id for t in confirmed)
    assert len(ids) == 1  # a single, stable identity


def test_tracker_creates_new_tracks_for_new_detections():
    tracker = Tracker(iou_threshold=0.3, n_init=1)
    frame1 = np.array([[0, 0, 20, 20, 0.9, 0]], dtype=float)
    conf1 = tracker.update(frame1)
    assert len(conf1) == 1

    # Second detection far away -> a distinct track appears.
    frame2 = np.array(
        [[0, 0, 20, 20, 0.9, 0], [200, 200, 240, 240, 0.8, 0]], dtype=float
    )
    conf2 = tracker.update(frame2)
    assert len(conf2) == 2
    assert len({t.id for t in conf2}) == 2


def test_tracker_drops_lost_track_after_max_age():
    tracker = Tracker(iou_threshold=0.3, n_init=1, max_age=2)
    det = np.array([[0, 0, 20, 20, 0.9, 0]], dtype=float)
    assert len(tracker.update(det)) == 1
    empty = np.zeros((0, 6))
    # Feed empty frames until the lost track is reaped.
    for _ in range(5):
        tracker.update(empty)
    assert tracker.confirmed_tracks == []
    assert tracker.tracks == []


def test_tracker_handles_empty_detections():
    tracker = Tracker()
    assert tracker.update(np.zeros((0, 6))) == []
    assert tracker.update([]) == []


def test_tracker_accepts_box_only_detections():
    tracker = Tracker(n_init=1)
    conf = tracker.update(np.array([[0, 0, 10, 10]], dtype=float))
    assert len(conf) == 1
    assert conf[0].class_id == 0


def test_tracker_end_to_end_with_mock_detector():
    # Real detector -> real tracker; ids must stay bounded and stable.
    from percepta.detect import MockDetector

    det = MockDetector(num_objects=3, seed=7)
    tracker = Tracker(iou_threshold=0.2, n_init=3, max_age=10)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    max_confirmed = 0
    for _ in range(40):
        confirmed = tracker.update(det.detect(frame))
        max_confirmed = max(max_confirmed, len(confirmed))
    # With 3 well-separated moving objects we expect ~3 confirmed tracks and
    # only a handful of ids over 40 frames (no ID explosion).
    assert max_confirmed == 3
    total_ids = tracker.frame_count and len(tracker.tracks)
    assert total_ids <= 5
