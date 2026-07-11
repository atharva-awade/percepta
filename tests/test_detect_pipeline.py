"""Tests for the MockDetector and the numpy-only pipeline path.

These exercise the detector contract and the full detect -> track -> analyse
loop without touching OpenCV, ultralytics or FastAPI.
"""

from __future__ import annotations

import numpy as np

from percepta.detect import Detector, MockDetector, build_detector, class_name
from percepta.pipeline import Pipeline, result_to_json
from percepta.track import Tracker


def test_mock_detector_shape_and_contract():
    det = MockDetector(num_objects=3)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = det.detect(frame)
    assert out.shape == (3, 6)
    # boxes are valid: x1<x2, y1<y2, score in (0,1], class id present
    assert np.all(out[:, 2] > out[:, 0])
    assert np.all(out[:, 3] > out[:, 1])
    assert np.all((out[:, 4] > 0) & (out[:, 4] <= 1))


def test_mock_detector_is_deterministic():
    a = MockDetector(num_objects=4, seed=42)
    b = MockDetector(num_objects=4, seed=42)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(10):
        np.testing.assert_allclose(a.detect(frame), b.detect(frame))


def test_mock_detector_reset_repeats_stream():
    det = MockDetector(num_objects=2, seed=1)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    first = [det.detect(frame).copy() for _ in range(3)]
    det.reset()
    second = [det.detect(frame).copy() for _ in range(3)]
    for x, y in zip(first, second):
        np.testing.assert_allclose(x, y)


def test_mock_detector_stays_in_bounds():
    det = MockDetector(num_objects=5, width=320, height=240, seed=3, noise=0.0)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(200):
        out = det.detect(frame)
        assert np.all(out[:, 0] >= 0) and np.all(out[:, 1] >= 0)
        assert np.all(out[:, 2] <= 320) and np.all(out[:, 3] <= 240)


def test_mock_detector_zero_objects():
    det = MockDetector(num_objects=0)
    out = det.detect(np.zeros((10, 10, 3), np.uint8))
    assert out.shape == (0, 6)


def test_build_detector_factory():
    assert isinstance(build_detector("mock", num_objects=1), MockDetector)
    # 'yolo' must construct without importing ultralytics (lazy).
    yolo = build_detector("yolo")
    assert yolo._model is None


def test_mock_detector_satisfies_protocol():
    assert isinstance(MockDetector(), Detector)


def test_class_name_lookup():
    assert class_name(0) == "person"
    assert class_name(999) == "class_999"


def test_pipeline_end_to_end_numpy_only():
    det = MockDetector(num_objects=3, seed=5)
    tracker = Tracker(iou_threshold=0.2, n_init=3, max_age=10)
    zones = {"z": [(0, 0), (320, 0), (320, 480), (0, 480)]}
    line = ((320, 0), (320, 480))
    pipe = Pipeline(det, tracker, zones=zones, line=line, heatmap_size=(640, 480), fps=30)

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    last = None
    for _ in range(30):
        last = pipe.process(frame)

    assert last is not None
    assert last.frame_index == 29
    # analytics wired up and producing structured output
    assert "z" in last.zone_counts
    assert last.line_total >= 0
    assert pipe.heatmap.total > 0.0
    # some tracks should be confirmed and dwell-accumulated
    assert len(pipe.dwell.frames) >= 1

    payload = result_to_json(last)
    assert set(payload) >= {"frame", "tracks", "zones", "line", "events"}
    for t in payload["tracks"]:
        assert set(t) == {"id", "box", "class", "score"}
