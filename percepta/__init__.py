"""Percepta -- a real-time multi-object perception engine.

Public surface:

* :class:`~percepta.detect.MockDetector`, :class:`~percepta.detect.UltralyticsBackend`,
  :func:`~percepta.detect.build_detector`
* :class:`~percepta.track.Tracker`, :class:`~percepta.track.Track`,
  :func:`~percepta.track.iou_matrix`
* :class:`~percepta.analytics.ZoneCounter`, :class:`~percepta.analytics.LineCrossingCounter`,
  :class:`~percepta.analytics.DwellTracker`, :class:`~percepta.analytics.Heatmap`
* :class:`~percepta.pipeline.Pipeline`

Heavy dependencies (ultralytics/torch, opencv, fastapi/uvicorn) are imported
lazily by the modules that need them, so ``import percepta`` stays cheap and
works with only NumPy installed.
"""

from __future__ import annotations

from .analytics import (
    DwellTracker,
    Heatmap,
    LineCrossingCounter,
    ZoneCounter,
    point_in_polygon,
    points_in_polygon,
)
from .detect import (
    COCO_CLASSES,
    Detector,
    MockDetector,
    UltralyticsBackend,
    build_detector,
    class_name,
)
from .pipeline import Pipeline
from .track import Track, TrackState, Tracker, greedy_match, hungarian_match, iou_matrix

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # detect
    "Detector",
    "MockDetector",
    "UltralyticsBackend",
    "build_detector",
    "class_name",
    "COCO_CLASSES",
    # track
    "Tracker",
    "Track",
    "TrackState",
    "iou_matrix",
    "greedy_match",
    "hungarian_match",
    # analytics
    "ZoneCounter",
    "LineCrossingCounter",
    "DwellTracker",
    "Heatmap",
    "point_in_polygon",
    "points_in_polygon",
    # pipeline
    "Pipeline",
]
