"""End-to-end perception pipeline plus frame sources and rendering.

This module wires the detector, tracker and analytics together and is shared by
both the CLI (:mod:`percepta.__main__`) and the WebSocket server
(:mod:`percepta.server`).

Everything needed to *reason about* a frame (detect -> track -> analyse) is pure
NumPy.  Anything that touches image I/O or drawing (OpenCV) is imported lazily,
so headless runs and the test-suite never require ``opencv-python``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np

from .analytics import DwellTracker, Heatmap, LineCrossingCounter, ZoneCounter
from .detect import Detector, class_name
from .track import Track, Tracker

# Palette (BGR for OpenCV) drawn from the Percepta design system.
_VIOLET = (237, 92, 124)   # #7C3AED-ish
_CYAN = (238, 211, 34)     # #22D3EE
_TEXT = (235, 231, 229)    # #E5E7EB
_PANEL = (24, 20, 16)


@dataclass
class FrameResult:
    """Everything the pipeline computed for one frame."""

    frame_index: int
    detections: np.ndarray
    tracks: list[Track]
    zone_counts: dict[str, int] = field(default_factory=dict)
    line_total: int = 0
    line_ab: int = 0
    line_ba: int = 0
    events: list[dict] = field(default_factory=list)


class Pipeline:
    """Detect -> track -> analyse, one frame at a time.

    The analytics stages are optional and only run when configured.  Zones are
    a ``{name: polygon}`` mapping; ``line`` is a ``(a, b)`` pair of points.
    """

    def __init__(
        self,
        detector: Detector,
        tracker: Tracker | None = None,
        zones: dict[str, Sequence[Sequence[float]]] | None = None,
        line: tuple[Sequence[float], Sequence[float]] | None = None,
        heatmap_size: tuple[int, int] | None = None,
        fps: float = 30.0,
    ) -> None:
        self.detector = detector
        self.tracker = tracker if tracker is not None else Tracker()
        self.fps = float(fps)
        self.dt = 1.0 / self.fps if self.fps > 0 else 1.0

        self.zone_counter = ZoneCounter(zones) if zones else None
        self.line_counter = (
            LineCrossingCounter(line[0], line[1]) if line is not None else None
        )
        self.dwell = DwellTracker()
        self.heatmap = (
            Heatmap(heatmap_size[1], heatmap_size[0]) if heatmap_size else None
        )
        self.frame_index = -1

    def process(self, frame: np.ndarray | None) -> FrameResult:
        """Run the full pipeline on a single frame and return a result."""
        self.frame_index += 1
        detections = self.detector.detect(frame)
        tracks = self.tracker.update(detections)

        result = FrameResult(
            frame_index=self.frame_index,
            detections=detections,
            tracks=tracks,
        )

        centers = [(tr.id, tr.center[0], tr.center[1]) for tr in tracks]

        if self.zone_counter is not None:
            result.zone_counts = self.zone_counter.update(centers)

        if self.line_counter is not None:
            for tid, x, y in centers:
                direction = self.line_counter.update(tid, (x, y))
                if direction is not None:
                    result.events.append(
                        {"type": "line_crossing", "track_id": tid, "direction": direction}
                    )
            result.line_total = self.line_counter.total
            result.line_ab = self.line_counter.count_ab
            result.line_ba = self.line_counter.count_ba

        self.dwell.update([tr.id for tr in tracks], dt=self.dt)

        if self.heatmap is not None:
            for _, x, y in centers:
                self.heatmap.add_point(x, y, weight=1.0, radius=6)
            self.heatmap.decay_step()

        return result


# --------------------------------------------------------------------------
# Frame sources
# --------------------------------------------------------------------------
class SyntheticSource:
    """Yield deterministic dark gradient frames (pure NumPy, no OpenCV).

    Handy for demos/tests: paired with ``MockDetector`` the whole stack runs
    with zero external inputs.
    """

    def __init__(self, width: int = 640, height: int = 480, max_frames: int = 300) -> None:
        self.width = int(width)
        self.height = int(height)
        self.max_frames = int(max_frames)
        base = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Vertical gradient echoing the #0B0E14 -> #0F1420 backdrop.
        top = np.array([20, 14, 11], dtype=float)
        bot = np.array([32, 20, 15], dtype=float)
        t = np.linspace(0.0, 1.0, self.height)[:, None]
        col = (top[None, :] * (1 - t) + bot[None, :] * t).astype(np.uint8)
        base[:] = col[:, None, :]
        self._base = base

    def __iter__(self) -> Iterator[np.ndarray]:
        for _ in range(self.max_frames):
            yield self._base.copy()


class VideoSource:
    """Frames from a webcam index or video file path (OpenCV, lazy import)."""

    def __init__(self, source: str | int, max_frames: int | None = None) -> None:
        self.source = source
        self.max_frames = max_frames

    def __iter__(self) -> Iterator[np.ndarray]:
        import cv2  # noqa: PLC0415 - lazy heavy import

        src: str | int = self.source
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"could not open video source: {self.source!r}")
        try:
            count = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
                count += 1
                if self.max_frames is not None and count >= self.max_frames:
                    break
        finally:
            cap.release()


def make_source(source: str, max_frames: int | None = None, **kwargs):
    """Build a frame source from a CLI ``--source`` string.

    ``"synthetic"`` -> :class:`SyntheticSource`; ``"webcam"``/``"0"`` -> webcam;
    anything else is treated as a video file path.
    """
    if source in ("synthetic", "mock"):
        return SyntheticSource(max_frames=max_frames or 300, **kwargs)
    if source == "webcam":
        return VideoSource(0, max_frames=max_frames)
    return VideoSource(source, max_frames=max_frames)


# --------------------------------------------------------------------------
# Rendering (OpenCV, all lazy)
# --------------------------------------------------------------------------
def draw_overlays(
    frame: np.ndarray,
    result: FrameResult,
    zones: dict[str, Sequence[Sequence[float]]] | None = None,
    line: tuple[Sequence[float], Sequence[float]] | None = None,
) -> np.ndarray:
    """Draw tracks, zones and the counting line onto a copy of ``frame``."""
    import cv2  # noqa: PLC0415

    canvas = frame.copy()

    if zones:
        for poly in zones.values():
            pts = np.asarray(poly, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], True, _VIOLET, 1, cv2.LINE_AA)

    if line is not None:
        a = tuple(int(v) for v in line[0])
        b = tuple(int(v) for v in line[1])
        cv2.line(canvas, a, b, _CYAN, 1, cv2.LINE_AA)

    for tr in result.tracks:
        x1, y1, x2, y2 = (int(v) for v in tr.to_xyxy())
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _CYAN, 2, cv2.LINE_AA)
        label = f"#{tr.id} {class_name(tr.class_id)} {tr.score:.2f}"
        cv2.putText(
            canvas, label, (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, _TEXT, 1, cv2.LINE_AA,
        )
    return canvas


def encode_jpeg_base64(frame: np.ndarray, quality: int = 70) -> str:
    """Encode a BGR frame as a base64 JPEG string (for WebSocket transport)."""
    import base64  # noqa: PLC0415
    import cv2  # noqa: PLC0415

    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def result_to_json(result: FrameResult) -> dict:
    """Serialise a :class:`FrameResult` to a JSON-friendly dict for the client."""
    tracks = [
        {
            "id": tr.id,
            "box": [round(float(v), 1) for v in tr.to_xyxy()],
            "class": class_name(tr.class_id),
            "score": round(float(tr.score), 3),
        }
        for tr in result.tracks
    ]
    return {
        "frame": result.frame_index,
        "tracks": tracks,
        "zones": result.zone_counts,
        "line": {
            "total": result.line_total,
            "ab": result.line_ab,
            "ba": result.line_ba,
        },
        "events": result.events,
    }
