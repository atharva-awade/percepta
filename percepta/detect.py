"""Detector abstraction for Percepta.

A :class:`Detector` is anything that turns a frame into an array of
detections shaped ``(N, 6)`` where each row is
``[x1, y1, x2, y2, score, class_id]`` in pixel coordinates.

Two backends are provided:

* :class:`MockDetector` -- deterministic synthetic detections implemented in
  pure NumPy.  It has **no** machine-learning dependencies, so the whole
  pipeline (tracking, analytics, server) runs end-to-end on any machine.
* :class:`UltralyticsBackend` -- wraps a pretrained Ultralytics YOLO model.
  ``ultralytics``/``torch`` are imported lazily *inside* the methods so that
  importing this module never pulls in heavy wheels.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np

# A small slice of the COCO label map -- enough to render friendly names in
# the dashboard without shipping the full table.
COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    15: "cat",
    16: "dog",
    24: "backpack",
    26: "handbag",
    39: "bottle",
    41: "cup",
    56: "chair",
    67: "cell phone",
}

# The dtype every backend must return: (N, 6) float array.
DETECTION_COLUMNS = ("x1", "y1", "x2", "y2", "score", "class_id")


def class_name(class_id: int) -> str:
    """Return a human-readable label for a COCO class id."""
    return COCO_CLASSES.get(int(class_id), f"class_{int(class_id)}")


@runtime_checkable
class Detector(Protocol):
    """Structural type for anything Percepta can detect with.

    Implementations return a ``(N, 6)`` float array; an empty frame yields a
    ``(0, 6)`` array (never ``None``).
    """

    def detect(self, frame: np.ndarray) -> np.ndarray:  # pragma: no cover - protocol
        ...


def _reflect(value: np.ndarray | float, lo: float, hi: float) -> np.ndarray:
    """Reflecting (bouncing) clamp of ``value`` into ``[lo, hi]``.

    Produces a smooth triangle wave so synthetic objects never teleport at the
    frame border -- important so a tracker can actually follow them.
    """
    span = hi - lo
    if span <= 0:
        return np.asarray(lo, dtype=float)
    m = np.mod(np.asarray(value, dtype=float) - lo, 2.0 * span)
    m = np.where(m > span, 2.0 * span - m, m)
    return lo + m


class MockDetector:
    """Deterministic synthetic detections -- no ML dependencies required.

    A fixed set of objects move on smooth, bouncing linear paths across the
    frame.  Positions are a pure function of an internal frame counter, so a
    given ``seed`` always produces the exact same stream (this is what makes
    the tracker and analytics reproducibly testable).

    Parameters
    ----------
    num_objects:
        Number of objects present each frame.
    width, height:
        Fallback frame size used when :meth:`detect` is called with ``None``.
    seed:
        Controls object trajectories, sizes and confidence jitter.
    noise:
        Std-dev (pixels) of per-frame Gaussian jitter added to box centres.
    class_ids:
        Optional explicit class id per object; defaults to ``person`` (0).
    """

    def __init__(
        self,
        num_objects: int = 3,
        width: int = 640,
        height: int = 480,
        seed: int = 0,
        noise: float = 1.5,
        class_ids: Sequence[int] | None = None,
    ) -> None:
        if num_objects < 0:
            raise ValueError("num_objects must be >= 0")
        self.num_objects = int(num_objects)
        self.width = int(width)
        self.height = int(height)
        self.seed = int(seed)
        self.noise = float(noise)
        self._t = 0

        rng = np.random.default_rng(self.seed)
        n = self.num_objects
        margin = 40.0
        # Deterministic per-object trajectory parameters.
        self._x0 = rng.uniform(margin, self.width - margin, size=n)
        self._y0 = rng.uniform(margin, self.height - margin, size=n)
        self._vx = rng.uniform(-6.0, 6.0, size=n)
        self._vy = rng.uniform(-4.0, 4.0, size=n)
        self._bw = rng.uniform(38.0, 90.0, size=n)
        self._bh = rng.uniform(60.0, 150.0, size=n)
        self._base_score = rng.uniform(0.72, 0.96, size=n)
        if class_ids is None:
            self._class_ids = np.zeros(n, dtype=float)
        else:
            ids = np.asarray(list(class_ids), dtype=float)
            if ids.shape[0] != n:
                raise ValueError("class_ids must have length num_objects")
            self._class_ids = ids

    @property
    def frame_index(self) -> int:
        """Number of frames served so far."""
        return self._t

    def reset(self) -> None:
        """Rewind the internal clock so the stream repeats from frame 0."""
        self._t = 0

    def detect(self, frame: np.ndarray | None = None) -> np.ndarray:
        """Return synthetic detections for the next frame.

        ``frame`` is only used to read the frame size; its pixel content is
        ignored (this backend does not actually look at the image).
        """
        if frame is not None and getattr(frame, "shape", None) is not None:
            h, w = int(frame.shape[0]), int(frame.shape[1])
        else:
            h, w = self.height, self.width

        n = self.num_objects
        if n == 0:
            self._t += 1
            return np.zeros((0, 6), dtype=float)

        t = self._t
        margin = 30.0
        cx = _reflect(self._x0 + self._vx * t, margin, w - margin)
        cy = _reflect(self._y0 + self._vy * t, margin, h - margin)

        # Deterministic per-frame jitter and confidence wobble.
        jit = np.random.default_rng(self.seed * 100_003 + t)
        cx = cx + jit.normal(0.0, self.noise, size=n)
        cy = cy + jit.normal(0.0, self.noise, size=n)
        score = np.clip(self._base_score + jit.normal(0.0, 0.02, size=n), 0.05, 0.999)

        bw = np.minimum(self._bw, w - 2.0)
        bh = np.minimum(self._bh, h - 2.0)
        x1 = np.clip(cx - bw / 2.0, 0.0, w - 1.0)
        y1 = np.clip(cy - bh / 2.0, 0.0, h - 1.0)
        x2 = np.clip(cx + bw / 2.0, 1.0, float(w))
        y2 = np.clip(cy + bh / 2.0, 1.0, float(h))

        out = np.stack([x1, y1, x2, y2, score, self._class_ids], axis=1)
        self._t += 1
        return out.astype(float)


class UltralyticsBackend:
    """Adapter around a pretrained Ultralytics YOLO detector.

    ``ultralytics`` (and its ``torch`` backend) are imported lazily the first
    time :meth:`detect` runs, so merely constructing this object -- or
    importing this module -- never requires the heavy wheels to be installed.

    Parameters
    ----------
    weights:
        Model checkpoint, e.g. ``"yolov8n.pt"`` (downloaded on first use).
    conf:
        Confidence threshold passed to the model.
    iou:
        NMS IoU threshold.
    device:
        ``None`` (auto), ``"cpu"``, ``"cuda"`` or a device index.
    classes:
        Optional list of class ids to keep (COCO indices).
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.25,
        iou: float = 0.45,
        device: str | int | None = None,
        classes: Sequence[int] | None = None,
    ) -> None:
        self.weights = weights
        self.conf = float(conf)
        self.iou = float(iou)
        self.device = device
        self.classes = list(classes) if classes is not None else None
        self._model = None  # loaded lazily

    def _ensure_model(self):
        if self._model is None:
            # Heavy import kept out of module scope on purpose.
            from ultralytics import YOLO  # noqa: PLC0415

            self._model = YOLO(self.weights)
        return self._model

    def detect(self, frame: np.ndarray) -> np.ndarray:
        model = self._ensure_model()
        results = model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            classes=self.classes,
            verbose=False,
        )
        if not results:
            return np.zeros((0, 6), dtype=float)

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 6), dtype=float)

        xyxy = boxes.xyxy.cpu().numpy().astype(float)
        conf = boxes.conf.cpu().numpy().astype(float).reshape(-1, 1)
        cls = boxes.cls.cpu().numpy().astype(float).reshape(-1, 1)
        return np.concatenate([xyxy, conf, cls], axis=1)


def build_detector(backend: str = "mock", **kwargs) -> Detector:
    """Factory: return a detector for ``backend`` in ``{"mock", "yolo"}``."""
    backend = backend.lower()
    if backend in ("mock", "synthetic"):
        return MockDetector(**kwargs)
    if backend in ("yolo", "ultralytics"):
        return UltralyticsBackend(**kwargs)
    raise ValueError(f"unknown backend: {backend!r} (expected 'mock' or 'yolo')")
