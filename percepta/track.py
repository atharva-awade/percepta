"""A small, dependency-free multi-object tracker (pure NumPy).

The tracker follows the classic tracking-by-detection recipe:

1. **Predict** every existing track forward with a constant-velocity model.
2. **Associate** predictions to the frame's detections by IoU (greedy or,
   optionally, an exact Hungarian assignment).
3. **Update** matched tracks, **spawn** new tracks for unmatched detections and
   **age out** tracks that went unmatched for too long.

Track lifecycle: a new track starts ``TENTATIVE``, is promoted to ``CONFIRMED``
after ``n_init`` consecutive hits, and is ``DELETED`` once it has been missing
for more than ``max_age`` frames (a tentative track is deleted the moment it is
missed).  This is deliberately compact and fully unit-tested -- no Kalman
covariance bookkeeping, just an EMA velocity estimate that is easy to reason
about.
"""

from __future__ import annotations

from enum import Enum
from itertools import count
from typing import Iterable

import numpy as np


def iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of ``[x1, y1, x2, y2]`` boxes.

    Returns an ``(A, B)`` array; empty inputs yield a correctly-shaped empty
    matrix so callers never special-case them.
    """
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=float)

    # Intersection rectangle for every (a, b) pair via broadcasting.
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    iw = np.clip(ix2 - ix1, 0.0, None)
    ih = np.clip(iy2 - iy1, 0.0, None)
    inter = iw * ih

    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0.0, inter / union, 0.0)
    return iou


def greedy_match(
    iou: np.ndarray, iou_threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy IoU association.

    Repeatedly takes the highest-IoU pair above ``iou_threshold``, commits it,
    and removes that row/column from further consideration.

    Returns ``(matches, unmatched_rows, unmatched_cols)`` where ``matches`` is a
    list of ``(row, col)`` index pairs.
    """
    n_rows, n_cols = iou.shape
    matches: list[tuple[int, int]] = []
    row_used = np.zeros(n_rows, dtype=bool)
    col_used = np.zeros(n_cols, dtype=bool)

    if n_rows and n_cols:
        # Iterate candidate pairs from best IoU to worst.
        order = np.argsort(iou, axis=None)[::-1]
        for flat in order:
            r, c = divmod(int(flat), n_cols)
            if iou[r, c] < iou_threshold:
                break  # everything after this is worse
            if row_used[r] or col_used[c]:
                continue
            row_used[r] = True
            col_used[c] = True
            matches.append((r, c))

    unmatched_rows = [r for r in range(n_rows) if not row_used[r]]
    unmatched_cols = [c for c in range(n_cols) if not col_used[c]]
    return matches, unmatched_rows, unmatched_cols


def hungarian_match(
    iou: np.ndarray, iou_threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal IoU association via the Hungarian algorithm.

    Maximises the total IoU of the assignment.  ``scipy`` is used when present;
    otherwise a compact pure-NumPy Hungarian implementation is used so there is
    no hard dependency.  Pairs below ``iou_threshold`` are rejected afterwards.
    """
    n_rows, n_cols = iou.shape
    if n_rows == 0 or n_cols == 0:
        return [], list(range(n_rows)), list(range(n_cols))

    cost = -iou  # maximise IoU == minimise negative IoU
    try:
        from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

        row_idx, col_idx = linear_sum_assignment(cost)
    except Exception:  # pragma: no cover - exercised only without scipy
        row_idx, col_idx = _hungarian_numpy(cost)

    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for r, c in zip(row_idx, col_idx):
        if iou[r, c] >= iou_threshold:
            matches.append((int(r), int(c)))
            matched_rows.add(int(r))
            matched_cols.add(int(c))

    unmatched_rows = [r for r in range(n_rows) if r not in matched_rows]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_cols]
    return matches, unmatched_rows, unmatched_cols


def _hungarian_numpy(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rectangular Hungarian (Kuhn-Munkres) assignment in pure NumPy.

    Returns matched ``(row_indices, col_indices)`` minimising total cost.  Used
    only as a fallback when SciPy is unavailable.
    """
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    transposed = n > m
    if transposed:
        cost = cost.T
        n, m = m, n

    # O(n^2 m) shortest-augmenting-path Hungarian on an n x m matrix (n <= m).
    INF = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)  # p[j] = row assigned to column j
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = -1
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    rows = []
    cols = []
    for j in range(1, m + 1):
        if p[j] != 0:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    rows_arr = np.asarray(rows, dtype=int)
    cols_arr = np.asarray(cols, dtype=int)
    if transposed:
        rows_arr, cols_arr = cols_arr, rows_arr
    order = np.argsort(rows_arr)
    return rows_arr[order], cols_arr[order]


class TrackState(Enum):
    """Lifecycle state of a track."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    DELETED = "deleted"


def _xyxy_to_cxcywh(box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box[:4]
    return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1], dtype=float)


def _cxcywh_to_xyxy(state: np.ndarray) -> np.ndarray:
    cx, cy, w, h = state[:4]
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=float)


class Track:
    """A single tracked object with a constant-velocity centre model.

    State is ``[cx, cy, w, h]`` plus a ``[vx, vy]`` centre velocity estimated
    with an exponential moving average.  :meth:`predict` advances the centre by
    the current velocity; :meth:`update` corrects the state toward a matched
    detection and refreshes the velocity estimate.
    """

    def __init__(
        self,
        box: np.ndarray,
        track_id: int,
        class_id: int = 0,
        score: float = 0.0,
        n_init: int = 3,
        max_age: int = 30,
        vel_smooth: float = 0.5,
    ) -> None:
        self.id = int(track_id)
        self.class_id = int(class_id)
        self.score = float(score)
        self.n_init = int(n_init)
        self.max_age = int(max_age)
        self.vel_smooth = float(vel_smooth)

        self.state = _xyxy_to_cxcywh(box)  # [cx, cy, w, h]
        self.velocity = np.zeros(2, dtype=float)

        self.hits = 1          # total number of matched detections
        self.age = 1           # total number of frames since creation
        self.time_since_update = 0
        self.lifecycle = TrackState.TENTATIVE if n_init > 1 else TrackState.CONFIRMED

    # -- geometry -------------------------------------------------------
    def to_xyxy(self) -> np.ndarray:
        """Current box estimate as ``[x1, y1, x2, y2]``."""
        return _cxcywh_to_xyxy(self.state)

    @property
    def center(self) -> tuple[float, float]:
        return float(self.state[0]), float(self.state[1])

    # -- state transitions ---------------------------------------------
    def predict(self) -> None:
        """Advance the centre by the current velocity (constant-velocity)."""
        self.state[0] += self.velocity[0]
        self.state[1] += self.velocity[1]
        self.age += 1
        self.time_since_update += 1

    def update(self, box: np.ndarray, score: float | None = None) -> None:
        """Correct the state toward a matched detection ``box``."""
        meas = _xyxy_to_cxcywh(box)
        prev_center = self.state[:2].copy()
        # EMA velocity from the measured centre displacement.
        new_v = meas[:2] - prev_center
        self.velocity = self.vel_smooth * new_v + (1.0 - self.vel_smooth) * self.velocity
        # Snap position/size to the measurement (size is not predicted).
        self.state = meas
        if score is not None:
            self.score = float(score)

        self.hits += 1
        self.time_since_update = 0
        if self.lifecycle is TrackState.TENTATIVE and self.hits >= self.n_init:
            self.lifecycle = TrackState.CONFIRMED

    def mark_missed(self) -> None:
        """Handle a frame in which this track was not matched."""
        if self.lifecycle is TrackState.TENTATIVE:
            self.lifecycle = TrackState.DELETED
        elif self.time_since_update > self.max_age:
            self.lifecycle = TrackState.DELETED

    # -- convenience ----------------------------------------------------
    @property
    def is_confirmed(self) -> bool:
        return self.lifecycle is TrackState.CONFIRMED

    @property
    def is_deleted(self) -> bool:
        return self.lifecycle is TrackState.DELETED


class Tracker:
    """Multi-object tracker: predict -> associate -> update lifecycle.

    Parameters
    ----------
    iou_threshold:
        Minimum IoU for a detection to match a predicted track.
    max_age:
        Frames a confirmed track may go unmatched before deletion.
    n_init:
        Consecutive hits required to promote a track to ``CONFIRMED``.
    use_hungarian:
        Use optimal Hungarian assignment instead of greedy matching.
    vel_smooth:
        EMA factor for the per-track velocity estimate (0..1).
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 30,
        n_init: int = 3,
        use_hungarian: bool = False,
        vel_smooth: float = 0.5,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.n_init = int(n_init)
        self.use_hungarian = bool(use_hungarian)
        self.vel_smooth = float(vel_smooth)

        self.tracks: list[Track] = []
        self._ids = count(1)
        self.frame_count = 0

    def _new_id(self) -> int:
        return next(self._ids)

    def update(self, detections: np.ndarray | Iterable) -> list[Track]:
        """Advance the tracker by one frame.

        ``detections`` is an ``(N, 6)`` array of
        ``[x1, y1, x2, y2, score, class_id]`` (extra columns are ignored; a
        ``(N, 4)`` array of boxes is also accepted).  Returns the list of
        currently **confirmed** tracks.
        """
        self.frame_count += 1
        dets = np.asarray(list(detections), dtype=float) if not isinstance(
            detections, np.ndarray
        ) else np.asarray(detections, dtype=float)
        if dets.size == 0:
            dets = np.zeros((0, 6), dtype=float)
        elif dets.ndim == 1:
            dets = dets.reshape(1, -1)
        if dets.shape[1] < 4:
            raise ValueError("detections need at least 4 columns [x1,y1,x2,y2]")

        det_boxes = dets[:, :4]
        det_scores = dets[:, 4] if dets.shape[1] > 4 else np.ones(len(dets))
        det_classes = dets[:, 5] if dets.shape[1] > 5 else np.zeros(len(dets))

        # 1. Predict every existing track forward.
        for tr in self.tracks:
            tr.predict()

        # 2. Associate predicted track boxes to detections by IoU.
        track_boxes = np.array([tr.to_xyxy() for tr in self.tracks]).reshape(-1, 4)
        iou = iou_matrix(track_boxes, det_boxes)
        matcher = hungarian_match if self.use_hungarian else greedy_match
        matches, unmatched_tracks, unmatched_dets = matcher(iou, self.iou_threshold)

        # 3a. Update matched tracks.
        for t_idx, d_idx in matches:
            self.tracks[t_idx].update(det_boxes[d_idx], score=float(det_scores[d_idx]))

        # 3b. Missed tracks age / die.
        for t_idx in unmatched_tracks:
            self.tracks[t_idx].mark_missed()

        # 3c. Spawn tracks for unmatched detections.
        for d_idx in unmatched_dets:
            self.tracks.append(
                Track(
                    det_boxes[d_idx],
                    track_id=self._new_id(),
                    class_id=int(det_classes[d_idx]),
                    score=float(det_scores[d_idx]),
                    n_init=self.n_init,
                    max_age=self.max_age,
                    vel_smooth=self.vel_smooth,
                )
            )

        # 4. Reap deleted tracks.
        self.tracks = [tr for tr in self.tracks if not tr.is_deleted]
        return [tr for tr in self.tracks if tr.is_confirmed]

    @property
    def confirmed_tracks(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.is_confirmed]
