"""Spatial analytics for tracked objects (pure NumPy / stdlib).

Four independent, composable primitives, each unit-tested:

* :func:`point_in_polygon` / :class:`ZoneCounter` -- how many tracks occupy
  each named region.
* :class:`LineCrossingCounter` -- directional tallies of tracks crossing a
  virtual line (via the sign of a 2D cross product).
* :class:`DwellTracker` -- how long each track id has been present / inside.
* :class:`Heatmap` -- a spatial occupancy accumulator with optional decay.

None of these depend on the tracker's ``Track`` class; they take plain
``(id, x, y)`` tuples so they can be reused with any detector/tracker.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

Point = Sequence[float]
Polygon = Sequence[Point]


def point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Ray-casting point-in-polygon test for a single point.

    Uses the crossing-number algorithm and works for arbitrary simple
    polygons (convex or concave).  Points exactly on an edge are treated
    consistently but their inclusion is not guaranteed (typical of ray
    casting).
    """
    poly = np.asarray(polygon, dtype=float)
    if poly.shape[0] < 3:
        return False
    x, y = float(point[0]), float(point[1])
    inside = False
    n = poly.shape[0]
    j = n - 1
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        xj, yj = poly[j, 0], poly[j, 1]
        intersects = (yi > y) != (yj > y)
        if intersects:
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def points_in_polygon(points: np.ndarray, polygon: Polygon) -> np.ndarray:
    """Vectorised :func:`point_in_polygon` for an ``(N, 2)`` array of points."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=float)
    if poly.shape[0] < 3 or pts.shape[0] == 0:
        return np.zeros(pts.shape[0], dtype=bool)

    x = pts[:, 0]
    y = pts[:, 1]
    inside = np.zeros(pts.shape[0], dtype=bool)
    n = poly.shape[0]
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = (yi > y) != (yj > y)
        # Guard the divide; cond is False wherever yj == yi so the value is unused.
        denom = np.where(yj != yi, yj - yi, 1.0)
        x_cross = (xj - xi) * (y - yi) / denom + xi
        inside ^= cond & (x < x_cross)
        j = i
    return inside


class ZoneCounter:
    """Count tracks inside each of several named polygonal zones.

    Parameters
    ----------
    zones:
        Mapping of ``zone_name -> polygon`` where a polygon is a list of
        ``(x, y)`` vertices.
    """

    def __init__(self, zones: dict[str, Polygon]) -> None:
        self.zones = {name: np.asarray(poly, dtype=float) for name, poly in zones.items()}
        # Every track id ever seen inside each zone (cumulative uniques).
        self.unique_ids: dict[str, set[int]] = {name: set() for name in self.zones}
        self.last_counts: dict[str, int] = {name: 0 for name in self.zones}

    def update(self, tracked_points: Iterable[tuple[int, float, float]]) -> dict[str, int]:
        """Update with this frame's ``(track_id, x, y)`` centres.

        Returns the current occupancy count per zone and records cumulative
        unique ids per zone (available via :attr:`unique_ids`).
        """
        items = list(tracked_points)
        counts = {name: 0 for name in self.zones}
        for name, poly in self.zones.items():
            for tid, x, y in items:
                if point_in_polygon((x, y), poly):
                    counts[name] += 1
                    self.unique_ids[name].add(int(tid))
        self.last_counts = counts
        return counts

    def unique_count(self, zone: str) -> int:
        """Total distinct track ids that have ever entered ``zone``."""
        return len(self.unique_ids[zone])


class LineCrossingCounter:
    """Directional counter for tracks crossing a virtual line ``a -> b``.

    A point's side of the line is the sign of the 2D cross product
    ``(b - a) x (p - a)`` -- positive on the **left** of the directed line
    ``a -> b``, negative on the right.  When a track id's side flips between
    consecutive updates it has crossed:

    * ``negative -> positive`` (right to left) increments :attr:`count_ab`
      and returns ``"ab"``;
    * ``positive -> negative`` (left to right) increments :attr:`count_ba`
      and returns ``"ba"``.

    Points landing exactly on the line are ignored so a stop on the line does
    not erase crossing history.
    """

    def __init__(self, a: Point, b: Point) -> None:
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self._last_side: dict[int, int] = {}
        self.count_ab = 0
        self.count_ba = 0
        self.crossings: list[tuple[int, str]] = []  # (track_id, direction) log

    def _side(self, point: Point) -> int:
        d = self.b - self.a
        p = np.asarray(point, dtype=float) - self.a
        cross = d[0] * p[1] - d[1] * p[0]
        if cross > 0:
            return 1
        if cross < 0:
            return -1
        return 0

    def update(self, track_id: int, point: Point) -> str | None:
        """Feed one track's current centre; return a direction if it crossed.

        Returns ``"ab"``, ``"ba"`` or ``None`` (no crossing this update).
        """
        side = self._side(point)
        prev = self._last_side.get(int(track_id))
        direction: str | None = None
        if prev is not None and side != 0 and prev != 0 and side != prev:
            if prev < 0 and side > 0:
                self.count_ab += 1
                direction = "ab"
            else:
                self.count_ba += 1
                direction = "ba"
            self.crossings.append((int(track_id), direction))
        # Only remember a definite side so a point that lands exactly on the
        # line does not erase crossing history.
        if side != 0:
            self._last_side[int(track_id)] = side
        return direction

    @property
    def total(self) -> int:
        return self.count_ab + self.count_ba


class DwellTracker:
    """Accumulate how long each track id remains present (or inside a zone).

    Call :meth:`update` once per frame with the set of currently-active ids and
    the frame's time-step ``dt`` (seconds).  Dwell time is reported both in
    frames and seconds.
    """

    def __init__(self) -> None:
        self.frames: dict[int, int] = {}
        self.seconds: dict[int, float] = {}
        self.first_seen: dict[int, int] = {}
        self.last_seen: dict[int, int] = {}
        self._frame_index = -1

    def update(self, active_ids: Iterable[int], dt: float = 1.0) -> None:
        """Record one frame of presence for ``active_ids``."""
        self._frame_index += 1
        for raw in active_ids:
            tid = int(raw)
            if tid not in self.frames:
                self.frames[tid] = 0
                self.seconds[tid] = 0.0
                self.first_seen[tid] = self._frame_index
            self.frames[tid] += 1
            self.seconds[tid] += float(dt)
            self.last_seen[tid] = self._frame_index

    def dwell_frames(self, track_id: int) -> int:
        return self.frames.get(int(track_id), 0)

    def dwell_seconds(self, track_id: int) -> float:
        return self.seconds.get(int(track_id), 0.0)

    def active_over(self, min_seconds: float) -> list[int]:
        """Ids whose accumulated dwell time is at least ``min_seconds``."""
        return [tid for tid, s in self.seconds.items() if s >= min_seconds]


class Heatmap:
    """Spatial occupancy accumulator on a fixed ``(height, width)`` grid.

    :meth:`add_point` deposits weight at a location (optionally as a small
    Gaussian splat); :meth:`decay_step` multiplies the whole grid by
    ``decay`` so recent activity dominates.  :meth:`normalized` returns the grid
    scaled to ``[0, 1]`` for rendering.
    """

    def __init__(self, height: int, width: int, decay: float = 1.0) -> None:
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive")
        self.height = int(height)
        self.width = int(width)
        self.decay = float(decay)
        self.grid = np.zeros((self.height, self.width), dtype=float)

    def add_point(self, x: float, y: float, weight: float = 1.0, radius: int = 0) -> None:
        """Add ``weight`` at ``(x, y)``; ``radius > 0`` splats a Gaussian blob."""
        xi = int(round(x))
        yi = int(round(y))
        if radius <= 0:
            if 0 <= xi < self.width and 0 <= yi < self.height:
                self.grid[yi, xi] += weight
            return

        x0, x1 = max(0, xi - radius), min(self.width, xi + radius + 1)
        y0, y1 = max(0, yi - radius), min(self.height, yi + radius + 1)
        if x0 >= x1 or y0 >= y1:
            return
        ys = np.arange(y0, y1)[:, None]
        xs = np.arange(x0, x1)[None, :]
        sigma = max(radius / 2.0, 1e-6)
        blob = np.exp(-((xs - xi) ** 2 + (ys - yi) ** 2) / (2.0 * sigma * sigma))
        self.grid[y0:y1, x0:x1] += weight * blob

    def add_box(self, box: Sequence[float], weight: float = 1.0, radius: int = 0) -> None:
        """Add weight at the centre of a ``[x1, y1, x2, y2]`` box."""
        x1, y1, x2, y2 = box[:4]
        self.add_point((x1 + x2) / 2.0, (y1 + y2) / 2.0, weight=weight, radius=radius)

    def decay_step(self) -> None:
        """Apply one multiplicative decay step (no-op when ``decay == 1``)."""
        if self.decay != 1.0:
            self.grid *= self.decay

    def normalized(self) -> np.ndarray:
        """Return the grid scaled to ``[0, 1]`` (all-zero grid stays zero)."""
        peak = float(self.grid.max())
        if peak <= 0.0:
            return np.zeros_like(self.grid)
        return self.grid / peak

    @property
    def total(self) -> float:
        return float(self.grid.sum())
