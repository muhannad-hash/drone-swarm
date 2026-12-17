"""Coverage planning: split a rectangular search area among drones and build sweep paths."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Area:
    """Axis-aligned rectangular search area in metres (world frame)."""
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min


def split_into_strips(area: Area, n: int) -> list[Area]:
    """Divide the area into n equal-width vertical strips, one per drone."""
    if n < 1:
        raise ValueError("need at least one drone")
    edges = np.linspace(area.x_min, area.x_max, n + 1)
    return [Area(edges[i], edges[i + 1], area.y_min, area.y_max) for i in range(n)]


def lawnmower_path(strip: Area, lane_spacing: float, altitude: float) -> np.ndarray:
    """Boustrophedon ("lawnmower") sweep of a strip; returns an (N, 3) array of waypoints.

    Lanes run along y. Their count is chosen so that neighbouring lanes are at most
    `lane_spacing` apart and the outer lanes sit half a spacing inside the strip edges.
    """
    if lane_spacing <= 0:
        raise ValueError("lane_spacing must be positive")
    n_lanes = max(1, int(np.ceil(strip.width / lane_spacing)))
    lane_w = strip.width / n_lanes
    xs = strip.x_min + lane_w * (np.arange(n_lanes) + 0.5)
    pts = []
    for i, x in enumerate(xs):
        ys = (strip.y_min, strip.y_max) if i % 2 == 0 else (strip.y_max, strip.y_min)
        pts.append((x, ys[0], altitude))
        pts.append((x, ys[1], altitude))
    return np.array(pts, dtype=float)


def plan_swarm(area: Area, n_drones: int, sensor_radius: float, altitude: float,
               overlap: float = 0.2) -> list[np.ndarray]:
    """One sweep path per drone. `overlap` is the fraction of sensor footprint shared by adjacent lanes."""
    spacing = 2 * sensor_radius * (1 - overlap)
    return [lawnmower_path(s, spacing, altitude) for s in split_into_strips(area, n_drones)]


class PathFollower:
    """Moves a "carrot" target along a polyline at constant speed for a position controller to chase."""

    def __init__(self, waypoints: np.ndarray, speed: float, start_time: float = 0.0):
        self.wp = np.asarray(waypoints, dtype=float)
        seg = np.linalg.norm(np.diff(self.wp, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.cum[-1])
        self.speed = speed
        self.start_time = start_time

    @property
    def end_time(self) -> float:
        return self.start_time + self.length / self.speed

    def progress(self, t: float) -> float:
        """Distance the carrot has travelled along the path at time t."""
        return min(max(t - self.start_time, 0.0) * self.speed, self.length)

    def progress_at(self, pos: np.ndarray, t: float, max_lag: float = 1.0) -> float:
        """Distance along the path actually flown: the point nearest `pos`, up to `max_lag` behind the carrot."""
        s = self.progress(t)
        candidates = np.linspace(max(0.0, s - max_lag), s, 51)
        dists = [np.linalg.norm(self.point_at(c) - pos) for c in candidates]
        return float(candidates[int(np.argmin(dists))])

    def path_from(self, s: float) -> np.ndarray:
        """Waypoints still ahead after travelling distance s, starting at that point."""
        return np.vstack([self.point_at(s), self.wp[self.cum > s]])

    def target(self, t: float) -> np.ndarray:
        return self.point_at(self.progress(t))

    def point_at(self, s: float) -> np.ndarray:
        i = int(np.searchsorted(self.cum, s, side="right")) - 1
        i = min(i, len(self.wp) - 2) if len(self.wp) > 1 else 0
        if len(self.wp) == 1:
            return self.wp[0].copy()
        seg_len = self.cum[i + 1] - self.cum[i]
        a = 0.0 if seg_len == 0 else (s - self.cum[i]) / seg_len
        return self.wp[i] + a * (self.wp[i + 1] - self.wp[i])

    def done(self, t: float) -> bool:
        return (t - self.start_time) * self.speed >= self.length


def split_path(waypoints: np.ndarray, n: int) -> list[np.ndarray]:
    """Cut a polyline into n consecutive pieces of equal length."""
    if n < 1:
        raise ValueError("need at least one piece")
    f = PathFollower(waypoints, speed=1.0)
    cuts = np.linspace(0.0, f.length, n + 1)
    return [np.vstack([f.point_at(a), f.wp[(f.cum > a) & (f.cum < b)], f.point_at(b)])
            for a, b in zip(cuts, cuts[1:])]


def share_path(remaining: np.ndarray, ends: dict[int, np.ndarray], altitudes: dict[int, float],
               min_piece: float = 1.0) -> dict[int, np.ndarray]:
    """Share a drone's unswept path among other drones.

    `ends` maps each helper's id to the point where its current work finishes. Returns extra
    waypoints, to append to that work, for each helper that gets a piece. Closest helper/piece
    pairs are matched first, and a piece is flown from its nearer end.

    Helpers cross each other's strips, so each does extra work at its own entry in `altitudes`,
    which should differ between drones and lie above the normal sweep. Work too short to give
    everyone `min_piece` metres goes to fewer drones.
    """
    length = float(np.linalg.norm(np.diff(remaining[:, :2], axis=0), axis=1).sum())
    if length < 1e-6:
        return {}
    if not ends:
        raise ValueError("no drones to take over")
    pieces = split_path(remaining, min(len(ends), max(1, int(length / min_piece))))
    options = sorted((float(np.linalg.norm(piece[end, :2] - pos[:2])), j, i, end)
                     for j, pos in ends.items() for i, piece in enumerate(pieces) for end in (0, -1))
    extra: dict[int, np.ndarray] = {}
    taken: set[int] = set()
    for _, j, i, end in options:
        if j in extra or i in taken:
            continue
        taken.add(i)
        piece = (pieces[i] if end == 0 else pieces[i][::-1]).copy()
        piece[:, 2] = altitudes[j]
        climb = [ends[j][0], ends[j][1], altitudes[j]]
        extra[j] = np.vstack([climb, piece])
    return extra


class CoverageGrid:
    """Occupancy-style grid recording which cells any drone's sensor has seen."""

    def __init__(self, area: Area, resolution: float = 0.1):
        self.area = area
        self.res = resolution
        self.nx = int(np.ceil(area.width / resolution))
        self.ny = int(np.ceil(area.height / resolution))
        cx = area.x_min + resolution * (np.arange(self.nx) + 0.5)
        cy = area.y_min + resolution * (np.arange(self.ny) + 0.5)
        self.cx, self.cy = np.meshgrid(cx, cy, indexing="ij")
        self.seen = np.zeros((self.nx, self.ny), dtype=bool)

    def mark(self, x: float, y: float, radius: float) -> None:
        self.seen |= (self.cx - x) ** 2 + (self.cy - y) ** 2 <= radius ** 2

    def mark_box(self, x: float, y: float, half_w: float, half_h: float) -> None:
        """Mark a photo's rectangular ground footprint as seen."""
        self.seen |= (np.abs(self.cx - x) <= half_w) & (np.abs(self.cy - y) <= half_h)

    @property
    def fraction(self) -> float:
        return float(self.seen.mean())
