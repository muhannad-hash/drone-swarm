"""Search where people are most likely to be first.

Lost people tend to stay near trails and buildings, so searchers weight those areas on the map.
`feature_prior` turns map features into a likelihood, and `priority_path` picks where in its
strip a drone starts sweeping, so that likely areas are seen early while all of it is covered.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from swarm.planner import Area, lawnmower_path

ValueFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def distance_to_polyline(x: np.ndarray, y: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance from each point (x, y) to a polyline of (N, 2) points."""
    pts = np.stack([np.ravel(x), np.ravel(y)], axis=1)[:, None, :]
    a, b = line[:-1][None], line[1:][None]
    ab = b - a
    t = np.clip(((pts - a) * ab).sum(-1) / np.maximum((ab ** 2).sum(-1), 1e-12), 0, 1)
    d = np.linalg.norm(pts - (a + t[..., None] * ab), axis=-1).min(axis=1)
    return d.reshape(np.shape(x))


def feature_prior(lines: list[np.ndarray], points: np.ndarray, sigma_line: float = 6.0,
                  sigma_point: float = 8.0, base: float = 0.15) -> ValueFn:
    """Relative likelihood of finding someone at (x, y), from trails (`lines`) and buildings (`points`)."""
    def value(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        v = np.full(x.shape, base)
        for line in lines:
            v = v + np.exp(-0.5 * (distance_to_polyline(x, y, line) / sigma_line) ** 2)
        for px, py in np.reshape(points, (-1, 2)):
            v = v + np.exp(-0.5 * (np.hypot(x - px, y - py) / sigma_point) ** 2)
        return v
    return value


def expected_find_time(route: np.ndarray, value: ValueFn, start: np.ndarray, step: float = 1.0) -> float:
    """Average distance flown before each point of the route is seen, weighted by likelihood.

    Divide by the speed to get the expected time to find someone, if the likelihood is right.
    """
    seg = np.linalg.norm(np.diff(route[:, :2], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    s = np.arange(0.0, cum[-1] + 1e-9, step)
    x = np.interp(s, cum, route[:, 0])
    y = np.interp(s, cum, route[:, 1])
    w = value(x, y)
    approach = float(np.linalg.norm(route[0, :2] - np.asarray(start, float)[:2]))
    return float((w * (s + approach)).sum() / w.sum())


def _loop_from(ring: np.ndarray, s: float) -> np.ndarray:
    """The closed polyline `ring` (first point repeated at the end), walked once around from distance s."""
    seg = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    i = min(int(np.searchsorted(cum, s, side="right")) - 1, len(seg) - 1)
    a = (s - cum[i]) / seg[i] if seg[i] > 0 else 0.0
    here = ring[i] + a * (ring[i + 1] - ring[i])
    return np.vstack([here, ring[i + 1:], ring[1:i + 1], here])


def priority_path(strip: Area, lane_spacing: float, altitude: float, value: ValueFn,
                  start: np.ndarray, step: float = 3.0) -> np.ndarray:
    """Lawnmower sweep of a strip, started where it pays off most; returns (N, 3) waypoints.

    A lawnmower sweep plus the hop from its last lane back to its first is a loop. Any point
    on that loop can be the start, in either direction. This picks the start with the lowest
    expected time to find someone under `value`, so it never does worse than a plain sweep
    (one of the options), and costs at most one crossing of the strip in extra flying.
    """
    plain = lawnmower_path(strip, lane_spacing, altitude)[:, :2]
    best_route, best = plain, expected_find_time(plain, value, start)
    for ring in (np.vstack([plain, plain[:1]]), np.vstack([plain[::-1], plain[-1:]])):
        if np.linalg.norm(plain[0] - plain[-1]) < 1e-9:
            continue
        perimeter = float(np.linalg.norm(np.diff(ring, axis=0), axis=1).sum())
        closing = float(np.linalg.norm(ring[-1] - ring[-2]))
        for s in np.arange(0.0, perimeter - closing, step):
            route = _loop_from(ring, s)
            # Skip the closing hop when the loop starts at a lane end next to it.
            for trimmed in (route, route[:-1] if s == 0 else route):
                cost = expected_find_time(trimmed, value, start)
                if cost < best - 1e-9:
                    best_route, best = trimmed, cost
    keep = np.ones(len(best_route), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(best_route, axis=0), axis=1) > 1e-9
    route = best_route[keep]
    return np.column_stack([route, np.full(len(route), altitude)])
