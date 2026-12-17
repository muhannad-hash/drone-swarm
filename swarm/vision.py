"""Find people in downward-looking drone photos. Simulator-agnostic: plain RGB arrays in, ground positions out.

The detector is a classical colour-anomaly search (the idea behind the "RX" detectors used in
real aerial search): learn what the ground looks like from the photo itself, flag small patches
that do not fit, and keep the ones that are person-sized. It knows nothing about the simulation.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

HeightFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Camera:
    """Gimballed camera looking straight down; image right is +x, image up is +y."""
    width: int = 256
    height: int = 192
    fov_deg: float = 50.0  # vertical

    @property
    def focal(self) -> float:
        return self.height / 2 / np.tan(np.radians(self.fov_deg) / 2)

    def half_footprint(self, distance: float) -> tuple[float, float]:
        """Half-width and half-height (m) of the ground seen from `distance` above it."""
        return self.width / 2 * distance / self.focal, self.height / 2 * distance / self.focal

    def project(self, cam: np.ndarray, point: np.ndarray) -> tuple[float, float] | None:
        """Pixel (column, row) of a world point, or None if it is not below the camera."""
        depth = cam[2] - point[2]
        if depth <= 0.05:
            return None
        return (self.width / 2 + self.focal * (point[0] - cam[0]) / depth,
                self.height / 2 - self.focal * (point[1] - cam[1]) / depth)

    def to_ground(self, cam: np.ndarray, col: float, row: float, height: HeightFn) -> np.ndarray:
        """World point where the ray through a pixel meets the terrain."""
        dx, dy = (col - self.width / 2) / self.focal, -(row - self.height / 2) / self.focal
        x, y, z = cam[0], cam[1], 0.0
        for _ in range(8):
            z = float(height(x, y))
            x, y = cam[0] + dx * (cam[2] - z), cam[1] + dy * (cam[2] - z)
        return np.array([x, y, z])


@dataclass(frozen=True)
class Detection:
    col: float
    row: float
    box: tuple[int, int, int, int]  # col0, row0, col1, row1
    score: float


def anomaly_map(rgb: np.ndarray) -> np.ndarray:
    """How unlike the ground each pixel's colour is, in standard deviations."""
    img = ndimage.gaussian_filter(rgb[..., :3].astype(float), (0.7, 0.7, 0))
    total = img.sum(axis=2) + 30.0
    # Colour ratios barely change in shade; brightness is kept as a third, weaker cue.
    feats = np.stack([img[..., 0] / total, img[..., 2] / total, 0.12 * np.log(total)], axis=-1).reshape(-1, 3)
    keep = np.ones(len(feats), dtype=bool)
    dist = np.zeros(len(feats))
    for _ in range(4):  # refit without the outliers so that people don't blend into the model
        mean = feats[keep].mean(axis=0)
        cov = np.cov(feats[keep].T) + np.diag([0.008, 0.008, 0.015]) ** 2
        diff = feats - mean
        dist = np.sqrt(np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff))
        keep = dist < max(3.0, float(np.quantile(dist, 0.6)))
    return dist.reshape(rgb.shape[:2])


def _clothing_pixels(pixels: np.ndarray) -> int:
    """Pixels that look like clothes or skin: not a landscape colour (green, brown, grey), or very bright.

    Dark pixels never count: in shade, camera noise alone can produce any hue.
    """
    r, g, b = pixels[:, :3].astype(float).T
    hi = np.maximum(np.maximum(r, g), b)
    odd_hue = (hi > 70) & ((r > 1.4 * g) | (b > 1.2 * g))
    bright = hi > 175
    return int((odd_hue | bright).sum())


def detect_people(rgb: np.ndarray, metres_per_pixel: float, threshold: float = 5.0,
                  area_m2: tuple[float, float] = (0.12, 1.6), max_length_m: float = 2.4,
                  min_clothing_m2: float = 0.03) -> list[Detection]:
    """Person-sized patches that do not look like the ground around them."""
    score = anomaly_map(rgb)
    mask = ndimage.binary_closing(score > threshold, iterations=2)
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
    h, w = mask.shape
    out = []
    for i, (rows, cols) in enumerate(ndimage.find_objects(labels), start=1):
        if rows.start <= 2 or cols.start <= 2 or rows.stop >= h - 2 or cols.stop >= w - 2:
            continue  # cut off by the frame, so its size is unknown; the next photo will have it
        blob = labels[rows, cols] == i
        area = blob.sum() * metres_per_pixel ** 2
        length = np.hypot(*blob.shape) * metres_per_pixel
        if not area_m2[0] <= area <= area_m2[1] or length > max_length_m:
            continue
        if _clothing_pixels(rgb[rows, cols][blob]) * metres_per_pixel ** 2 < min_clothing_m2:
            continue  # shadow, rock or foliage
        r, c = np.nonzero(blob)
        out.append(Detection(cols.start + c.mean() + 0.5, rows.start + r.mean() + 0.5,
                             (cols.start, rows.start, cols.stop, rows.stop),
                             float(score[rows, cols][blob].mean())))
    return out


@dataclass
class Sighting:
    position: np.ndarray
    count: int = 1
    confirmed: bool = False


@dataclass
class SightingMap:
    """Merges detections from all drones; a spot counts once it was seen in `needed` photos."""
    merge_radius: float = 1.5
    needed: int = 2
    sightings: list[Sighting] = field(default_factory=list)

    def add(self, position: np.ndarray) -> Sighting | None:
        """Record a detection. Returns the sighting if this one confirmed it."""
        near = [s for s in self.sightings if np.linalg.norm(s.position[:2] - position[:2]) < self.merge_radius]
        if not near:
            self.sightings.append(Sighting(np.array(position, dtype=float)))
            return None
        s = min(near, key=lambda s: np.linalg.norm(s.position[:2] - position[:2]))
        s.count += 1
        s.position += (position - s.position) / s.count
        if not s.confirmed and s.count >= self.needed:
            s.confirmed = True
            return s
        return None

    @property
    def confirmed(self) -> list[Sighting]:
        return [s for s in self.sightings if s.confirmed]
