"""Learn how a scanner bends images from an object with flat walls, when there is no field map.

Uneven magnets and gradient coils both shift the image along the readout by a smooth amount that
obeys Laplace's equation. A flat wall that looks curved shows that shift directly.

Flat walls cannot show a constant shift, a tilt or a change of scale, so those are not corrected.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .fieldmap import _design, grid_mm

_UNIT_MM = 50.0


@dataclass(frozen=True)
class Wall:
    """Points on a wall that is flat in reality and square to the readout.

    `depth_mm` is roughly where the wall sits along the readout. `seen_mm` is where the image shows
    it at each (phase 1, phase 2) position in `across_mm`.
    """

    depth_mm: float
    across_mm: np.ndarray
    seen_mm: np.ndarray


def _bending(degree: int, x, y, z) -> np.ndarray:
    """Harmonic shapes of degree 2 and up: flat walls say nothing about degrees 0 and 1."""
    points = np.stack(np.broadcast_arrays(x, y, z), axis=-1) / _UNIT_MM
    flat = _design(points.reshape(-1, 3), degree)[:, 4:]
    return flat.reshape(*points.shape[:-1], -1)


@dataclass(frozen=True)
class Bend:
    """A learned shift along the readout, trusted only inside the cylinder that was measured."""

    weights: np.ndarray
    degree: int
    centre_mm: tuple[float, float]
    radius_mm: float
    span_mm: tuple[float, float]

    def shift_mm(self, x, y, z) -> np.ndarray:
        """How far the image of the point (x, y, z) is moved along the readout."""
        x, y, z = np.broadcast_arrays(x, np.subtract(y, self.centre_mm[0]), np.subtract(z, self.centre_mm[1]))
        parts = np.array_split(np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1), x.size // 50_000 + 1)
        return np.concatenate([_bending(self.degree, *p.T) @ self.weights for p in parts]).reshape(x.shape)

    def covers(self, x, y, z) -> np.ndarray:
        across = np.hypot(y - self.centre_mm[0], z - self.centre_mm[1])
        return (across <= self.radius_mm) & (x >= self.span_mm[0]) & (x <= self.span_mm[1])


def _placement(walls: Sequence[Wall], centre_mm):
    """Unknowns that say where the object lies: one offset for each wall and one tilt for all."""
    rows = []
    for i, wall in enumerate(walls):
        block = np.zeros((len(wall.seen_mm), len(walls) + 2))
        block[:, i] = 1
        block[:, -2:] = (wall.across_mm - centre_mm) / _UNIT_MM
        rows.append(block)
    return rows


def learn_bend(walls: Sequence[Wall], centre_mm, degree: int = 4, damping: float = 0.05) -> Bend:
    """Find the smallest smooth shift that makes every wall flat and all of them parallel."""
    centre = np.asarray(centre_mm, float)
    a, b = [], []
    for wall, place in zip(walls, _placement(walls, centre)):
        y, z = (wall.across_mm - centre).T
        weight = len(y) ** -0.5  # each wall counts the same
        a.append(weight * np.hstack([place, _bending(degree, wall.depth_mm, y, z)]))
        b.append(weight * wall.seen_mm)
    a, b = np.vstack(a), np.concatenate(b)
    ridge = np.full(a.shape[1], damping**2)
    ridge[: len(walls) + 2] *= 1e-6
    weights = np.linalg.solve(a.T @ a + np.diag(ridge), a.T @ b)[len(walls) + 2 :]
    depths = [wall.depth_mm for wall in walls]
    radius = max(np.hypot(*(wall.across_mm - centre).T).max() for wall in walls)
    return Bend(weights, degree, tuple(centre), float(radius), (min(depths), max(depths)))


def flatness_mm(walls: Sequence[Wall], centre_mm, bend: Bend | None = None) -> list[float]:
    """How far each wall is from flat and parallel to the others (rms), after removing `bend`."""
    centre = np.asarray(centre_mm, float)
    left = [
        w.seen_mm - (0 if bend is None else bend.shift_mm(w.depth_mm, *w.across_mm.T)) for w in walls
    ]
    place = _placement(walls, centre)
    fit = np.linalg.lstsq(np.vstack(place), np.concatenate(left), rcond=None)[0]
    return [float(np.sqrt(np.mean((v - p @ fit) ** 2))) for v, p in zip(left, place)]


def straighten(image: np.ndarray, fov_mm, bend: Bend) -> np.ndarray:
    """Undo a learned bend in a magnitude image (readout, phase 1, phase 2).

    Everything outside the measured cylinder is set to zero, because nothing is known there.
    """
    grid = np.meshgrid(*grid_mm(image.shape, fov_mm), indexing="ij")
    shift = bend.shift_mm(*grid)
    step = fov_mm[0] / image.shape[0]
    stretch = 1 + np.gradient(shift, step, axis=0)
    source = np.arange(image.shape[0])[:, None, None] + shift / step
    low = np.clip(np.floor(source).astype(int), 0, image.shape[0] - 2)
    part = np.clip(source - low, 0, 1)
    values = (1 - part) * np.take_along_axis(image, low, 0) + part * np.take_along_axis(image, low + 1, 0)
    return np.where(bend.covers(*grid) & (stretch > 0), values * stretch, 0)
