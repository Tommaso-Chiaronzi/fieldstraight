"""Measure the magnetic field from spin-echo images with shifted readouts.

Two things make low-field maps awkward. The field varies so much that the
phase wraps, and the map is measured with images that are themselves bent by
the field. Both are handled here: the phase is unwrapped outwards from the
clearest voxel, and every measurement is moved back to where its signal really
came from before a smooth field is fitted.

The fit uses harmonic polynomials, the only smooth shapes a static field can
take in a region with no magnets or currents in it. They also give sensible
values between and slightly beyond the measured voxels.
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass

import numpy as np

# Phase left over by the fit, in turns over the longest delay. Good scans leave 0.03, pure noise over 0.7.
_WORST_FIT_TURNS = 0.2
# How loosely the fit may pin the field down, relative to the loosest voxel it was fitted to.
_LOOSEST = 2.0


def grid_mm(shape, fov_mm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxel centres in mm, with the scanner's centre at index n // 2."""
    return tuple((np.arange(n) - n // 2) / n * fov for n, fov in zip(shape, fov_mm))


def _points(shape, fov_mm) -> np.ndarray:
    return np.stack([a.ravel() for a in np.meshgrid(*grid_mm(shape, fov_mm), indexing="ij")], axis=1)


def _harmonic_terms(degree: int):
    """Harmonic polynomials as (exponents, weights) per degree."""
    for order in range(degree + 1):
        powers = [p for p in itertools.product(range(order + 1), repeat=3) if sum(p) == order]
        lower = {p: i for i, p in enumerate(q for q in itertools.product(range(order), repeat=3) if sum(q) == order - 2)}
        laplacian = np.zeros((len(lower), len(powers)))
        for column, p in enumerate(powers):
            for axis in range(3):
                if p[axis] >= 2:
                    q = tuple(v - 2 * (a == axis) for a, v in enumerate(p))
                    laplacian[lower[q], column] += p[axis] * (p[axis] - 1)
        if lower:
            _, singular, vh = np.linalg.svd(laplacian)
            weights = vh[(singular > 1e-9).sum() :]
        else:
            weights = np.eye(len(powers))
        yield powers, weights


def _design(points: np.ndarray, degree: int) -> np.ndarray:
    table = np.ones((degree + 1, *points.shape))
    for i in range(1, degree + 1):
        table[i] = table[i - 1] * points
    columns = []
    for powers, weights in _harmonic_terms(degree):
        monomials = np.stack([table[a, :, 0] * table[b, :, 1] * table[c, :, 2] for a, b, c in powers], axis=1)
        columns.append(monomials @ weights.T)
    return np.concatenate(columns, axis=1)


@dataclass(frozen=True)
class Field:
    """A smooth field in Hz.

    It can be trusted where ``measured`` says so: near the voxels it was fitted
    to, which need not fill a whole ball around the centre. ``certainty`` holds
    the matrix that turns the field's terms into how loosely they pin the field
    down at a point, scaled to 1 at the loosest voxel of the fit.
    """

    coefficients: np.ndarray
    degree: int
    radius_mm: float
    residual_hz: float
    certainty: np.ndarray

    def at(self, points_mm: np.ndarray) -> np.ndarray:
        """Field at points (n, 3). Beyond the measured radius it is held at the edge value."""
        return self._each(points_mm, lambda terms: terms @ self.coefficients)

    def measured(self, points_mm: np.ndarray) -> np.ndarray:
        """Whether the field scan had signal at or close to each of the points (n, 3)."""
        loose = self._each(points_mm, lambda terms: ((terms @ self.certainty) ** 2).sum(1))
        return (loose <= _LOOSEST) & (np.linalg.norm(points_mm, axis=1) <= self.radius_mm)

    def _each(self, points_mm, value) -> np.ndarray:
        r = np.linalg.norm(points_mm, axis=1)
        inside = points_mm / np.maximum(r, self.radius_mm)[:, None]
        chunks = np.array_split(inside, len(inside) // 50_000 + 1)
        return np.concatenate([value(_design(c, self.degree)) for c in chunks])

    def on_grid(self, shape, fov_mm) -> np.ndarray:
        return self.at(_points(shape, fov_mm)).reshape(shape)

    def measured_on_grid(self, shape, fov_mm) -> np.ndarray:
        return self.measured(_points(shape, fov_mm)).reshape(shape)


def unwrap(phase: np.ndarray, weight: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Unwrap a 3D phase image, visiting the strongest voxels first.

    Voxels not connected to the starting voxel come back as NaN.
    """
    out = np.full(phase.shape, np.nan)
    if not mask.any():
        raise ValueError("the mask is empty")
    start = np.unravel_index(np.argmax(np.where(mask, weight, -np.inf)), phase.shape)
    out[start] = phase[start]
    heap = [(-weight[start], start)]
    while heap:
        _, here = heapq.heappop(heap)
        for axis, step in itertools.product(range(3), (-1, 1)):
            there = list(here)
            there[axis] += step
            if not 0 <= there[axis] < phase.shape[axis]:
                continue
            there = tuple(there)
            if mask[there] and np.isnan(out[there]):
                jump = phase[there] - out[here]
                out[there] = phase[there] - 2 * np.pi * np.round(jump / (2 * np.pi))
                heapq.heappush(heap, (-weight[there], there))
    return out


def measure_field(images, delays_s, fov_mm, dwell_s, *, degree=6, threshold=0.25) -> Field:
    """Fit a field to complex images (delay, readout, phase 1, phase 2).

    ``delays_s`` are the extra times between echo and readout centre. The
    field is assumed to be nearest zero, within half a phase turn over the
    shortest delay step, on average over the middle of the object.
    """
    images = np.asarray(images)
    delays = np.asarray(delays_s, float)
    if images.ndim != 4 or len(images) != len(delays) or len(delays) < 2:
        raise ValueError("need one 3D image per delay, and at least two delays")
    if not (np.diff(delays) > 0).all():
        raise ValueError("delays must increase")
    if not np.isfinite(images).all():
        raise ValueError("the field scan holds NaN or infinite values")
    if not images.any():
        raise ValueError("the field scan holds no signal")
    strength = np.sqrt((np.abs(images) ** 2).mean(0))
    mask = strength > threshold * np.percentile(strength, 99)

    first = np.angle(images[1] * images[0].conj())
    turns = -unwrap(first, strength, mask) / (2 * np.pi)
    mask = np.isfinite(turns)
    points = _points(images.shape[1:], fov_mm)[mask.ravel()]
    middle = np.linalg.norm(points, axis=1) < 0.5 * np.linalg.norm(points, axis=1).max()
    if not middle.any():
        raise ValueError("no signal near the scanner's centre, so the field's offset is unknown")
    turns = turns[mask]
    field = (turns - np.round(np.median(turns[middle]))) / (delays[1] - delays[0])
    # Later delays are more precise. Use the running estimate to resolve their wraps.
    for image, delay in zip(images[2:], delays[2:]):
        span = delay - delays[0]
        turns = -np.angle(image * images[0].conj())[mask] / (2 * np.pi)
        field = (turns + np.round(field * span - turns)) / span

    # A voxel's signal came from field * dwell (in fields of view) away.
    true = points.copy()
    true[:, 0] -= field * dwell_s * fov_mm[0]
    radius = float(np.linalg.norm(true, axis=1).max())
    design = _design(true / radius, degree)
    weight = strength[mask] / strength.max()
    for _ in range(10):
        root = np.sqrt(weight)[:, None]
        coefficients = np.linalg.lstsq(design * root, field * root[:, 0], rcond=None)[0]
        off = np.abs(field - design @ coefficients)
        scale = 1.4826 * np.median(off) + 1e-9
        weight = strength[mask] / strength.max() / np.maximum(1, off / (2 * scale))
    if scale * (delays[-1] - delays[0]) > _WORST_FIT_TURNS:
        raise ValueError(f"no smooth field fits the field scan (it is off by {scale:.0f} Hz); is it noisy, or are the delays wrong?")
    certainty = np.linalg.pinv(np.linalg.qr(design, mode="r"))
    certainty /= np.sqrt(((design @ certainty) ** 2).sum(1).max())
    return Field(coefficients, degree, radius, float(scale), certainty)
