"""Radial (PETRA and other centre-out) reconstruction with a known field map.

Signal model, with positions r in fractions of the field of view, k in cycles
per field of view, and t the time since the excitation pulse:

    s_j = sum_r m(r) exp(-2i pi (k_j . r + df(r) t_j))

There is no echo here, so the field acts from the pulse onwards, and it blurs
in every direction at once. The trick that splits Cartesian scans into lines
does not apply. Instead the field term is written as a short sum

    exp(-2i pi df t) = sum_l time_l(t) space_l(df)

found by a singular value decomposition, so that applying the model costs a
handful of non-uniform FFTs. The image is then solved for with conjugate
gradients.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Trajectory:
    """Sample positions (cycles per field of view), times and k-space volumes."""

    k: np.ndarray
    time_s: np.ndarray
    volume: np.ndarray


def petra(shape, spokes: int, samples: int, dwell_s: float, dead_s: float) -> Trajectory:
    """A PETRA scan: centre-out spokes, with the missed centre measured point by point."""
    edge = np.array(shape) / 2
    i = np.arange(spokes) + 0.5
    polar, turn = np.arccos(1 - 2 * i / spokes), np.pi * (1 + 5**0.5) * i
    direction = np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], 1)
    time = dead_s + dwell_s * np.arange(samples)
    radius = time / time[-1]
    spoke_k = (radius[:, None, None] * direction * edge).reshape(-1, 3)
    step = radius[1] - radius[0]
    shell = 4 * np.pi * radius**2 * step * edge.prod() / spokes

    # The dead time hides the centre, which is filled at one fixed time.
    reach = np.ceil(radius[0] * edge).astype(int)
    points = np.stack(np.meshgrid(*(np.arange(-n, n + 1) for n in reach), indexing="ij"), -1).reshape(-1, 3)
    points = points[np.linalg.norm(points / edge, axis=1) < radius[0] - step / 2]
    return Trajectory(
        np.concatenate([points, spoke_k]).astype(float),
        np.concatenate([np.full(len(points), dead_s), np.repeat(time, spokes)]),
        np.concatenate([np.ones(len(points)), np.repeat(shell, spokes)]),
    )


class RadialModel:
    """The signal model and its adjoint, for one trajectory and field map."""

    def __init__(self, k, time_s, shape, field_hz=None, *, tolerance=1e-3):
        import finufft

        k, time_s = np.asarray(k, float), np.asarray(time_s, float)
        if k.ndim != 2 or k.shape[1] != 3 or time_s.shape != (len(k),):
            raise ValueError("k must be (samples, 3), with one time per sample")
        if not (np.isfinite(k).all() and np.isfinite(time_s).all()):
            raise ValueError("the trajectory holds NaN or infinite values")
        if (np.abs(k) > np.array(shape) / 2 * (1 + 1e-9)).any():
            raise ValueError("the trajectory goes beyond the image's resolution")
        self.shape = tuple(shape)
        field = np.zeros(self.shape) if field_hz is None else np.asarray(field_hz, float)
        if field.shape != self.shape or not np.isfinite(field).all():
            raise ValueError("the field map must match the image's shape and be finite")
        self._split(time_s, field, tolerance)

        points = [np.clip(2 * np.pi * k[:, a] / n, -np.pi, np.pi).astype(np.float32) for a, n in enumerate(self.shape)]
        count = len(self.in_time)
        self._to_k = finufft.Plan(2, self.shape, count, tolerance, -1, dtype=np.complex64)
        self._to_image = finufft.Plan(1, self.shape, count, tolerance, 1, dtype=np.complex64)
        self._to_k.setpts(*points)
        self._to_image.setpts(*points)

    def _split(self, time_s, field, tolerance):
        times, where = np.unique(time_s, return_inverse=True)
        middle = (field.min() + field.max()) / 2
        # Fine enough that linear interpolation between columns stays below the tolerance.
        turns = (field.max() - field.min()) * times.max()
        table = np.linspace(field.min(), field.max(), int(np.ceil(5 * turns / np.sqrt(tolerance))) + 2)
        exact = np.exp(-2j * np.pi * np.outer(times, table - middle))
        u, singular, _ = np.linalg.svd(exact, full_matrices=False)
        left = np.sqrt(np.cumsum(singular[::-1] ** 2)[::-1] / (singular**2).sum())
        rank = max(1, int((left > tolerance / 3).sum()))
        u = u[:, :rank]
        weights = u.conj().T @ exact
        carrier = np.exp(-2j * np.pi * middle * times)
        self.in_time = np.ascontiguousarray((u * carrier[:, None])[where].T, np.complex64)
        self.in_space = np.stack([
            np.interp(field, table, w.real) + 1j * np.interp(field, table, w.imag) for w in weights
        ]).astype(np.complex64)  # fmt: skip

    def forward(self, image: np.ndarray) -> np.ndarray:
        parts = self._to_k.execute((self.in_space * image).astype(np.complex64))
        return np.einsum("ls,ls->s", self.in_time, parts.reshape(self.in_time.shape))

    def adjoint(self, samples: np.ndarray) -> np.ndarray:
        parts = self._to_image.execute((self.in_time.conj() * samples).astype(np.complex64))
        return np.einsum("lxyz,lxyz->xyz", self.in_space.conj(), parts.reshape(self.in_space.shape))


def reconstruct_radial(samples, trajectory: Trajectory, shape, field_hz=None, *, iterations=8, damping=1e-2, tolerance=1e-3):
    """Weighted, damped least squares by conjugate gradients. Omit the field to ignore it."""
    model = RadialModel(trajectory.k, trajectory.time_s, shape, field_hz, tolerance=tolerance)
    samples = np.asarray(samples)
    if samples.shape != trajectory.time_s.shape or not np.isfinite(samples).all():
        raise ValueError("need one finite value per sample of the trajectory")
    weight = trajectory.volume / np.prod(shape)

    image = np.zeros(shape, np.complex128)
    residual = model.adjoint(weight * samples)
    direction, size = residual.copy(), np.vdot(residual, residual).real
    start = size
    for _ in range(iterations):
        if size <= 1e-16 * start:
            break
        step = model.adjoint(weight * model.forward(direction)) + damping * direction
        length = size / np.vdot(direction, step).real
        image += length * direction
        residual -= length * step
        size, before = np.vdot(residual, residual).real, size
        direction = residual + size / before * direction
    return image
