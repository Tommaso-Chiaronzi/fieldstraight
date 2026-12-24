"""Cartesian spin-echo (RARE/TSE) reconstruction with a known field map.

Signal model, with positions x, y, z in fractions of the field of view and
integer k-space indices centred on zero:

    s(kx, ky, kz) = sum_r m(r) exp(-2i pi (kx x + ky y + kz z + df(r) t(kx)))

The refocusing pulse cancels the field's phase at the echo, so what is left
depends on the readout time alone. The two phase-encode axes can therefore be
undone with ordinary FFTs, leaving one small independent problem per readout
line. That is exact, not an approximation.

All arrays are ordered (readout, phase 1, phase 2), with k-space centre at
index n // 2. Field maps are in Hz on the image grid. The dwell time is in
seconds, and negative if the readout gradient runs the other way relative to
the field map's sign.
"""
from __future__ import annotations

import numpy as np


def _centred(n: int) -> np.ndarray:
    return np.arange(n) - n // 2


def _ifft(a: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    shifted = np.fft.ifftshift(a, axes=axes)
    return np.fft.fftshift(np.fft.ifftn(shifted, axes=axes), axes=axes)


def _check(kspace: np.ndarray, field_hz: np.ndarray, dwell_s: float) -> None:
    if kspace.ndim != 3:
        raise ValueError(f"kspace must have 3 axes, got shape {kspace.shape}")
    if field_hz.shape != kspace.shape:
        raise ValueError(f"field map {field_hz.shape} and kspace {kspace.shape} differ in shape")
    if not np.isfinite(field_hz).all():
        raise ValueError("field map holds NaN or infinite values")
    if not np.isfinite(kspace).all():
        raise ValueError("kspace holds NaN or infinite values")
    if not np.isfinite(dwell_s) or dwell_s == 0:
        raise ValueError("dwell time must be finite and non-zero")


def _encoding(field_lines: np.ndarray, dwell_s: float) -> np.ndarray:
    """Encoding matrices (line, k, x) for field lines (line, x)."""
    n = field_lines.shape[1]
    k = _centred(n)
    # Off-resonance over the readout is a shift of x by df * dwell.
    position = k / n + field_lines * dwell_s
    step = np.exp(-2j * np.pi * position)
    out = np.empty((len(field_lines), n, n), np.complex128)
    out[:, 0] = np.exp(-2j * np.pi * k[0] * position)
    for i in range(1, n):
        np.multiply(out[:, i - 1], step, out=out[:, i])
    return out


def _by_line(kspace, field_hz, dwell_s, solve, batch):
    n, ny, nz = kspace.shape
    hybrid = np.ascontiguousarray(_ifft(kspace, (1, 2)).reshape(n, -1).T)
    field = np.ascontiguousarray(field_hz.reshape(n, -1).T, dtype=float)
    out = np.empty_like(hybrid, dtype=np.complex128)
    for i in range(0, len(hybrid), batch):
        part = slice(i, i + batch)
        out[part] = solve(_encoding(field[part], dwell_s), hybrid[part])
    return out.T.reshape(n, ny, nz)


def fourier(kspace: np.ndarray) -> np.ndarray:
    """Plain reconstruction, ignoring the field."""
    return _ifft(kspace, (0, 1, 2))


def conjugate_phase(kspace, field_hz, dwell_s, *, batch=64) -> np.ndarray:
    """Conjugate-phase reconstruction. Corrects position, not signal pile-up."""
    _check(kspace, field_hz, dwell_s)

    def solve(e, s):
        return (s[:, None, :] @ e.conj())[:, 0] / e.shape[1]

    return _by_line(kspace, field_hz, dwell_s, solve, batch)


def least_squares(kspace, field_hz, dwell_s, *, damping=0.02, batch=64) -> np.ndarray:
    """Tikhonov-damped least squares. Also corrects pile-up and dimming.

    ``damping`` is relative to an undistorted voxel's weight. Raise it for
    noisy scans.
    """
    _check(kspace, field_hz, dwell_s)
    if not damping > 0:
        raise ValueError("damping must be positive")

    def solve(e, s):
        n = e.shape[1]
        eh = np.ascontiguousarray(e.conj().transpose(0, 2, 1))
        normal = eh @ e
        normal[:, np.arange(n), np.arange(n)] += damping * n
        return np.linalg.solve(normal, eh @ s[:, :, None])[:, :, 0]

    return _by_line(kspace, field_hz, dwell_s, solve, batch)
