import numpy as np
import pytest
from test_cartesian import scan

import test_cartesian
from fieldstraight import fourier, measure_field
from fieldstraight.fieldmap import _design, _harmonic_terms, grid_mm, unwrap

SHAPE = (32, 32, 32)
FOV = (200.0, 200.0, 200.0)
DWELL = 1 / 40e3


def true_field(x, y, z):
    """Harmonic field in Hz, positions in mm. Passes the 667 Hz at which phase wraps."""
    u, v, w = x / 80, y / 80, z / 80
    return 60 + 800 * (u**2 - v**2) + 350 * w * (2 * w**2 - 3 * u**2 - 3 * v**2) + 300 * u * v + 250 * v


@pytest.fixture(scope="module")
def shifted_scans():
    delays = (0.0, 0.75e-3, 1.5e-3)
    fine = 4
    n = SHAPE[0]
    pixels = (np.arange(n) - n // 2) / n
    x = (pixels[:, None] + ((np.arange(fine) + 0.5) / fine - 0.5) / n).ravel()
    y = z = pixels
    X, Y, Z = np.meshgrid(x * 200, y * 200, z * 200, indexing="ij")
    f = true_field(X, Y, Z)
    ball = (X**2 + Y**2 + Z**2 < 78**2).astype(float)
    rng = np.random.default_rng(0)
    before = test_cartesian.SHAPE, test_cartesian.DWELL
    test_cartesian.SHAPE, test_cartesian.DWELL = SHAPE, DWELL
    try:
        images = [fourier(scan(ball * np.exp(-2j * np.pi * f * d), f, x, y, z)) for d in delays]
    finally:
        test_cartesian.SHAPE, test_cartesian.DWELL = before
    noise = rng.standard_normal((2, 3, *SHAPE)) * 0.03
    return np.array(images) + noise[0] + 1j * noise[1], delays


def test_every_term_is_harmonic():
    rng = np.random.default_rng(0)
    points = rng.uniform(-1, 1, (20, 3))
    h = 1e-3
    lap = -6 * _design(points, 5)
    for axis in np.eye(3) * h:
        lap += _design(points + axis, 5) + _design(points - axis, 5)
    assert np.abs(lap / h**2).max() < 1e-3
    assert sum(len(w) for _, w in _harmonic_terms(5)) == 36


def test_recovers_a_wrapped_field(shifted_scans):
    images, delays = shifted_scans
    field = measure_field(images, delays, FOV, DWELL, degree=4)
    X, Y, Z = np.meshgrid(*grid_mm(SHAPE, FOV), indexing="ij")
    inside = X**2 + Y**2 + Z**2 < 70**2
    truth = true_field(X, Y, Z)
    assert np.abs(truth[inside]).max() > 0.5 / 0.75e-3  # really does wrap
    assert np.abs(field.on_grid(SHAPE, FOV) - truth)[inside].max() < 40


def test_undoing_the_maps_own_distortion_matters(shifted_scans):
    images, delays = shifted_scans
    X, Y, Z = np.meshgrid(*grid_mm(SHAPE, FOV), indexing="ij")
    inside = X**2 + Y**2 + Z**2 < 70**2
    errors = [
        np.abs(measure_field(images, delays, FOV, d, degree=4).on_grid(SHAPE, FOV) - true_field(X, Y, Z))[inside].max()
        for d in (DWELL, 1e-12)
    ]
    assert errors[0] < 0.5 * errors[1]


def test_unwrap_leaves_islands_out():
    mask = np.zeros((7, 1, 1), bool)
    mask[[0, 1, 2, 5]] = True
    out = unwrap(np.zeros((7, 1, 1)), np.arange(7, 0, -1.0).reshape(7, 1, 1), mask)
    assert np.isfinite(out[:3]).all() and np.isnan(out[3:]).all()


def test_delays_must_match_images():
    with pytest.raises(ValueError, match="per delay"):
        measure_field(np.ones((3, 4, 4, 4)), (0, 1e-3), FOV, DWELL)
