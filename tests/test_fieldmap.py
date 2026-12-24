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


def make_shifted_scans(dwell):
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
    test_cartesian.SHAPE, test_cartesian.DWELL = SHAPE, dwell
    try:
        images = [fourier(scan(ball * np.exp(-2j * np.pi * f * d), f, x, y, z)) for d in delays]
    finally:
        test_cartesian.SHAPE, test_cartesian.DWELL = before
    noise = rng.standard_normal((2, 3, *SHAPE)) * 0.03
    return np.array(images) + noise[0] + 1j * noise[1], delays


@pytest.fixture(scope="module")
def shifted_scans():
    return make_shifted_scans(DWELL)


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


def simple_scans(inside, field, delays=(0.0, 0.75e-3, 1.5e-3), noise=0.03):
    """Images without distortion, for tests of the fit alone. `inside` and `field` take x, y, z in mm."""
    grid = np.meshgrid(*grid_mm((24, 24, 24), FOV), indexing="ij")
    rng = np.random.default_rng(3)
    images = np.array([inside(*grid) * np.exp(-2j * np.pi * field(*grid) * d) for d in delays])
    return images + noise * (rng.standard_normal(images.shape) + 1j * rng.standard_normal(images.shape)), delays


def ball(x, y, z):
    return x**2 + y**2 + z**2 < 75**2


def gentle(x, y, z):
    return 40 + 2.0 * x - 1.5 * y + 0.02 * (x**2 - z**2)


def worst_error(field, truth, where):
    points = np.stack([a.ravel() for a in np.meshgrid(*grid_mm((24, 24, 24), FOV), indexing="ij")], 1)
    points = points[where(*points.T)]
    return np.abs(field.at(points) - truth(*points.T)).max()


def test_later_delays_make_the_map_more_precise():
    images, delays = simple_scans(ball, gentle, noise=0.1)
    all_three = measure_field(images, delays, FOV, 1e-9)
    first_two = measure_field(images[:2], delays[:2], FOV, 1e-9)
    assert all_three.residual_hz < 0.7 * first_two.residual_hz


def test_a_few_wild_voxels_do_not_bend_the_map():
    images, delays = simple_scans(ball, gentle)
    wild = np.random.default_rng(4).random(images.shape[1:]) < 0.05
    images[1:, wild & (np.arange(24) > 12)] *= np.exp(1j)
    assert worst_error(measure_field(images, delays, FOV, 1e-9), gentle, ball) < 6


def test_the_field_is_held_steady_beyond_the_measurement():
    field = measure_field(*simple_scans(ball, gentle), FOV, 1e-9)
    along = np.array([[0.6, 0.0, 0.8]]) * field.radius_mm
    assert np.allclose(field.at(3 * along), field.at(along))
    assert abs(field.at(0.5 * along) - field.at(along)) > 10


@pytest.mark.parametrize("inside", [
    lambda x, y, z: (x - 30) ** 2 + y**2 + z**2 < 50**2,
    lambda x, y, z: ball(x, y, z) & (np.abs(z) < 12),
    ball,
])  # fmt: skip
def test_only_trusts_places_near_the_measured_ones(inside):
    """An object off to one side, or a flat one, says nothing about the rest of the ball around the centre."""
    field = measure_field(*simple_scans(inside, true_field), FOV, 1e-9)
    points = np.stack([a.ravel() for a in np.meshgrid(*grid_mm((24, 24, 24), FOV), indexing="ij")], 1)
    trusted, seen = field.measured(points), inside(*points.T)
    off = np.abs(field.at(points) - true_field(*points.T))
    assert trusted[seen].mean() > 0.99
    assert off[trusted].max() < 25
    if inside is not ball:
        near = np.linalg.norm(points, axis=1) < field.radius_mm
        assert off[near & ~trusted].max() > 100  # the fit really is wild there


def test_unwrap_goes_around_a_bad_voxel():
    """Two ways lead to the last voxel: a short one through a bad voxel and a long one through good ones."""
    true = np.array([[0.0, 99.0, 8.0], [2.0, 4.0, 6.0]])[..., None]
    weight = np.array([[9.0, 0.1, 5.0], [8.0, 7.0, 6.0]])[..., None]
    phase = np.angle(np.exp(1j * true))
    phase[0, 1] = 0
    out = unwrap(phase, weight, np.ones(phase.shape, bool))
    good = weight > 1
    assert np.allclose(out[good], true[good])


def test_useless_field_scans_are_refused():
    images, delays = simple_scans(ball, gentle)
    rng = np.random.default_rng(5)
    cases = [
        (images, (0, 2e-3, 1e-3), "increase"),
        (images, (0, np.nan, 1e-3), "increase"),
        (np.where(np.arange(24) == 7, np.nan, images), delays, "NaN"),
        (0 * images, delays, "no signal"),
        (rng.standard_normal(images.shape) + 0j, delays, "no smooth field"),
        (simple_scans(lambda x, y, z: (x - 70) ** 2 + y**2 + z**2 < 15**2, gentle, noise=0)[0], delays, "centre"),
    ]
    for scans, times, reason in cases:
        with pytest.raises(ValueError, match=reason):
            measure_field(scans, times, FOV, 1e-9)
