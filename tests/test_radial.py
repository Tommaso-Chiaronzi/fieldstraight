import numpy as np
import pytest

from fieldstraight.radial import RadialModel, petra, reconstruct_radial

SHAPE = (14, 12, 10)
SCAN = petra(SHAPE, spokes=220, samples=12, dwell_s=100e-6, dead_s=300e-6)


def positions():
    return np.meshgrid(*[(np.arange(n) - n // 2) / n for n in SHAPE], indexing="ij")


def field():
    x, y, z = positions()
    return 900 * (4 * x**2 - 4 * y * z) + 700 * x + 150


def ball():
    x, y, z = positions()
    return np.exp(-(((x - 0.05) / 0.2) ** 2 + (y / 0.18) ** 2 + (z / 0.2) ** 2)) * (1 + 0.5j)


def exact(image, k, time_s, field_hz):
    r = np.stack([a.ravel() for a in positions()])
    return np.exp(-2j * np.pi * (k @ r + np.outer(time_s, field_hz.ravel()))) @ image.ravel()


@pytest.mark.parametrize("tolerance", [1e-3, 1e-5])
def test_the_model_equals_the_exact_sum(tolerance):
    rng = np.random.default_rng(0)
    image = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    want = exact(image, SCAN.k, SCAN.time_s, field())
    got = RadialModel(SCAN.k, SCAN.time_s, SHAPE, field(), tolerance=tolerance).forward(image)
    assert np.linalg.norm(got - want) < 10 * tolerance * np.linalg.norm(want)


def test_the_test_field_is_strong_enough_to_matter():
    turns = np.ptp(field()) * SCAN.time_s.max()
    assert turns > 1
    split = RadialModel(SCAN.k, SCAN.time_s, SHAPE, field())
    assert 3 < len(split.in_time) < 20


def test_forward_and_adjoint_match():
    rng = np.random.default_rng(1)
    model = RadialModel(SCAN.k, SCAN.time_s, SHAPE, field(), tolerance=1e-5)
    image = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    samples = rng.standard_normal(len(SCAN.k)) + 1j * rng.standard_normal(len(SCAN.k))
    one, two = np.vdot(samples, model.forward(image)), np.vdot(model.adjoint(samples), image)
    assert abs(one - two) < 1e-4 * abs(one)


def test_petra_covers_k_space_once():
    assert np.abs(SCAN.k).max() <= max(SHAPE) / 2
    assert SCAN.volume.sum() == pytest.approx(np.pi / 6 * np.prod(SHAPE), rel=0.15)
    centre = SCAN.time_s == SCAN.time_s.min()
    assert (SCAN.k[centre] == 0).all(1).sum() == 1


def test_correction_recovers_the_image():
    signal = exact(ball(), SCAN.k, SCAN.time_s, field())
    fixed = reconstruct_radial(signal, SCAN, SHAPE, field())
    ignored = reconstruct_radial(signal, SCAN, SHAPE)
    size = np.linalg.norm(ball())
    assert np.linalg.norm(fixed - ball()) < 0.05 * size
    assert np.linalg.norm(ignored - ball()) > 0.3 * size


def test_wrong_sign_makes_it_worse():
    signal = exact(ball(), SCAN.k, SCAN.time_s, field())
    ignored, wrong = (reconstruct_radial(signal, SCAN, SHAPE, f) for f in (None, -field()))
    assert np.linalg.norm(abs(wrong) - abs(ball())) > np.linalg.norm(abs(ignored) - abs(ball()))


def test_bad_input_is_refused():
    good = np.zeros(len(SCAN.k), complex)
    with pytest.raises(ValueError, match="field map"):
        RadialModel(SCAN.k, SCAN.time_s, SHAPE, np.zeros((3, 3, 3)))
    with pytest.raises(ValueError, match="resolution"):
        RadialModel(SCAN.k * 2, SCAN.time_s, SHAPE)
    with pytest.raises(ValueError, match="finite"):
        reconstruct_radial(np.where(np.arange(len(good)) == 3, np.nan, good), SCAN, SHAPE)
    with pytest.raises(ValueError, match="one time per sample"):
        RadialModel(SCAN.k, SCAN.time_s[:-1], SHAPE)


def test_reaches_the_weighted_least_squares_answer_in_few_steps():
    r = np.stack([a.ravel() for a in positions()])
    model = np.exp(-2j * np.pi * (SCAN.k @ r + np.outer(SCAN.time_s, field().ravel())))
    signal = model @ ball().ravel()
    weight = SCAN.volume / np.prod(SHAPE)
    normal = (model.conj().T * weight) @ model + 0.05 * np.eye(model.shape[1])
    want = np.linalg.solve(normal, model.conj().T @ (weight * signal)).reshape(SHAPE)
    got = reconstruct_radial(signal, SCAN, SHAPE, field(), damping=0.05, iterations=16, tolerance=1e-5)
    assert np.linalg.norm(got - want) < 2e-3 * np.linalg.norm(want)
