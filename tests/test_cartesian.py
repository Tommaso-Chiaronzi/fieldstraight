import numpy as np
import pytest

from fieldstraight import conjugate_phase, fourier, least_squares

SHAPE = (32, 12, 10)
DWELL = 1 / 30e3
HZ_PER_PIXEL = 1 / (DWELL * SHAPE[0])


def axes(shape, fine=1):
    """Positions in fractions of the field of view, with `fine` samples per readout pixel."""
    pixels = (np.arange(shape[0]) - shape[0] // 2) / shape[0]
    offsets = ((np.arange(fine) + 0.5) / fine - 0.5) / shape[0]
    x = (pixels[:, None] + offsets).ravel()
    return x, *((np.arange(n) - n // 2) / n for n in shape[1:])


def body(x, y, z):
    x, y, z = np.meshgrid(x, y, z, indexing="ij")
    ball = (x / 0.33) ** 2 + (y / 0.4) ** 2 + (z / 0.45) ** 2 < 1
    return ball * (1 + 0.5 * ((x - 0.1) ** 2 + y**2 < 0.02))


def field(x, y, z, pixels):
    """Smooth field whose largest shift inside the body is about `pixels`."""
    x, y, z = np.meshgrid(x, y, z, indexing="ij")
    f = 4 * x**2 - 2 * y**2 - 2 * z**2 + 2 * x * y + x * z
    return f / 0.45 * pixels * HZ_PER_PIXEL


def scan(m, f, x, y, z):
    """Brute-force 3D signal, written out independently of the package."""
    nx, ny, nz = SHAPE
    kx, ky, kz = (np.arange(n) - n // 2 for n in SHAPE)
    t = kx * DWELL
    s = np.zeros(SHAPE, complex)
    for i in range(nx):
        phased = m * np.exp(-2j * np.pi * (kx[i] * x[:, None, None] + f * t[i]))
        s[i] = np.einsum(
            "yz,ay,bz->ab",
            phased.sum(0),
            np.exp(-2j * np.pi * np.outer(ky, y)),
            np.exp(-2j * np.pi * np.outer(kz, z)),
        )
    return s * nx / len(x)


def error(image, truth):
    return np.linalg.norm(np.abs(image) - truth) / np.linalg.norm(truth)


def case(pixels, fine=4):
    coarse, dense = axes(SHAPE), axes(SHAPE, fine)
    m = body(*dense)
    truth = m.reshape(SHAPE[0], fine, *SHAPE[1:]).mean(1)
    return scan(m, field(*dense, pixels), *dense), field(*coarse, pixels), truth


def test_fine_grid_is_centred_on_pixels():
    x, _, _ = axes(SHAPE, 4)
    assert np.allclose(x.reshape(SHAPE[0], 4).mean(1), axes(SHAPE)[0])


def test_matches_brute_force_triple_sum():
    s, f, _ = case(3)
    x, y, z = axes(SHAPE)
    kx, ky, kz = np.meshgrid(*(np.arange(n) - n // 2 for n in SHAPE), indexing="ij")
    image = conjugate_phase(s, f, DWELL, batch=7)
    for a, b, c in [(0, 0, 0), (5, 11, 3), (16, 6, 5), (31, 2, 9)]:
        phase = kx * x[a] + ky * y[b] + kz * z[c] + f[a, b, c] * kx * DWELL
        assert image[a, b, c] == pytest.approx((s * np.exp(2j * np.pi * phase)).mean(), abs=1e-10)


def test_no_field_means_plain_fourier():
    s, _, _ = case(0)
    assert np.allclose(conjugate_phase(s, np.zeros(SHAPE), DWELL), fourier(s))


def test_correction_removes_error():
    s, f, truth = case(3)
    plain, cp, ls = (error(im, truth) for im in (fourier(s), conjugate_phase(s, f, DWELL), least_squares(s, f, DWELL)))
    assert cp < 0.75 * plain
    assert ls < cp


def test_wrong_sign_makes_it_worse():
    s, f, truth = case(3)
    assert error(conjugate_phase(s, f, -DWELL), truth) > error(fourier(s), truth)


def test_noise_is_not_blown_up():
    s, f, _ = case(3)
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(SHAPE) + 1j * rng.standard_normal(SHAPE)
    before = np.linalg.norm(fourier(noise))
    assert np.linalg.norm(least_squares(noise, f, DWELL)) < 3 * before


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda s, f: (s[0], f, DWELL), "3 axes"),
        (lambda s, f: (s, f[1:], DWELL), "differ in shape"),
        (lambda s, f: (s, np.where(f == f.max(), np.nan, f), DWELL), "NaN"),
        (lambda s, f: (s, f, 0.0), "dwell"),
    ],
)
def test_bad_input_is_refused(change, message):
    s, f = np.ones(SHAPE, complex), field(*axes(SHAPE), 1)
    with pytest.raises(ValueError, match=message):
        conjugate_phase(*change(s, f))


@pytest.mark.parametrize("shape", [(8, 6, 4), (9, 7, 5)])
def test_both_methods_match_the_textbook_sums(shape):
    """Phase included, for even and odd sizes, against the signal model written out in full."""
    rng = np.random.default_rng(2)
    r = np.stack([a.ravel() for a in np.meshgrid(*[(np.arange(n) - n // 2) / n for n in shape], indexing="ij")])
    k = np.stack([a.ravel() for a in np.meshgrid(*[np.arange(n) - n // 2 for n in shape], indexing="ij")])
    f = rng.uniform(-0.4, 0.4, shape) / (DWELL * shape[0])
    model = np.exp(-2j * np.pi * (k.T @ r + np.outer(k[0] * DWELL, f.ravel())))
    s = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    size = s.size
    plain = np.exp(2j * np.pi * (r.T @ k)) @ s.ravel() / size
    assert np.allclose(fourier(s).ravel(), plain)
    assert np.allclose(conjugate_phase(s, f, DWELL, batch=3).ravel(), model.conj().T @ s.ravel() / size)
    solved = np.linalg.solve(model.conj().T @ model + 0.02 * size * np.eye(size), model.conj().T @ s.ravel())
    assert np.allclose(least_squares(s, f, DWELL, batch=3).ravel(), solved)


def test_bad_numbers_are_refused():
    s, f = np.ones((4, 2, 2), complex), np.zeros((4, 2, 2))
    hole = np.where(np.arange(16).reshape(4, 2, 2) == 5, np.nan, 1)
    for solve in (conjugate_phase, least_squares):
        with pytest.raises(ValueError, match="kspace holds NaN"):
            solve(s * hole, f, DWELL)
        with pytest.raises(ValueError, match="field map holds NaN"):
            solve(s, f * hole, DWELL)
        with pytest.raises(ValueError, match="dwell"):
            solve(s, f, 0)
    for damping in (0, -1, np.nan):
        with pytest.raises(ValueError, match="damping"):
            least_squares(s, f, DWELL, damping=damping)
