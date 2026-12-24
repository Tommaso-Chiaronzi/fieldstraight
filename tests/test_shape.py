import numpy as np
import pytest

from fieldstraight.fieldmap import grid_mm
from fieldstraight.shape import Bend, Wall, _bending, flatness_mm, learn_bend, straighten

CENTRE = (-17.0, 2.0)


def true_bend(seed=0, size=1.0):
    n = _bending(4, 0.0, 0.0, 0.0).shape[-1]
    weights = np.random.default_rng(seed).normal(0, size, n)
    return Bend(weights, 4, CENTRE, 45.0, (-50.0, 50.0))


def walls(bend, depths=(-50.0, -10.0, 50.0), noise=0.0):
    rng = np.random.default_rng(1)
    y, z = np.meshgrid(np.arange(-45, 46, 3.0), np.arange(-45, 46, 5.0), indexing="ij")
    keep = np.hypot(y, z) <= 45
    across = np.stack([y[keep] + CENTRE[0], z[keep] + CENTRE[1]], -1)
    tilt = across @ [0.02, -0.01]
    return [
        Wall(d, across, d + 1.5 + tilt + bend.shift_mm(d, *across.T) + rng.normal(0, noise, len(across)))
        for d in depths
    ]


def test_basis_obeys_laplace():
    h, p = 0.5, np.array([12.0, -20.0, 31.0])
    centre = _bending(4, *p)
    around = sum(_bending(4, *(p + s * h * np.eye(3)[i])) for i in range(3) for s in (-1, 1))
    assert np.abs(around - 6 * centre).max() < 1e-6
    assert centre.shape == (5 + 7 + 9,)


def test_learned_bend_flattens_walls_it_has_not_seen():
    bend = true_bend()
    seen = walls(bend, noise=0.1)
    hidden = walls(bend, depths=(-50.0, -30.0, 20.0, 50.0))
    learned = learn_bend(seen, CENTRE)
    assert max(flatness_mm(hidden, CENTRE)) > 0.8
    assert max(flatness_mm(hidden, CENTRE, learned)) < 0.15


def test_flat_walls_need_no_correction():
    flat = walls(true_bend(size=0.0))
    assert max(flatness_mm(flat, CENTRE)) < 1e-9
    assert np.abs(learn_bend(flat, CENTRE).weights).max() < 1e-6


def test_straighten_restores_a_bent_block():
    shape, fov = (150, 40, 20), (150.0, 180.0, 150.0)
    bend = true_bend(size=2.0)
    x, y, z = np.meshgrid(*grid_mm(shape, fov), indexing="ij")
    block = lambda at: 1 / (1 + np.exp((np.abs(at) - 30) / 1.0))
    # where did the material seen at x come from? solve x = at + shift(at)
    at = x.copy()
    for _ in range(15):
        at = np.clip(x - bend.shift_mm(at, y, z), -75, 75)  # only the covered part matters
    seen = block(at) / (1 + (bend.shift_mm(at + 0.5, y, z) - bend.shift_mm(at - 0.5, y, z)))
    inside = bend.covers(x, y, z)
    fixed = straighten(seen, fov, bend)
    before, after = (np.abs(v - block(x))[inside].mean() for v in (seen, fixed))
    assert after < before / 4
    assert (fixed[~inside] == 0).all()


def test_outside_the_measured_region_is_blank():
    bend = true_bend()
    assert not bend.covers(80.0, *CENTRE)
    assert not bend.covers(0.0, CENTRE[0] + 60, CENTRE[1])
    assert straighten(np.ones((100, 60, 30)), (240.0, 180.0, 160.0), bend)[0].max() == pytest.approx(0)


def test_every_wall_counts_the_same():
    """A wall seen at 50 times more points must not drown out the others."""
    bend = true_bend()
    few = walls(bend, noise=0.3)
    many = [Wall(w.depth_mm, np.repeat(w.across_mm, n, 0), np.repeat(w.seen_mm, n)) for w, n in zip(few, (50, 1, 1))]
    assert np.allclose(learn_bend(few, CENTRE).weights, learn_bend(many, CENTRE).weights)


def test_folded_parts_are_blank_not_negative():
    slope = (_bending(4, 31.0, 0.0, 0.0) - _bending(4, 29.0, 0.0, 0.0)) / 2
    fold = Bend(-3 * slope / (slope @ slope), 4, CENTRE, 45.0, (-50.0, 50.0))
    grid = np.meshgrid(*grid_mm((120, 60, 30), (120.0, 180.0, 150.0)), indexing="ij")
    stretch = 1 + np.gradient(fold.shift_mm(*grid), 1.0, axis=0)
    fixed = straighten(np.ones((120, 60, 30)), (120.0, 180.0, 150.0), fold)
    assert (stretch[fold.covers(*grid)] < 0).any()
    assert fixed.min() == 0
