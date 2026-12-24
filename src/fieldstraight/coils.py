"""Measure skewed or mis-scaled gradient coils from an image of an object with known markers.

A gradient coil that is too strong, too weak or slightly tilted stretches or shears the whole image
evenly. A field scan can't show that, but an object whose markers sit at known places can.

The markers may be balls, brighter or darker than their surroundings, or hollow balls with a dark
wall. They are found by themselves: the image is searched for things of the right size and shape,
and the layout is turned and moved until it lands on as many of them as possible.

An even turn of the whole image can't be told from the object lying at an angle, so it is left out.
"""
from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

_KINDS = ("bright", "dark", "hollow")
_LEAST_MARKERS = 6
_LEAST_FOUND = 0.75
# An object counts as flat when it is this much thinner than it is wide.
_FLAT = 0.15


@dataclass(frozen=True)
class Coils:
    """``matrix`` moves a true position (mm from the centre) to where the image shows it.

    ``found`` tells which markers were used. The errors are the distances (rms, mm) between a marker
    and where the others say it should be, with and without the matrix. ``unsure`` is the largest
    standard error of a number in the matrix. ``mirrored`` means that the layout only fits as its
    mirror image, in the order of the image's axes; it is None for a flat layout, which can't tell.
    """

    matrix: np.ndarray
    found: np.ndarray
    places_mm: np.ndarray
    error_mm: float
    error_without_mm: float
    unsure: float
    flat: bool
    mirrored: bool | None


def _template(offsets_mm, radius, soft, kind):
    r = np.sqrt(sum(o**2 for o in offsets_mm))
    if kind == "hollow":
        return -np.exp(-(((r - radius) / soft) ** 2))
    ball = 1 / (1 + np.exp(np.clip((r - radius) / (0.35 * soft), -50, 50)))
    return ball if kind == "bright" else -ball


def _reach(radius, voxel):
    return max(1.5 * radius, radius + 2 * voxel.max())


def _likeness(image, voxel, radius, kind):
    """How much the surroundings of every voxel look like a marker, from -1 to 1."""
    from scipy.signal import fftconvolve

    reach = _reach(radius, voxel)
    offsets = np.meshgrid(*[np.arange(-int(reach / v), int(reach / v) + 1) * v for v in voxel], indexing="ij")
    near = (sum(o**2 for o in offsets) <= reach**2).astype(float)
    shape = _template(offsets, radius, voxel.mean(), kind)
    shape = (shape - shape[near > 0].mean()) * near
    count = near.sum()

    def around(a, b):
        return fftconvolve(a, b, mode="same")  # the templates are symmetric, so no need to flip them

    mean = around(image, near) / count
    spread = np.maximum(around(image**2, near) / count - mean**2, 0)
    # Even regions, air above all, must not count as a match because of a ripple in the noise.
    floor = (0.03 * np.percentile(image, 99)) ** 2
    return around(image, shape) / np.sqrt((spread + floor) * count * (shape**2).sum())


def _candidates(likeness, voxel, radius, most):
    """The best matches that do not overlap, as places in mm from the centre."""
    from scipy.ndimage import maximum_filter

    size = [max(3, 2 * int(radius / v) + 1) for v in voxel]
    peak = (likeness == maximum_filter(likeness, size)) & (likeness > 0.2)
    index = np.argwhere(peak)
    order = np.argsort(-likeness[peak])[:most]
    return (index[order] - np.array(likeness.shape) // 2) * voxel, likeness[peak][order]


def _sharpen(image, voxel, radius, kind, place):
    """Move a match to the best place between voxels."""
    from scipy.optimize import minimize

    middle = np.array(image.shape) // 2
    reach = _reach(radius, voxel)
    low = np.maximum(np.floor((place - reach) / voxel).astype(int) - 1 + middle, 0)
    high = np.minimum(np.ceil((place + reach) / voxel).astype(int) + 2 + middle, image.shape)
    part = image[tuple(slice(a, b) for a, b in zip(low, high))]
    axes = np.meshgrid(*[(np.arange(a, b) - m) * v for a, b, m, v in zip(low, high, middle, voxel)], indexing="ij")
    near = sum((a - p) ** 2 for a, p in zip(axes, place)) <= reach**2
    axes, values = [a[near] for a in axes], part[near] - part[near].mean()

    def unlike(at):
        shape = _template([a - p for a, p in zip(axes, at)], radius, voxel.mean(), kind)
        shape = shape - shape.mean()
        return -(shape @ values) / np.sqrt((shape @ shape) * (values @ values) + 1e-300)

    simplex = place + np.vstack([np.zeros(3), np.diag(0.7 * voxel)])
    best = minimize(unlike, place, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-7, "initial_simplex": simplex})
    return best.x


def _tolerance(distance):
    """How far the coils and the measurement may move something, in mm, over a distance."""
    return 2.5 + 0.05 * distance


def _poses(layout, places):
    """Guess turns and shifts of the layout by laying three of its markers on three matches."""
    centre = layout.mean(0)
    triples = list(itertools.combinations(range(len(layout)), 3))
    a, b, c = layout[np.array(triples)].transpose(1, 0, 2)
    order = np.argsort(-np.linalg.norm(np.cross(b - a, c - a), axis=1))
    apart = np.linalg.norm(places[:, None] - places[None], axis=2)
    # A few triples are enough unless some of their markers were missed, so they share few markers.
    used = np.zeros(len(layout), int)
    chosen = []
    for i in order:
        if used[list(triples[i])].max() < 3:
            chosen.append(triples[i])
            used[list(triples[i])] += 1
        if len(chosen) == 8:
            break
    for i, j, k in chosen:
        ij, ik, jk = (np.linalg.norm(layout[p] - layout[q]) for p, q in ((i, j), (i, k), (j, k)))
        one = np.abs(apart - ij) < _tolerance(ij)
        two = np.abs(apart - ik) < _tolerance(ik)
        three = np.abs(apart - jk) < _tolerance(jk)
        p, q, r = np.nonzero(one[:, :, None] & two[:, None, :] & three[None])
        if not len(p):
            continue
        seen = places[np.stack([p, q, r], 1)]
        base = layout[[i, j, k]]
        middle = seen.mean(1, keepdims=True)
        u, _, vt = np.linalg.svd(np.einsum("nmi,mj->nij", seen - middle, base - base.mean(0)))
        for side in (1, -1):  # three points fit equally well from either side of their plane
            turn = u @ (np.array([1, 1, side])[:, None] * vt)
            yield turn, middle[:, 0] - (base.mean(0) - centre) @ turn.transpose(0, 2, 1)


def _match(predicted, places, allowed):
    """Pair up markers and matches one to one. Returns the match for each marker, or -1."""
    from scipy.optimize import linear_sum_assignment

    distance = np.linalg.norm(predicted[:, None] - places[None], axis=2)
    cost = np.where(distance < allowed[:, None], distance, 1e3)
    rows, columns = linear_sum_assignment(cost)
    out = np.full(len(predicted), -1)
    good = cost[rows, columns] < 1e3
    out[rows[good]] = columns[good]
    return out


def _shapes(flat_axes, size_known):
    """The symmetric changes that the markers can show, as 3 x 3 matrices in the layout's axes."""
    axes = range(2 if flat_axes else 3)
    shapes = []
    for i, j in itertools.combinations_with_replacement(axes, 2):
        m = np.zeros((3, 3))
        m[i, j] = m[j, i] = 1
        shapes.append(m)
    if not size_known:
        even = np.diag([1.0 if i in axes else 0.0 for i in range(3)])
        shapes = [m - np.trace(m) / len(axes) * even for m in shapes]
        shapes.pop()  # the last diagonal one now follows from the others
    return shapes


def _fit(points, seen, turn, shift, shapes, size_known):
    """Fit pose, coils and, if it is not known, size to ``seen = matrix @ (size * turn @ points + shift)``.

    The size is returned as part of the turn.
    """
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    def unpack(q):
        now = Rotation.from_rotvec(q[:3]).as_matrix() @ turn
        change = sum((w * s for w, s in zip(q[6:], shapes)), np.zeros((3, 3)))
        size = 1 if size_known else 1 + q[-1]
        return size * now, shift + 100 * q[3:6], np.eye(3) + now @ change @ now.T

    def off(q):
        now, at, matrix = unpack(q)
        return ((points @ now.T + at) @ matrix.T - seen).ravel()

    # One marker in the wrong place, or with an air bubble, should not pull at all the others.
    result = least_squares(off, np.zeros(6 + len(shapes) + (not size_known)), loss="soft_l1", f_scale=1.0)
    return (*unpack(result.x), result)


def _left_out(points, seen, turn, shift, shapes, size_known):
    """How far each marker is from where the others say it should be (rms, mm)."""
    errors = []
    for i in range(len(points)):
        others = np.arange(len(points)) != i
        now, at, matrix, _ = _fit(points[others], seen[others], turn, shift, shapes, size_known)
        errors.append(np.linalg.norm(matrix @ (now @ points[i] + at) - seen[i]))
    return float(np.sqrt(np.mean(np.square(errors))))


def _check(image, layout, voxel, diameter):
    if image.ndim != 3 or not np.isfinite(image).all() or not image.any():
        raise ValueError("need one 3D image that is not empty")
    if not (np.isfinite(voxel) & (voxel > 0)).all():
        raise ValueError("the image doesn't say how large its voxels are")
    if layout.ndim != 2 or layout.shape[1] != 3 or not np.isfinite(layout).all():
        raise ValueError("the layout must hold three numbers (mm) for each marker")
    if len(layout) < _LEAST_MARKERS:
        raise ValueError(f"the layout holds {len(layout)} markers; at least {_LEAST_MARKERS} are needed")
    if not diameter >= 3 * voxel.max():
        raise ValueError(f"markers must be at least 3 voxels ({3 * voxel.max():.1f} mm) across to be found well")
    apart = np.linalg.norm(layout[:, None] - layout[None], axis=2) + 1e9 * np.eye(len(layout))
    if apart.min() < diameter:
        raise ValueError("two markers in the layout are closer together than their diameter")


def measure_coils(image, voxel_mm: Sequence[float], layout_mm, diameter_mm: float, *, size_known: bool = True) -> Coils:
    """Find the markers of a known object in a magnitude image and work out the coils' matrix.

    ``layout_mm`` holds the true place of each marker (n, 3), from any origin and at any angle. The
    image's centre is at index n // 2. With ``size_known=False`` the layout may be a little too large
    or too small as a whole, and only skew and uneven stretching are measured.
    """
    from scipy.spatial.distance import cdist

    image, voxel, layout = np.asarray(image, float), np.asarray(voxel_mm, float), np.asarray(layout_mm, float)
    _check(image, layout, voxel, diameter_mm)
    _, width, axes = np.linalg.svd(layout - layout.mean(0), full_matrices=False)
    if width[1] < _FLAT * width[0]:
        raise ValueError("the markers lie on one line; they must spread in at least two directions")
    flat = bool(width[2] < _FLAT * width[0])
    points = (layout - layout.mean(0)) @ axes.T
    shapes = _shapes(flat, size_known)
    allowed = _tolerance(np.linalg.norm(points, axis=1))
    needed = max(_LEAST_MARKERS, int(np.ceil(_LEAST_FOUND * len(points))))

    best = None
    most = 0
    for kind in _KINDS:
        places, alike = _candidates(_likeness(image, voxel, diameter_mm / 2, kind), voxel, diameter_mm / 2, 4 * len(points) + 10)
        if len(places) < 3:
            continue
        guesses = []
        for turn, shift in _poses(points, places):
            predicted = np.einsum("nij,mj->nmi", turn, points) + shift[:, None]
            nearest = [cdist(p.reshape(-1, 3), places).min(1) for p in np.array_split(predicted, len(predicted) // 2000 + 1)]
            distance = np.concatenate(nearest).reshape(predicted.shape[:2])
            hit = distance < allowed
            value = hit.sum(1) - (np.where(hit, distance, 0) / allowed).mean(1)
            guesses += [(value[i], turn[i], shift[i]) for i in np.argsort(-value)[:5]]
        for _, turn, shift in sorted(guesses, key=lambda g: -g[0])[:10]:
            pairs = _match(points @ turn.T + shift, places, allowed)
            start = turn, shift
            for _ in range(3):
                used = pairs >= 0
                if used.sum() < 4:
                    break
                now, at, matrix, _ = _fit(points[used], places[pairs[used]], *start, shapes if used.sum() >= _LEAST_MARKERS else [], size_known)
                pairs = _match((points @ now.T + at) @ matrix.T, places, allowed)
            used = pairs >= 0
            most = max(most, int(used.sum()))
            if used.sum() < needed:
                continue
            off = np.linalg.norm((points[used] @ now.T + at) @ matrix.T - places[pairs[used]], axis=1)
            # A hollow ball also looks a little like a bright one. The closer likeness wins.
            value = used.sum() + alike[pairs[used]].mean() - np.sqrt((off**2).mean()) / _tolerance(0)
            if best is None or value > best[0]:
                best = value, kind, used, places[pairs[used]], turn, shift
    if best is None:
        raise ValueError(f"too few markers fit the layout (at best {most} of {len(points)}, {needed} are needed); are the layout and the diameter right?")

    _, kind, used, places, turn, shift = best
    places = np.array([_sharpen(image, voxel, diameter_mm / 2, kind, p) for p in places])
    points = points[used]
    _, _, matrix, result = _fit(points, places, turn, shift, shapes, size_known)
    free = max(3 * len(points) - len(result.x), 1)
    spread = np.linalg.pinv(result.jac.T @ result.jac) * 2 * result.cost / free
    # Each number in the matrix is at most the sum of the changes it is made of.
    turned = np.array([(turn @ s @ turn.T).ravel() for s in shapes])
    unsure = np.sqrt(np.einsum("in,ij,jn->n", turned, spread[6 : 6 + len(shapes), 6 : 6 + len(shapes)], turned).max())
    return Coils(
        matrix=matrix,
        found=used,
        places_mm=places,
        error_mm=_left_out(points, places, turn, shift, shapes, size_known),
        error_without_mm=_left_out(points, places, turn, shift, [], size_known),
        unsure=float(unsure),
        flat=flat,
        mirrored=None if flat else bool(np.linalg.det(turn @ axes) < 0),
    )
