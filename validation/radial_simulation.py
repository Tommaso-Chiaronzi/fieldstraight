"""Simulate a radial (PETRA) scan in a real, measured magnet field and reconstruct it.

    uv run validation/radial_simulation.py OSIIONE_Reference_System_Data_v1.zip

The scan's size and timing follow Table III of https://arxiv.org/abs/2603.19287:
200 x 160 x 160 mm, 9488 spokes of 60 samples, 48 kHz, 300 us dead time. The
field is the one measured in the public scans that caliber_phantom.py uses. No
raw radial scan is public, so the object is made up: a leg-like shape with
bones and small inserts, drawn on a grid twice as fine as the image so that
the simulation does not share the reconstruction's voxels.
"""
from __future__ import annotations

import itertools
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from caliber_phantom import DELAYS_S, FIELD_SCAN, SCANS

from fieldstraight import fourier, measure_field, read_ismrmrd
from fieldstraight.console import read_settings
from fieldstraight.radial import RadialModel, petra, reconstruct_radial

FOV_MM = np.array([200.0, 160.0, 160.0])
SHAPE = (118, 100, 100)
SPOKES, SAMPLES, DWELL_S, DEAD_S = 9488, 60, 1 / 48e3, 300e-6
NOISE = 0.02  # of the object's brightness, per voxel, in a perfect scan


def measured_field(archive):
    """The field in Hz as a function of position, with the proton-density scan's shims."""
    folder = SCANS["proton density"]
    with tempfile.TemporaryDirectory() as scratch, zipfile.ZipFile(archive) as z:
        wanted = [n for n in z.namelist() if n.endswith(("ismrmrd_data.h5", "meta.json")) and n.split("/")[-2] in {FIELD_SCAN, folder}]
        z.extractall(scratch, wanted)
        root = Path(scratch) / "OSIIONE_Reference_System_Data_v1"
        scan = read_ismrmrd(root / FIELD_SCAN / "ismrmrd_data.h5")
        field = measure_field([fourier(k) for k in scan.kspace], DELAYS_S, scan.fov_mm, scan.dwell_s)
        shim = read_settings(root / folder / "ismrmrd_data.h5").shim_hz_per_mm
    return lambda x, y, z: field.at(np.stack([x.ravel(), y.ravel(), z.ravel()], 1)).reshape(x.shape) + shim[0] * x + shim[1] * y + shim[2] * z


def leg(x, y, z):
    """Brightness of a made-up leg, positions in mm."""
    image = 0.6 * (((y / 58) ** 2 + (z / 52) ** 2 < 1) & (abs(x) < 80))
    image[((y / 50) ** 2 + (z / 44) ** 2 < 1) & (abs(x) < 80)] = 1.0
    for y0, z0, radius in ((-12, 6, 17), (24, -16, 8)):
        r = np.hypot(y - y0, z - z0)
        image[(r < radius) & (abs(x) < 80)] = 0.25
        image[(r < radius - 5) & (abs(x) < 80)] = 0.8
    for i, radius in enumerate((6, 5, 4, 3, 2.5)):
        image[(x + 60 - 30 * i) ** 2 + (y - 22) ** 2 + (z - 18) ** 2 < radius**2] = 0.0
    return image


def positions(shape, shift=(0, 0, 0)):
    """Voxel centres in mm; shift is in voxels."""
    axes = [(np.arange(n) - n // 2 + s) / n * f for n, f, s in zip(shape, FOV_MM, shift)]
    return np.meshgrid(*axes, indexing="ij")


def acquire(trajectory, shape, field):
    """Signal of the object on a grid twice as fine, as eight interleaved coarse grids."""
    signal, truth = 0, 0
    for shift in itertools.product((-0.25, 0.25), repeat=3):
        x, y, z = positions(shape, shift)
        part = leg(x, y, z) / 8
        hz = field(x, y, z) if field else None
        turn = np.exp(-2j * np.pi * (trajectory.k / shape) @ np.array(shift))
        signal = signal + turn * RadialModel(trajectory.k, trajectory.time_s, shape, hz, tolerance=1e-5).forward(part)
        truth = truth + part
    return signal, truth


def add_noise(signal, trajectory, shape, seed=0):
    rng = np.random.default_rng(seed)
    size = NOISE * np.sqrt(np.prod(shape))
    return signal + size * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape))


def error(image, target, inside):
    """Relative error, after matching overall brightness."""
    image, target = abs(image)[inside], abs(target)[inside]
    return np.linalg.norm(image * (image @ target) / (image @ image) - target) / np.linalg.norm(target)


def algebraic(signal, trajectory, shape, field_hz, sweeps=15, relaxation=0.5, seed=0):
    """ART, the method in the paper: visit the samples one by one."""
    r = np.stack([(np.arange(n) - n // 2)[(...,) + (None,) * (2 - a)] / n * np.ones(shape) for a, n in enumerate(shape)], -1).reshape(-1, 3)
    hz = np.zeros(len(r)) if field_hz is None else field_hz.ravel()
    rows = np.empty((len(signal), len(r)), np.complex64)
    for j, (k, t) in enumerate(zip(trajectory.k, trajectory.time_s)):
        rows[j] = np.exp(-2j * np.pi * (r @ k + hz * t))
    image, rng = np.zeros(len(r), np.complex64), np.random.default_rng(seed)
    for _ in range(sweeps):
        for j in rng.permutation(len(rows)):
            image += relaxation / len(r) * (signal[j] - rows[j] @ image) * rows[j].conj()
    return image.reshape(shape)


def small_comparison(field):
    """On a scan small enough for ART, compare it with the fast method."""
    shape = (24, 20, 20)
    trajectory = petra(shape, 400, 12, 5 * DWELL_S, DEAD_S)
    x, y, z = positions(shape)
    inside, hz = leg(x, y, z) > 0, field(x, y, z)
    signal, truth = acquire(trajectory, shape, field)
    signal = add_noise(signal, trajectory, shape)
    perfect = add_noise(acquire(trajectory, shape, None)[0], trajectory, shape, 1)
    print(f"Small scan, {' x '.join(map(str, shape))}: error against the object")
    for label, data, f in (("perfect magnet", perfect, None), ("field ignored", signal, None), ("field corrected", signal, hz)):
        started = time.perf_counter()
        fast = reconstruct_radial(data, trajectory, shape, f)
        middle = time.perf_counter()
        art = algebraic(data, trajectory, shape, f)
        end = time.perf_counter()
        print(f"  {label:15s} fast {error(fast, truth, inside):.3f} ({middle - started:.2f} s)   ART {error(art, truth, inside):.3f} ({end - middle:.1f} s)")


def full_size(field, strength=1.0):
    trajectory = petra(SHAPE, SPOKES, SAMPLES, DWELL_S, DEAD_S)
    scaled = lambda x, y, z: strength * field(x, y, z)  # noqa: E731
    signal, _ = acquire(trajectory, SHAPE, scaled)
    signal = add_noise(signal, trajectory, SHAPE)
    ideal, _ = acquire(trajectory, SHAPE, None)
    ideal = reconstruct_radial(add_noise(ideal, trajectory, SHAPE, 1), trajectory, SHAPE)
    x, y, z = positions(SHAPE)
    inside, hz = leg(x, y, z) > 0, scaled(x, y, z)
    low, high = hz[inside].min(), hz[inside].max()
    print(f"\nFull size, {' x '.join(map(str, SHAPE))}, {len(signal)} samples, field x{strength:g}: {low:.0f} to {high:.0f} Hz in the object")
    # Outside the object the field does not matter, so do not spend effort on its extremes.
    hz = np.clip(hz, low, high)
    for label, f in (("ignored", None), ("corrected", hz)):
        started = time.perf_counter()
        image = reconstruct_radial(signal, trajectory, SHAPE, f)
        took = time.perf_counter() - started
        print(f"  field {label:10s} error {error(image, ideal, inside):.3f}   {took:.1f} s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    magnet = measured_field(sys.argv[1])
    small_comparison(magnet)
    full_size(magnet)
    full_size(magnet, strength=4)
