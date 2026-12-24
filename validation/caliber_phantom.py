"""Check the correction on public scans of a phantom whose layout is known.

    uv run validation/caliber_phantom.py OSIIONE_Reference_System_Data_v1.zip

The data is Herthum & Schote, "OSI2ONE Low-field MRI Reference System Data",
https://zenodo.org/records/21807140 (CC BY 4.0).

The CaliberMRI phantom holds 14 small spheres on two evenly spaced rings, of 8
and 6. The field comes from a separate scan. Each sphere's position is
predicted from the other 13, fitting the rings' sizes, the phantom's pose and
a small skew between the scanner's gradient axes. The error is the distance
between the predicted and the found position.
"""
from __future__ import annotations

import itertools
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares as fit
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from fieldstraight import conjugate_phase, fourier, measure_field, read_ismrmrd
from fieldstraight.console import read_settings, shim_field
from fieldstraight.fieldmap import grid_mm

FIELD_SCAN = "2026-07-23-110503-tse_3d_B0_dt0-1500_TE10ms_no-shim_CaliberMRI"
SCANS = {
    "proton density": "2026-07-23-112655-tse_3d_PDw_100px_CaliberMRI",
    "T1-weighted": "2026-07-23-114223-tse_3d_T1w_100px_CaliberMRI",
}
DELAYS_S = (0.0, 0.75e-3, 1.5e-3)  # ro_shifts in the field scan's sequence file
ROUGH_CENTRES = [  # read off the uncorrected image, mm
    (22, 55), (54, 27), (52, -17), (23, -47), (-15, -52), (-47, -22), (-48, 18), (-20, 50),
    (8, 25), (25, 10), (19, -14), (-3, -21), (-20, -5), (-15, 17),
]  # fmt: skip


def _directions(n=400):
    i = np.arange(n) + 0.5
    polar, turn = np.arccos(1 - 2 * i / n), np.pi * (1 + 5**0.5) * i
    return np.stack([np.cos(turn) * np.sin(polar), np.sin(turn) * np.sin(polar), np.cos(polar)], 1)


def find_centre(image, start, voxel_mm):
    """Centre of a sphere from its dark plastic shell, 9.25 mm in radius."""
    rays, middle = _directions(), np.array(image.shape) // 2

    def shell(centre):
        at = [map_coordinates(image, ((centre + rays * r) / voxel_mm + middle).T, order=1).mean() for r in (6.25, 9.25, 12.25)]
        return at[1] - (at[0] + at[2]) / 2

    steps = itertools.product(range(-6, 7, 2), repeat=3)
    best = min((np.add(start, s) for s in steps), key=shell)
    simplex = best + np.vstack([np.zeros(3), 1.5 * np.eye(3)])
    return minimize(shell, best, method="Nelder-Mead", options=dict(xatol=0.02, fatol=1e-7, initial_simplex=simplex)).x


def layout(q):
    """Two rings, posed and skewed. q: radii, twist, rotation (3), position (3), skew (2)."""
    angle = -np.radians(np.r_[np.arange(8) * 45.0, np.arange(6) * 60.0 + q[2]])
    radius = np.r_[np.full(8, q[0]), np.full(6, q[1])]
    p = Rotation.from_rotvec(q[3:6]).apply(np.c_[radius * np.cos(angle), radius * np.sin(angle), 0 * angle])
    skew = np.c_[p[:, 0] * q[9] + p[:, 1] * q[10], p[:, 0] * q[10] - p[:, 1] * q[9], 0 * angle]
    return p + skew + q[6:9]


def start_from(centres):
    return np.r_[54, 25, 3, 0, 0, np.radians(68), centres.mean(0), 0, 0]


def left_out_errors(centres, allow_skew=True):
    """Distance of each sphere from where the other 13 say it should be."""
    start = start_from(centres)
    free = len(start) if allow_skew else len(start) - 2
    out = []
    for i in range(len(centres)):
        others = np.delete(np.arange(len(centres)), i)
        q = np.zeros(len(start))
        q[:free] = fit(lambda v: (layout(np.r_[v, start[free:]]) - centres)[others].ravel(), start[:free]).x
        out.append(np.linalg.norm(centres[i] - layout(q)[i]))
    return np.array(out)


def main(archive: str) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        with zipfile.ZipFile(archive) as z:
            wanted = [n for n in z.namelist() if n.endswith(("ismrmrd_data.h5", "meta.json")) and n.split("/")[-2] in {FIELD_SCAN, *SCANS.values()}]
            z.extractall(scratch, wanted)
        root = Path(scratch) / "OSIIONE_Reference_System_Data_v1"
        scan = read_ismrmrd(root / FIELD_SCAN / "ismrmrd_data.h5")
        field = measure_field([fourier(k) for k in scan.kspace], DELAYS_S, scan.fov_mm, scan.dwell_s)
        for name, folder in SCANS.items():
            scan = read_ismrmrd(root / folder / "ismrmrd_data.h5")
            shape = scan.kspace.shape[1:]
            settings = read_settings(root / folder / "ismrmrd_data.h5")
            shim = shim_field(settings.shim_hz_per_mm, grid_mm(shape, scan.fov_mm), (100, 100, 100))
            total = field.on_grid(shape, scan.fov_mm) + shim
            started = time.perf_counter()
            corrected = conjugate_phase(scan.kspace[0], total, scan.dwell_s)
            took = time.perf_counter() - started
            print(f"{name}: corrected {' x '.join(map(str, shape))} in {took:.1f} s")
            for label, image in (("before", fourier(scan.kspace[0])), ("after", corrected)):
                image = scan.crop(np.abs(image))
                image = image / np.percentile(image, 95)
                voxel = scan.fov_mm[1] / shape[1]
                error = left_out_errors(np.array([find_centre(image, (*c, -5), voxel) for c in ROUGH_CENTRES]))
                print(f"  {label:6s} rms {np.sqrt((error**2).mean()):.2f} mm, median {np.median(error):.2f}, worst {error.max():.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
