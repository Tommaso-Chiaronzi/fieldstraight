"""Learn a scanner's bend from one scan of a flat-walled phantom, then test it on other scans.

    uv run validation/flat_walls.py data/ACRphantomData.zip [picture.png]

The data is Borreguero, Fernández-García & Alonso, https://zenodo.org/records/20700288
(CC BY 4.0): an ACR phantom in a 72 mT scanner, first in a lab and days later in an office. There
is no field map.

Three walls lie across the readout: the two ends and the edge of the inner chamber. The bend is
learned from the first lab scan only. The error is how far the walls are from flat and parallel.
That they really are flat and parallel is an assumption about how the phantom was made.
"""
from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from fieldstraight import Wall, flatness_mm, fourier, learn_bend, read_ismrmrd
from fieldstraight.fieldmap import grid_mm

LEARN = "Lab_n01_PDw.h5"
TEST = [
    "Lab_n03_PDw.h5", "Lab_n05_PDw.h5", "Lab_n01_TE10ms.h5", "Lab_n05_TE10ms.h5",
    "Office_n01_PDw.h5", "Office_n02_PDw.h5", "Office_n03_PDw.h5", "Office_n01_TE10ms.h5",
]  # fmt: skip
NAMES = ("left end", "inner wall", "right end")
DEPTHS_MM = (-53.5, -10.0, 46.5)  # read off the images; the ends are 100 mm apart
CENTRE_MM = (-17.6, 0.3)  # phantom axis, read off the images
RADIUS_MM = 44.0  # stays clear of the round side wall
FINER = 8


def load(folder: Path, name: str):
    scan = read_ismrmrd(next(folder.rglob(name)))
    image = fourier(scan.kspace[0])
    if "_TE" in name:  # these files store the image mirrored in all three directions
        image = np.roll(image[::-1, ::-1, ::-1], 1, (0, 1, 2))
    return image, scan.fov_mm


def finer_readout(image: np.ndarray) -> np.ndarray:
    n = image.shape[0]
    k = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(image, 0), axis=0), 0)
    k *= np.sqrt(np.hanning(n + 2)[1:-1])[:, None, None]  # less ringing at the walls
    padded = np.zeros((n * FINER, *image.shape[1:]), complex)
    start = n * FINER // 2 - n // 2
    padded[start : start + n] = k
    fine = np.abs(np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(padded, 0), axis=0), 0))
    return uniform_filter1d(fine, 3, axis=1)


def crossing(line, x, start, step, level):
    """Walk from `start` until the signal falls below `level`; None at the end of the line."""
    i = start
    while 0 < i < len(line) - 1:
        if line[i] < level:
            return x[i] + (level - line[i]) / (line[i - step] - line[i]) * (x[i - step] - x[i])
        i += step
    return None


def find_walls(image: np.ndarray, fov_mm) -> list[Wall]:
    fine = finer_readout(image)
    x, y, z = grid_mm((fine.shape[0], *image.shape[1:]), fov_mm)
    at = lambda mm: int(np.searchsorted(x, mm))
    typical = np.percentile(fine, 97)
    found = [[], [], []]
    for j, k in np.ndindex(image.shape[1:]):
        if np.hypot(y[j] - CENTRE_MM[0], z[k] - CENTRE_MM[1]) >= RADIUS_MM:
            continue
        line = fine[:, j, k]
        bright = np.flatnonzero(line > 0.45 * typical)
        if not len(bright):
            continue
        first, last = bright[0], bright[-1]
        gap = [int(mm / (x[1] - x[0])) for mm in (2, 6)]
        inside = [line[first + gap[0] : first + gap[1]], line[last - gap[1] : last - gap[0]]]
        for wall, start, step, water in ((0, first + gap[0], -1, inside[0]), (2, last - gap[0], 1, inside[1])):
            level = np.median(water)
            if level > 0.5 * typical and (hit := crossing(line, x, start, step, level / 2)) is not None:
                found[wall].append((y[j], z[k], hit))
        level = np.median(line[at(0) : at(8)])
        hit = crossing(line, x, at(5), -1, level / 2)
        if hit is not None and hit > -30 and np.median(line[at(hit - 3) : at(hit)]) < 0.35 * level:
            found[1].append((y[j], z[k], hit))
    return [clean(depth, np.array(points)) for depth, points in zip(DEPTHS_MM, found)]


def clean(depth, points) -> Wall:
    """Drop points where an insert touches the wall: they stand out from a smooth surface."""
    u, v = ((points[:, :2] - CENTRE_MM) / 50).T
    smooth = np.stack([u**a * v**b for a in range(5) for b in range(5 - a)], 1)
    keep = np.ones(len(points), bool)
    for _ in range(8):
        fit = np.linalg.lstsq(smooth[keep], points[keep, 2], rcond=None)[0]
        off = np.abs(points[:, 2] - smooth @ fit)
        keep = off < max(4.4 * np.median(off[keep]), 0.3)
    return Wall(depth, points[keep, :2], points[keep, 2])


def off_flat(walls, bend=None):
    """Distance of each wall point from flat walls that share one tilt, in mm."""
    left = [w.seen_mm - (0 if bend is None else bend.shift_mm(w.depth_mm, *w.across_mm.T)) for w in walls]
    place = np.zeros((sum(map(len, left)), len(walls) + 2))
    place[:, -2:] = np.vstack([w.across_mm for w in walls])
    place[np.arange(len(place)), np.repeat(range(len(walls)), [len(v) for v in left])] = 1
    seen = np.concatenate(left)
    rest = seen - place @ np.linalg.lstsq(place, seen, rcond=None)[0]
    return np.split(rest, np.cumsum([len(v) for v in left])[:-1])


def picture(path, walls, bend):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9})
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), sharex=True, sharey=True, layout="constrained")
    for row, label, learned in zip(axes, ("Before", "After"), (None, bend)):
        for ax, wall, name, off in zip(row, walls, NAMES, off_flat(walls, learned)):
            y, z = (wall.across_mm - CENTRE_MM).T
            grid = np.full((120, 30), np.nan)
            grid[np.rint(y / 1.5).astype(int) + 60, np.rint(z / 5).astype(int) + 15] = off
            shown = ax.pcolormesh(
                (np.arange(30) - 15) * 5.0, (np.arange(120) - 60) * 1.5, grid, cmap="RdBu_r", vmin=-4, vmax=4,
                shading="nearest", rasterized=True,
            )  # fmt: skip
            ax.set(xlim=(-50, 50), ylim=(-50, 50), aspect="equal", facecolor="0.9")
            ax.set_title(f"{name.capitalize()}: {np.sqrt(np.mean(off**2)):.2f} mm rms", loc="left")
        row[0].set_ylabel(f"{label}\nPhase direction (mm)")
    for ax in axes[1]:
        ax.set_xlabel("Slice direction (mm)")
    fig.colorbar(shown, ax=axes, label="Distance from flat (mm)", ticks=[-4, -2, 0, 2, 4], shrink=0.8)
    fig.savefig(path, dpi=200)


def main(archive, png=None):
    show = lambda errors: "  ".join(f"{e:5.2f}" for e in errors)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(archive) as z:
            wanted = {LEARN, *TEST}
            z.extractall(tmp, [m for m in z.namelist() if Path(m).name in wanted and "__MACOSX" not in m])
        folder = Path(tmp)
        walls = find_walls(*load(folder, LEARN))
        bend = learn_bend(walls, CENTRE_MM)

        print("Error in mm (rms) for:", ", ".join(NAMES))
        print(f"{LEARN:22} before {show(flatness_mm(walls, CENTRE_MM))}   after {show(flatness_mm(walls, CENTRE_MM, bend))}   (learned here)")
        before, after = [], []
        for name in TEST:
            image, fov = load(folder, name)
            other = find_walls(image, fov)
            before.append(flatness_mm(other, CENTRE_MM))
            after.append(flatness_mm(other, CENTRE_MM, bend))
            print(f"{name:22} before {show(before[-1])}   after {show(after[-1])}")
            if png and name == "Office_n01_PDw.h5":
                picture(png, other, bend)
        pooled = [float(np.sqrt(np.mean(np.square(v)))) for v in (before, after)]
        print(f"All {len(TEST)} unseen scans, all walls: {pooled[0]:.2f} mm before, {pooled[1]:.2f} mm after")

        print("Learned with one wall hidden, that wall's own curvature (mm rms):")
        for i, name in enumerate(NAMES):
            partial = learn_bend([w for j, w in enumerate(walls) if j != i], CENTRE_MM)
            alone = [walls[i]]
            print(f"  {name:10} before {show(flatness_mm(alone, CENTRE_MM))}   after {show(flatness_mm(alone, CENTRE_MM, partial))}")


if __name__ == "__main__":
    main(*sys.argv[1:])
