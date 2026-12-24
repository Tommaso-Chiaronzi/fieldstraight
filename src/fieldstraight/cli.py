"""The ``fieldstraight`` command: raw scan and field scan in, corrected image out."""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from . import dicom, nifti
from .cartesian import conjugate_phase, fourier, least_squares
from .coils import measure_coils
from .console import read_settings, shim_field
from .fieldmap import grid_mm, measure_field
from .io import Scan, read_ismrmrd

MOST_SKEW = 0.2


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fieldstraight",
        description="Straighten a low-field MRI scan that was bent by the magnet's uneven field.",
        epilog="Research only. Do not use the images for diagnosis.",
    )
    p.add_argument("scan", type=Path, help="raw Cartesian spin-echo scan (ISMRMRD, .h5)")
    p.add_argument("field_scan", type=Path, help="raw scan that measured the field: one image per readout delay (ISMRMRD, .h5)")
    p.add_argument("output", type=Path, help="corrected image to write (.nii or .nii.gz)")
    p.add_argument("--before", type=Path, metavar="FILE", help="also save the uncorrected image, to compare")
    p.add_argument("--dicom", type=Path, metavar="FOLDER", help="also save the corrected image as DICOM, for hospital viewers: one file per slice, in this folder")
    p.add_argument("--delays-ms", type=float, nargs="+", metavar="MS", help="the field scan's readout delays; read from meta.json if left out")
    p.add_argument("--coil-matrix", type=Path, metavar="FILE", help="text file with 3 x 3 numbers that correct skewed or mis-scaled gradient coils")
    p.add_argument("--brightness", action="store_true", help="also correct brightness where the image was squeezed or stretched (slower)")
    p.add_argument("--reverse", action="store_true", help="flip the direction of the correction, for scanners that need it")
    p.add_argument("--overwrite", action="store_true", help="replace output files that already exist")
    return p


def _check_parent(path: Path) -> None:
    if not path.parent.is_dir():
        raise ValueError(f"the folder {path.parent} does not exist")


def _check_outputs(paths, overwrite: bool) -> None:
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("the output and --before must be different files")
    for path in paths:
        if not path.name.lower().endswith(nifti.SUFFIXES):
            raise ValueError(f"{path} must end in .nii or .nii.gz")
        _check_parent(path)
        if path.exists() and not overwrite:
            raise ValueError(f"{path} already exists; add --overwrite to replace it")


def _read(path: Path) -> Scan:
    if path.is_dir():
        raise ValueError(f"{path} is a folder, not a scan file")
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    try:
        scan = read_ismrmrd(path)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    if not (np.isfinite(scan.dwell_s) and scan.dwell_s > 0):
        raise ValueError(f"{path}: the time between samples is missing, so the shift can't be worked out")
    # Leaving out the corners of k-space, as many scans do, still fills 78%.
    if scan.filled < 0.75:
        _warn(f"{path} holds only {scan.filled:.0%} of the scan's readouts; the image may be blurred or show ghosts")
    return scan


def read_coil_matrix(path: Path) -> np.ndarray:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # an empty file is reported below
            matrix = np.loadtxt(path, encoding="utf-8")
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} can't be read as numbers ({error})") from error
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError(f"{path} must hold 3 rows of 3 numbers")
    if np.abs(matrix - np.eye(3)).max() > MOST_SKEW:
        raise ValueError(f"{path} is more than {MOST_SKEW:.0%} away from a perfect scanner's matrix (ones on the diagonal, zeros elsewhere)")
    return matrix


def undo_coils(image: np.ndarray, matrix: np.ndarray, voxel_mm) -> np.ndarray:
    """Resample an image in which a point at p mm (from the centre) shows up at matrix @ p."""
    from scipy.ndimage import affine_transform

    voxel = np.asarray(voxel_mm, float)
    step = matrix * voxel / voxel[:, None]
    middle = np.array(image.shape) // 2
    return np.maximum(affine_transform(image, step, middle - step @ middle, order=3), 0)


def _same_setup(scan: Scan, field_scan: Scan) -> None:
    known = scan.directions is not None and field_scan.directions is not None
    if known and not np.allclose(scan.directions, field_scan.directions, atol=1e-3):
        raise ValueError("the two scans were taken along different directions, so this field scan doesn't fit")
    if not np.allclose(scan.centre_mm, field_scan.centre_mm, atol=0.01):
        raise ValueError("the two scans have different centres, so this field scan doesn't fit")


def _delays(given_ms, settings, field_scan: Scan) -> np.ndarray:
    if given_ms is not None:
        delays = np.array(given_ms) * 1e-3
    elif settings is not None and settings.delays_s is not None:
        delays = np.array(settings.delays_s)
    else:
        raise ValueError("the field scan's delays are unknown; give them with --delays-ms, for example --delays-ms 0 0.75 1.5")
    if len(delays) != len(field_scan.kspace):
        raise ValueError(f"the field scan holds {len(field_scan.kspace)} image(s) but there are {len(delays)} delays")
    return delays


def _say(text: str) -> None:
    print(text, flush=True)


def _warn(text: str) -> None:
    print(f"warning: {text}", file=sys.stderr, flush=True)


def _report(scan: Scan, image, total_hz, dwell_s, beyond) -> None:
    """Say how far things moved, and where the result deserves less trust."""
    bright = image > 0.2 * np.percentile(image, 99.5)
    if not bright.any():
        _warn("the image is empty")
        return
    shift = np.abs(scan.crop(total_hz)[bright]) * abs(dwell_s) * scan.fov_mm[0]
    _say(f"moved the object by up to {np.percentile(shift, 99):.1f} mm (typically {np.median(shift):.1f} mm)")
    outside = beyond[bright].mean()
    if outside > 0.01:
        _warn(f"{outside:.0%} of the object lies where the field was not measured; don't trust its shape there")
    stretch = 1 + np.gradient(total_hz, axis=0) * dwell_s * scan.kspace.shape[1]
    folded = (scan.crop(stretch)[bright] <= 0.05).mean()
    if folded > 0.001:
        _warn(f"the field folds {folded:.1%} of the object onto itself; that part can't be recovered")


def run(args: argparse.Namespace) -> None:
    outputs = [args.output] + ([args.before] if args.before else [])
    _check_outputs(outputs, args.overwrite)
    if args.dicom:
        _check_parent(args.dicom)
        if any(args.dicom.resolve() in (p.resolve(), *p.resolve().parents) for p in outputs):
            raise ValueError("--dicom needs a folder of its own, apart from the other output files")
        dicom.check_folder(args.dicom, args.overwrite)
    matrix = read_coil_matrix(args.coil_matrix) if args.coil_matrix else None
    scan, field_scan = _read(args.scan), _read(args.field_scan)
    _same_setup(scan, field_scan)
    if args.dicom and scan.directions is None:
        raise ValueError(f"{args.scan}: {dicom.NO_DIRECTIONS}")
    settings, field_settings = read_settings(args.scan), read_settings(args.field_scan)
    delays = _delays(args.delays_ms, field_settings, field_scan)
    sign = -1 if args.reverse else 1

    started = time.perf_counter()
    field = measure_field([fourier(k) for k in field_scan.kspace], delays, field_scan.fov_mm, sign * field_scan.dwell_s)
    _say(f"field measured out to {field.radius_mm:.0f} mm from the centre, fitted to within {field.residual_hz:.0f} Hz")

    shape, dwell = scan.kspace.shape[1:], sign * scan.dwell_s
    axes = grid_mm(shape, scan.fov_mm)
    total = field.on_grid(shape, scan.fov_mm)
    if settings is None or field_settings is None:
        _warn("no meta.json beside both scans, so I assume they used the same shim settings and frequency")
    else:
        change = settings.shim_hz_per_mm - field_settings.shim_hz_per_mm
        if change.any():
            reach = np.array(scan.fov_mm) * scan.recon_shape / shape / 2
            total += shim_field(change, axes, reach)
            _say(f"added the change in shim between the scans: {', '.join(f'{g:.1f}' for g in change)} Hz/mm")
        offset = abs(settings.tuned_hz - field_settings.tuned_hz) * scan.dwell_s * scan.fov_mm[0]
        if offset > 0.05:
            _warn(f"the scanner was retuned between the scans, so the whole image may sit up to {offset:.1f} mm off along the readout; its shape is not affected")

    solve = least_squares if args.brightness else conjugate_phase
    voxel = np.array(scan.fov_mm) / shape

    def finish(images, matrix=None):
        if matrix is not None:
            images = [undo_coils(i, matrix, voxel) for i in images]
        images = np.stack([scan.crop(i) for i in images], axis=-1)
        return images[..., 0] if images.shape[-1] == 1 else images

    corrected = finish([np.abs(solve(k, total, dwell)) for k in scan.kspace], matrix)
    first = corrected if corrected.ndim == 3 else corrected[..., 0]
    _report(scan, first, total, dwell, scan.crop(~field.measured_on_grid(shape, scan.fov_mm)))
    if matrix is None:
        _warn("skewed gradient coils are not corrected without --coil-matrix (fieldstraight-coils can measure it); on the one scanner tested, correcting the field alone made positions worse")
    if scan.directions is None:
        _warn("the scan doesn't say how it was oriented, so left, right, front and back in the image are arbitrary")

    nifti.save(args.output, corrected, scan)
    if args.before:
        nifti.save(args.before, finish([np.abs(fourier(k)) for k in scan.kspace]), scan)
    if args.dicom:
        done = ["the magnet's uneven field", *(["skewed gradient coils"] if matrix is not None else []), *(["brightness"] if args.brightness else [])]
        dicom.save(args.dicom, corrected, scan, f"Corrected for {', '.join(done)}")
        outputs.append(args.dicom)
    _say(f"saved {' and '.join(str(p) for p in outputs)} in {time.perf_counter() - started:.0f} s")
    _say("Research only. Do not use for diagnosis.")


def _coils_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fieldstraight-coils",
        description="Measure how skewed or mis-scaled the gradient coils are, from an image of an object with round markers at known places.",
        epilog="Give the result to fieldstraight with --coil-matrix. Research only.",
    )
    p.add_argument("image", type=Path, help="image of the object, made by fieldstraight without --coil-matrix (.nii or .nii.gz)")
    p.add_argument("layout", type=Path, help="text file with the true x y z of each marker's centre in mm, one marker per line, at any angle and from any origin")
    p.add_argument("output", type=Path, help="coil matrix to write (text file)")
    p.add_argument("--diameter", type=float, required=True, metavar="MM", help="diameter of the markers")
    p.add_argument("--size-unknown", action="store_true", help="the layout may be slightly too large or too small as a whole; measures skew and uneven stretching only")
    p.add_argument("--overwrite", action="store_true", help="replace the output file if it exists")
    return p


def _numbers(path: Path) -> np.ndarray:
    try:
        lines = [line.split("#")[0].replace(",", " ").split() for line in path.read_text(encoding="utf-8-sig").splitlines()]
        rows = [[float(v) for v in line] for line in lines if line]
    except (OSError, ValueError) as error:
        raise ValueError(f"{path} can't be read as numbers ({error})") from error
    if not rows or any(len(row) != 3 for row in rows):
        raise ValueError(f"{path} must hold three numbers (x y z, in mm) on each line")
    return np.array(rows)


def run_coils(args: argparse.Namespace) -> None:
    if args.output.exists() and not args.overwrite:
        raise ValueError(f"{args.output} already exists; add --overwrite to replace it")
    _check_parent(args.output)
    layout = _numbers(args.layout)
    image, affine = nifti.load(args.image)
    voxel = np.linalg.norm(affine[:3, :3], axis=0)
    coils = measure_coils(image, voxel, layout, args.diameter, size_known=not args.size_unknown)

    _say(f"found {coils.found.sum()} of the {len(layout)} markers")
    _say(f"markers sit {coils.error_without_mm:.2f} mm (rms) from where the others say they should be, and {coils.error_mm:.2f} mm once the coils are corrected")
    if coils.error_mm > 0.9 * coils.error_without_mm:
        _warn("correcting the coils hardly helps on this object, so they may be fine as they are; I'd leave --coil-matrix out")
    if coils.error_mm > 0.5 * voxel.max():
        _warn("the markers still don't fit well; check the layout, and that the image was corrected with a field scan")
    if coils.flat:
        _warn("the markers lie in one plane, so stretching or skew across that plane is not measured")
    if coils.mirrored is not None and coils.mirrored != (np.linalg.det(affine[:3, :3]) < 0):
        _warn("the layout only fits as its mirror image; either it was written down from the other side, or left and right are swapped in the image")
    if np.abs(coils.matrix - np.eye(3)).max() > MOST_SKEW:
        raise ValueError(f"the coils seem more than {MOST_SKEW:.0%} off, which is hard to believe; are the layout and the diameter right?")
    note = f"measured by fieldstraight-coils from {args.image.name}; numbers good to about {coils.unsure:.4f}"
    np.savetxt(args.output, coils.matrix, fmt="%.5f", header=note, encoding="utf-8")
    _say(f"saved {args.output} (its numbers are good to about {coils.unsure:.4f}):")
    _say("\n".join("  " + " ".join(f"{v:8.4f}" for v in row) for row in coils.matrix))


def main(argv: list[str] | None = None) -> int:
    return _guarded(run, _parser().parse_args(argv))


def main_coils(argv: list[str] | None = None) -> int:
    return _guarded(run_coils, _coils_parser().parse_args(argv))


def _guarded(run, args) -> int:
    try:
        run(args)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except MemoryError:
        print("error: this scan needs more memory than the computer has free", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
