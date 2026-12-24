"""Save images as NIfTI, which 3D Slicer, ITK-SNAP and most research viewers open."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .io import Scan

SUFFIXES = (".nii", ".nii.gz")
NOTE = "fieldstraight - RESEARCH ONLY, NOT FOR DIAGNOSIS"


def affine(scan: Scan, shape) -> np.ndarray:
    """Voxel index to mm (right, front, head), for an image cropped to ``shape``."""
    voxel = np.array(scan.fov_mm) / scan.kspace.shape[1:]
    directions = np.eye(3) if scan.directions is None else scan.directions * (-1, -1, 1)
    out = np.eye(4)
    out[:3, :3] = (directions * voxel[:, None]).T
    centre = np.array(scan.centre_mm) * (-1, -1, 1)
    out[:3, 3] = centre - out[:3, :3] @ (np.array(shape[:3]) // 2)
    return out


def load(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a 3D image and its voxel-to-mm matrix. Repetitions are averaged."""
    import nibabel

    try:
        file = nibabel.load(path)
        image = np.asarray(file.dataobj, float)
    except (OSError, EOFError, ValueError, nibabel.filebasedimages.ImageFileError) as error:
        raise ValueError(f"{path} can't be read as an image ({error})") from error
    if image.ndim == 4:
        image = image.mean(3)
    return image, file.affine


def save(path: str | Path, image: np.ndarray, scan: Scan) -> None:
    """Write a real image (readout, phase 1, phase 2[, repetition])."""
    import nibabel

    path = Path(path)
    out = nibabel.Nifti1Image(image.astype(np.float32), affine(scan, image.shape))
    out.header.set_xyzt_units("mm")
    out.header["descrip"] = NOTE.encode()
    # A crash or a full disk must not leave half an image under the final name.
    partial = path.with_name(f".partial-{os.getpid()}-{path.name}")
    try:
        nibabel.save(out, partial)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
