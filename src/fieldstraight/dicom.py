"""Save images as DICOM, which hospital viewers open: a folder with one file per slice."""
from __future__ import annotations

import os
import re
import secrets
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

from .io import Scan
from .nifti import NOTE, affine

NO_DIRECTIONS = "the scan doesn't say how it was oriented, and a DICOM viewer would mark left and right anyway; save it as NIfTI only"
_OURS = re.compile(r"(image-\d+-)?slice-\d+\.dcm")
_BRIGHTEST = 32767  # fits signed and unsigned 16-bit readers
# How radiologists expect a slice: which way runs right and which way runs down
# the screen, for slices across the patient's left-right, front-back and
# foot-head axis. Directions point to the patient's left, back and head.
_ON_SCREEN = {0: ((0, 1, 0), (0, 0, -1)), 1: ((1, 0, 0), (0, 0, -1)), 2: ((1, 0, 0), (0, 1, 0))}


def check_folder(folder: Path, overwrite: bool) -> None:
    """Refuse a folder whose files we would mix with, or delete, by mistake."""
    if not folder.exists():
        return
    if not folder.is_dir():
        raise ValueError(f"{folder} is a file; --dicom needs a folder")
    names = [p.name for p in folder.iterdir()]
    if any(not _OURS.fullmatch(name) for name in names):
        raise ValueError(f"the folder {folder} holds other files; choose a new folder for the DICOM slices")
    if names and not overwrite:
        raise ValueError(f"{folder} already holds DICOM slices; add --overwrite to replace them")


def _upright(image: np.ndarray, to_mm: np.ndarray):
    """Turn and flip whole slices so that they appear upright. Returns (down, across, slice) and its matrix."""
    slice_axis = int(np.argmax(np.abs(to_mm[:3, 2])))
    across, down = (np.array(v) for v in _ON_SCREEN[slice_axis])
    order = [1, 0, 2] if abs(across @ to_mm[:3, 0]) > abs(across @ to_mm[:3, 1]) else [0, 1, 2]
    image, to_mm = image.transpose(*order, *range(3, image.ndim)), to_mm[:, [*order, 3]]
    # Slices are numbered along the direction that viewers sort by.
    towards = [down, across, np.cross(across, down)]
    for axis, direction in enumerate(towards):
        if direction @ to_mm[:3, axis] < 0:
            to_mm = to_mm.copy()
            to_mm[:3, 3] += to_mm[:3, axis] * (image.shape[axis] - 1)
            to_mm[:3, axis] *= -1
            image = np.flip(image, axis)
    return image, to_mm


def save(folder: str | Path, image: np.ndarray, scan: Scan, description: str) -> None:
    """Write a real image (readout, phase 1, phase 2[, repetition]), one series per repetition."""
    from pydicom.uid import generate_uid

    if scan.directions is None:
        raise ValueError(NO_DIRECTIONS)
    folder = Path(folder).resolve()
    to_mm = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine(scan, image.shape)
    image, to_mm = _upright(image, to_mm)
    brightest = image.max()
    pixels = np.rint(image * (_BRIGHTEST / brightest if brightest > 0 else 1)).astype(np.uint16)
    window = max(float(np.percentile(pixels, 99.8)), 1.0)
    pixels = pixels.reshape(*pixels.shape[:3], -1)

    common = _common(to_mm, scan, description, window)
    # A crash or a full disk must not leave some of the slices under the final name.
    partial = folder.with_name(f".partial-{os.getpid()}-{folder.name}")
    old = folder.with_name(f".old-{os.getpid()}-{folder.name}")
    try:
        partial.mkdir()
        for repetition in range(pixels.shape[3]):
            series = generate_uid(prefix=None)
            prefix = f"image-{repetition + 1}-" if pixels.shape[3] > 1 else ""
            for number in range(pixels.shape[2]):
                one = _slice(common, pixels[:, :, number, repetition], to_mm, number)
                one.SeriesInstanceUID, one.SeriesNumber = series, repetition + 1
                one.save_as(partial / f"{prefix}slice-{number + 1:03d}.dcm", enforce_file_format=True)
        if folder.exists():
            check_folder(folder, overwrite=True)
            folder.rename(old)
        partial.rename(folder)
    except BaseException:
        if old.exists() and not folder.exists():
            old.rename(folder)
        raise
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    shutil.rmtree(old, ignore_errors=True)


def _decimal(values) -> list:
    from pydicom.valuerep import DSfloat

    return [DSfloat(float(v) + 0.0, auto_format=True) for v in np.round(values, 9)]


def _common(to_mm: np.ndarray, scan: Scan, description: str, window: float):
    """Everything that the slices share."""
    from pydicom.dataset import Dataset
    from pydicom.uid import MRImageStorage, generate_uid

    voxel = np.linalg.norm(to_mm[:3, :3], axis=0)
    d = Dataset()
    d.SOPClassUID = MRImageStorage
    d.ImageType = ["DERIVED", "PRIMARY", "OTHER"]
    d.Modality = "MR"
    d.Manufacturer = "fieldstraight"
    d.StudyDescription = d.SeriesDescription = NOTE
    d.ImageComments = NOTE
    d.DerivationDescription = description
    # Left empty rather than guessed. DICOM allows that for all of these.
    for name in ("PatientName", "PatientBirthDate", "PatientSex", "ReferringPhysicianName"):
        setattr(d, name, "")
    for name in ("AccessionNumber", "PatientPosition", "PositionReferenceIndicator", "Laterality"):
        setattr(d, name, "")
    for name in ("ScanOptions", "RepetitionTime", "EchoTime", "EchoTrainLength"):
        setattr(d, name, None)
    # Archives file everything with an empty patient ID under one patient, so
    # the scans of two people would be mixed up.
    d.StudyID = secrets.token_hex(6)
    d.PatientID = f"UNKNOWN-{d.StudyID}"
    d.StudyInstanceUID, d.FrameOfReferenceUID = generate_uid(prefix=None), generate_uid(prefix=None)
    d.StudyDate = d.SeriesDate = scan.taken.strftime("%Y%m%d") if scan.taken else ""
    d.StudyTime = d.SeriesTime = scan.taken.strftime("%H%M%S") if scan.taken else ""
    now = datetime.now()
    d.ContentDate, d.ContentTime = now.strftime("%Y%m%d"), now.strftime("%H%M%S")
    d.ScanningSequence, d.SequenceVariant, d.MRAcquisitionType = "SE", "NONE", "3D"
    d.ImageOrientationPatient = _decimal(np.r_[to_mm[:3, 1] / voxel[1], to_mm[:3, 0] / voxel[0]])
    d.PixelSpacing = _decimal(voxel[:2])
    d.SliceThickness, d.SpacingBetweenSlices = _decimal([voxel[2]] * 2)
    d.WindowCenter, d.WindowWidth = _decimal([window / 2, window])
    d.SamplesPerPixel, d.PhotometricInterpretation, d.PixelRepresentation = 1, "MONOCHROME2", 0
    d.BitsAllocated, d.BitsStored, d.HighBit = 16, 16, 15
    return d


def _slice(common, pixels: np.ndarray, to_mm: np.ndarray, number: int):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    d = Dataset(common)
    d.SOPInstanceUID = generate_uid(prefix=None)
    d.InstanceNumber = number + 1
    d.ImagePositionPatient = _decimal(to_mm[:3, 3] + number * to_mm[:3, 2])
    d.Rows, d.Columns = pixels.shape
    d.PixelData = pixels.astype("<u2").tobytes()
    d["PixelData"].VR = "OW"
    d.file_meta = FileMetaDataset()
    d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    return d
