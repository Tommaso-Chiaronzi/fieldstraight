"""DICOM slices, read back with GDCM (through SimpleITK), which shares no code with pydicom."""
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from test_cli import SCAN_DWELL, SCAN_FOV, SCAN_SHAPE, balls, field_file, shifted_scans, write_scan  # noqa: F401

from fieldstraight import dicom, nifti
from fieldstraight.cli import main
from fieldstraight.io import Scan

SHAPE = (6, 5, 4)
TURN = np.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1.0]])
AXES = np.eye(3)
ORIENTATIONS = {
    "as scanned": np.array([(-1, 0, 0), (0, 0, -1), (0, 1, 0)], float),
    "axial": AXES,
    "axial, swapped": AXES[[1, 0, 2]],
    "axial, all flipped": -AXES,
    "sagittal": AXES[[1, 2, 0]] * [[1], [-1], [1]],
    "sagittal, swapped": AXES[[2, 1, 0]],
    "coronal, flipped": AXES[[0, 2, 1]] * [[-1], [1], [-1]],
    "tilted": AXES @ TURN,
}


def make_scan(directions=AXES, taken=None):
    shape = (12, 5, 4)
    return Scan(np.zeros((1, *shape), complex), (36.0, 20.0, 24.0), SHAPE, 1e-5, 1.0, directions, (3.0, -7.0, 11.0), taken)


def files(folder):
    return sorted(folder.glob("*.dcm"))


def read_series(folder):
    """Values at positions in the patient (left, back, head), as GDCM sees them."""
    (series,) = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder))
    image = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), series))
    return image, sitk.GetArrayFromImage(image)


@pytest.mark.parametrize("directions", ORIENTATIONS.values(), ids=ORIENTATIONS)
def test_every_voxel_lands_where_the_nifti_file_puts_it(tmp_path, directions):
    scan = make_scan(directions)
    values = np.random.default_rng(1).permutation(np.arange(1, np.prod(SHAPE) + 1)).reshape(SHAPE).astype(float)
    dicom.save(tmp_path / "d", values, scan, "test")
    image, data = read_series(tmp_path / "d")
    assert data.size == values.size
    to_mm = nifti.affine(scan, SHAPE)
    for index in np.ndindex(SHAPE):
        x, y, z = (to_mm @ (*index, 1))[:3]
        where = image.TransformPhysicalPointToContinuousIndex((-x, -y, z))
        assert np.allclose(where, np.rint(where), atol=1e-4)
        i, j, k = np.rint(where).astype(int)
        assert data[k, j, i] == round(values[index] * 32767 / values.max())


@pytest.mark.parametrize("name, right, down", [
    ("as scanned", (1, 0, 0), (0, 0, -1)), ("coronal, flipped", (1, 0, 0), (0, 0, -1)),
    ("axial", (1, 0, 0), (0, 1, 0)), ("axial, swapped", (1, 0, 0), (0, 1, 0)), ("axial, all flipped", (1, 0, 0), (0, 1, 0)),
    ("sagittal", (0, 1, 0), (0, 0, -1)), ("sagittal, swapped", (0, 1, 0), (0, 0, -1)),
])  # fmt: skip
def test_slices_appear_upright_and_in_order(tmp_path, name, right, down):
    dicom.save(tmp_path / "d", np.ones(SHAPE), make_scan(ORIENTATIONS[name]), "test")
    slices = [pydicom.dcmread(f) for f in files(tmp_path / "d")]
    assert [s.InstanceNumber for s in slices] == list(range(1, SHAPE[2] + 1))
    assert all(np.allclose(s.ImageOrientationPatient, [*right, *down]) for s in slices)
    along = [np.cross(right, down) @ np.array(s.ImagePositionPatient, float) for s in slices]
    assert np.allclose(np.diff(along), 6)


def test_says_what_it_is_and_guesses_nothing(tmp_path):
    dicom.save(tmp_path / "d", np.random.default_rng(0).random(SHAPE), make_scan(taken=datetime(2026, 7, 23, 11, 26, 55)), "Corrected for tests")
    slices = [pydicom.dcmread(f) for f in files(tmp_path / "d")]
    first = slices[0]
    assert "NOT FOR DIAGNOSIS" in first.StudyDescription and "NOT FOR DIAGNOSIS" in first.SeriesDescription and "NOT FOR DIAGNOSIS" in first.ImageComments
    assert first.ImageType[0] == "DERIVED" and first.DerivationDescription == "Corrected for tests"
    assert (first.StudyDate, first.StudyTime) == ("20260723", "112655")
    for tag in ("PatientName", "PatientBirthDate", "PatientSex", "PatientPosition", "EchoTime", "RepetitionTime"):
        assert tag in first and not first[tag].value
    assert (first.Rows, first.Columns) == (5, 6)
    assert np.allclose(first.PixelSpacing, (4, 3)) and first.SliceThickness == 6
    assert 0 < first.WindowCenter < first.WindowWidth <= 32767
    assert len({s.SOPInstanceUID for s in slices}) == len(slices)
    assert len({(s.SeriesInstanceUID, s.StudyInstanceUID, s.FrameOfReferenceUID) for s in slices}) == 1


def test_an_archive_cannot_mix_up_two_unnamed_scans(tmp_path):
    ids = []
    for name in ("one", "two"):
        dicom.save(tmp_path / name, np.ones(SHAPE), make_scan(), "test")
        slices = [pydicom.dcmread(f) for f in files(tmp_path / name)]
        (patient, study), = {(s.PatientID, s.StudyID) for s in slices}
        assert patient.startswith("UNKNOWN-") and 0 < len(study) <= 16
        ids.append((patient, study))
    assert ids[0][0] != ids[1][0] and ids[0][1] != ids[1][1]


def test_repetitions_become_series_with_one_brightness_scale(tmp_path):
    dicom.save(tmp_path / "d", np.stack([np.full(SHAPE, 1.0), np.full(SHAPE, 4.0)], -1), make_scan(), "test")
    slices = [pydicom.dcmread(f) for f in files(tmp_path / "d")]
    series = {}
    for s in slices:
        series.setdefault(s.SeriesInstanceUID, []).append(s)
    assert [len(v) for v in series.values()] == [4, 4]
    assert [(v[0].SeriesNumber, v[0].pixel_array.max()) for v in series.values()] == [(1, 8192), (2, 32767)]


@pytest.mark.filterwarnings("error")
def test_an_empty_image_can_still_be_opened(tmp_path):
    dicom.save(tmp_path / "d", np.zeros(SHAPE), make_scan(), "test")
    first = pydicom.dcmread(files(tmp_path / "d")[0])
    assert first.WindowWidth >= 1 and not first.pixel_array.any()


def test_replaces_old_slices_but_never_other_files(tmp_path):
    folder = tmp_path / "d"
    dicom.save(folder, np.ones((*SHAPE, 2)), make_scan(), "test")
    with pytest.raises(ValueError, match="--overwrite"):
        dicom.check_folder(folder, overwrite=False)
    dicom.check_folder(folder, overwrite=True)
    dicom.save(folder, np.ones(SHAPE), make_scan(), "test")
    assert [f.name for f in files(folder)] == [f"slice-00{i}.dcm" for i in range(1, 5)]
    (folder / "notes.txt").write_text("mine")
    with pytest.raises(ValueError, match="other files"):
        dicom.check_folder(folder, overwrite=True)
    with pytest.raises(ValueError, match="other files"):
        dicom.save(folder, np.ones(SHAPE), make_scan(), "test")
    assert (folder / "notes.txt").read_text() == "mine" and len(files(folder)) == 4
    assert [p.name for p in tmp_path.iterdir()] == ["d"]


def test_a_failed_save_leaves_the_old_slices(tmp_path, monkeypatch):
    folder = tmp_path / "d"
    dicom.save(folder, np.ones(SHAPE), make_scan(), "test")
    before = {f.name: f.read_bytes() for f in files(folder)}
    monkeypatch.setattr(pydicom.Dataset, "save_as", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        dicom.save(folder, np.zeros(SHAPE), make_scan(), "test")
    assert {f.name: f.read_bytes() for f in files(folder)} == before
    assert [p.name for p in tmp_path.iterdir()] == ["d"]


def test_a_failed_swap_puts_the_old_slices_back(tmp_path, monkeypatch):
    folder = tmp_path / "d"
    dicom.save(folder, np.ones(SHAPE), make_scan(), "test")
    before = {f.name: f.read_bytes() for f in files(folder)}
    rename = Path.rename

    def fail(self, target):
        if self.name.startswith(".partial"):
            raise PermissionError("in use")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(PermissionError):
        dicom.save(folder, np.zeros(SHAPE), make_scan(), "test")
    assert {f.name: f.read_bytes() for f in files(folder)} == before
    assert [p.name for p in tmp_path.iterdir()] == ["d"]


def test_command_saves_the_same_picture_twice(tmp_path, field_file, capsys):  # noqa: F811
    np.savetxt(tmp_path / "coils.txt", np.eye(3))
    scan = write_scan(tmp_path / "s" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL)
    out, folder = tmp_path / "a.nii", tmp_path / "slices"
    args = [str(v) for v in (scan, field_file, out, "--dicom", folder, "--coil-matrix", tmp_path / "coils.txt")]
    assert main(args) == 0
    assert str(folder) in capsys.readouterr().out
    image, data = read_series(folder)
    values, to_mm = nifti.load(out)
    index = np.random.default_rng(0).integers(0, 32, (300, 3))
    world = (np.c_[index, np.ones(300)] @ to_mm.T)[:, :3] * (-1, -1, 1)
    found = [data[image.TransformPhysicalPointToIndex([float(v) for v in p])[::-1]] for p in world]
    assert np.abs(np.array(found) - values[tuple(index.T)] * 32767 / values.max()).max() <= 1
    said = pydicom.dcmread(files(folder)[0]).DerivationDescription
    assert "uneven field" in said and "coils" in said and "brightness" not in said
    assert main(args) == 1 and "--overwrite" in capsys.readouterr().err


@pytest.mark.parametrize("folder, message", [
    ("missing/slices", "the folder"), ("a.nii", "folder of its own"), (".", "folder of its own"), ("busy", "other files"), ("file", "is a file"),
])  # fmt: skip
def test_command_refuses_a_bad_folder_before_working(tmp_path, capsys, folder, message):
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "holiday.jpg").write_text("x")
    (tmp_path / "file").write_text("x")
    assert main(["no-scan.h5", "no-field.h5", str(tmp_path / "a.nii"), "--dicom", str(tmp_path / folder), "--overwrite"]) == 1
    assert message in capsys.readouterr().err


def test_refuses_to_guess_left_and_right(tmp_path, field_file, capsys):  # noqa: F811
    scan = write_scan(tmp_path / "s" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL, directions=((0, 0, 0),) * 3)
    assert main([str(scan), str(field_file), str(tmp_path / "a.nii"), "--dicom", str(tmp_path / "d")]) == 1
    assert "oriented" in capsys.readouterr().err and not (tmp_path / "a.nii").exists()
    with pytest.raises(ValueError, match="oriented"):
        dicom.save(tmp_path / "d", np.ones(SHAPE), make_scan(None), "test")
