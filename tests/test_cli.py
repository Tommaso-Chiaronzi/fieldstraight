"""Run the whole command on made-up scans of small balls at known places."""
import json

import h5py
import nibabel
import numpy as np
import pytest
from test_fieldmap import DWELL, FOV, SHAPE, shifted_scans, true_field  # noqa: F401
from test_io import HEAD

from fieldstraight.cli import main

BALLS = np.array([(0, 0, 0), (55, 10, -5), (-50, 20, 10), (5, 55, 15), (-10, -50, -20), (30, -30, 35), (-25, 25, -45)], float)
SCAN_SHAPE, SCAN_FOV, SCAN_DWELL = (64, 32, 32), (400.0, 200.0, 200.0), 1 / 30e3
SHIM_MV = {"x": -12.0, "y": -38.2, "z": 45.7}
SHIM_HZ_PER_MM = np.array([-12.0 * 520, -38.2 * 487, 45.7 * 422]) * 1.5e-9 * 42.577e3
DIRECTIONS = ((-1, 0, 0), (0, 0, -1), (0, 1, 0))
XML = """<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD"><encoding>
<encodedSpace><matrixSize><x>{0}</x><y>{1}</y><z>{2}</z></matrixSize>
<fieldOfView_mm><x>{4}</x><y>{5}</y><z>{6}</z></fieldOfView_mm></encodedSpace>
<reconSpace><matrixSize><x>{3}</x><y>{1}</y><z>{2}</z></matrixSize></reconSpace>
<trajectory>cartesian</trajectory></encoding></ismrmrdHeader>"""


def write_scan(path, kspace, fov, keep, dwell_s, directions=DIRECTIONS, gradient_offset=None, delays=None, tuned=2064538.0):
    """kspace is (repetition, readout, phase 1, phase 2)."""
    path.parent.mkdir(exist_ok=True)
    reps, n, n1, n2 = kspace.shape
    rows = np.zeros(reps * n1 * n2, np.dtype([("head", HEAD), ("data", h5py.vlen_dtype(np.float32))]))
    head = rows["head"]
    head["number_of_samples"], head["active_channels"], head["center_sample"] = n, 1, n // 2
    head["sample_time_us"] = dwell_s * 1e6
    for name, direction in zip(("read_dir", "phase_dir", "slice_dir"), directions):
        head[name] = direction
    where = np.indices((reps, n1, n2)).reshape(3, -1)
    for name, index in zip(("repetition", "kspace_encode_step_1", "kspace_encode_step_2"), where):
        head["idx"][name] = index
    rows["head"] = head
    for row, (r, i, j) in zip(rows, where.T):
        row["data"] = np.ascontiguousarray(kspace[r, :, i, j], np.complex64).view(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset/data", data=rows)
        f.create_dataset("dataset/xml", data=[XML.format(n, n1, n2, keep, *fov).encode()], dtype=h5py.string_dtype())
    if gradient_offset is not None:
        meta = {
            "device_configuration": {"tx": {"gradient_efficiency": [0.00052, 0.000487, 0.000422], "gpa_gain": [1.5] * 3}},
            "acquisition_parameter": {
                "larmor_frequency": tuned, "gradient_offset": gradient_offset, "channel_assignment": {"x": 1, "y": 2, "z": 3},
            },
            "sequence": {"definitions": {"channel_order": "x y z"} | ({"ro_shifts": delays} if delays else {})},
        }  # fmt: skip
        (path.parent / "meta.json").write_text(json.dumps(meta))
    return path


def balls(coils=np.eye(3), shim=(0, 0, 0), spread=1.0):
    """Signal of soft balls. The coils put a ball at p where a perfect scanner shows coils @ p."""
    k = [(np.arange(n) - n // 2) / f for n, f in zip(SCAN_SHAPE, SCAN_FOV)]
    kx, ky, kz = np.meshgrid(*k, indexing="ij")
    time = (np.arange(SCAN_SHAPE[0]) - SCAN_SHAPE[0] // 2)[:, None, None] * SCAN_DWELL
    out = 0
    for x, y, z in spread * BALLS @ np.asarray(coils).T:
        hz = true_field(x, y, z) + np.dot(shim, (x, y, z))
        out = out + np.exp(-2j * np.pi * (kx * x + ky * y + kz * z + hz * time))
    return (out * np.exp(-2 * (np.pi * 5) ** 2 * (kx**2 + ky**2 + kz**2)))[None]


def errors_mm(path):
    """Distance of each ball from its true place, going by the file's own coordinates."""
    image = nibabel.load(path)
    data = image.get_fdata()
    index = np.stack(np.meshgrid(*map(np.arange, data.shape), indexing="ij"), -1).reshape(-1, 3)
    world = nibabel.affines.apply_affine(image.affine, index)
    truth = BALLS @ np.array(DIRECTIONS) * (-1, -1, 1)
    out = []
    for place in truth:
        near = np.linalg.norm(world - place, axis=1) < 22
        weight = data.reshape(-1)[near] ** 2
        out.append(np.linalg.norm(weight @ world[near] / weight.sum() - place))
    return np.array(out)


@pytest.fixture(scope="module")
def field_file(shifted_scans, tmp_path_factory):  # noqa: F811
    images, delays = shifted_scans
    kspace = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(images, axes=(1, 2, 3)), axes=(1, 2, 3)), axes=(1, 2, 3))
    path = tmp_path_factory.mktemp("field") / "f" / "field.h5"
    return write_scan(path, kspace, FOV, SHAPE[0], DWELL, gradient_offset=dict.fromkeys("xyz", 0), delays=list(delays))


@pytest.mark.parametrize("extra", [[], ["--brightness"]])
def test_puts_balls_back_despite_field_shim_and_coils(tmp_path, field_file, capsys, extra):
    coils = np.array([[1.02, 0.03, 0], [0.03, 0.98, 0], [0, 0.02, 1.01]])
    np.savetxt(tmp_path / "coils.txt", coils)
    scan = write_scan(tmp_path / "s" / "scan.h5", balls(coils, SHIM_HZ_PER_MM), SCAN_FOV, 32, SCAN_DWELL, gradient_offset=SHIM_MV)
    before, after = tmp_path / "before.nii", tmp_path / "after.nii.gz"
    args = [str(v) for v in (scan, field_file, after, "--before", before, "--coil-matrix", tmp_path / "coils.txt", *extra)]
    assert main(args) == 0
    assert errors_mm(before).max() > 6
    assert errors_mm(after).max() < 1
    assert nibabel.load(after).shape == (32, 32, 32)
    assert b"NOT FOR DIAGNOSIS" in nibabel.load(after).header["descrip"].item()
    said = capsys.readouterr()
    assert "added the change in shim" in said.out and "coils are not corrected" not in said.err


def test_every_step_is_needed(tmp_path, field_file):
    """Leaving out the coils or the shim, or flipping the sign, must show."""
    coils = np.array([[1.05, 0.05, 0], [0.05, 0.95, 0], [0, 0, 1]])
    np.savetxt(tmp_path / "coils.txt", coils)
    kspace = balls(coils, 4 * SHIM_HZ_PER_MM)
    shim = {axis: 4 * v for axis, v in SHIM_MV.items()}
    scan = write_scan(tmp_path / "s" / "scan.h5", kspace, SCAN_FOV, 32, SCAN_DWELL, gradient_offset=shim)
    bare = write_scan(tmp_path / "bare" / "scan.h5", kspace, SCAN_FOV, 32, SCAN_DWELL)
    full = ["--coil-matrix", str(tmp_path / "coils.txt")]
    worst = {}
    for name, source, extra in (("full", scan, full), ("coils", scan, []), ("shim", bare, full), ("sign", scan, [*full, "--reverse"])):
        out = tmp_path / f"{name}.nii"
        assert main([str(source), str(field_file), str(out), *extra]) == 0
        worst[name] = errors_mm(out).max()
    assert worst["full"] < 1
    assert min(worst["coils"], worst["shim"], worst["sign"]) > 2


def test_warns_where_the_result_is_weak(tmp_path, field_file, capsys):
    wide = write_scan(tmp_path / "w" / "scan.h5", balls(spread=1.6), SCAN_FOV, 32, SCAN_DWELL)
    assert main([str(wide), str(field_file), str(tmp_path / "a.nii")]) == 0
    assert "outside the region where the field was measured" in capsys.readouterr().err
    scan = write_scan(tmp_path / "s" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL)
    assert main([str(scan), str(field_file), str(tmp_path / "b.nii")]) == 0
    said = capsys.readouterr().err
    assert "outside the region" not in said and "folds" not in said
    # Delays an eighth as long make the same phases mean a field eight times as strong.
    assert main([str(scan), str(field_file), str(tmp_path / "c.nii"), "--delays-ms", "0", "0.09375", "0.1875"]) == 0
    assert "folds" in capsys.readouterr().err


def test_warns_about_what_it_cannot_know(tmp_path, field_file, capsys):
    bare = write_scan(tmp_path / "bare" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL, directions=((0, 0, 0),) * 3)
    assert main([str(bare), str(field_file), str(tmp_path / "a.nii")]) == 0
    said = capsys.readouterr().err
    assert "same shim settings" in said and "arbitrary" in said and "coils are not corrected" in said
    tuned = write_scan(tmp_path / "t" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL, gradient_offset=SHIM_MV, tuned=2064438.0)
    assert main([str(tuned), str(field_file), str(tmp_path / "b.nii")]) == 0
    assert "1.3 mm off along the readout" in capsys.readouterr().err


def test_repetitions_become_a_4d_image(tmp_path, field_file):
    scan = write_scan(tmp_path / "s" / "scan.h5", np.concatenate([balls(), 2 * balls()]), SCAN_FOV, 32, SCAN_DWELL)
    assert main([str(scan), str(field_file), str(tmp_path / "a.nii")]) == 0
    data = nibabel.load(tmp_path / "a.nii").get_fdata()
    assert data.shape == (32, 32, 32, 2) and np.allclose(data[..., 1], 2 * data[..., 0], rtol=1e-4)


def test_refuses_with_a_reason_and_writes_nothing(tmp_path, field_file, capsys):
    good = write_scan(tmp_path / "g" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL)
    no_time = write_scan(tmp_path / "n" / "scan.h5", balls(), SCAN_FOV, 32, 0)
    turned = write_scan(tmp_path / "r" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL, directions=((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    broken_meta = write_scan(tmp_path / "m" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL)
    (tmp_path / "m" / "meta.json").write_text("{}")
    junk = tmp_path / "junk.h5"
    junk.write_bytes(b"not a scan")
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f["dataset/data"], f["dataset/xml"] = np.zeros(3), [b"<a"]
    far, small = tmp_path / "far.txt", tmp_path / "small.txt"
    np.savetxt(far, 2 * np.eye(3))
    small.write_text("1 0\n0 1\n")
    kept = tmp_path / "kept.nii"
    kept.write_text("mine")
    out = tmp_path / "out.nii"
    cases = [
        ((tmp_path / "none.h5", field_file, out), "does not exist"),
        ((junk, field_file, out), "not a readable ISMRMRD file"),
        ((other, field_file, out), "not a readable ISMRMRD file"),
        ((no_time, field_file, out), "time between samples is missing"),
        ((turned, field_file, out), "different directions"),
        ((broken_meta, field_file, out), "not laid out as expected"),
        ((good, good, out), "--delays-ms"),
        ((good, field_file, out, "--delays-ms", 0, 1), "3 image(s) but there are 2 delays"),
        ((good, field_file, out, "--delays-ms", 0, 2, 1), "delays must increase"),
        ((good, field_file, kept), "already exists"),
        ((good, field_file, tmp_path / "out.png"), "must end in .nii"),
        ((good, field_file, tmp_path / "nowhere" / "out.nii"), "does not exist"),
        ((good, field_file, out, "--before", out), "different files"),
        ((good, field_file, out, "--coil-matrix", far), "more than 20%"),
        ((good, field_file, out, "--coil-matrix", small), "3 rows of 3"),
    ]
    for args, reason in cases:
        assert main([str(a) for a in args]) == 1
        assert reason in capsys.readouterr().err
    assert kept.read_text() == "mine"
    assert not list(tmp_path.glob("out*")) and not list(tmp_path.glob(".partial*"))
    assert main([str(good), str(field_file), str(kept), "--overwrite"]) == 0
    assert nibabel.load(kept).shape == (32, 32, 32)


def test_another_program_reads_the_same_places(tmp_path, field_file):
    """ITK is the library that 3D Slicer and ITK-SNAP read images with."""
    sitk = pytest.importorskip("SimpleITK")
    scan = write_scan(tmp_path / "s" / "scan.h5", balls(), SCAN_FOV, 32, SCAN_DWELL)
    out = tmp_path / "a.nii.gz"
    assert main([str(scan), str(field_file), str(out)]) == 0
    image, ours = sitk.ReadImage(str(out)), nibabel.load(out)
    index = (3, 20, 9)
    assert np.allclose(np.array(image.TransformIndexToPhysicalPoint(index)) * (-1, -1, 1), nibabel.affines.apply_affine(ours.affine, index), atol=1e-3)
    assert image[index] == pytest.approx(float(ours.dataobj[index]))
