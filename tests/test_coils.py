"""Measure coils from made-up images of markers whose places are known."""
import nibabel
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fieldstraight import measure_coils
from fieldstraight.cli import main_coils, read_coil_matrix
from fieldstraight.coils import _fit, _shapes, _sharpen

COILS = np.array([[1.02, 0.03, 0.01], [0.03, 0.98, 0], [0.01, 0, 1.01]])
SIZE, VOXEL, DIAMETER = (61, 54, 49), np.array([3.0, 3.0, 3.4]), 18.0
SHIFT = np.array([-2.0, 4.0, 1.0])
TURN = Rotation.from_euler("zyx", [35, 12, -8], degrees=True).as_matrix()
SOLID = np.array([[x, y, z] for x in (-42, 0, 42) for y in (-32, 32) for z in (-28, 28)], float)
SOLID += np.random.default_rng(5).uniform(-6, 6, SOLID.shape)
AROUND = np.radians(np.r_[np.arange(8) * 45, np.arange(5) * 72 + 3])
RINGS = np.c_[np.r_[np.full(8, 54), np.full(5, 25)] * [np.cos(AROUND), np.sin(AROUND)]].T @ np.eye(2, 3)


def picture(layout, kind="bright", coils=COILS, noise=0.03, fine=2):
    """An egg-shaped body with markers in it, drawn on a finer grid. Coils move p to coils @ p."""
    rng = np.random.default_rng(0)
    axes = [((np.arange(n * fine) + 0.5) / fine - 0.5 - n // 2) * v for n, v in zip(SIZE, VOXEL)]
    true = np.stack(np.meshgrid(*axes, indexing="ij"), -1) @ np.linalg.inv(coils).T
    image = 1.0 * (((true / (86, 78, 80)) ** 2).sum(-1) < 1)
    for place in layout @ TURN.T + SHIFT:
        r = np.linalg.norm(true - place, axis=-1)
        if kind == "hollow":
            image[np.abs(r - DIAMETER / 2) < 1.6] = 0.1
        else:
            image[r < DIAMETER / 2] = 2.0 if kind == "bright" else 0.2
    image = image.reshape(SIZE[0], fine, SIZE[1], fine, SIZE[2], fine).mean((1, 3, 5))
    return np.abs(image + noise * (rng.standard_normal(SIZE) + 1j * rng.standard_normal(SIZE)))


@pytest.fixture(scope="module")
def solid():
    return picture(SOLID)


@pytest.mark.parametrize("kind", ["bright", "dark", "hollow"])
def test_finds_the_coils_from_any_kind_of_marker(kind):
    """The layout is written down from another origin and at another angle than in the scanner."""
    got = measure_coils(picture(SOLID, kind), VOXEL, SOLID @ TURN + (7, 80, -9), DIAMETER)
    assert got.found.all() and not got.flat and got.mirrored is False
    assert np.abs(got.matrix - COILS).max() < 0.002
    assert got.error_mm < 0.2 and got.error_without_mm > 1.5
    assert np.allclose(got.matrix, got.matrix.T)


def test_an_image_without_noise_is_no_harder():
    """Air of exactly zero must not be taken for markers."""
    got = measure_coils(picture(SOLID, "dark", noise=0), VOXEL, SOLID, DIAMETER)
    assert got.found.all() and np.abs(got.matrix - COILS).max() < 0.002


def test_a_flat_object_shows_only_what_lies_in_its_plane():
    got = measure_coils(picture(RINGS, "hollow"), VOXEL, RINGS, DIAMETER)
    assert got.flat and got.mirrored is None and got.found.all()
    across = TURN @ (0, 0, 1)
    assert np.allclose(got.matrix @ across, across, atol=2e-3)
    for along in (TURN @ (1, 0, 0), TURN @ (0, 1, 0), TURN @ (0.6, 0.8, 0)):
        assert along @ got.matrix @ along == pytest.approx(along @ COILS @ along, abs=2e-3)


def test_an_unknown_size_leaves_the_skew(solid):
    got = measure_coils(solid, VOXEL, 1.03 * SOLID, DIAMETER, size_known=False)
    even = np.trace(COILS) / 3
    assert np.abs(got.matrix - COILS / even).max() < 0.002
    assert got.error_mm < 0.2
    assert np.trace(got.matrix) == pytest.approx(3)
    # Told that the size is right, it must blame the coils for it.
    assert np.abs(measure_coils(solid, VOXEL, 1.03 * SOLID, DIAMETER).matrix - COILS / 1.03).max() < 0.002


def test_a_missing_and_a_misplaced_marker_do_no_harm(solid):
    layout = np.vstack([SOLID, [90.0, 0, 0]])
    layout[4] += (0, 6, 0)
    got = measure_coils(solid, VOXEL, layout, DIAMETER)
    assert not got.found[-1] and got.found.sum() >= 11
    assert np.abs(got.matrix - COILS).max() < 0.012


def test_one_bad_marker_hardly_pulls_the_fit():
    seen = (SOLID @ TURN.T + SHIFT) @ COILS.T
    seen[3] += (5, 0, 0)
    matrix = _fit(SOLID, seen, TURN, SHIFT, _shapes(False, True), True)[2]
    assert np.abs(matrix - COILS).max() < 0.008


def test_a_mirrored_layout_is_noticed(solid):
    got = measure_coils(solid, VOXEL, SOLID * (1, 1, -1), DIAMETER)
    assert got.mirrored is True and np.abs(got.matrix - COILS).max() < 0.002


def test_the_stated_uncertainty_is_honest():
    """With noisy places, the error in the matrix must be about as large as it says."""
    rng = np.random.default_rng(1)
    image = picture(SOLID, noise=0.4)
    got = measure_coils(image, VOXEL, SOLID, DIAMETER)
    assert np.abs(got.matrix - COILS).max() < 4 * got.unsure
    moved = SOLID + rng.normal(0, 0.8, SOLID.shape)
    worse = measure_coils(picture(SOLID), VOXEL, moved, DIAMETER)
    assert 0.5 * worse.unsure < np.abs(worse.matrix - COILS).max() < 4 * worse.unsure
    # Judged by the others, a marker seems further off than it is, never closer.
    assert np.sqrt(((moved - SOLID) ** 2).sum(1).mean()) < worse.error_mm < 3
    # Twelve markers with a spread of about 35 mm and 0.8 mm of error each.
    assert worse.unsure == pytest.approx(0.8 / (28 * 12**0.5), rel=0.5)


def test_places_are_found_between_voxels():
    place = np.array([4.3, -7.1, 9.8])
    axes = np.meshgrid(*[(np.arange(n) - n // 2) * v for n, v in zip(SIZE, VOXEL)], indexing="ij")
    r = np.sqrt(sum((a - p) ** 2 for a, p in zip(axes, place)))
    image = 1 / (1 + np.exp(r - DIAMETER / 2))
    rough = np.round(place / VOXEL) * VOXEL
    assert np.linalg.norm(rough - place) > 1
    assert np.linalg.norm(_sharpen(image, VOXEL, DIAMETER / 2, "bright", rough) - place) < 0.05


def test_refuses_what_cannot_work(solid):
    line = np.c_[np.arange(8) * 20.0, np.zeros((8, 2))]
    noise = np.abs(np.random.default_rng(0).standard_normal((40, 40, 40)))
    cases = [
        (solid, SOLID[:5], DIAMETER, "at least 6"),
        (solid, SOLID, 8, "at least 3 voxels"),
        (solid, SOLID, np.nan, "at least 3 voxels"),
        (solid, np.vstack([SOLID, SOLID[0] + 5]), DIAMETER, "closer together"),
        (solid, line, DIAMETER, "on one line"),
        (solid, SOLID[:, :2], DIAMETER, "three numbers"),
        (0 * solid, SOLID, DIAMETER, "not empty"),
        (np.where(solid > 1.9, np.nan, solid), SOLID, DIAMETER, "not empty"),
        (noise, SOLID, DIAMETER, "too few markers"),
        (solid, np.vstack([SOLID, [(x, 0, 0) for x in (-42, -21, 0, 21, 42)]]), DIAMETER, "at best 12 of 17, 13 are needed"),
    ]
    for image, layout, diameter, reason in cases:
        with pytest.raises(ValueError, match=reason):
            measure_coils(image, VOXEL, layout, diameter)
    with pytest.raises(ValueError, match="how large its voxels are"):
        measure_coils(solid, (3, 0, 3), SOLID, DIAMETER)


def saved(path, image, flip=1):
    place = np.diag([-VOXEL[0], -VOXEL[1], flip * VOXEL[2], 1])
    nibabel.save(nibabel.Nifti1Image(image.astype(np.float32), place), path)
    return path


def test_the_command_writes_a_matrix_the_other_command_reads(tmp_path, solid, capsys):
    image = saved(tmp_path / "phantom.nii.gz", np.stack([solid, 3 * solid], -1))
    layout, out = tmp_path / "layout.csv", tmp_path / "coils.txt"
    np.savetxt(layout, SOLID, delimiter=",", header="x, y, z in mm")
    args = [str(image), str(layout), str(out), "--diameter", str(DIAMETER)]
    assert main_coils(args) == 0
    said = capsys.readouterr()
    assert "found 12 of the 12 markers" in said.out and said.err == ""
    assert np.abs(read_coil_matrix(out) - COILS).max() < 0.002
    before = out.read_text()
    assert main_coils([*args, "--size-unknown"]) == 1
    assert "already exists" in capsys.readouterr().err and out.read_text() == before
    assert main_coils([*args, "--size-unknown", "--overwrite"]) == 0
    assert np.trace(read_coil_matrix(out)) == pytest.approx(3, abs=1e-4)


def test_repetitions_are_averaged(tmp_path, solid):
    from fieldstraight.nifti import load

    image, place = load(saved(tmp_path / "a.nii", np.stack([solid, 3 * solid], -1)))
    assert np.allclose(image, 2 * solid, atol=1e-5) and place[0, 0] == -3


def test_the_command_says_where_to_be_careful(tmp_path, capsys):
    layout, out = tmp_path / "layout.txt", tmp_path / "coils.txt"

    def said(image, places, flip=1):
        np.savetxt(layout, places)
        assert main_coils([str(saved(tmp_path / "a.nii", image, flip)), str(layout), str(out), "--diameter", "18", "--overwrite"]) == 0
        return capsys.readouterr().err

    straight = picture(SOLID, coils=np.eye(3))
    assert "hardly helps" in said(straight, SOLID)
    assert "mirror image" not in said(straight, SOLID)
    assert "mirror image" in said(straight, SOLID * (1, 1, -1))
    assert "mirror image" in said(straight, SOLID, flip=-1)
    assert "mirror image" not in said(straight, SOLID * (1, 1, -1), flip=-1)
    assert "one plane" in said(picture(RINGS, "hollow"), RINGS)
    wobbly = SOLID + np.random.default_rng(2).normal(0, 1.5, SOLID.shape)
    assert "still don't fit well" in said(straight, wobbly)


def test_the_command_refuses_with_a_reason(tmp_path, solid, capsys, monkeypatch):
    image, out = saved(tmp_path / "a.nii", solid), tmp_path / "coils.txt"
    good, pairs, words, empty, junk = (tmp_path / n for n in ("good.txt", "pairs.txt", "words.txt", "empty.txt", "junk.nii"))
    np.savetxt(good, SOLID)
    np.savetxt(pairs, SOLID[:, :2])
    words.write_text("left right top\n")
    empty.write_text("# nothing\n")
    junk.write_bytes(b"not an image")
    cases = [
        ((tmp_path / "none.nii", good, out), "can't be read as an image"),
        ((junk, good, out), "can't be read as an image"),
        ((image, tmp_path / "none.txt", out), "can't be read as numbers"),
        ((image, words, out), "can't be read as numbers"),
        ((image, pairs, out), "three numbers (x y z"),
        ((image, empty, out), "three numbers (x y z"),
        ((image, good, tmp_path / "nowhere" / "coils.txt"), "does not exist"),
    ]
    for paths, reason in cases:
        assert main_coils([*map(str, paths), "--diameter", "18"]) == 1
        assert reason in capsys.readouterr().err
    monkeypatch.setattr("fieldstraight.cli.MOST_SKEW", 0.01)
    assert main_coils([str(image), str(good), str(out), "--diameter", "18"]) == 1
    assert "hard to believe" in capsys.readouterr().err
    assert not out.exists()
