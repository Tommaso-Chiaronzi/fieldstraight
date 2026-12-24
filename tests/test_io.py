from datetime import datetime

import h5py
import numpy as np
import pytest

from fieldstraight import read_ismrmrd

XML = """<?xml version="1.0"?><ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD"><encoding>
<encodedSpace><matrixSize><x>8</x><y>4</y><z>2</z></matrixSize>
<fieldOfView_mm><x>400</x><y>200</y><z>100</z></fieldOfView_mm></encodedSpace>
<reconSpace><matrixSize><x>4</x><y>4</y><z>2</z></matrixSize>
<fieldOfView_mm><x>200</x><y>200</y><z>100</z></fieldOfView_mm></reconSpace>
<encodingLimits><kspace_encoding_step_1><center>2</center></kspace_encoding_step_1>
<kspace_encoding_step_2><center>1</center></kspace_encoding_step_2></encodingLimits>
<trajectory>{}</trajectory></encoding></ismrmrdHeader>"""
INDEX = np.dtype(
    [(name, "u2") for name in
     ("kspace_encode_step_1", "kspace_encode_step_2", "repetition", "contrast", "slice", "phase", "set")]
)  # fmt: skip
HEAD = np.dtype(
    [("flags", "u8"), ("number_of_samples", "u2"), ("discard_pre", "u2"), ("discard_post", "u2"),
     ("active_channels", "u2"), ("center_sample", "u2"), ("sample_time_us", "f4"), ("position", "f4", 3),
     ("read_dir", "f4", 3), ("phase_dir", "f4", 3), ("slice_dir", "f4", 3), ("idx", INDEX)]
)  # fmt: skip


def write(path, readouts, trajectory="cartesian", channels=1, directions=((-1, 0, 0), (0, 0, -1), (0, 1, 0)), change=None, xml=XML):
    row = np.dtype([("head", HEAD), ("data", h5py.vlen_dtype(np.float32))])
    rows = np.empty(len(readouts), row)
    for i, (samples, where) in enumerate(readouts):
        where = (*where, 0, 0, 0, 0)[:7]
        rows[i]["head"] = (0, len(samples), 1, 1, channels, 4, 25.0, (1, 2, 3), *directions, where)
        rows[i]["data"] = np.asarray(samples, np.complex64).view(np.float32)
    if change:
        head = rows["head"].copy()
        change(head)
        rows["head"] = head
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset/data", data=rows, dtype=row)
        f.create_dataset("dataset/xml", data=[xml.format(trajectory).encode()], dtype=h5py.string_dtype())
    return path


def test_places_averages_and_trims(tmp_path):
    line = np.arange(10) + 1j
    noise = (np.ones(30), (0, 0, 0))
    scan = read_ismrmrd(write(tmp_path / "a.h5", [(line, (3, 1, 0)), (3 * line, (3, 1, 0)), (line, (0, 0, 1)), noise]))
    assert scan.kspace.shape == (2, 8, 4, 2) and scan.filled == 1 / 8
    assert np.allclose(scan.kspace[0, :, 3, 1], 2 * line[1:9])
    assert np.allclose(scan.kspace[1, :, 0, 0], line[1:9])
    assert np.count_nonzero(np.abs(scan.kspace).sum(1)) == 2
    assert scan.dwell_s == pytest.approx(25e-6) and scan.fov_mm == (400, 200, 100)
    assert scan.directions.tolist() == [[-1, 0, 0], [0, 0, -1], [0, 1, 0]] and scan.centre_mm == (1, 2, 3)
    assert scan.crop(np.arange(8)[:, None, None])[:, 0, 0].tolist() == [2, 3, 4, 5]


def test_refuses_what_it_cannot_read(tmp_path):
    line = [(np.ones(10), (0, 0, 0))]
    with pytest.raises(ValueError, match="Cartesian"):
        read_ismrmrd(write(tmp_path / "r.h5", line, trajectory="radial"))
    with pytest.raises(ValueError, match="single-channel"):
        read_ismrmrd(write(tmp_path / "c.h5", line, channels=2))
    with pytest.raises(ValueError, match="no readouts"):
        read_ismrmrd(write(tmp_path / "n.h5", [(np.ones(30), (0, 0, 0))]))
    with pytest.raises(ValueError, match="several images, told apart by 'contrast'"):
        read_ismrmrd(write(tmp_path / "e.h5", [(np.ones(10), (0, 0, 0, 0)), (np.ones(10), (0, 0, 0, 1))]))


def test_missing_directions_are_not_made_up(tmp_path):
    scan = read_ismrmrd(write(tmp_path / "d.h5", [(np.ones(10), (0, 0, 0))], directions=((0, 0, 0),) * 3))
    assert scan.directions is None


FULL = [(np.ones(10), (i, j, 0)) for i in range(4) for j in range(2)]


def test_skips_readouts_marked_as_noise(tmp_path):
    def mark(head):
        head["flags"][-1] = 1 << 18

    scan = read_ismrmrd(write(tmp_path / "a.h5", [*FULL, (np.full(10, 99), (0, 0, 0))], change=mark))
    assert np.allclose(scan.kspace, 1) and scan.filled == 1


def test_follows_the_stated_centre_of_k_space(tmp_path):
    """Partial scans start late: here step 0 is just before the centre, which sits at index 2."""
    early = XML.replace("<center>2</center>", "<center>1</center>")
    scan = read_ismrmrd(write(tmp_path / "a.h5", [(np.ones(10), (0, 1, 0)), (np.ones(10), (2, 1, 0))], xml=early))
    assert np.flatnonzero(np.abs(scan.kspace).sum((0, 1, 3))).tolist() == [1, 3]


@pytest.mark.parametrize("field, value, reason", [
    ("sample_time_us", 50.0, "dwell"),
    ("center_sample", 5, "dwell"),
    ("position", (9, 9, 9), "position or direction"),
    ("read_dir", (0, 1, 0), "position or direction"),
])  # fmt: skip
def test_refuses_settings_that_change_midway(tmp_path, field, value, reason):
    def alter(head):
        head[field][3] = value

    with pytest.raises(ValueError, match=reason):
        read_ismrmrd(write(tmp_path / "a.h5", FULL, change=alter))


def test_refuses_an_echo_off_the_middle(tmp_path):
    def shift(head):
        head["center_sample"] = 3

    with pytest.raises(ValueError, match="centred on the echo"):
        read_ismrmrd(write(tmp_path / "a.h5", FULL, change=shift))


@pytest.mark.parametrize("place, name", [(3, "contrast"), (4, "slice"), (5, "phase"), (6, "set")])
def test_refuses_several_images_in_one_file(tmp_path, place, name):
    second = [0] * 7
    second[place] = 1
    with pytest.raises(ValueError, match=f"told apart by '{name}'"):
        read_ismrmrd(write(tmp_path / "a.h5", [*FULL, (np.ones(10), second)]))


def test_refuses_readouts_outside_the_matrix(tmp_path):
    for where in ((4, 0, 0), (0, 2, 0)):
        with pytest.raises(ValueError, match="outside the scan's matrix"):
            read_ismrmrd(write(tmp_path / "a.h5", [*FULL, (np.ones(10), where)]))
    late = XML.replace("<center>2</center>", "<center>3</center>")
    with pytest.raises(ValueError, match="outside the scan's matrix"):
        read_ismrmrd(write(tmp_path / "a.h5", FULL, xml=late))


@pytest.mark.parametrize("old, new, reason", [
    ("<x>8</x>", "<x>0</x>", "impossible encodedSpace/matrixSize"),
    ("<x>400</x>", "<x>-400</x>", "impossible encodedSpace/fieldOfView_mm"),
    ("<x>400</x>", "<x>nan</x>", "impossible encodedSpace/fieldOfView_mm"),
    ("<x>400</x>", "<x>wide</x>", "unreadable encodedSpace/fieldOfView_mm"),
    ("<x>400</x>", "", "lacks encodedSpace/fieldOfView_mm"),
    ("<reconSpace><matrixSize><x>4</x>", "<reconSpace><matrixSize><x>9</x>", "9 pixels from 8 samples"),
    ("<y>4</y><z>2</z></matrixSize>\n<fieldOfView_mm><x>400", "<y>60000</y><z>60000</z></matrixSize>\n<fieldOfView_mm><x>400", "far too few"),
])  # fmt: skip
def test_refuses_impossible_headers(tmp_path, old, new, reason):
    assert old in XML
    with pytest.raises(ValueError, match=reason):
        read_ismrmrd(write(tmp_path / "a.h5", FULL, xml=XML.replace(old, new)))


def test_refuses_damaged_data(tmp_path):
    path = write(tmp_path / "a.h5", FULL)
    with h5py.File(path, "r+") as f:
        row = f["dataset/data"][3]
        row["data"] = row["data"][:6]
        f["dataset/data"][3] = row
    with pytest.raises(ValueError, match="fewer samples"):
        read_ismrmrd(path)
    # The second of three images is missing.
    gap = [(line, (i, j, r)) for r in (0, 2) for line, (i, j, _) in FULL]
    with pytest.raises(ValueError, match="only 0% of its readouts"):
        read_ismrmrd(write(tmp_path / "b.h5", gap))


def test_odd_sizes_are_cropped_around_the_centre():
    from fieldstraight.io import Scan

    for n, keep in ((9, 5), (9, 4), (8, 5), (8, 8)):
        scan = Scan(np.zeros((1, n, 1, 1)), (1.0, 1.0, 1.0), (keep, 1, 1), 1e-5, 1.0)
        kept = scan.crop(np.arange(n)[:, None, None])[:, 0, 0]
        assert len(kept) == keep and kept[keep // 2] == n // 2


@pytest.mark.parametrize("info, expected", [
    ("<seriesDate>2026-07-23</seriesDate><seriesTime>11:26:55</seriesTime>", datetime(2026, 7, 23, 11, 26, 55)),
    ("<seriesDate>2026-07-23</seriesDate>", datetime(2026, 7, 23)),
    ("<studyDate>2026-07-22</studyDate><seriesDate>2026-07-23</seriesDate>", datetime(2026, 7, 22)),
    ("<studyDate>soon</studyDate><seriesDate>2026-07-23</seriesDate><seriesTime>11:26:55.250+02:00</seriesTime>", datetime(2026, 7, 23, 11, 26, 55)),
    ("<seriesDate>2026-13-45</seriesDate>", None),
    ("", None),
])  # fmt: skip
def test_reads_when_the_scan_was_taken(tmp_path, info, expected):
    xml = XML.replace("<encoding>", f"<measurementInformation>{info}</measurementInformation><encoding>", 1)
    lines = [(np.ones(10), (i, j, 0)) for i in range(4) for j in range(2)]
    assert read_ismrmrd(write(tmp_path / "a.h5", lines, xml=xml)).taken == expected
