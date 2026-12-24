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


def write(path, readouts, trajectory="cartesian", channels=1, directions=((-1, 0, 0), (0, 0, -1), (0, 1, 0))):
    row = np.dtype([("head", HEAD), ("data", h5py.vlen_dtype(np.float32))])
    rows = np.empty(len(readouts), row)
    for i, (samples, where) in enumerate(readouts):
        where = (*where, 0, 0, 0, 0)[:7]
        rows[i]["head"] = (0, len(samples), 1, 1, channels, 4, 25.0, (1, 2, 3), *directions, where)
        rows[i]["data"] = np.asarray(samples, np.complex64).view(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset/data", data=rows, dtype=row)
        f.create_dataset("dataset/xml", data=[XML.format(trajectory).encode()], dtype=h5py.string_dtype())
    return path


def test_places_averages_and_trims(tmp_path):
    line = np.arange(10) + 1j
    noise = (np.ones(30), (0, 0, 0))
    scan = read_ismrmrd(write(tmp_path / "a.h5", [(line, (3, 1, 0)), (3 * line, (3, 1, 0)), (line, (0, 0, 1)), noise]))
    assert scan.kspace.shape == (2, 8, 4, 2)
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
