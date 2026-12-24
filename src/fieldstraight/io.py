"""Read single-channel Cartesian scans in the open ISMRMRD format."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

_NOISE = 1 << 18  # ISMRMRD flag 19, ACQ_IS_NOISE_MEASUREMENT
_LEAST_FILLED = 0.1  # below this, the header describes another scan or most of the data is lost


@dataclass(frozen=True)
class Scan:
    """Raw data as (repetition, readout, phase 1, phase 2), centred on n // 2.

    ``directions`` holds one unit vector per axis, pointing to the patient's
    left, back and head as the file states them, or None if it does not.
    ``filled`` is the share of phase-encode steps that were measured, in the
    emptiest repetition. The others are zero. ``taken`` is None if the file
    does not say when.
    """

    kspace: np.ndarray
    fov_mm: tuple[float, float, float]
    recon_shape: tuple[int, int, int]
    dwell_s: float
    filled: float
    directions: np.ndarray | None = None
    centre_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    taken: datetime | None = None

    def crop(self, image: np.ndarray) -> np.ndarray:
        """Cut away readout oversampling from an image on the k-space grid."""
        n, keep = image.shape[-3], self.recon_shape[0]
        start = n // 2 - keep // 2
        return image[..., start : start + keep, :, :]


def _triple(node, path, kind):
    found = [node.findtext(f"{path}/{{*}}{axis}") for axis in "xyz"]
    path = path.replace("{*}", "")
    if None in found:
        raise ValueError(f"the scan's header lacks {path}")
    try:
        values = tuple(kind(v) for v in found)
    except ValueError as error:
        raise ValueError(f"the scan's header has an unreadable {path} ({error})") from error
    if not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"the scan's header has an impossible {path}: {' x '.join(found)}")
    return values


def _directions(head) -> np.ndarray | None:
    found = np.stack([head[f"{name}_dir"][0] for name in ("read", "phase", "slice")]).astype(float)
    straight = np.allclose(found @ found.T, np.eye(3), atol=1e-3)
    return found if straight else None


def _taken(header) -> datetime | None:
    for kind in ("study", "series"):
        day, time = (header.findtext(f".//{{*}}{kind}{part}") for part in ("Date", "Time"))
        try:
            return datetime.fromisoformat(f"{day}T{(time or '00:00:00')[:8]}")
        except ValueError:
            continue
    return None


def read_ismrmrd(path: str | Path, group: str = "dataset") -> Scan:
    import h5py

    try:
        with h5py.File(path, "r") as f:
            xml, rows = f[group]["xml"][0], f[group]["data"][:]
        header, head = ET.fromstring(xml), rows["head"]
    except (OSError, KeyError, ValueError, TypeError, ET.ParseError) as error:
        raise ValueError(f"this is not a readable ISMRMRD file ({error})") from error
    encoding = header.find(".//{*}encoding")
    if encoding is None or encoding.findtext("{*}trajectory") != "cartesian":
        raise ValueError("only Cartesian scans can be read")
    shape = _triple(encoding, "{*}encodedSpace/{*}matrixSize", int)
    fov = _triple(encoding, "{*}encodedSpace/{*}fieldOfView_mm", float)
    recon = _triple(encoding, "{*}reconSpace/{*}matrixSize", int)
    if shape[0] < 2 or recon[0] > shape[0]:
        raise ValueError(f"the scan's header asks for {recon[0]} pixels from {shape[0]} samples per readout")

    keep = (head["flags"] & _NOISE) == 0
    useful = head["number_of_samples"].astype(int) - head["discard_pre"] - head["discard_post"]
    keep &= useful == shape[0]  # some consoles leave noise readouts unflagged
    if not keep.any():
        raise ValueError("no readouts match the scan's matrix size")
    rows, head = rows[keep], head[keep]
    if (head["active_channels"] != 1).any():
        raise ValueError("only single-channel scans can be read")
    for counter in ("contrast", "slice", "phase", "set"):
        if np.ptp(head["idx"][counter].astype(int)):
            raise ValueError(f"the file holds several images, told apart by '{counter}', which can't be read yet")
    for name in ("position", "read_dir", "phase_dir", "slice_dir"):
        if (head[name] != head[name][0]).any():
            raise ValueError("the scan's position or direction changes between readouts")
    dwell = np.unique(head["sample_time_us"])
    centre = np.unique(head["center_sample"])
    if len(dwell) != 1 or len(centre) != 1 or centre[0] != shape[0] // 2:
        raise ValueError("readouts must share one dwell time and be centred on the echo")

    limits = [
        encoding.findtext(f"{{*}}encodingLimits/{{*}}kspace_encoding_step_{i}/{{*}}center") for i in (1, 2)
    ]
    steps = [
        head["idx"][f"kspace_encode_step_{i}"].astype(int) - int(c if c is not None else n // 2) + n // 2
        for i, c, n in zip((1, 2), limits, shape[1:])
    ]
    for step, n in zip(steps, shape[1:]):
        if step.min() < 0 or step.max() >= n:
            raise ValueError("a readout lies outside the scan's matrix")

    repetition = head["idx"]["repetition"].astype(int)
    # Checked before making room for the image, whose size comes from the header alone.
    if len(rows) < _LEAST_FILLED * (int(repetition.max()) + 1) * shape[1] * shape[2]:
        raise ValueError(f"the file holds only {len(rows)} readouts, far too few for the image its header describes")
    total = np.zeros((repetition.max() + 1, shape[1], shape[2], shape[0]), np.complex128)
    count = np.zeros(total.shape[:3])
    for row, *where in zip(rows, repetition, *steps):
        first = int(row["head"]["discard_pre"])
        line = row["data"].view(np.complex64)[first : first + shape[0]]
        if len(line) != shape[0]:
            raise ValueError("a readout holds fewer samples than it should; the file is damaged")
        total[tuple(where)] += line
        count[tuple(where)] += 1
    filled = float((count > 0).mean(axis=(1, 2)).min())
    if filled < _LEAST_FILLED:
        raise ValueError(f"an image in the file has only {filled:.0%} of its readouts")
    total /= np.maximum(count, 1)[..., None]
    return Scan(
        kspace=np.moveaxis(total, 3, 1),
        fov_mm=fov,
        recon_shape=recon,
        dwell_s=float(dwell[0]) * 1e-6,
        filled=filled,
        directions=_directions(head),
        centre_mm=tuple(float(v) for v in head["position"][0]),
        taken=_taken(header),
    )
