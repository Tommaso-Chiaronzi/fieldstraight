"""Run the `fieldstraight` command on real scans, coil correction included.

    uv run validation/command.py data/OSIIONE_Reference_System_Data_v1.zip

The skew of the gradient coils is learned from the proton-density scan and
used on the T1-weighted scan. Unlike in caliber_phantom.py, the errors make no
allowance for a skew: the two rings must come out evenly spaced and round.
"""
from __future__ import annotations

import sys
import tempfile
import zipfile
from pathlib import Path

import nibabel
import numpy as np
from caliber_phantom import FIELD_SCAN, ROUGH_CENTRES, SCANS, find_centre, fit, layout, left_out_errors, start_from

from fieldstraight.cli import main as fieldstraight


def centres(path):
    file = nibabel.load(path)
    image = file.get_fdata()
    return np.array([find_centre(image / np.percentile(image, 95), (*c, -5), file.header.get_zooms()[0]) for c in ROUGH_CENTRES])


def learn_coils(found):
    """The skew and stretch, in the plane of the rings, that make them round."""
    a, b = fit(lambda q: (layout(q) - found).ravel(), start_from(found)).x[9:]
    return np.array([[1 + a, b, 0], [b, 1 - a, 0], [0, 0, 1]])


def report(label, found):
    error = left_out_errors(found, allow_skew=False)
    print(f"  {label:28s} rms {np.sqrt((error**2).mean()):.2f} mm, median {np.median(error):.2f}, worst {error.max():.2f}", flush=True)


def main(archive: str, keep: str | None = None) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        with zipfile.ZipFile(archive) as z:
            wanted = [n for n in z.namelist() if n.endswith(("ismrmrd_data.h5", "meta.json")) and n.split("/")[-2] in {FIELD_SCAN, *SCANS.values()}]
            z.extractall(scratch, wanted)
        root = Path(scratch) / "OSIIONE_Reference_System_Data_v1"
        out = Path(keep) if keep else Path(scratch)
        learn, test = (str(root / folder / "ismrmrd_data.h5") for folder in SCANS.values())
        field = str(root / FIELD_SCAN / "ismrmrd_data.h5")

        def run(*args):
            if fieldstraight([str(a) for a in args]):
                sys.exit("the command failed")

        run(learn, field, out / "pd.nii.gz", "--before", out / "pd-before.nii.gz", "--overwrite")
        coils = learn_coils(centres(out / "pd.nii.gz"))
        np.savetxt(out / "coils.txt", coils, fmt="%.5f")
        print(f"coils, learned from the proton-density scan:\n{coils.round(4)}\n")
        run(test, field, out / "t1.nii.gz", "--before", out / "t1-before.nii.gz", "--overwrite")
        run(test, field, out / "t1-coils.nii.gz", "--coil-matrix", out / "coils.txt", "--overwrite")
        print("T1-weighted scan, not used to learn the coils:")
        before = centres(out / "t1-before.nii.gz")
        report("uncorrected", before)
        coils_only = learn_coils(centres(out / "pd-before.nii.gz"))
        report("coils corrected", np.linalg.solve(coils_only, before.T).T)
        report("field corrected", centres(out / "t1.nii.gz"))
        report("field and coils corrected", centres(out / "t1-coils.nii.gz"))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
