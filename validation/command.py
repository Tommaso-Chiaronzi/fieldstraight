"""Run `fieldstraight` and `fieldstraight-coils` on real scans.

    uv run validation/command.py data/OSIIONE_Reference_System_Data_v1.zip

The skew of the gradient coils is measured on the proton-density scan and used
on the T1-weighted scan. The rings' true sizes are not known for certain (see the
README), so they are taken from the proton-density scan too, which leaves out an
even change of scale. Unlike in caliber_phantom.py, the errors make no allowance
for a skew: the two rings must come out evenly spaced and round.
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
from fieldstraight.cli import main_coils as fieldstraight_coils


def centres(path):
    file = nibabel.load(path)
    image = file.get_fdata()
    return np.array([find_centre(image / np.percentile(image, 95), (*c, -5), file.header.get_zooms()[0]) for c in ROUGH_CENTRES])


def round_rings(found):
    """The two rings as they should be: round, evenly spaced and lying flat."""
    size = fit(lambda q: (layout(q) - found).ravel(), start_from(found)).x[:3]
    return layout(np.r_[size, np.zeros(8)])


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

        def run(*args, command=fieldstraight):
            if command([str(a) for a in args]):
                sys.exit("the command failed")

        run(learn, field, out / "pd.nii.gz", "--before", out / "pd-before.nii.gz", "--overwrite")
        np.savetxt(out / "rings.txt", round_rings(centres(out / "pd.nii.gz")), fmt="%.2f")
        for name in ("pd", "pd-before"):
            run(out / f"{name}.nii.gz", out / "rings.txt", out / f"{name}-coils.txt", "--diameter", 18.5, "--size-unknown", "--overwrite", command=fieldstraight_coils)
        run(test, field, out / "t1.nii.gz", "--before", out / "t1-before.nii.gz", "--overwrite")
        run(test, field, out / "t1-coils.nii.gz", "--coil-matrix", out / "pd-coils.txt", "--overwrite")
        print("T1-weighted scan, not used to learn the coils:")
        before = centres(out / "t1-before.nii.gz")
        report("uncorrected", before)
        coils_only = np.loadtxt(out / "pd-before-coils.txt")
        report("coils corrected", np.linalg.solve(coils_only, before.T).T)
        report("field corrected", centres(out / "t1.nii.gz"))
        report("field and coils corrected", centres(out / "t1-coils.nii.gz"))


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*sys.argv[1:])
