# fieldstraight

Cheap, portable MRI scanners use permanent magnets whose field is uneven, and that bends the image. Correcting it is slow enough that some teams send every scan to a cloud GPU: one [2026 paper](https://arxiv.org/abs/2603.19287) reports 85 minutes on the scanner's own computer for one scan, and almost 20 hours for a radial one.

`fieldstraight` does that correction on an ordinary CPU, with no internet connection.

**This is early research code. Do not use it for diagnosis.**

## Why it is fast

In a Cartesian spin-echo scan, the field's effect depends only on time within a readout. The other two directions can be undone with ordinary FFTs first, which leaves a small separate problem for each line. The result is identical to the brute-force sum over the whole volume, and a test checks that.

Radial scans (PETRA) have no such shortcut, because the field blurs them in every direction at once. There, the field's effect is split into a short sum of terms (8 to 30 in the tests below), each of which needs only a fast non-uniform FFT, and the image is solved for in 8 steps. This matches the brute-force sum to a tolerance you choose, 1 part in 1,000 by default.

## Results on real scans

Tested on public scans of a CaliberMRI phantom, which holds 14 small spheres on two evenly spaced rings. The field was measured in a separate scan. Each sphere's position is predicted from the other 13.

| Scan | Position error before (rms) | After | Time |
|---|---|---|---|
| Proton density | 1.21 mm | 0.68 mm | 5 s |
| T1-weighted | 1.22 mm | 0.67 mm | 5 s |

Times are for 200 × 100 × 100 points on 4 cores of an Intel i5-1334U laptop chip.

![A slice of the phantom with each sphere's position error before and after correction, and the errors in both scans](sphere-errors.png)

The `fieldstraight` command was then checked with no such allowance. The skew of the coils was measured with `fieldstraight-coils` on the proton-density scan, where it found all 14 spheres by itself, and used on the T1-weighted scan:

| T1-weighted scan | Position error (rms) |
|---|---|
| Uncorrected | 1.73 mm |
| Coils corrected only | 1.08 mm |
| Field corrected only | 2.09 mm |
| Field and coils corrected | 0.66 mm |

**So correct both. On this scanner, correcting the field alone made positions worse.** The whole command took 11 s on the same laptop, or 80 s with `--brightness`. On battery and with other programs busy, it took 33 to 66 s, and once about 3 minutes. The uncorrected image it saves matches the published one, orientation included.

What these numbers do not show:

- **The gradient coils bend the image too.** The errors in the first table allow for a small skew between the gradient axes, fitted to the spheres. Without that allowance, field correction alone does not reduce the error (1.38 mm before, 1.70 mm after, on the proton-density scan).
- The rings' sizes are fitted to the proton-density scan, not taken from a datasheet, so an overall scale error would go unnoticed. The authors' [digital phantom](https://gitlab.com/osii/phantoms/digital-phantom) uses ring radii of 52.5 and 22 mm, while the corrected scans give 54.4 and 23.4 mm. We don't know yet which is right, and have asked them.
- One scanner, one phantom, no people. The coils' skew was learned and tested on the same phantom, scanned twice within half an hour, and only in the plane of the rings.
- The paper's own code and data were not run, so the times are not a like-for-like race.

## Results on simulated radial scans

There is no public raw radial scan that we know of, so **these are simulations**. The scan has the size and timing given in the paper: 118 × 100 × 100 points, 9,488 spokes. The magnetic field is the one measured in the real scans above. The object is a made-up leg.

| Field | Error if ignored | Error after correction | Time |
|---|---|---|---|
| As measured | 9.5% | 2.0% | 7 s |
| 2 × stronger | 16.3% | 2.2% | 13 s |
| 4 × stronger | 21.7% | 3.5% | 27 to 32 s |
| 8 × stronger | 29.4% | 12.7% | 39 s |

Errors are measured against the same scan in a perfect magnet. Noise alone gives 1.6%. At 8 × the correction starts to fail.

![Slices through the simulated leg, before and after correction](radial-before-after.png)

The paper uses an algebraic method (ART) for these scans. On a scan small enough to run both, our own version of ART and `fieldstraight` gave equally good images (error against the object 10.2% and 10.3%). The authors' program was not run, and their 20 hours were measured on another computer.

The simulation leaves out signal decay, gradient-coil errors, the radio pulse's own width and any movement.

## Without a field map

Some scans come with no field map. An object with flat walls can stand in for one: a wall that looks curved in the image shows how far each point was moved. `learn_bend` finds the smallest smooth shift that makes the walls flat and parallel.

Tested on [public scans](https://zenodo.org/records/20700288) of an ACR phantom in a 72 mT scanner. The bend was learned from one scan in a lab, then used on 8 other scans, 4 of them taken days later in an office. The error is how far three walls are from flat and parallel.

| 8 scans not used for learning | Before (rms) | After |
|---|---|---|
| Three walls together | 1.49 mm | 0.28 mm |

![Distance from flat on three walls, before and after correction, in a scan taken in the office](bend-before-after.png)

What this does not show:

- **It does not carry over to the knee scans in the same dataset, so they are not corrected.** The knees were read out along the bore. The scanner's makers say that coil is 27% off linear over a 15 cm sphere, which should bend the phantom's ends by 1 to 2.5 mm between middle and edge, in opposite directions. The phantom shows 0.3 mm or less, so it was probably read out in another direction, as its file headers also suggest.
- We also tried to learn the coil's error from the bright rims where the knee images fold over. The answer changed from 45% to 71% depending on the knee used, so it was dropped.
- It holds between the walls and gets much worse beyond them. With one wall hidden, the error on that wall's curvature went from 0.62 to 0.18 mm for the inner wall, but only from 1.79 to 1.07 mm for the left end. `straighten` blanks everything outside the measured region.
- Flat walls cannot show a wrong scale, shift or tilt, so those are not corrected.
- That the walls are truly flat and parallel is assumed, not measured.

## Use the command

You need [Python](https://www.python.org/downloads/) 3.10 to 3.14. Version 3.15 does not work yet, because `h5py`, which reads the scans, has no ready-made version for it. In this folder, run `pip install .` once. On Windows with several versions of Python, choose one: `py -3.13 -m pip install .`. Then:

```
fieldstraight scan.h5 field_scan.h5 corrected.nii.gz
```

- `scan.h5` is the raw scan and `field_scan.h5` is a raw scan that measured the field, both in the open ISMRMRD format. The field scan holds the same image two or more times, with the readout delayed by a little more each time.
- `corrected.nii.gz` is the result, in NIfTI format. Free viewers such as 3D Slicer and ITK-SNAP open it.
- `--dicom slices` also saves the corrected image as DICOM, the format hospital viewers read: a folder with one file per slice, turned so that they appear upright.
- `--before before.nii.gz` also saves the uncorrected image, so you can compare the two.

If the scanner software (Nexus Console) left a `meta.json` next to each scan, the delays and the shim settings are read from there. Keep each scan in its own folder with its `meta.json`. Without one, give the delays yourself, for example `--delays-ms 0 0.75 1.5`, and use the same shim settings for both scans.

The DICOM files are marked "RESEARCH ONLY, NOT FOR DIAGNOSIS" in the study and series names. They hold no patient name. The patient ID is a random placeholder such as `UNKNOWN-3f9a1c07be52`, new each time you save, because archives put all scans with an empty ID under one patient. Scan settings such as the echo time are left empty, not guessed. If the scan file says nothing about orientation, `--dicom` is refused, because a viewer would mark left and right anyway. Brightness is rescaled, so its numbers mean nothing by themselves.

The command says how far it moved things. It warns you when part of the object lies where the field was not measured, where the field folded the image onto itself, or when many readouts are missing. It refuses a field scan that is too noisy to give a smooth field, and files that are damaged or contradict themselves.

**On a new scanner, test it on an object of known shape first.** The command cannot tell whether a scanner counts the field in the opposite direction. If the object comes out more bent than before, add `--reverse`.

**Correct skewed gradient coils too.** Coils that are slightly skewed or mis-scaled bend the image as well, and a field scan cannot show that. On the scanner we tested, positions got worse until this was corrected. The next section shows how to measure it. Then add `--coil-matrix coils.txt`.

`--brightness` also corrects brightness where the field squeezed or stretched the image, and is slower. `fieldstraight --help` lists everything.

## Measure the gradient coils

Scan an object with at least 6 round markers at known places, such as most MRI phantoms have. Correct the scan with `fieldstraight` as above, without `--coil-matrix`, then run:

```
fieldstraight-coils phantom.nii.gz layout.txt coils.txt --diameter 18.5
```

- `layout.txt` holds the true x y z of each marker's centre in mm, one marker per line. Any origin and any angle will do, because the command finds out how the object lay in the scanner.
- `--diameter` is the markers' diameter in mm, at least 3 voxels. They may be brighter or darker than what surrounds them, or hollow with a dark wall. All markers must be the same size.
- `--size-unknown` is for a layout that may be slightly too large or too small as a whole. Then only skew and uneven stretching are measured.

It finds the markers by itself, says how well they fit before and after the correction, and warns you when the result is weak. Markers that all lie in one plane say nothing about stretching across that plane.

`coils.txt` holds 3 rows of 3 numbers: multiplied by a point's true position (along the readout, first and second phase directions, in mm from the centre), they give the position where it shows up. A perfect scanner has ones on the diagonal and zeros elsewhere. Coils that bend rather than skew or stretch the image are not covered.

## Use it from Python

```python
from fieldstraight import conjugate_phase, fourier, measure_field, read_ismrmrd

field_scan = read_ismrmrd("field_scan.h5")
field = measure_field(
    [fourier(k) for k in field_scan.kspace],
    delays_s=(0, 0.75e-3, 1.5e-3),
    fov_mm=field_scan.fov_mm,
    dwell_s=field_scan.dwell_s,
)

scan = read_ismrmrd("scan.h5")
field_hz = field.on_grid(scan.kspace.shape[1:], scan.fov_mm)
image = scan.crop(abs(conjugate_phase(scan.kspace[0], field_hz, scan.dwell_s)))
```

`measure_coils` is the Python side of `fieldstraight-coils`.

If the two scans used different shim settings, add the difference to `field_hz`. `fieldstraight.console` reads it from `meta.json`.

`least_squares` takes the same arguments. It is slower (25 s on the scans above) and also corrects brightness where the field squeezes or stretches the image.

For a radial scan, pass the sample positions (cycles per field of view), the time of each sample since the pulse, and the k-space volume each sample stands for:

```python
from fieldstraight import Trajectory, reconstruct_radial

image = reconstruct_radial(samples, Trajectory(k, time_s, volume), (118, 100, 100), field_hz)
```

## Check it yourself

Download `OSIIONE_Reference_System_Data_v1.zip` from [Zenodo](https://zenodo.org/records/21807140) (Herthum and Schote, CC BY 4.0) into `data/`, then:

```
uv run pytest
uv run validation/caliber_phantom.py data/OSIIONE_Reference_System_Data_v1.zip
uv run validation/command.py data/OSIIONE_Reference_System_Data_v1.zip
uv run validation/radial_simulation.py data/OSIIONE_Reference_System_Data_v1.zip
```

For the scans without a field map, download `ACRphantomData.zip` from [Zenodo](https://zenodo.org/records/20700288) (Borreguero, Fernández-García and Alonso, CC BY 4.0) into `data/`, then:

```
uv run validation/flat_walls.py data/ACRphantomData.zip
```

The radial script takes about two and a half minutes and runs the 1 × and 4 × rows.

## Limits

One receive channel. One image per file: scans that hold several echoes or slices are refused. An overall shift of the image, from retuning the scanner between scans, is reported but not corrected. Radial scans are tested on simulations only, and there is no reader for a scanner's own radial files yet. Gradient coils are corrected only for a skew or scale that you have measured, or as part of a bend learned from flat walls. The DICOM files were opened in the OHIF viewer through an Orthanc archive, and checked with two independent readers (GDCM and dcm2niix), but not in a hospital's own viewer. The command has been run on scans from one scanner. On Windows 11 (Python 3.13) and Linux it gives identical images. The tests also run on a Mac at every change, but no real scan has been corrected on one.

## Licence

[MIT](LICENSE). The pictures of phantoms are made from the CC BY 4.0 scans linked above.
