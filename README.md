# Paired renal mass diameter measurements

This Python implementation measures maximum diameters on a native three-dimensional binary mask and compares measurement rules on paired contours. It is research code. It does not provide clinical interpretation, staging, treatment advice or independent reader validation.

The package includes the geometric computation, continuous and event analyses, adapters for aligned arrays, and synthetic tests. All examples generate artificial shapes or numbers in memory. No images, segmentations, clinical records, identifiers, mappings, study results, credentials or third-party source files are distributed. The code does not contact external services.

## Install and test

Use Python 3.12 in a clean virtual environment. The tested interpreter is Python 3.12.16 with NumPy 2.5.4 and SciPy 1.18.1. The package requires these numerical libraries separately. Run these commands at the release root.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
python -B synthetic_demo.py
~~~

On Windows use the activation command for your shell. Do not disable Python assertions during tests. Tests include exhaustive distances and endpoint pairs on procedurally generated objects, a 40 mm equality check, matched event counts, confidence intervals, rank-deficient shapes, invalid inputs and the command line. The demo verifies that two independent entry points to the same statistics return the same primary summary. Its temporary tables disappear on exit.

## Measure one mask

Inputs are nonempty three-dimensional arrays of zeros and ones. Supply the target object alone. Convert any multilabel source to a binary target mask before calling this code. The grid must be orthogonal and ordered inferior, posterior, left (IPL). Index 0 fixes an axial plane, index 1 a coronal plane and index 2 a sagittal plane. Supply distances between adjacent grid planes in mm, in the same order as the array axes. Do not substitute the nominal slice thickness for axial spacing.

~~~python
import numpy as np
from renal_measure import measure_binary

mask = np.zeros((12, 16, 18), dtype=bool)
mask[3:9, 4:12, 6:14] = True
result = measure_binary(mask, spacing_mm=(2.5, 1.0, 1.0))
axial, three_plane, spatial = result["main"]
~~~

The function crops the foreground with a one-voxel zero border. It preserves the original grid offset. Supply an optional 4 × 4 voxel-to-RAS affine in mm as the third argument for physical endpoint coordinates. If omitted, the adapter assumes an axis-aligned IPL grid with zero origin. A binary array contains no orientation metadata, so callers must verify orientation, grid alignment, label identity and units before use. A supplied affine undergoes orthogonality, orientation and spacing checks.

Each method returns maximum Euclidean distances in the order axial, three-plane, unrestricted three-dimensional. The three-plane search permits every direction in every native orthogonal plane. It is an automated geometric operation. It does not resample the input or simulate manual caliper placement. Endpoint pairs need not define a segment lying entirely inside the mask. Disconnected components can contribute to the same diameter.

| Result field | Definition |
|---|---|
| main | Interface midpoints between adjacent foreground and background voxels, native integer-index planes |
| center | Centers of tumor voxels sharing a face with background |
| half | Interface midpoints with additional half-index planes |
| largest | Main rule restricted to the largest 26-connected component |
| edge | Whether the mask touches the original grid edge |
| components, extra_voxels | Number of components and foreground count outside the largest component |
| endpoints | Grid and physical endpoints, selected plane axis and component information for each diameter |

The command line accepts a single non-pickled numeric NumPy array. It prints distances only. Use local, authorized inputs outside this repository.

~~~sh
python -B -m renal_measure measure MASK.npy --spacing 2.5 1 1
~~~

## Estimate the primary contrast

Use one entry per independent sampling unit. The three source contours must be aligned to the same target. Do not include any consensus mask as an extra contour. Place all cases in a fixed order before bootstrapping.

~~~python
import numpy as np
from renal_measure import primary

x = np.arange(54, dtype=float).reshape(6, 3, 3) + 1
x[:, 1, 2] += np.arange(6)
summary = primary(x)
~~~

The input has shape (number of complete cases, three source contours, three methods). The final axis contains axial, three-plane and spatial measurements in mm. The numbers must be finite, nonnegative and ordered within each contour. The example uses arithmetic inputs, independent of any study. For supplied arrays the same analysis is available from the command line.

~~~sh
python -B -m renal_measure primary TRIPLETS.npy
~~~

For each method, W is the average of the three absolute pairwise diameter differences within one case. The primary estimate is the mean of W for the spatial method minus W for the three-plane method. Each case enters once. The range of within-contour spatial minus three-plane increments is a separate quantity. Shared contour guidance may affect both methods. Neither contrast estimates agreement of independently sampled radiologists.

The percentile intervals use 30,000 whole-case resamples, PCG64 seed 20261218 reset per group, 500 resamples per batch and linear quantiles. The same resampled indices are used for paired quantities. The point estimate is invariant to case order up to floating-point precision. Exact bootstrap endpoints can change with row order. The 1e-9 mm tie tolerance is only for counting signs of paired variation differences. Main category assignment uses a strict comparison of unrounded diameter to 40 mm. Equality is assigned to the lower category.

## Run the full set of supported aggregate comparisons

Use the Python API for this operation. The program takes aligned arrays and externally verified analytic inputs in memory. No case identifier is required. Deduplicate and order the eligible inputs before analysis. No source files, patient identifiers, private paths or linkage machinery are needed by the package.

~~~python
from pathlib import Path
from tempfile import TemporaryDirectory
from synthetic_demo import examples
from renal_measure import aggregate

cases, _ = examples()
with TemporaryDirectory() as directory:
    aggregate(cases, Path(directory) / "synthetic")
~~~

For your own eligible cases, build each entry using prepare_case. Refer to synthetic_demo.py for a runnable example. All fields except the affine are required.

| Argument | Required value |
|---|---|
| released | One binary reference mask |
| sources | Empty sequence or exactly three aligned binary masks. For a triplet the voxelwise majority must reproduce the reference |
| spacing_mm | Positive interplane distances on the shared IPL grid |
| affine_mm | Optional common voxel-to-RAS affine, as above |
| report_mm, specimen_mm | Positive reported and specimen diameters in mm, verified separately by the caller |
| prior_release | Boolean membership in the earlier release, used only for subgroup analyses |
| multiple_legacy_objects | Boolean source quality flag for multiple legacy objects |
| extreme_ct | Boolean quality flag supplied by the caller for any source intensity below −2048 or above 4095 |
| malignant | True, False or None for unknown |
| stage | Lowercase T-component category without prefix, or None for unavailable. The restricted subgroup uses 1, 1a, 1b, 2, 2a and 2b |

The adapter derives strict mask eligibility from single-component status and lack of boundary contact, checking the reference alone or the reference plus all source contours as appropriate. For the size-coding sensitivity analysis, it flags a recorded 1a, 1b, 2a or 2b if inconsistent with the specimen-size bands divided at 40, 70 and 100 mm. It never infers a patient's stage. Correct clinical linkage is the responsibility of the caller.

The adapter passes cases in the supplied order to the two original statistical modules. Internally, E uses the reference mask once per case and R uses only the three source contours in the nested subset. In paired event rows, 01 denotes a gain and 10 a loss from the first condition to the second. The conservative paired interval subtracts opposite endpoints of separate two-sided 97.5% Clopper–Pearson intervals. The all-three proportion is conditional on at least one crossing for the rule in use. If the denominator is zero the fraction is undefined. The rounding variant applies floor of diameter plus 0.5 before classification.

The output directory must be new, with an existing parent. The seven CSV files contain aggregate summaries only.

| File | Contents |
|---|---|
| primary.csv | Primary contrast and distribution diagnostics |
| primary_sensitivity.csv | Alternate definitions and subgroups |
| continuous.csv | Diameter ranges, increments and paired boundary effects |
| events_rates.csv | Frequencies with exact and Wilson intervals |
| events_paired.csv | Paired cell counts and differences in percentage points |
| events_specimen.csv | Imaging and specimen differences, descriptive limits, category agreement and kappa |
| events_abs_change.csv | Paired change in absolute discrepancies |

The continuous tables leave undefined entries blank. Event tables use NA for undefined estimates. A singleton or constant sample does not establish population certainty. The output may contain small subgroup counts. Keep even aggregate outputs in a controlled area and review disclosure risk before sharing.

## Scope and reproducibility

The calculation of the four geometric definitions is preserved. A separate cross-check against an external C implementation was omitted from this portable edition. The tests instead include an exhaustive reference calculation implemented in Python. The continuous and event modules retain the analysis implementation. Input adapters, safeguards, command-line commands and synthetic integration tests are specific to this edition.

The package does not retrieve source data, extract labels from source archives, read CT images, link clinical records, select a clinical cohort, reconstruct acquisition quality flags, reproduce an independent external-library audit, build a baseline characteristics table, create manuscript figures or regenerate a paper without separately prepared data. It includes no warranties about eligibility, provenance or generalizability. No rights to any external data are granted by this package. AI-assisted coding was used. Review and validate the implementation for the intended research setting before use.
