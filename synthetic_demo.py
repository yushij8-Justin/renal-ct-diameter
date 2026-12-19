"""Local end-to-end exercise with generated shapes. No inputs or network needed."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from renal_measure import aggregate, measure_binary, prepare_case, primary


def shape(index):
    """Return an artificial reference mask and three stylized variations."""
    i, p, l = np.ogrid[-10:11, -25:26, -26:27]
    z = i / (4.7 + index * 0.55)
    y = (p + i / 2) / (13 + index)
    x = (l + i) / (17 + index)
    core = x**2 + y**2 + z**2 <= 1
    narrower = (x * 1.06)**2 + y**2 + z**2 <= 1
    wider = x**2 + y**2 + (z / 1.14)**2 <= 1
    return core, [narrower, core.copy(), wider]


def examples():
    """Generate fictitious inputs, using loop positions only in memory."""
    spacing = (2.5, 1.0, 1.0)
    cases, repeats = [], []
    for index in range(6):
        volume, sources = shape(index)
        if index == 5:
            sources = []
        else:
            repeats.append([measure_binary(mask, spacing)["main"] for mask in sources])
        cases.append(prepare_case(
            volume, sources, spacing_mm=spacing,
            report_mm=33.0 + 2.3 * index, specimen_mm=34.0 + 1.7 * index,
            prior_release=bool(sources), multiple_legacy_objects=False,
            extreme_ct=False, malignant=None, stage=None,
        ))
    return cases, np.asarray(repeats)


def main():
    cases, x = examples()
    summary = primary(x)
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "simulated"
        aggregate(cases, target)
        with (target / "primary.csv").open(encoding="utf-8") as file:
            row, = csv.DictReader(file)
        for key in ("n", "mean", "boot_lo", "boot_hi"):
            np.testing.assert_allclose(float(row[key]), summary[key], rtol=0, atol=1e-12)
        print("Artificial shapes only. Primary difference in variation (mm)")
        print({k: float(summary[k]) for k in ("mean", "boot_lo", "boot_hi")})
        print("Temporary tables checked. No files retained.")


if __name__ == "__main__":
    main()
