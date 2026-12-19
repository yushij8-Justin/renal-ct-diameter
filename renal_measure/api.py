"""Portable input adapters. This module does not perform database access."""
from dataclasses import dataclass
from pathlib import Path
from numbers import Real
import math

import numpy as np

from . import geometry, continuous, events


def _grid(spacing_mm, affine_mm):
    step = np.asarray(spacing_mm, dtype=float)
    if step.shape != (3,) or not np.all(np.isfinite(step) & (step > 0)):
        raise ValueError("provide three positive, finite grid steps in mm")
    if affine_mm is None:
        i, p, l = step
        affine_mm = [[0, 0, -l, 0], [0, -p, 0, 0], [-i, 0, 0, 0], [0, 0, 0, 1]]
    aff = np.asarray(affine_mm, dtype=float)
    if (aff.shape != (4, 4) or not np.isfinite(aff).all()
            or not np.allclose(aff[3], [0, 0, 0, 1], atol=1e-8, rtol=0)):
        raise ValueError("a finite homogeneous voxel-to-RAS affine is required")
    # The geometry kernel also checks orthogonality and spacing.
    if (np.abs(aff[:3, :3]).argmax(axis=0).tolist() != [2, 1, 0]
            or not (aff[[2, 1, 0], [0, 1, 2]] < 0).all()):
        raise ValueError("axis order must be inferior, posterior, left")
    return step, aff


def _binary(mask):
    a = np.asarray(mask)
    if (a.ndim != 3 or a.dtype.kind not in "uibf" or not a.any()
            or not np.logical_or(a == 0, a == 1).all()):
        raise ValueError("expected a nonempty binary 3D mask")
    return a


def measure_binary(mask, spacing_mm, affine_mm=None):
    """Compute distances for one native binary volume on an orthogonal IPL grid."""
    a = _binary(mask)
    step, aff = _grid(spacing_mm, affine_mm)
    coords = np.argwhere(a)
    lower, upper = coords.min(axis=0), coords.max(axis=0) + 1
    slices = tuple(slice(lo, hi) for lo, hi in zip(lower, upper))
    padded = np.pad(a[slices].astype(np.uint8), 1)
    result = geometry.measure(padded, lower - 1, aff, step)
    result["edge"] = bool(np.any(lower == 0) or np.any(upper == a.shape))
    return result


def primary(diameters):
    """Core comparison on a (case, source contour, method) array. Unit is mm."""
    x = np.asarray(diameters, dtype=float)
    if (x.ndim != 3 or x.shape[1:] != (3, 3) or not len(x)
            or not np.isfinite(x).all() or (x < 0).any()
            or (np.diff(x, axis=-1) < 0).any()):
        raise ValueError("need complete cases, three contours and nested AX/MPR/3D")
    metrics = continuous._repeat_metrics(x)
    summaries = continuous._summaries("R", "main", metrics, len(x), len(x))
    row = summaries[continuous.PRIMARY].copy()
    for name in continuous.METHODS:
        row["mean_w_" + name] = summaries["w_" + name]["mean"]
    return row


@dataclass(frozen=True)
class _Measurements:
    fields: dict


def prepare_case(released, sources, *, spacing_mm, report_mm, specimen_mm,
                 prior_release, multiple_legacy_objects, extreme_ct,
                 malignant, stage, affine_mm=None):
    """Build one in-memory input for aggregate(). Use only aligned masks."""
    for value in (report_mm, specimen_mm):
        if isinstance(value, bool) or not isinstance(value, Real) or not (
                math.isfinite(value) and value > 0):
            raise ValueError("two positive clinical sizes in mm are required")
    if any(type(v) is not bool for v in (
            prior_release, multiple_legacy_objects, extreme_ct)):
        raise ValueError("quality and provenance flags must be booleans")
    if malignant is not None and type(malignant) is not bool:
        raise ValueError("malignant must be boolean or None")
    if stage is not None and (not isinstance(stage, str)
                              or not stage or stage != stage.strip().lower()):
        raise ValueError("use a lowercase stage category or None")
    a = _binary(released)
    src = tuple(_binary(item) for item in sources)
    if len(src) not in (0, 3) or any(m.shape != a.shape for m in src):
        raise ValueError("supply zero or three aligned source contours")
    if src:
        votes = sum(m.astype(np.uint8) for m in src)
        if not np.array_equal(votes >= 2, a):
            raise ValueError("reference mask differs from the source majority")
    measures = [measure_binary(m, spacing_mm, affine_mm) for m in (a, *src)]
    strict = [not m["edge"] and m["components"] == 1 for m in measures]
    expected = ("1a" if specimen_mm <= 40 else "1b" if specimen_mm <= 70
                else "2a" if specimen_mm <= 100 else "2b")
    suspect = stage in {"1a", "1b", "2a", "2b"} and stage != expected
    row = dict(R=bool(src), old=prior_release, multiold=multiple_legacy_objects,
               extreme=extreme_ct, strictE=strict[0], strictR=bool(src) and all(strict),
               spacing=float(spacing_mm[0]), report=float(report_mm),
               path=float(specimen_mm), malignant=malignant, stage=stage, suspect=suspect)
    for name in ("main", "center", "half", "largest"):
        row[name] = [m[name] for m in measures]
    return _Measurements(row)


def aggregate(cases, destination):
    """Write seven aggregate tables in a new directory. Preserve input ordering."""
    rows = []
    for pos, case in enumerate(cases):
        if not isinstance(case, _Measurements):
            raise TypeError("use prepare_case for each eligible case")
        rows.append(dict(case.fields, key=pos))
    if not rows:
        raise ValueError("at least one case required")
    target = Path(destination)
    target.mkdir(mode=0o700, parents=False, exist_ok=False)
    continuous.compute(rows, target)
    events.compute(rows, target)
