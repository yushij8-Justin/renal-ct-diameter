"""Frozen SAP v0.1, sections S4 and S5. Aggregates only.

All classification uses > 40 mm on the selected reading, without a tolerance.
In paired tables 0/1 denote absence/presence of the named event. 'plus' means
0->1, 'minus' means 1->0. Rates are fractions, paired differences use points.
The calling pipeline supplies E in stable source-key order, with sizes in mm.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
from scipy.stats import beta

METHODS = ("AX", "MPR", "3D")
VARIANTS = ("center", "half", "round", "largest")
Z = NormalDist().inv_cdf(0.975)


@lru_cache(None)
def _exact(k, n, alpha=0.05):
    if not n:
        return None, None
    lo = 0.0 if not k else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.isf(alpha / 2, k + 1, n - k))
    return lo, hi


def _rate(k, n):
    k, n = int(k), int(n)
    if not 0 <= k <= n:
        raise ValueError("invalid event denominator")
    p = lower = upper = None
    if n:
        p = k / n
        center = (k + Z**2 / 2) / (n + Z**2)
        half = Z * sqrt(k * (1 - p) + Z**2 / 4) / (n + Z**2)
        lower, upper = (center - half if k else 0.0), (center + half if k < n else 1.0)
    lo, hi = _exact(k, n)
    return dict(count=k, n=n, rate=p, wilson95_low=lower, wilson95_high=upper,
                exact95_low=lo, exact95_high=hi)


def _cells(a, b):
    if a.shape != b.shape or a.ndim != 1 or a.dtype != bool or b.dtype != bool:
        raise ValueError("paired binary vectors required")
    return tuple(map(int, np.bincount(2 * a + b, minlength=4)))


def _paired(a, b):
    """Conservative 95% interval by simultaneous 97.5% C-P bounds."""
    n00, plus, minus, n11 = _cells(a, b)
    n = len(a)
    pl, pu = _exact(plus, n, 0.025)
    ml, mu = _exact(minus, n, 0.025)
    return dict(n=n, n00=n00, n01_plus=plus, n10_minus=minus, n11=n11,
                delta_pp=100 * (plus - minus) / n if n else None,
                low95_pp=100 * (pl - mu) if n else None,
                high95_pp=100 * (pu - ml) if n else None,
                plus_cp975_low=pl, plus_cp975_high=pu, minus_cp975_low=ml, minus_cp975_high=mu)


def _bootstrap(x):
    """Each set restarts with the same 60 batches as the continuous module."""
    if len(x) < 2:
        return None, None
    rng = np.random.Generator(np.random.PCG64(20261218))
    n = len(x)
    means = np.concatenate([x[rng.integers(0, n, size=(500, n))].mean(axis=1)
                            for _ in range(60)])
    return (np.quantile(means, [0.025, 0.975], method="linear") if np.ptp(x)
            else (x[0], x[0]))


def _specimen(x, path):
    n = len(x)
    # The first coordinate is the image, the second is the specimen.
    ll, lh, hl, hh = _cells(x > 40, path > 40)
    chance_num = (ll + lh) * (ll + hl) + (hl + hh) * (lh + hh)
    denom = n * n - chance_num
    diff = x - path
    ab = np.abs(diff)
    flat = bool(np.ptp(diff) == 0) if n > 1 else None
    bias = (diff[0] if flat else diff.mean()) if n else None
    sd = (0.0 if flat else diff.std(ddof=1)) if n > 1 else None
    qlo, qhi = np.quantile(diff, [0.025, 0.975], method="linear") if n else (None, None)
    return dict(both_low=ll, imaging_high_only=hl, pathology_high_only=lh, both_high=hh,
                **_rate(ll + hh, n),
                cohen_kappa=(n * (ll + hh) - chance_num) / denom if denom else None,
                mean_signed_mm=bias, mean_abs_mm=ab.mean() if n else None,
                median_abs_mm=np.median(ab) if n else None, sd_signed_mm=sd,
                signed_p025_mm=qlo, signed_p975_mm=qhi,
                loa_low_mm=bias - 1.96 * sd if sd is not None else None,
                loa_high_mm=bias + 1.96 * sd if sd is not None else None,
                constant_diff=flat)


def _sets(rows, cohort):
    base = [r for r in rows if cohort == "E" or r["R"]]
    yield "main", base
    for variant in VARIANTS:
        yield variant, base
    yield "strict", [r for r in base if r["strict" + cohort]]
    yield "no_multiold", [r for r in base if not r["multiold"]]
    yield "no_extreme", [r for r in base if not r["extreme"]]
    yield "report30_50", [r for r in base if 30 <= r["report"] <= 50]
    known = [r for r in base if r["spacing"] is not None and
             np.isfinite(r["spacing"]) and r["spacing"] > 0]
    yield "spacing_le3", [r for r in known if r["spacing"] <= 3]
    yield "spacing_gt3", [r for r in known if r["spacing"] > 3]
    if cohort == "E":
        yield "old", [r for r in base if r["old"]]
        yield "new", [r for r in base if not r["old"]]


def _path_sets(rows):
    yield "malignant_pt1_2", [r for r in rows if r["malignant"] and
                              r["stage"] in {"1", "1a", "1b", "2", "2a", "2b"}]
    yield "no_path40", [r for r in rows if r["path"] != 40]
    yield "no_path38_42", [r for r in rows if not 38 <= r["path"] <= 42]
    yield "no_suspect", [r for r in rows if not r["suspect"]]


def _measurements(group, cohort, variant):
    source = variant if variant in ("center", "half", "largest") else "main"
    shape = (3, 3) if cohort == "R" else (3,)
    a = np.full((len(group), *shape), np.nan)
    for i, r in enumerate(group):
        if r.get(source) is None:
            continue
        if len(r[source]) != (4 if r["R"] else 1):
            raise ValueError("inconsistent contour count")
        reading = r[source][1:] if cohort == "R" else r[source][0]
        if reading is None or (cohort == "R" and any(v is None for v in reading)):
            continue
        values = np.asarray(reading, dtype=float)
        if values.shape != shape:
            raise ValueError("incorrect measurement shape")
        a[i] = values
    ok = np.isfinite(a).all(axis=tuple(range(1, a.ndim)))
    if source == "main" and not ok.all():
        raise ValueError("primary geometry missing in eligible set")
    if variant == "round":
        a = np.floor(a + 0.5)
    if np.any(a[ok] < 0) or np.any(np.diff(a[ok], axis=-1) < -1e-9):
        raise ValueError("non-nested diameter measurements")
    if np.any(np.diff((a[ok] > 40).astype(int), axis=-1) < 0):
        raise ValueError("reverse direction crossing at 40 mm")
    return a, ok


def compute(rows, out):
    """Write tables to out. No individual observations are exported."""
    rows = list(rows)
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("duplicate case key")
    if any(not np.isfinite(r[k]) or r[k] <= 0 for r in rows for k in ("path", "report")):
        raise ValueError("incomplete clinical sizes in E")
    rates, paired, agreement, errors = [], [], [], []

    for cohort in ("E", "R"):
        groups = list(_sets(rows, cohort))
        if cohort == "E":
            groups.extend(_path_sets(rows))
        for scenario, group in groups:
            a, ok = _measurements(group, cohort, scenario)
            x = a[ok]
            h = x > 40
            meta = dict(cohort=cohort, scenario=scenario, eligible=len(group),
                        unavailable=int((~ok).sum()))
            path_only = scenario in {"malignant_pt1_2", "no_path40", "no_path38_42", "no_suspect"}

            def rate(event, method, flags):
                rates.append(dict(**meta, event=event, method=method,
                                  **_rate(flags.sum(), len(flags))))

            def pair(event, first, second, left, right):
                paired.append(dict(**meta, event=event, first=first, second=second,
                                   **_paired(left, right)))

            if cohort == "R":
                unstable = h.any(axis=1) != h.all(axis=1)
                for j, m in enumerate(METHODS):
                    rate("unstable", m, unstable[:, j])
                pair("unstable", "MPR", "3D", unstable[:, 1], unstable[:, 2])
                votes = (~h[:, :, 1] & h[:, :, 2]).sum(axis=1)
                for k in range(4):
                    rate(f"support_{k}", "MPR_to_3D", votes == k)
                rate("any_support", "MPR_to_3D", votes > 0)
                rate("all_given_any", "MPR_to_3D", votes[votes > 0] == 3)
            else:
                path = np.array([r["path"] for r in group], dtype=float)[ok]
                report = np.array([r["report"] for r in group], dtype=float)[ok]
                if not path_only:
                    for i, j in ((0, 1), (1, 2), (0, 2)):
                        pair("high_class", METHODS[i], METHODS[j], h[:, i], h[:, j])
                        rate("upshift", f"{METHODS[i]}_to_{METHODS[j]}", ~h[:, i] & h[:, j])
                for m, values in zip((*METHODS, "report"), (*x.T, report)):
                    agreement.append(dict(**meta, method=m, **_specimen(values, path)))
                for i, j in ((0, 1), (1, 2)):
                    before, after = h[:, i] == (path > 40), h[:, j] == (path > 40)
                    pair("agree_path", METHODS[i], METHODS[j], before, after)
                    rate("gain_given_shift", f"{METHODS[i]}_to_{METHODS[j]}",
                         after[h[:, i] != h[:, j]])
                change = np.abs(x[:, 2] - path) - np.abs(x[:, 1] - path)
                lo, hi = _bootstrap(change)
                errors.append(dict(**meta, n=len(change),
                                   mean_abs_error_3D_minus_MPR_mm=change.mean() if len(change) else None,
                                   boot95_low_mm=lo, boot95_high_mm=hi,
                                   constant_change=bool(np.ptp(change) == 0) if len(change) > 1 else None))

            # Contrast the same cases under each change of implementation.
            # The main vs center table for E is already given in the main scenario.
            if scenario in VARIANTS and (cohort == "R" or scenario != "center"):
                native = _measurements(group, cohort, "main")[0][ok] > 40
                before = ~native[..., 1] & native[..., 2]
                after = ~h[..., 1] & h[..., 2]
                if cohort == "R":
                    pair("any_support", "main", scenario, before.any(axis=1), after.any(axis=1))
                else:
                    pair("MPR_to_3D_upshift", "main", scenario, before, after)

            # Matched boundary contrasts. Never combine alternative implementations.
            if scenario in VARIANTS or path_only:
                continue
            c, complete = _measurements(group, cohort, "center")
            meta["unavailable"] = int((~complete).sum())
            center, native = c[complete] > 40, a[complete] > 40
            for j, method in enumerate(METHODS):
                u, v = native[..., j], center[..., j]
                if cohort == "E":
                    pair("high_" + method, "interface", "center", u, v)
                    rate("interface_low_center_high", method, ~u & v)
                    rate("interface_high_center_low", method, u & ~v)
                else:
                    within = (u.any(axis=1) != u.all(axis=1)) | (v.any(axis=1) != v.all(axis=1))
                    opposite = ~within & (u[:, 0] != v[:, 0])
                    rate("any_six_disagree", method, within | opposite)
                    rate("within_boundary_unstable", method, within)
                    rate("stable_opposite", method, opposite)
            if cohort == "E":
                left = ~native[:, 1] & native[:, 2]
                right = ~center[:, 1] & center[:, 2]
                pair("MPR_to_3D_upshift", "interface", "center", left, right)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (("rates", rates), ("paired", paired), ("specimen", agreement),
                        ("abs_change", errors)):
        with (out / f"events_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            for record in table:
                writer.writerow({k: "NA" if v is None else v for k, v in record.items()})
