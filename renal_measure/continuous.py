"""Continuous endpoints under SAP v0.1. Only aggregate CSVs leave this module.

compute receives the complete E rows, sorted once on the source case key before
pseudonymization. All distances and interval limits are in mm. q025...q975
describe the case distribution. boot_lo and boot_hi describe the case mean.
An empty estimate is unavailable, never a zero. The all-equal flag denotes
a collapsed empirical distribution, not population-level certainty.
"""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

METHODS = ("ax", "mpr", "3d")
SCENARIOS = ("main", "center", "half", "round", "largest", "strict", "no_multiold",
             "no_extreme", "report30_50", "spacing_le3", "spacing_gt3", "old", "new")
SEED, DRAWS, BLOCK = 20261218, 30_000, 500
SIGN_TOL = 1e-9
QUANTILES = {"q025": .025, "q25": .25, "median": .5, "q75": .75, "q95": .95, "q975": .975}
PRIMARY = "w_3d_minus_mpr"


def _include(r, scenario, cohort):
    if cohort == "R" and not r["R"]:
        return False
    if scenario == "strict":
        return r["strict" + cohort]
    if scenario == "no_multiold":
        return not r["multiold"]
    if scenario == "no_extreme":
        return not r["extreme"]
    if scenario == "report30_50":
        return r["report"] is not None and 30 <= r["report"] <= 50
    if scenario in ("spacing_le3", "spacing_gt3"):
        sp = r["spacing"]
        if sp is None or not math.isfinite(sp) or sp <= 0:
            return False
        return sp <= 3 if scenario == "spacing_le3" else sp > 3
    if scenario in ("old", "new"):
        return bool(r["old"]) == (scenario == "old")
    return True


def _measurements(selected, cohort, definition):
    """Complete pairs for a specified implementation. Never pool label 0 with 1..3."""
    shape = (3, 3) if cohort == "R" else (3,)
    out = np.full((len(selected), *shape), np.nan)
    for i, row in enumerate(selected):
        src = row.get(definition)
        if src is None:
            if definition == "main":
                raise ValueError("missing primary measurements")
            continue
        if len(src) != (4 if row["R"] else 1):
            raise ValueError("wrong number of contour arrays")
        block = src[1:] if cohort == "R" else src[0]
        if block is None or (cohort == "R" and any(v is None for v in block)):
            continue
        x = np.asarray(block, dtype=np.float64)
        if x.shape != shape:
            raise ValueError("inconsistent diameter dimensions")
        if np.isfinite(x).all():
            if (x < 0).any() or np.any(np.diff(x, axis=-1) < -1.e-9):
                raise ValueError("diameter nesting failed")
            out[i] = x
    valid = np.isfinite(out.reshape(len(out), math.prod(shape))).all(axis=1)
    if definition == "main" and not valid.all():
        raise ValueError("a main measurement is unavailable. Review S3 before analysis.")
    return out, valid


def _repeat_metrics(x):
    """R has shape (cases, repeated contours, methods)."""
    u, v, w = x[:, 0], x[:, 1], x[:, 2]
    width = np.ptp(x, axis=1)
    pair = (np.abs(u-v) + np.abs(u-w) + np.abs(v-w)) / 3.0
    np.testing.assert_allclose(pair, width * (2/3), rtol=1.e-13, atol=1.e-12)
    result = {PRIMARY: pair[:, 2] - pair[:, 1]}
    result.update({"w_" + m: pair[:, j] for j, m in enumerate(METHODS)})
    result.update({"range_" + m: width[:, j] for j, m in enumerate(METHODS)})
    result["w_mpr_minus_ax"] = pair[:, 1] - pair[:, 0]
    result["range_increment_3d_minus_mpr"] = np.ptp(x[:, :, 2] - x[:, :, 1], axis=1)
    np.testing.assert_allclose(result[PRIMARY], (width[:, 2]-width[:, 1])*2/3,
                               atol=1.e-12, rtol=1.e-12)
    return result


def _main_metrics(x):
    ax, mpr, spatial = x.T
    result = {"diameter_" + m: x[:, j] for j, m in enumerate(METHODS)}
    result.update(increment_3d_minus_mpr=spatial-mpr,
                  increment_mpr_minus_ax=mpr-ax, increment_3d_minus_ax=spatial-ax)
    np.testing.assert_allclose((spatial-mpr)+(mpr-ax), spatial-ax, atol=1.e-12, rtol=0)
    return result


def _boundary_metrics(center, main):
    result = {"center_minus_interface_" + m: center[:, j] - main[:, j]
              for j, m in enumerate(METHODS)}
    interaction = (center[:, 2]-center[:, 1]) - (main[:, 2]-main[:, 1])
    np.testing.assert_allclose(interaction, result["center_minus_interface_3d"]
                               - result["center_minus_interface_mpr"], atol=1.e-12, rtol=0)
    result["interaction_center_minus_interface_3d_minus_mpr"] = interaction
    return result


def _intervals(metrics):
    """One index block shared by all contrasts in a group. Reset PCG64 per group."""
    n = len(next(iter(metrics.values())))
    if n < 2:
        return {k: (None, None) for k in metrics}
    rng = np.random.Generator(np.random.PCG64(SEED))
    vals = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in metrics.items()}
    samples = {k: np.empty(DRAWS, dtype=np.float64) for k in vals}
    for i in range(0, DRAWS, BLOCK):
        index = rng.integers(0, n, size=(BLOCK, n))
        for k, v in vals.items():
            samples[k][i:i+BLOCK] = v[index].mean(axis=1)
    return {k: np.quantile(draws, [.025, .975], method="linear") if np.ptp(vals[k])
            else (vals[k][0], vals[k][0]) for k, draws in samples.items()}


def _describe(x, interval, is_range, is_d):
    n = len(x)
    if n == 0:
        return dict(n=0, status="not_estimable")
    flat = np.ptp(x) == 0
    mean = float(x[0]) if flat else float(np.mean(x))
    row = dict(n=n, status=("singleton" if n == 1 else "constant" if flat else "ok"),
               mean=mean, boot_lo=interval[0], boot_hi=interval[1])
    q = np.quantile(x, list(QUANTILES.values()), method="linear")
    row.update(zip(QUANTILES, q))
    if n >= 2:
        sd = 0.0 if flat else np.std(x, ddof=1)
        h = t.ppf(.975, n-1) * sd / math.sqrt(n)
        row.update(sd=sd, t_halfwidth=h, t_lo=mean-h, t_hi=mean+h)
    if is_range:
        row.update(n_gt_1mm=int((x > 1.).sum()), n_gt_2mm=int((x > 2.).sum()))
    if is_d:
        plus, minus = int((x > SIGN_TOL).sum()), int((x < -SIGN_TOL).sum())
        row.update(n_positive=plus, n_negative=minus, n_same=n-plus-minus)
        if n >= 2:
            cut = n // 20
            loo = (x.sum()-x) / (n-1)
            row.update(trim_each_n=cut, trim_mean=np.mean(np.sort(x)[cut:n-cut]),
                       loo_mean_min=np.min(loo), loo_mean_max=np.max(loo))
    return row


def _summaries(cohort, scenario, metrics, n_pool, n_selected):
    intervals = _intervals(metrics)
    result = {}
    for k, x in metrics.items():
        if x.ndim != 1 or len(x) > n_selected or not np.isfinite(x).all():
            raise ValueError("unexpected case vector")
        row = dict(cohort=cohort, scenario=scenario, metric=k, unit="mm",
                   n_base=n_pool, n_selected=n_selected, n_unmeasurable=n_selected-len(x))
        row.update(_describe(x, intervals[k], k.startswith("range_"), k == PRIMARY))
        result[k] = row
    return result


def _write(path, items):
    keys = list(dict.fromkeys(k for row in items for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(items)


def compute(rows, out):
    """Write one primary estimate, its checks, and prespecified continuous summaries."""
    rows = list(rows)
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("duplicate study key")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    secondary, contrasts = [], []
    for cohort in ("R", "E"):
        n_base = len(rows) if cohort == "E" else sum(bool(r["R"]) for r in rows)
        for scenario in SCENARIOS:
            selected = [r for r in rows if _include(r, scenario, cohort)]
            definition = scenario if scenario in ("center", "half", "largest") else "main"
            arr, ok = _measurements(selected, cohort, definition)
            x = arr[ok]
            if scenario == "round":
                x = np.floor(x + 0.5)
            metrics = _repeat_metrics(x) if cohort == "R" else _main_metrics(x)
            summaries = _summaries(cohort, scenario, metrics, n_base, len(selected))
            if cohort == "R":
                row = summaries.pop(PRIMARY)
                for method in METHODS:
                    row["mean_w_" + method] = summaries["w_" + method].get("mean")
                contrasts.append(row)
            secondary.extend(summaries.values())
            # S3 always pairs the two native, unrounded, all-component definitions.
            # Same case order and index draws as S2 whenever denominators coincide.
            if cohort == "E" and scenario not in ("center", "half", "largest", "round"):
                center, both = _measurements(selected, cohort, "center")
                effects = _boundary_metrics(center[both], arr[both])
                secondary.extend(_summaries(cohort, scenario, effects, n_base, len(selected)).values())
    _write(out / "primary.csv", contrasts[:1])
    _write(out / "primary_sensitivity.csv", contrasts[1:])
    _write(out / "continuous.csv", secondary)
