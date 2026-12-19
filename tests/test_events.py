"""Standalone synthetic unit tests for the aggregate event/clinical tables."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import binomtest

from renal_measure import events


def synthetic(key, path, main, repeats, center=None):
    a = [main] + repeats
    return dict(key=key, R=bool(repeats), old=bool(repeats), report=40.0,
                path=path, malignant=True, stage="1a", suspect=path > 40,
                spacing=3, strictE=True, strictR=True, multiold=False,
                extreme=False, main=a, half=a, largest=a,
                center=center if center is not None else a)


def read(out, table, **conditions):
    with (out / f"events_{table}.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if all(r[k] == v for k, v in conditions.items())]
    if len(rows) != 1:
        raise ValueError("nonunique result")
    return rows[0]


class Checks(unittest.TestCase):
    def test_intervals(self):
        for n in (1, 6, 41):
            for k in (0, 1, n // 2, n):
                values = events._rate(k, n)
                for name, method in (("wilson95", "wilson"), ("exact95", "exact")):
                    ci = binomtest(k, n).proportion_ci(method=method)
                    self.assertAlmostEqual(values[name + "_low"], ci.low)
                    self.assertAlmostEqual(values[name + "_high"], ci.high)
        self.assertIsNone(events._rate(0, 0)["rate"])
        x = np.array([0, 0, 0, 1, 1], bool)
        y = np.array([1, 1, 0, 0, 1], bool)
        pair = events._paired(x, y)
        self.assertEqual(pair["delta_pp"], 20.0)
        left = binomtest(2, 5).proportion_ci(0.975)
        right = binomtest(1, 5).proportion_ci(0.975)
        self.assertAlmostEqual(pair["low95_pp"], 100 * (left.low - right.high))
        self.assertAlmostEqual(pair["high95_pp"], 100 * (left.high - right.low))

    def test_direction_support_and_specimen(self):
        low, cross, high = [36, 40, 40], [39, 40, 40.1], [41, 42, 43]
        rows = [
            synthetic(0, 42.0, cross, [low, low, cross], [low] * 4),
            synthetic(1, 40.0, low, [cross, high, high], [low, cross, high, high]),
            synthetic(2, 38.0, high, [high] * 3, [low] * 4),
            synthetic(3, 40.0, cross, [cross] * 3),
            synthetic(4, 30.0, low, []),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            events.compute(rows, out)
            u = read(out, "paired", scenario="main", event="unstable")
            self.assertEqual([int(u[k]) for k in ("n00", "n01_plus", "n10_minus", "n11")],
                             [2, 1, 1, 0])
            v = read(out, "rates", scenario="main", event="all_given_any")
            self.assertEqual((v["count"], v["n"]), ("1", "3"))
            w = read(out, "rates", scenario="main", event="stable_opposite", method="3D")
            self.assertEqual((w["count"], w["n"]), ("1", "4"))
            t = read(out, "paired", scenario="main", event="MPR_to_3D_upshift")
            self.assertEqual((t["n01_plus"], t["n10_minus"], t["n11"]), ("0", "1", "1"))
            c = read(out, "rates", scenario="main", event="gain_given_shift", method="MPR_to_3D")
            self.assertEqual((c["count"], c["n"]), ("1", "2"))
            r = read(out, "rates", scenario="round", event="all_given_any")
            self.assertEqual((r["rate"], r["n"]), ("NA", "0"))
            p = read(out, "specimen", scenario="main", method="3D")
            self.assertEqual((p["count"], p["n"]), ("3", "5"))
            self.assertAlmostEqual(float(p["cohen_kappa"]), (3 * 5 - 11) / (25 - 11))
            p = read(out, "specimen", scenario="no_path38_42", method="report")
            self.assertEqual((p["n"], p["cohen_kappa"]), ("1", "NA"))
            e = read(out, "abs_change", scenario="main")
            self.assertAlmostEqual(float(e["mean_abs_error_3D_minus_MPR_mm"]), 0.2)
            self.assertEqual(read(out, "abs_change", scenario="new")["boot95_low_mm"], "NA")
            self.assertEqual(read(out, "abs_change", scenario="spacing_gt3")["n"], "0")

    def test_missing_alternative_and_empty_groups(self):
        a = [38, 39, 40]
        b = [39, 40, 41]
        row = synthetic(0, 42, b, [a, b, a], [a, a, None, a])
        row["spacing"] = None
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            events.compute([row], out)
            u = read(out, "paired", scenario="main", event="unstable")
            self.assertEqual(u["n"], "1")
            u = read(out, "paired", scenario="center", event="unstable")
            self.assertEqual((u["n"], u["unavailable"]), ("0", "1"))
            u = read(out, "paired", scenario="main", event="MPR_to_3D_upshift")
            self.assertEqual((u["n"], u["n10_minus"]), ("1", "1"))
            events.compute([], out)
            u = read(out, "paired", scenario="main", event="unstable")
            self.assertEqual((u["n"], u["delta_pp"]), ("0", "NA"))

    def test_invalid_inputs(self):
        a = [40, 40, 40]
        row = synthetic(0, 5, a, [])
        with self.assertRaises(ValueError):
            events.compute([row, row], None)
        invalid = np.nextafter(40., np.inf)
        with self.assertRaises(ValueError):
            events.compute([dict(row, main=[[35, invalid, 40]])], None)
        with self.assertRaises(ValueError):
            events.compute([dict(row, main=[[35, np.nan, 42]])], None)


if __name__ == "__main__":
    unittest.main()
