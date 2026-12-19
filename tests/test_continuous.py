"""Synthetic-only checks. No external data required."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from renal_measure import continuous as c


def synthetic():
    repeats = [[[30,31,31], [30,31,32], [31,32,35]],
               [[28,30,34], [30,31,34], [31,33,34]],
               [[30,31,31.5]]*3, []]
    rows = []
    for j, triple in enumerate(repeats):
        main = np.array([[31.5, 32.1, 34.5], *triple])
        rows.append(dict(key=j, R=bool(triple), old=bool(triple),
                         strictE=(j != 1), strictR=(j == 0),
                         multiold=(j == 1), extreme=(j == 0),
                         report=[30, 50, 29.9, 50.1][j], spacing=[2.5, 3., 3.1, 5.][j],
                         main=main.tolist(), largest=main.tolist(), half=main.tolist(),
                         center=(main-[1, 1., .5]).tolist()))
    return rows


def simulate(rows):
    with tempfile.TemporaryDirectory() as tmp:
        c.compute(rows, tmp)
        result = {}
        for p in Path(tmp).glob('*.csv'):
            with p.open() as f:
                result[p.stem] = list(csv.DictReader(f))
            assert 'key' not in result[p.stem][0]
        return result


class TestContinuous(unittest.TestCase):
    def test_measures_and_strata(self):
        out = simulate(synthetic())
        main, = out["primary"]
        self.assertEqual((main["n"], main["n_positive"], main["n_negative"], main["n_same"]),
                         ("3", "1", "1", "1"))
        self.assertAlmostEqual(float(main["mean"]), 0.)
        self.assertAlmostEqual(float(main["mean_w_mpr"]), 8/9)
        self.assertAlmostEqual(float(main["sd"]), 2.)
        self.assertAlmostEqual(float(main["loo_mean_min"]), -1.)
        self.assertAlmostEqual(float(main["loo_mean_max"]), 1.)
        sensitivity = {r["scenario"]: r for r in out["primary_sensitivity"]}
        self.assertEqual(sensitivity["new"]["status"], "not_estimable")
        self.assertEqual(sensitivity["strict"]["boot_lo"], "")
        self.assertAlmostEqual(float(sensitivity["strict"]["mean"]), 2.)
        self.assertEqual(sensitivity["report30_50"]["n"], '2')
        self.assertEqual(sensitivity["spacing_le3"]["n"], '2')
        self.assertEqual(sensitivity["spacing_gt3"]["n"], '1')
        self.assertAlmostEqual(float(sensitivity["no_multiold"]["mean"]), 1.)
        self.assertAlmostEqual(float(sensitivity["no_extreme"]["mean"]), -1.)
        rows = {(r["scenario"], r["metric"]): r for r in out["continuous"]}
        self.assertEqual(rows["main", "range_increment_3d_minus_mpr"]["n_gt_2mm"], "2")
        self.assertEqual(rows["main", "range_ax"]["n_gt_2mm"], "1")
        self.assertAlmostEqual(float(rows["round", "diameter_ax"]["mean"]), 32.)
        self.assertAlmostEqual(float(rows["round", "increment_3d_minus_mpr"]["mean"]), 3.)
        k = "interaction_center_minus_interface_3d_minus_mpr"
        self.assertAlmostEqual(float(rows["main", k]["mean"]), .5)
        self.assertEqual(rows["main", k]["status"], "constant")
        self.assertEqual(rows["new", "increment_mpr_minus_ax"]["n"], "1")

    def test_resampling_and_signs(self):
        d = np.arange(1., 42.) ** 1.5
        d[-1] = 5e-10
        d[0] = -2
        idx = np.random.default_rng(20261218).integers(0, len(d), size=(30_000, len(d)))
        expected = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        intervals = c._intervals({"x":d, "y":-d})
        np.testing.assert_allclose(intervals["x"], expected, rtol=0., atol=1e-12)
        np.testing.assert_allclose(intervals["y"], -expected[::-1], rtol=0., atol=1e-12)
        summary = c._describe(d, intervals["x"], False, True)
        self.assertEqual(summary["n_same"], 1)
        self.assertEqual(summary["trim_each_n"], 2)
        self.assertAlmostEqual(summary["trim_mean"], np.mean(sorted(d)[2:-2]))
        drop = [np.delete(d, i).mean() for i in range(len(d))]
        self.assertAlmostEqual(summary["loo_mean_min"], min(drop))
        self.assertAlmostEqual(summary["loo_mean_max"], max(drop))

    def test_missing_alternative_and_invalid_records(self):
        rows = synthetic()
        rows[0]["center"] = None
        out = simulate(rows)
        self.assertEqual(out["primary"][0]["n"], "3")
        alt = out["primary_sensitivity"][0]
        self.assertEqual((alt["n"], alt["n_unmeasurable"]), ("2", "1"))
        with self.assertRaises(ValueError):
            simulate(rows + rows)
        rows[0]["main"] = None
        with self.assertRaises(ValueError):
            simulate(rows)


if __name__ == "__main__":
    unittest.main()
