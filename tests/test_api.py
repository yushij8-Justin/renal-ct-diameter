"""Self-contained adapter checks using procedural binary objects only."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from renal_measure import aggregate, measure_binary, prepare_case, primary
from synthetic_demo import examples, shape


class AdapterTests(unittest.TestCase):
    def test_measurement_grid_and_bounds(self):
        x = np.zeros((5, 7, 9), dtype=bool)
        x[2, 2, 4] = True
        sp = (3, 2, 1)
        a = np.array([[0, 0, -1, 31], [0, -2, 0, -4], [-3, 0, 0, 5], [0, 0, 0, 1]])
        m = measure_binary(x, sp, a)
        self.assertEqual(m["main"], [2., 3., 3.])
        self.assertFalse(m["edge"])
        for endpoint in m["endpoints"]["main"]:
            grid = np.asarray(endpoint["grid"])
            np.testing.assert_allclose(grid @ a[:3, :3].T + a[:3, 3],
                                       endpoint["physical_mm"])
        x[0, 0, 0] = True
        self.assertTrue(measure_binary(x, sp)["edge"])
        for invalid in (np.zeros_like(x), x.astype(int)*2, x[0], np.full(x.shape, np.nan)):
            with self.assertRaises(ValueError):
                measure_binary(invalid, sp)
        for spacing, matrix in (([1, 0, 1], None), (sp, np.eye(4)), ([1, 1, 1], a)):
            with self.assertRaises(ValueError):
                measure_binary(x, spacing, matrix)

    def test_repeated_masks(self):
        ref, src = shape(1)
        options = dict(spacing_mm=[1.5, 1., 1.], report_mm=27, specimen_mm=29,
                       prior_release=True, multiple_legacy_objects=False,
                       extreme_ct=False, malignant=None, stage=None)
        for wrong in (src[:2], [src[0]]*3, [ref, ref, ref[:-1]]):
            with self.assertRaises(ValueError):
                prepare_case(ref, wrong, **options)
        for field, value in (("report_mm", 0), ("specimen_mm", float("nan")),
                             ("extreme_ct", "false"), ("stage", "1A")):
            with self.assertRaises(ValueError):
                prepare_case(ref, src, **{**options, field: value})

    def test_direct_vs_full(self):
        cases, x = examples()
        row = primary(x)
        dist = x[:, :, 2] - x[:, :, 1]
        self.assertTrue((dist >= 0).all())
        expected = np.ptp(x[:, :, 2], axis=1) - np.ptp(x[:, :, 1], axis=1)
        self.assertAlmostEqual(row["mean"], (expected*2/3).mean())
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "test"
            aggregate(cases, target)
            self.assertEqual(len(list(target.glob("*.csv"))), 7)
            for f in target.glob("*.csv"):
                with f.open() as file:
                    fields = csv.DictReader(file).fieldnames
                    self.assertFalse({"key", "path", "report", "stage"} & set(fields))
            with (target / "primary.csv").open() as file:
                actual, = csv.DictReader(file)
            for key in ("mean", "boot_lo", "boot_hi", "mean_w_3d", "mean_w_mpr"):
                self.assertAlmostEqual(float(actual[key]), row[key])
            with self.assertRaises(FileExistsError):
                aggregate(cases, target)
        with self.assertRaises(ValueError):
            primary(x[:, :2])
        with self.assertRaises(ValueError):
            primary(x[:, :, ::-1])

    def test_cli(self):
        with TemporaryDirectory() as tmp:
            def invoke(cmd, data, *args):
                path = Path(tmp) / "generated.npy"
                np.save(path, data, allow_pickle=False)
                output = subprocess.check_output(
                    [sys.executable, "-B", "-m", "renal_measure", cmd, str(path), *args])
                return json.loads(output)

            ref, _ = shape(0)
            m = invoke("measure", ref, "--spacing", "2", "1", "1")
            self.assertEqual(m["main"], measure_binary(ref, [2, 1, 1])["main"])
            a = np.arange(27.).reshape((3, 3, 3)) + 1
            r = invoke("primary", a)
            self.assertEqual(r["mean"], 0.)
            self.assertEqual(r["n"], 3)


if __name__ == "__main__":
    unittest.main()
