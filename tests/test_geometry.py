"""Phantom-only preflight. Compare to exhaustive pair enumeration."""
import json
import unittest
import numpy as np
from scipy.spatial.distance import cdist
from scipy.ndimage import label
from renal_measure import geometry


def affine(spacing):
    # NIfTI RAS physical axes for IPL voxel order, including a translation.
    i, p, l = spacing
    return np.array([[0, 0, -l, 19], [0, -p, 0, -4], [-i, 0, 0, 5], [0, 0, 0, 1.]])


def exhaustive(x, low, a, center=False, half=False):
    """Construct the surface from foreground vertices and enumerate all pairs."""
    points = set()
    for v in np.argwhere(x):
        for d in np.r_[np.eye(3, dtype=int), -np.eye(3, dtype=int)]:
            if not x[tuple(v + d)]:
                points.add(tuple(v if center else v + d / 2))
    world = {tuple((a @ np.r_[v + low, 1])[:3]): v for v in points}
    xyz = np.array(sorted(world))
    ijk = np.array([world[tuple(w)] for w in xyz])
    distances = cdist(xyz, xyz)

    def pair(mat):
        r, s = np.unravel_index(mat.argmax(), mat.shape)
        return float(mat[r, s]), (ijk[[r, s]] + low).tolist()
    planes = []
    for axis in range(3):
        ok = ijk[:, axis, None] == ijk[None, :, axis]
        if not half:
            ok &= ijk[:, axis, None] % 1 == 0
        planes.append(pair(np.where(ok, distances, -1)))
    return [planes[0], max(planes, key=lambda z: z[0]), pair(distances)]


def preflight():
    rng = np.random.default_rng(504091)
    count = 0

    def test(x, step):
        nonlocal count
        m = np.pad(x.astype(np.uint8), 1)
        step = np.array(step, dtype=float)
        a = affine(step)
        low = np.array([-1, -1, 4])
        result = geometry.measure(m, low, a, step)
        json.dumps(result, allow_nan=False)
        components, k = label(m, np.ones((3, 3, 3)))
        assert k == result["components"]
        largest = min(range(1, k + 1), key=lambda t: (
            -np.count_nonzero(components == t), tuple(np.argwhere(components == t)[0])))
        for version in ("main", "center", "half", "largest"):
            subset = components == largest if version == "largest" else m
            ref = exhaustive(subset, low, a, version == "center", version == "half")
            for j, (distance, grid) in enumerate(ref):
                assert abs(distance - result[version][j]) <= 1e-9
                info = result["endpoints"][version][j]
                assert grid == info["grid"], (version, j, grid, info)
                assert abs(distance - np.linalg.norm(np.diff(info["physical_mm"], axis=0))) <= 1e-9
                assert info["across"] == (len(set(info["component_ids"])) > 1)
        count += 1
        return result

    point = test(np.ones((1, 1, 1)), [4., 1., 0.5])
    assert point["main"] == [1., 4., 4.] and point["center"] == [0., 0., 0.]
    assert min(np.array(point["endpoints"]["main"][2]["grid"])[:, 0]) == -0.5
    brick = test(np.ones((3, 4, 5)), [1, 1, 1])
    assert np.allclose(brick["main"], np.sqrt([34., 34., 38.]))
    rod = test(np.ones((1, 1, 40)), [1, 1, 1])
    assert rod["main"] == [40.] * 3 and rod["center"] == [39.] * 3
    dashed = np.zeros((4, 4, 8))
    dashed[0, 0, :2] = 1
    dashed[-2:, -1, -1] = 1
    multi = test(dashed, [5., 1., 0.5])
    assert multi["components"] == 2 and multi["endpoints"]["main"][2]["across"]
    assert multi["largest"][2] == np.sqrt(25.25) and multi["extra_voxels"] == 2
    for shape in [(1, 7, 6), (3, 6, 5), (4, 5, 8), (1, 1, 51)]:
        for _ in range(6):
            x = rng.uniform(size=shape) < 0.45
            test(x, rng.integers(1, 14, 3) / 4)
    try:
        geometry.measure(np.ones((3, 3, 3)), [0, 0, 0], affine([1, 1, 1]), [1, 1, 1])
    except ValueError as exc:
        assert "rim" in str(exc)
    else:
        raise AssertionError("unpadded input accepted")
    return {"synthetic_masks": count, "exhaustive_diameters_and_endpoint_pairs": count * 12,
            "invalid_padding_rejected": True}


class GeometryTests(unittest.TestCase):
    def test_exhaustive(self):
        if not __debug__:
            raise RuntimeError("Enable assertions when running tests")
        report = preflight()
        self.assertEqual(report["synthetic_masks"], 28)
        self.assertEqual(report["exhaustive_diameters_and_endpoint_pairs"], 336)


if __name__ == "__main__":
    unittest.main()
