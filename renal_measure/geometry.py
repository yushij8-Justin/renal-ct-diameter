"""Automatic diameters on a padded binary mask. Input axes are IPL.

The caller checks the source orientation. Axis 0 fixes an axial slice, 1 a
coronal plane, and 2 a sagittal plane. Distances use the orthogonal voxel
metric. Native coordinates and physical coordinates retain the crop offset.
The selected endpoints are a reproducible representative if there are ties.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.ndimage import binary_erosion, label
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist

TOL = 1e-6


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _points(mask, center):
    if center:
        # Six-neighbor surface. Clipping by the native FOV has already
        # been logged by the caller, before adding a one-voxel zero rim.
        return np.argwhere((mask != 0) & ~binary_erosion(mask)).astype(np.float64)
    parts = []
    for axis in range(3):
        pts = np.argwhere(np.diff(mask, axis=axis) != 0).astype(np.float64)
        pts[:, axis] += 0.5
        parts.append(pts)
    return np.concatenate(parts)


def _vertices(x):
    """Use exact grid positions for the hull. No jitter, even on flat contours."""
    try:
        return np.sort(ConvexHull(x).vertices)
    except QhullError:
        # Collinear and coplanar degenerate objects. If the numerical
        # rank is full, keep every point for bounded-memory exhaustive search.
        z = x - x[0]
        rank = np.linalg.matrix_rank(z)
        if rank == 1:
            s = x[:, np.ptp(x, axis=0).argmax()]
            return np.sort([s.argmin(), s.argmax()])
        if rank == 2 and x.shape[1] == 3:
            for axes in ((0, 1), (0, 2), (1, 2)):
                if np.linalg.matrix_rank(z[:, axes]) == 2:
                    try:
                        return np.sort(ConvexHull(x[:, axes]).vertices)
                    except QhullError:
                        continue
        return np.arange(len(x))


def _far(ids, pts, scaled, axes):
    # ids arrive in physical endpoint order. Physical lexicographic ranks
    # resolve ties within and across planes of the same fixed axis.
    if len(ids) > 18:
        ids = ids[_vertices(pts[ids][:, axes])]
    vec = scaled[ids]
    best = (-1., 0, 0)
    block = max(1, min(512, 2**20 // len(ids)))
    for start in range(0, len(ids), block):
        sq = cdist(vec[start:start + block], vec, "sqeuclidean")
        u, v = divmod(int(sq.argmax()), len(ids))
        best = max(best, (float(sq[u, v]), -int(ids[u + start]), -int(ids[v])))
    return best


def _measure_surface(mask, labels, low, affine, step, center=False, largest_id=None,
                     add_half=False):
    pts = _points(mask, center)
    world = (pts + low) @ affine[:3, :3].T + affine[:3, 3]
    order = np.lexsort((world[:, 2], world[:, 1], world[:, 0]))
    pts, world = pts[order], world[order]
    scaled = pts * step
    native, extended = [], []
    for axis in range(3):
        free = [j for j in range(3) if j != axis]
        ix = pts[:, axis].argsort(kind="stable")
        coord = pts[ix, axis]
        cuts = np.r_[0, np.flatnonzero(np.diff(coord)) + 1, len(ix)]
        orig = extra = (-1., 0, 0)
        for a, b in zip(cuts[:-1], cuts[1:]):
            if coord[a].is_integer():
                orig = max(orig, _far(ix[a:b], pts, scaled, free))
            elif add_half:
                extra = max(extra, _far(ix[a:b], pts, scaled, free))
        _check(orig[0] >= 0, "empty native plane set")
        native.append(orig)
        extended.append(max(orig, extra))
    spatial = _far(np.arange(len(pts)), pts, scaled, [0, 1, 2])

    def describe(planes):
        # First maximizing axis in axial/coronal/sagittal order.
        mpr = max(range(3), key=lambda i: planes[i][0])
        diam, details = [], []
        for axis, (sq, i, j) in [(0, planes[0]), (mpr, planes[mpr]), (None, spatial)]:
            ends = [-i, -j]
            xyz, phys = pts[ends], world[ends]
            if axis is not None:
                _check(xyz[0, axis] == xyz[1, axis], "plane mismatch")
            length = math.sqrt(sq)
            _check(abs(float(np.linalg.norm(phys[1] - phys[0])) - length) <= TOL,
                   "endpoint length inconsistent with affine")
            cl = []
            for point in xyz:
                if center:
                    comp = int(labels[tuple(point.astype(int))])
                else:
                    a = int(labels[tuple(np.floor(point).astype(int))])
                    b = int(labels[tuple(np.ceil(point).astype(int))])
                    if largest_id is not None:
                        a, b = (v if v == largest_id else 0 for v in (a, b))
                    _check((a == 0) != (b == 0), "endpoint off interface")
                    comp = max(a, b)
                _check(comp > 0, "endpoint without component")
                cl.append(comp)
            diam.append(length)
            details.append(dict(axis=axis, grid=(xyz + low).tolist(),
                                physical_mm=phys.tolist(), component_ids=cl,
                                across=cl[0] != cl[1]))
        _check(0 <= diam[0] <= diam[1] <= diam[2], "non-nested measurements")
        return diam, details

    return describe(native), describe(extended) if add_half else None


def measure(mask, low, affine, spacing):
    """Return AX/MPR/3D for the four geometric definitions."""
    mask = np.asarray(mask)
    low = np.asarray(low, dtype=np.float64)
    aff = np.asarray(affine, dtype=np.float64)
    sp = np.asarray(spacing, dtype=np.float64)
    _check(mask.ndim == 3 and min(mask.shape) >= 3 and mask.max() == 1 and
           np.isin(mask, [0, 1]).all(), "expect nonempty binary volume")
    _check(not any(mask.take([0, -1], axis=i).any() for i in range(3)), "zero rim missing")
    _check(low.shape == (3,) and np.isfinite(low).all() and np.all(low == np.floor(low)),
           "invalid crop offset")
    _check(sp.shape == (3,) and np.isfinite(sp).all() and np.all(sp > 0), "invalid spacing")
    _check(aff.shape == (4, 4) and np.isfinite(aff).all() and
           np.allclose(aff[:3, :3].T @ aff[:3, :3], np.diag(sp ** 2), rtol=0, atol=1e-4),
           "nonorthogonal or incompatible affine")
    labels, n = label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    counts = np.bincount(labels.ravel())[1:]
    out = dict(components=int(n), extra_voxels=int(counts.sum() - counts.max()),
               endpoints={})
    args = labels, low, aff, sp
    main, half = _measure_surface(mask, *args, add_half=True)
    center, _ = _measure_surface(mask, *args, center=True)
    largest = main
    if n > 1:
        candidates = np.flatnonzero(counts == counts.max()) + 1
        idx = int(candidates[0])
        if len(candidates) > 1:
            # C-order is lexicographic order of original voxel indices.
            flat = labels.ravel()
            idx = int(flat[np.argmax(np.isin(flat, candidates))])
        largest, _ = _measure_surface(labels == idx, *args, largest_id=idx)
    for name, pair in zip(("main", "center", "half", "largest"), (main, center, half, largest)):
        out[name], out["endpoints"][name] = pair
    delta = np.asarray(out["main"]) - out["center"]
    bound = np.array([max(sp[1:]), max(sp), max(sp)])
    _check(np.all(delta >= -TOL) and np.all(delta <= bound + TOL), "boundary shift bound")
    return out
