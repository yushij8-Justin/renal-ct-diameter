"""Local measurement or paired analysis from user-supplied numeric NumPy arrays."""
import argparse
import json
import numpy as np

from . import measure_binary, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    mask = sub.add_parser("measure", help="measure an IPL-ordered binary volume")
    mask.add_argument("input", help="3D numeric .npy")
    mask.add_argument("--spacing", nargs=3, required=True, type=float,
                      metavar=("I_MM", "P_MM", "L_MM"))
    pairs = sub.add_parser("primary", help="summarize a complete paired array in mm")
    pairs.add_argument("input", help="(n, 3, 3) numeric .npy")
    args = parser.parse_args()
    a = np.load(args.input, allow_pickle=False)
    if not isinstance(a, np.ndarray) or a.dtype.kind not in "uibf":
        raise ValueError("supply one numeric NumPy array")
    if args.mode == "measure":
        result = measure_binary(a, args.spacing)
        summary = {k: result[k] for k in ("main", "center", "half", "largest")}
    else:
        summary = primary(a)
    print(json.dumps(summary, allow_nan=False, indent=2, default=lambda x: x.item()))


if __name__ == "__main__":
    main()
