# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Edge-case snapshot for the binary family: empty and zero-attribute inputs.

The main golden snapshot uses well-formed data, so it never reaches the
n_attributes == 0 guards that some binary metrics carry and others do not.
Those guards are exactly what a shared base class risks flattening, so pin them
(value *and* warning) before any such refactor.

Usage:  python golden_edge.py save | check
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

from distmeasures.registry import DISTANCE_REGISTRY

SNAP = Path(__file__).with_name("snapshots") / "golden_edge.pkl"

BINARY = ["jaccard", "dice", "simple_matching", "russell_rao", "yule_q", "yule_w",
          "hamann", "ochiai_i", "ochiai_ii", "baroni_urbani_i", "baroni_urbani_ii",
          "sokal_sneath_i", "sokal_sneath_ii", "sokal_sneath_iii", "mountford",
          "cole", "roger_tanimoto", "goodman_kruskal", "hamming"]

ZERO_ATTR_1D = np.empty(0, dtype=int)
ZERO_ATTR_2D = np.empty((3, 0), dtype=int)
ONE_ROW = np.array([[1, 0, 1, 1]])
CONSTANT = np.array([[1, 1, 1], [1, 1, 1]])
ALL_ZERO = np.array([[0, 0, 0], [0, 0, 0]])
OPPOSITE = np.array([[1, 1, 0], [0, 0, 1]])

# A pairwise call takes its single-row shortcut only for 1-D input, so ONE_ROW
# above - which is 2-D - goes down the ordinary path and never reaches it. The
# shortcut must agree with the value the same metric puts on its own diagonal
# one row further down, and these three vectors are where a hardcoded constant
# would not.
ONE_VEC = np.array([1, 0, 1, 1])
ONE_VEC_CONSTANT = np.array([1, 1, 1, 1])
ONE_VEC_ALL_ZERO = np.array([0, 0, 0, 0])

CASES = {
    "zeroattr_p2p":    (ZERO_ATTR_1D, ZERO_ATTR_1D),
    "zeroattr_p2a":    (ZERO_ATTR_1D, ZERO_ATTR_2D),
    "zeroattr_a2a":    (ZERO_ATTR_2D, ZERO_ATTR_2D),
    "zeroattr_pair":   (ZERO_ATTR_2D, None),
    "onerow_pair":     (ONE_ROW, None),
    "onevec_pair":     (ONE_VEC, None),
    "onevec_const_pair": (ONE_VEC_CONSTANT, None),
    "onevec_zero_pair": (ONE_VEC_ALL_ZERO, None),
    "constant_pair":   (CONSTANT, None),
    "allzero_pair":    (ALL_ZERO, None),
    "opposite_pair":   (OPPOSITE, None),
    "constant_a2a":    (CONSTANT, CONSTANT),
    "allzero_a2a":     (ALL_ZERO, ALL_ZERO),
    "opposite_a2a":    (OPPOSITE, OPPOSITE[::-1]),
}


def _load(name):
    import importlib
    module_path, class_name = DISTANCE_REGISTRY[name]
    return getattr(importlib.import_module(module_path), class_name)


def _freeze(v):
    """Render to strings: these cases are full of NaN, which never equals itself.

    Rounded to 12 significant figures first, so a different BLAS or numpy build
    cannot change the stored text. These are degenerate-input results - 0, 1,
    NaN, inf - not long computations, so nothing meaningful is lost.
    """
    arr = np.asarray(v, dtype=float)
    return ("array", arr.shape,
            tuple(f"{z:.12g}" for z in arr.ravel().tolist()))


def capture():
    out = {}
    for name in BINARY:
        cls = _load(name)
        for case, (x, y) in CASES.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    r = cls().compute(x) if y is None else cls().compute(x, y)
                    value = _freeze(r)
                except Exception as e:
                    value = f"{type(e).__name__}: {e}"
            msgs = tuple(sorted(str(w.message) for w in caught))
            out[(name, case)] = (value, msgs)
    return out


if __name__ == "__main__":
    cur = capture()
    if sys.argv[1] == "save":
        pickle.dump(cur, open(SNAP, "wb"))
        warned = sum(1 for v, m in cur.values() if m)
        print(f"saved {len(cur)} edge cases over {len(BINARY)} binary metrics "
              f"({warned} emit warnings)")
    else:
        old = pickle.load(open(SNAP, "rb"))
        diffs = [(k, old.get(k), cur.get(k)) for k in sorted(set(old) | set(cur), key=str)
                 if old.get(k) != cur.get(k)]
        print(f"compared {len(cur)} edge cases")
        if not diffs:
            print("bit-for-bit identical to the snapshot")
        else:
            print(f"\n{len(diffs)} DIFFERENCES:")
            for k, o, n in diffs[:25]:
                print(f"   {k}")
                print(f"      was: {str(o)[:150]}")
                print(f"      now: {str(n)[:150]}")
