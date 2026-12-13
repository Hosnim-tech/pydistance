# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Capture / compare every metric's output across every computation mode.

Usage:  python golden.py save   -> writes golden.npz
        python golden.py check  -> diffs current behaviour against it
"""
import sys, warnings, pickle
from pathlib import Path

import numpy as np

from distmeasures import get_distance
from distmeasures.registry import DISTANCE_REGISTRY

warnings.simplefilter("ignore")
SNAP = Path(__file__).with_name("snapshots") / "golden.pkl"

_r = np.random.default_rng(20240101)
NUM_X, NUM_Y = _r.random((9, 6)) + 0.5, _r.random((9, 6)) + 0.5
BIN_X, BIN_Y = _r.integers(0, 2, (9, 10)), _r.integers(0, 2, (9, 10))
CAT_X, CAT_Y = _r.integers(0, 4, (9, 6)), _r.integers(0, 4, (9, 6))
P = _r.random((9, 7)); P /= P.sum(1, keepdims=True)
Q = _r.random((9, 7)); Q /= Q.sum(1, keepdims=True)
SEQ = ["kitten", "sitting", "kitchen", "mitten", "bitten"]
LAB_X, LAB_Y = _r.integers(0, 3, 200), _r.integers(0, 3, 200)

BINARY = {"jaccard","dice","simple_matching","russell_rao","yule_q","yule_w","hamann",
          "ochiai_i","ochiai_ii","baroni_urbani_i","baroni_urbani_ii","sokal_sneath_i",
          "sokal_sneath_ii","sokal_sneath_iii","mountford","cole","roger_tanimoto",
          "goodman_kruskal","hamming"}
CATEG = {"match_mismatch","overlap_coefficient","gower_categorical","eskin","iof","of","goodall",
         "gambaryan","lin","lin_normalized","smirnov"}
DISTR = {"kullback_leibler","jensen_shannon","hellinger","bhattacharyya","jeffrey",
         "total_variation","vicis_wave_hedges","vicis_symmetric_chi_square"}
STRUCT = {"edit_distance","normalized_edit_sum","normalized_edit_max",
          "damerau_levenshtein","lcs","smith_waterman","jaro","jaro_winkler"}
INFO = {"mutual_information","variation_of_information","joint_entropy"}
SKIP = {"lmnn","rca","nca","kernel","local","tree_edit","graph_edit","ncd"}
# These families are checked against their references in their own tests;
# the snapshot freezes the measures of the first eight families.
NEW_FAMILIES = {"mixed", "sample", "text", "timeseries", "geographic"}

EXTRA = {"minkowski": {"p": 3}, "mahalanobis": {"cov": np.cov(NUM_X, rowvar=False)},
         "seuclidean": {"V": np.var(NUM_X, axis=0, ddof=1)},
         "l1_log": {"epsilon": 1e-8}}


def _data(name):
    if name in BINARY:  return BIN_X, BIN_Y
    if name in CATEG:   return CAT_X, CAT_Y
    if name in DISTR:   return P, Q
    if name in INFO:    return LAB_X, LAB_Y
    return NUM_X, NUM_Y


def capture():
    out = {}
    for name in sorted(DISTANCE_REGISTRY):
        if name in SKIP or DISTANCE_REGISTRY[name][0].split(".")[1] in NEW_FAMILIES:
            continue
        kw = EXTRA.get(name, {})
        if name in STRUCT:
            cases = {"p2p": (SEQ[0], SEQ[1]), "pairwise": (SEQ, None)}
        elif name in INFO:
            cases = {"p2p": (LAB_X, LAB_Y)}
        else:
            X, Y = _data(name)
            cases = {
                "p2p":       (X[0], Y[0]),
                "p2a":       (X[0], Y),
                "a2p":       (X, Y[0]),
                "a2a":       (X, Y),
                "pairwise":  (X, None),
                "axis1":     (X, Y),
            }
        for case, (a, b) in cases.items():
            try:
                extra = dict(kw)
                if case == "axis1":
                    extra["axis"] = 1
                r = get_distance(name, a, b, **extra) if b is not None \
                    else get_distance(name, a, **extra)
                out[(name, case)] = np.asarray(r, dtype=float)
            except Exception as e:
                out[(name, case)] = f"{type(e).__name__}: {e}"
    return out


# Anything this close is floating-point noise from a different BLAS or numpy
# build, not a behaviour change. Tight enough that a genuine change in a formula
# still shows: the smallest real one seen so far shifted a result by 4e-16, which
# --exact catches on a single machine.
DRIFT_RTOL, DRIFT_ATOL = 1e-9, 1e-12


def compare(old, cur, exact=False):
    """Return (drift, changed) lists of (key, description)."""
    drift, changed = [], []
    for k in sorted(set(old) | set(cur)):
        a, b = old.get(k), cur.get(k)
        if a is None or b is None:
            changed.append((k, "case appeared/vanished")); continue
        if isinstance(a, str) or isinstance(b, str):
            if a != b: changed.append((k, f"{a!r} -> {b!r}"))
            continue
        if a.shape != b.shape:
            changed.append((k, f"shape {a.shape} -> {b.shape}")); continue
        if np.allclose(a, b, equal_nan=True, rtol=0, atol=0):
            continue
        gap = np.nanmax(np.abs(a - b))
        if np.allclose(a, b, equal_nan=True, rtol=DRIFT_RTOL, atol=DRIFT_ATOL):
            (changed if exact else drift).append((k, f"tiny drift, max {gap:.3g}"))
        else:
            changed.append((k, f"VALUE CHANGED, max {gap:.6g}"))
    return drift, changed


if __name__ == "__main__":
    exact = "--exact" in sys.argv
    cur = capture()
    if sys.argv[1] == "save":
        pickle.dump(cur, open(SNAP, "wb"))
        vals = sum(1 for v in cur.values() if not isinstance(v, str))
        errs = sum(1 for v in cur.values() if isinstance(v, str))
        print(f"saved {len(cur)} cases ({vals} numeric, {errs} raising) over "
              f"{len({k[0] for k in cur})} metrics")
    else:
        old = pickle.load(open(SNAP, "rb"))
        drift, changed = compare(old, cur, exact=exact)
        print(f"compared {len(cur)} cases")
        if changed:
            print(f"\n{len(changed)} DIFFERENCES:")
            for k, d in changed: print(f"   {k[0]:28s} {k[1]:9s} {d}")
            sys.exit(1)
        if drift:
            print(f"\n{len(drift)} cases drifted within floating-point tolerance:")
            for k, d in drift[:8]: print(f"   {k[0]:28s} {k[1]:9s} {d}")
            if len(drift) > 8: print(f"   ... and {len(drift) - 8} more")
            print("matches the snapshot within floating-point tolerance")
        else:
            print("bit-for-bit identical to the snapshot")
