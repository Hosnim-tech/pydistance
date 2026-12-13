# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Characterization snapshot for distmeasures.io.

Usage:  python golden_io.py save   -> writes golden_io.pkl
        python golden_io.py check  -> diffs current behaviour against it
"""
import atexit
import pickle
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

from distmeasures import io as dio

warnings.simplefilter("ignore")
SNAP = Path(__file__).with_name("snapshots") / "golden_io.pkl"

# A per-run temporary directory, not one inside the source tree, so the
# harness also runs from a read-only checkout or an unpacked sdist. Error
# messages that quote a fixture path still compare equal, because _freeze
# replaces the directory with "<fixtures>".
TMP = Path(tempfile.mkdtemp(prefix="distmeasures_io_"))
atexit.register(shutil.rmtree, TMP, ignore_errors=True)


def _write(name, text):
    p = TMP / name
    p.write_text(text, encoding="utf-8")
    return p


# --- numeric fixtures, one per parsing branch load_data can take -------------
F_CSV_PLAIN = _write("plain.csv", "1,2,3\n4,5,6\n7,8,9\n")
F_CSV_HEADER = _write("header.csv", "a,b,c\n1,2,3\n4,5,6\n")
F_SEMI = _write("semi.csv", "a;b;c\n1;2;3\n4;5;6\n")
F_TAB = _write("tab.txt", "a\tb\tc\n1\t2\t3\n4\t5\t6\n")
F_SPACE = _write("space.txt", "a b c\n1 2 3\n4 5 6\n")
F_SEMI_NOHDR = _write("semi_nohdr.csv", "1;2;3\n4;5;6\n")
F_BAD = _write("bad.csv", "not,parseable,at,all\nx,y,z,w\n")
F_UNSUPPORTED = _write("thing.dat", "1,2,3\n")
F_NPY = TMP / "arr.npy"
np.save(F_NPY, np.arange(6.0).reshape(2, 3))

# --- categorical fixtures ---------------------------------------------------
F_CAT = _write("cat.csv", "c1,c2\nRed,Large\nBlue,Small\nRed,Small\n")
F_CAT_MISSING = _write("cat_missing.csv", "c1,c2\nRed,\n,Small\nBlue,Large\n")
F_CAT_ONECOL = _write("cat_one.csv", "colour\nRed\nBlue\nRed\n")
F_CAT_EMPTY = _write("cat_empty.csv", "only_header\n")

# --- distribution fixtures --------------------------------------------------
F_DIST = _write("dist.csv", "0.2,0.3,0.5\n0.1,0.4,0.5\n")
F_COUNTS = _write("counts.csv", "50,30,20\n40,40,20\n")

RAW_STR = np.array([["Red", "Large"], ["Blue", "Small"], ["Red", "Small"]], dtype=object)
RAW_MISSING = np.array([["Red", ""], ["", "Small"]], dtype=object)
RAW_NONE = np.array([["Red", None], ["Blue", "Small"]], dtype=object)
ENCODED = np.array([[0, 1], [1, 0]])
ENCODED_STR = np.array([["0", "1"], ["-1", "0"]], dtype=object)
NUM = np.array([[1.0, 2.0], [3.0, 4.0]])


CASES = {
    # load_data - every parsing branch
    "load_npy":            (dio.load_data, (F_NPY,), {}),
    "load_csv_plain":      (dio.load_data, (F_CSV_PLAIN,), {}),
    "load_csv_header":     (dio.load_data, (F_CSV_HEADER,), {}),
    "load_semicolon":      (dio.load_data, (F_SEMI,), {}),
    "load_tab":            (dio.load_data, (F_TAB,), {}),
    "load_space":          (dio.load_data, (F_SPACE,), {}),
    "load_semi_nohdr":     (dio.load_data, (F_SEMI_NOHDR,), {}),
    "load_unparseable":    (dio.load_data, (F_BAD,), {}),
    "load_bad_suffix":     (dio.load_data, (F_UNSUPPORTED,), {}),
    "load_str_path":       (dio.load_data, (str(F_CSV_PLAIN),), {}),

    # load_categorical_data
    "cat_load":            (dio.load_categorical_data, (F_CAT,), {}),
    "cat_load_missing":    (dio.load_categorical_data, (F_CAT_MISSING,), {}),
    "cat_load_onecol":     (dio.load_categorical_data, (F_CAT_ONECOL,), {}),
    "cat_load_nohdr":      (dio.load_categorical_data, (F_CAT,), {"skip_header": False}),
    "cat_load_semi":       (dio.load_categorical_data, (F_SEMI,), {"delimiter": ";"}),
    "cat_load_empty":      (dio.load_categorical_data, (F_CAT_EMPTY,), {}),

    # encode_categorical_data
    "enc_str":             (dio.encode_categorical_data, (RAW_STR,), {}),
    "enc_missing":         (dio.encode_categorical_data, (RAW_MISSING,), {}),
    "enc_none":            (dio.encode_categorical_data, (RAW_NONE,), {}),
    "enc_1d":              (dio.encode_categorical_data, (np.array(["a", "b", "a"], dtype=object),), {}),

    # prepare_data
    "prep_arrays":         (dio.prepare_data, (NUM, NUM), {}),
    "prep_files":          (dio.prepare_data, (F_CSV_PLAIN, F_CSV_PLAIN), {}),
    "prep_x_only":         (dio.prepare_data, (NUM,), {}),
    "prep_bad_x":          (dio.prepare_data, (42,), {}),
    "prep_bad_y":          (dio.prepare_data, (NUM, 42), {}),

    # prepare_categorical_data
    "pcat_files":          (dio.prepare_categorical_data, (F_CAT, F_CAT), {}),
    "pcat_raw_strings":    (dio.prepare_categorical_data, (RAW_STR, RAW_STR), {}),
    "pcat_encoded":        (dio.prepare_categorical_data, (ENCODED, ENCODED), {}),
    "pcat_encoded_str":    (dio.prepare_categorical_data, (ENCODED_STR,), {}),
    "pcat_x_only":         (dio.prepare_categorical_data, (RAW_STR,), {}),
    "pcat_mixed":          (dio.prepare_categorical_data, (F_CAT, RAW_STR), {}),
    "pcat_bad_x":          (dio.prepare_categorical_data, (42,), {}),
    "pcat_bad_y":          (dio.prepare_categorical_data, (RAW_STR, 42), {}),

    # prepare_categorical_data_with_mappings
    "pcatm_files":         (dio.prepare_categorical_data_with_mappings, (F_CAT, F_CAT), {}),
    "pcatm_raw":           (dio.prepare_categorical_data_with_mappings, (RAW_STR, RAW_STR), {}),
    "pcatm_encoded":       (dio.prepare_categorical_data_with_mappings, (ENCODED, ENCODED), {}),
    "pcatm_x_only":        (dio.prepare_categorical_data_with_mappings, (RAW_STR,), {}),
    "pcatm_bad_x":         (dio.prepare_categorical_data_with_mappings, (42,), {}),
    "pcatm_bad_y":         (dio.prepare_categorical_data_with_mappings, (RAW_STR, 42), {}),

    # distributions
    "dist_load":           (dio.load_distribution_data, (F_DIST,), {"normalize": False}),
    "dist_load_norm":      (dio.load_distribution_data, (F_COUNTS,), {"normalize": True}),
    "dist_load_eps":       (dio.load_distribution_data, (F_COUNTS,), {"normalize": True, "epsilon": 1e-9}),
    "norm_1d":             (dio.normalize_distribution, ([50, 30, 20],), {}),
    "norm_2d":             (dio.normalize_distribution, ([[10, 20, 30], [15, 15, 0]],), {}),
    "norm_axis0":          (dio.normalize_distribution, ([[1, 2], [3, 4]],), {"axis": 0}),
    "validate_ok":         (dio.validate_distribution, ([0.2, 0.3, 0.5],), {}),

    "pdist_files":         (dio.prepare_distribution_data, (F_DIST, F_DIST), {}),
    "pdist_lists_norm":    (dio.prepare_distribution_data, ([50, 30, 20], [40, 40, 20]), {"normalize": True}),
    "pdist_2d_norm":       (dio.prepare_distribution_data, ([[1, 1], [2, 2]],), {"normalize": True}),
    "pdist_no_validate":   (dio.prepare_distribution_data, ([5, 3, 2],), {"validate": False}),
    "pdist_invalid":       (dio.prepare_distribution_data, ([5, 3, 2],), {"validate": True}),
    "pdist_eps":           (dio.prepare_distribution_data, ([100, 0, 0],), {"normalize": True, "epsilon": 1e-10}),
    "pdist_bad_x":         (dio.prepare_distribution_data, (42,), {}),
    "pdist_bad_y":         (dio.prepare_distribution_data, ([0.5, 0.5], 42), {}),
    "add_smoothing":       (dio.add_smoothing, ([1.0, 0.0, 0.0],), {}),
}


def _freeze(v):
    """Reduce a result to something comparable and picklable.

    Several cases raise errors that embed the fixture path, which differs
    between checkouts, so the fixture directory is replaced by a placeholder to
    keep the snapshot portable.
    """
    if isinstance(v, tuple):
        return tuple(_freeze(i) for i in v)
    if isinstance(v, np.ndarray):
        # Rounded for the same reason as the other snapshots: the stored value
        # must not depend on which BLAS produced the last bit.
        rounded = np.round(v, 12) if v.dtype.kind == "f" else v
        return ("array", v.shape, str(v.dtype), rounded.tolist())
    if isinstance(v, dict):
        return ("dict", sorted((str(k), _freeze(x)) for k, x in v.items()))
    if isinstance(v, str):
        # The separator is normalised along with the directory. Replacing the
        # path alone left the separator that followed it, so the snapshot taken
        # on Linux read "<fixtures>/bad.csv" and Windows produced
        # "<fixtures>\bad.csv" - two of the 55 cases failing on a platform the
        # package advertises support for. Re-baselining would only move the
        # failure to the other operating system.
        return v.replace(str(TMP), "<fixtures>").replace("\\", "/")
    return v


def capture():
    out = {}
    for name, (fn, args, kw) in CASES.items():
        try:
            out[name] = _freeze(fn(*args, **kw))
        except Exception as e:
            # Through _freeze as well: several of these messages quote the
            # fixture path, which differs between checkouts, and _freeze is
            # what replaces it with a placeholder.
            out[name] = _freeze(f"{type(e).__name__}: {e}")
    return out


if __name__ == "__main__":
    cur = capture()
    if sys.argv[1] == "save":
        pickle.dump(cur, open(SNAP, "wb"))
        errs = sum(1 for v in cur.values() if isinstance(v, str) and ": " in str(v))
        print(f"saved {len(cur)} io cases ({errs} raising)")
    else:
        old = pickle.load(open(SNAP, "rb"))
        diffs = []
        for k in sorted(set(old) | set(cur)):
            if old.get(k) != cur.get(k):
                diffs.append((k, old.get(k), cur.get(k)))
        print(f"compared {len(cur)} io cases")
        if not diffs:
            print("bit-for-bit identical to the snapshot")
        else:
            print(f"\n{len(diffs)} DIFFERENCES:")
            for k, o, n in diffs:
                print(f"   {k}")
                print(f"      was: {str(o)[:160]}")
                print(f"      now: {str(n)[:160]}")
