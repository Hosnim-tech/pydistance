# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Time distmeasures against SciPy, rapidfuzz and tslearn on the same inputs.

Each case computes one cross matrix (every item of A against every item of B)
with this package and with the reference library, checks that the two agree,
and records the best of several runs. The results go to benchmarks/results.json,
which the documentation site renders.

Run it with the reference libraries installed:

    pip install -e ".[fast]" rapidfuzz tslearn
    python benchmarks/run_benchmarks.py

The compiled (numba) and the numpy versions of the dynamic programs are both
timed: the numpy one in a subprocess with DISTMEASURES_DISABLE_NUMBA=1.
"""

import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

REPEATS = 5
HERE = pathlib.Path(__file__).resolve().parent

#: Why the values of a case differ from the reference library's, where they do.
NOTES = {
    "levenshtein_similarity": "rapidfuzz's cdist returns float32, hence differences "
                              "of order 1e-8.",
    "jaro_winkler": "Two conventions differ. rapidfuzz, like Winkler's strcmp95, applies "
                    "the prefix bonus only when the Jaro similarity exceeds 0.7, and "
                    "rounds half the number of out-of-order matches down; this package "
                    "applies the bonus always and keeps the half (Jaro's t = 1.5 for "
                    "three out-of-order matches). Values agree where neither applies.",
}


def best_time(function, repeats=REPEATS):
    """The fastest of several runs, in seconds, after one warm-up run."""
    function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return min(times)


def words(n, rng, low=5, high=15):
    letters = np.array(list("abcdefghij"))
    return ["".join(rng.choice(letters, size=rng.integers(low, high))) for _ in range(n)]


def cases():
    """(name, reference library, our function, reference function, size) for each case."""
    from scipy.spatial.distance import cdist, pdist

    from distmeasures import cross_distance, pairwise_distance

    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 50))
    Y = rng.normal(size=(1000, 50))
    B1 = rng.random((2000, 200)) < 0.3
    B2 = rng.random((1000, 200)) < 0.3
    out = [
        ("euclidean, 2000 x 1000 rows of 50", "SciPy cdist",
         lambda: cross_distance("euclidean", X, Y), lambda: cdist(X, Y, "euclidean")),
        ("manhattan, 2000 x 1000 rows of 50", "SciPy cdist",
         lambda: cross_distance("manhattan", X, Y), lambda: cdist(X, Y, "cityblock")),
        ("cosine, 2000 x 1000 rows of 50 (as a distance)", "SciPy cdist",
         lambda: 1 - cross_distance("cosine", X, Y), lambda: cdist(X, Y, "cosine")),
        ("jaccard, 2000 x 1000 binary rows of 200 (as a distance)", "SciPy cdist",
         lambda: 1 - cross_distance("jaccard", B1, B2), lambda: cdist(B1, B2, "jaccard")),
        ("euclidean pairwise, 2000 rows of 50 (condensed)", "SciPy pdist",
         lambda: pairwise_distance("euclidean", X)[np.triu_indices(len(X), 1)],
         lambda: pdist(X, "euclidean")),
    ]
    try:
        from rapidfuzz import process
        from rapidfuzz.distance import JaroWinkler, Levenshtein
    except ImportError:
        pass
    else:
        A, Bw = words(500, rng), words(500, rng)
        out += [
            ("levenshtein_similarity, 500 x 500 words", "rapidfuzz cdist",
             lambda: cross_distance("levenshtein_similarity", A, Bw),
             lambda: process.cdist(A, Bw, scorer=Levenshtein.normalized_similarity)),
            ("jaro_winkler, 500 x 500 words", "rapidfuzz cdist",
             lambda: cross_distance("jaro_winkler", A, Bw),
             lambda: process.cdist(A, Bw, scorer=JaroWinkler.similarity)),
        ]
    try:
        from tslearn.metrics import cdist_dtw
    except ImportError:
        pass
    else:
        S1 = [rng.normal(size=100).cumsum() for _ in range(100)]
        S2 = [rng.normal(size=100).cumsum() for _ in range(100)]
        T1, T2 = np.array(S1)[:, :, None], np.array(S2)[:, :, None]
        out += [
            ("dtw, 100 x 100 series of length 100", "tslearn cdist_dtw",
             lambda: cross_distance("dtw", S1, S2), lambda: cdist_dtw(T1, T2)),
            ("dtw with window 10, 100 x 100 series of length 100", "tslearn cdist_dtw",
             lambda: cross_distance("dtw", S1, S2, window=10),
             lambda: cdist_dtw(T1, T2, global_constraint="sakoe_chiba", sakoe_chiba_radius=10)),
        ]
    return out


def run(only_ours=False):
    """Time every case; with only_ours, time this package alone (for the numpy run)."""
    results = []
    for name, library, ours, reference in cases():
        row = {"case": name, "reference": library, "ours_seconds": best_time(ours),
               "note": next((v for k, v in NOTES.items() if name.startswith(k)), None)}
        if not only_ours:
            row["reference_seconds"] = best_time(reference)
            difference = np.max(np.abs(np.asarray(ours(), dtype=float)
                                       - np.asarray(reference(), dtype=float)))
            row["max_abs_difference"] = float(difference)
        results.append(row)
    return results


def environment():
    import scipy
    import sklearn

    from distmeasures import __version__
    from distmeasures.utils.compiled import HAVE_NUMBA
    versions = {"python": platform.python_version(), "distmeasures": __version__,
                "numpy": np.__version__, "scipy": scipy.__version__,
                "scikit-learn": sklearn.__version__}
    for module in ("numba", "rapidfuzz", "tslearn"):
        try:
            versions[module] = __import__(module).__version__
        except ImportError:
            versions[module] = None
    return {"platform": platform.platform(), "machine": platform.machine(),
            "processor": cpu_name(), "versions": versions, "numba_used": HAVE_NUMBA,
            "repeats": REPEATS}


def cpu_name():
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def main():
    if "--ours-only" in sys.argv:
        print(json.dumps(run(only_ours=True)))
        return
    results = run()
    numpy_env = dict(os.environ, DISTMEASURES_DISABLE_NUMBA="1")
    numpy_run = subprocess.run([sys.executable, __file__, "--ours-only"], env=numpy_env,
                               capture_output=True, text=True, check=True)
    for row, plain in zip(results, json.loads(numpy_run.stdout)):
        row["ours_numpy_seconds"] = plain["ours_seconds"]
    report = {"environment": environment(), "results": results}
    path = HERE / "results.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in results:
        print(f"{row['case']:<58} ours {row['ours_seconds']:8.4f}s  numpy "
              f"{row['ours_numpy_seconds']:8.4f}s  {row['reference']:<18} "
              f"{row['reference_seconds']:8.4f}s  max diff {row['max_abs_difference']:.1e}")
    print("wrote", path)


if __name__ == "__main__":
    main()
