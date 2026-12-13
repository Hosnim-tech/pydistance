# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Full scipy/sklearn cross-validation of distmeasures after the fixes.

Covers point-to-point, point-to-array (cdist) and pairwise (pdist) code paths.
"""
import warnings
import numpy as np
from scipy.spatial import distance as sd
from scipy.spatial.distance import pdist, cdist, squareform, jensenshannon
from scipy.stats import entropy as sentropy
from sklearn.metrics import mutual_info_score

from distmeasures import get_distance

warnings.simplefilter("ignore")
rng = np.random.default_rng(0)

PASS, FAIL, results = 0, [], []

def chk(name, got, want, tol=1e-9):
    global PASS
    got, want = np.asarray(got, float), np.asarray(want, float)
    ok = got.shape == want.shape and np.allclose(got, want, atol=tol, rtol=1e-7, equal_nan=True)
    results.append((ok, name))
    if ok: PASS += 1
    else: FAIL.append((name, got, want))

u, v = rng.random(8) * 10, rng.random(8) * 10
X = rng.random((25, 6)) + 0.5
Y = rng.random((25, 6)) + 0.5
P = rng.random((15, 7)); P /= P.sum(1, keepdims=True)

# ---------------------------------------------------------------- numeric
print("NUMERIC  (point-to-point vs scipy)")
for name, ref, kw in [
    ("euclidean", sd.euclidean, {}), ("manhattan", sd.cityblock, {}),
    ("chebyshev", sd.chebyshev, {}), ("canberra", sd.canberra, {}),
    ("bray_curtis", sd.braycurtis, {}), ("squared_euclidean", sd.sqeuclidean, {}),
]:
    chk(name, get_distance(name, u, v), ref(u, v))
chk("minkowski p=3", get_distance("minkowski", u, v, p=3), sd.minkowski(u, v, p=3))
chk("minkowski p=1.5", get_distance("minkowski", u, v, p=1.5), sd.minkowski(u, v, p=1.5))
chk("soergel", get_distance("soergel", u, v), np.sum(np.abs(u - v)) / np.sum(np.maximum(u, v)))
V = np.var(X, axis=0, ddof=1)
chk("seuclidean", get_distance("seuclidean", X[0], X[1], V=V), sd.seuclidean(X[0], X[1], V))
chk("seuclidean PAIRWISE", get_distance("seuclidean", X, V=V),
    squareform(pdist(X, 'seuclidean', V=V)))
cov = np.cov(X, rowvar=False)
chk("mahalanobis", get_distance("mahalanobis", X[0], X[1], cov=cov),
    sd.mahalanobis(X[0], X[1], np.linalg.inv(cov)))

# ---------------------------------------------------------------- angular
print("ANGULAR")
chk("cosine (sim)", get_distance("cosine", u, v), 1 - sd.cosine(u, v))
chk("correlation (dist)", get_distance("correlation", u, v), sd.correlation(u, v))
chk("pearson (sim)", get_distance("pearson", u, v), np.corrcoef(u, v)[0, 1])
chk("inner_product", get_distance("inner_product", u, v), float(u @ v))
# angular distance is documented as radians in [0, pi]
chk("angular_distance (rad)", get_distance("angular_distance", u, v),
    np.arccos(np.clip(1 - sd.cosine(u, v), -1, 1)))

# ---------------------------------------------------------------- binary
print("BINARY")
bx, by = rng.integers(0, 2, 20), rng.integers(0, 2, 20)
a = int(((bx == 1) & (by == 1)).sum()); b = int(((bx == 1) & (by == 0)).sum())
c = int(((bx == 0) & (by == 1)).sum()); d = int(((bx == 0) & (by == 0)).sum())
n = a + b + c + d
# scipy returns DISSIMILARITIES for these; the package returns similarities
chk("jaccard  (1-scipy)", get_distance("jaccard", bx, by), 1 - sd.jaccard(bx, by))
chk("dice     (1-scipy)", get_distance("dice", bx, by), 1 - sd.dice(bx, by))
chk("russell_rao (1-scipy)", get_distance("russell_rao", bx, by), 1 - sd.russellrao(bx, by))
chk("roger_tanimoto (1-scipy)", get_distance("roger_tanimoto", bx, by), 1 - sd.rogerstanimoto(bx, by))
chk("sokal_sneath_i (1-scipy)", get_distance("sokal_sneath_i", bx, by), 1 - sd.sokalsneath(bx, by))
chk("yule_q   (1-scipy yule)", get_distance("yule_q", bx, by), 1 - sd.yule(bx, by))
# hamming is documented as normalized (sklearn convention) == scipy hamming
chk("hamming (normalized)", get_distance("hamming", bx, by), sd.hamming(bx, by))
# closed forms for the rest
chk("simple_matching", get_distance("simple_matching", bx, by), (a + d) / n)
chk("sokal_sneath_ii", get_distance("sokal_sneath_ii", bx, by), 2 * (a + d) / (2 * (a + d) + b + c))
chk("sokal_sneath_iii", get_distance("sokal_sneath_iii", bx, by), (a + d) / (b + c))
chk("ochiai_i", get_distance("ochiai_i", bx, by), a / np.sqrt((a + b) * (a + c)))
chk("hamann", get_distance("hamann", bx, by), ((a + d) - (b + c)) / n)
chk("yule_w", get_distance("yule_w", bx, by),
    (np.sqrt(a * d) - np.sqrt(b * c)) / (np.sqrt(a * d) + np.sqrt(b * c)))
chk("mountford", get_distance("mountford", bx, by), a / (0.5 * (a * b + a * c) + b * c))
chk("baroni_urbani_i", get_distance("baroni_urbani_i", bx, by),
    (np.sqrt(a * d) + a) / (np.sqrt(a * d) + a + b + c))
chk("baroni_urbani_ii", get_distance("baroni_urbani_ii", bx, by),
    (np.sqrt(a * d) + a - (b + c)) / (np.sqrt(a * d) + a + b + c))
# Cole C7 -- Cole (1949) eqs (4),(6),(7)
num = a * d - b * c
den = min((a+b)*(b+d), (a+c)*(c+d)) if num >= 0 else min((a+b)*(a+c), (b+d)*(c+d))
chk("cole (C7, Cole 1949)", get_distance("cole", bx, by), num / den)

# ---------------------------------------------------------------- distribution
print("DISTRIBUTION")
p, q = P[0], P[1]
chk("kullback_leibler", get_distance("kullback_leibler", p, q), sentropy(p, q))
chk("kullback_leibler base2", get_distance("kullback_leibler", p, q, base='2'), sentropy(p, q, base=2))
# JS defaults to base 2 in this package
chk("jensen_shannon (base2)", get_distance("jensen_shannon", p, q), jensenshannon(p, q, base=2))
chk("jensen_shannon base=e", get_distance("jensen_shannon", p, q, base='e'), jensenshannon(p, q))
chk("hellinger", get_distance("hellinger", p, q),
    np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / np.sqrt(2))
chk("bhattacharyya", get_distance("bhattacharyya", p, q), -np.log(np.sum(np.sqrt(p * q))))
chk("total_variation", get_distance("total_variation", p, q), 0.5 * np.sum(np.abs(p - q)))
chk("jeffrey", get_distance("jeffrey", p, q), sentropy(p, q) + sentropy(q, p))

# ---------------------------------------------------------------- information
print("INFORMATION")
la, lb = rng.integers(0, 4, 300), rng.integers(0, 4, 300)
chk("mutual_information", get_distance("mutual_information", la, lb), mutual_info_score(la, lb))

# ---------------------------------------------------------------- structure
print("STRUCTURE  (known reference values)")
chk("edit_distance kitten/sitting", get_distance("edit_distance", "kitten", "sitting"), 3)
chk("normalized_edit_max", get_distance("normalized_edit_max", "kitten", "sitting"), 3 / 7)
chk("lcs AGGTAB/GXTXAYB", get_distance("lcs", "AGGTAB", "GXTXAYB"), 6 + 7 - 2 * 4)
chk("jaro MARTHA/MARHTA", get_distance("jaro", "MARTHA", "MARHTA"), 0.9444444444444445)
chk("jaro_winkler DWAYNE/DUANE", get_distance("jaro_winkler", "DWAYNE", "DUANE"), 0.84)
chk("jaro_winkler DIXON/DICKSONX", get_distance("jaro_winkler", "DIXON", "DICKSONX"), 0.8133333333333332)
# OSA variant: "ca"->"abc" is 3 (true DL would be 2)
chk("damerau_levenshtein OSA ca/abc", get_distance("damerau_levenshtein", "ca", "abc"), 3)

# ---------------------------------------------------------------- ARRAY / PAIRWISE PATHS
print("ARRAY + PAIRWISE PATHS  (vs cdist / pdist)")
chk("euclidean point_to_array", get_distance("euclidean", X[0], Y), cdist(X[:1], Y)[0])
chk("euclidean array_to_array", get_distance("euclidean", X, Y),
    np.linalg.norm(X - Y, axis=1))
chk("euclidean PAIRWISE", get_distance("euclidean", X), squareform(pdist(X)))
chk("manhattan PAIRWISE", get_distance("manhattan", X), squareform(pdist(X, 'cityblock')))
chk("chebyshev PAIRWISE", get_distance("chebyshev", X), squareform(pdist(X, 'chebyshev')))
chk("canberra PAIRWISE", get_distance("canberra", X), squareform(pdist(X, 'canberra')))
chk("bray_curtis PAIRWISE", get_distance("bray_curtis", X), squareform(pdist(X, 'braycurtis')))
chk("minkowski p=3 PAIRWISE", get_distance("minkowski", X, p=3), squareform(pdist(X, 'minkowski', p=3)))
chk("cosine PAIRWISE (sim)", get_distance("cosine", X), 1 - squareform(pdist(X, 'cosine')))
chk("correlation PAIRWISE", get_distance("correlation", X), squareform(pdist(X, 'correlation')))
chk("mahalanobis PAIRWISE", get_distance("mahalanobis", X, cov=cov),
    squareform(pdist(X, 'mahalanobis', VI=np.linalg.inv(cov))))
B = rng.integers(0, 2, (18, 12))
chk("jaccard PAIRWISE (sim)", get_distance("jaccard", B), 1 - squareform(pdist(B, 'jaccard')))
chk("dice PAIRWISE (sim)", get_distance("dice", B), 1 - squareform(pdist(B, 'dice')))
chk("hamming PAIRWISE", get_distance("hamming", B), squareform(pdist(B, 'hamming')))
chk("kullback_leibler PAIRWISE", get_distance("kullback_leibler", P),
    np.array([[sentropy(pi, pj) for pj in P] for pi in P]))
chk("jensen_shannon PAIRWISE", get_distance("jensen_shannon", P),
    np.array([[jensenshannon(pi, pj, base=2) for pj in P] for pi in P]))

# ---------------------------------------------------------------- report
print("\n" + "=" * 78)
for ok, name in results:
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}")
print("=" * 78)
print(f"{PASS}/{len(results)} matched a reference implementation")
if FAIL:
    print("\nMISMATCHES:")
    for name, got, want in FAIL:
        print(f"  {name}\n     got  {got}\n     want {want}")
