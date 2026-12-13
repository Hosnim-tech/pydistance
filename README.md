# distmeasures

A comprehensive library of distance and similarity measures for Python: 91
measures across 13 families, behind one consistent interface.

The aim is breadth and fidelity to the source literature. `scipy.spatial.distance`
covers the common numeric and binary measures well; this package additionally
implements the categorical, mixed-data, information-theoretic, structural,
text, time-series, distributional, geographic and metric-learning families,
and it implements them from the papers that define them. Every measure can be
used in a cross distance matrix, a nearest-neighbour search and a scikit-learn
classifier, and `compare_metrics` ranks them on your own labelled data.

```python
from distmeasures import get_distance

get_distance("euclidean", [1, 2, 3], [4, 5, 6])          # 5.196...
get_distance("jaccard", [1, 0, 1, 1], [1, 1, 0, 1])      # 0.5
get_distance("kullback_leibler", [0.5, 0.5], [0.9, 0.1]) # 0.5108...
get_distance("jaro_winkler", "MARTHA", "MARHTA")         # 0.9611...
get_distance("dtw", [1, 2, 3, 4], [1, 1, 2, 3, 4])       # 0.0
get_distance("haversine", [48.8566, 2.3522], [51.5074, -0.1278])  # 343.56 km
```

## Install

```bash
pip install distmeasures
```

Requires Python ≥ 3.12, numpy, scipy, scikit-learn ≥ 1.6, joblib and psutil,
which pip installs with it. The package is imported as `distmeasures`.

**For time series and strings, install the `fast` extra:**
`pip install "distmeasures[fast]"`. It adds numba, which compiles the edit
distances and the time-series measures: a pairwise DTW matrix of 60 series of
200 points then takes about 0.1 s instead of several seconds. The first call
spends a fraction of a second compiling, and the results are the same with or
without it.

Other optional packages are used when present:

- pandas DataFrames are read by the mixed-data and categorical measures, with
  the feature types taken from the column dtypes.
- matplotlib draws `compare_metrics(...).plot()` and two of the demos in
  [`examples/`](https://github.com/Hosnim-tech/pydistance/tree/main/examples)
  (`pip install "distmeasures[examples]"`).

To work on the source and run the test suite:

```bash
git clone https://github.com/Hosnim-tech/pydistance.git
cd pydistance
pip install -e ".[test]"
```

## Documentation

The [website](https://hosnim-tech.github.io/pydistance/) has a page for every
measure, generated from its metadata and docstrings, a guide to choosing a
measure, the API, and [benchmarks](https://hosnim-tech.github.io/pydistance/benchmarks.html)
against SciPy, rapidfuzz and tslearn.

Each [release](https://github.com/Hosnim-tech/pydistance/releases) also carries two
PDFs: a reference manual with one chapter per measure (its definition, range,
properties and worked examples) and a short tutorial for getting started.

The same 91 measures, with the same names, parameters and results, are
available in R as the package
[distmeasures](https://github.com/Hosnim-tech/distmeasures), a native
implementation that does not call Python.

## The interface

Every measure is reachable through `get_distance(name, x, y=None, axis=0, **kwargs)`.

```python
from distmeasures import get_distance, get_available_distances

get_available_distances()        # every registered name
```

**Four computation modes**, selected by the shape of what you pass:

| call | mode | returns |
|---|---|---|
| `get_distance("euclidean", u, v)` | point-to-point | scalar |
| `get_distance("euclidean", u, Y)` | point-to-array | `(n,)` array |
| `get_distance("euclidean", X, Y)` | array-to-array | `(n,)` array, row *i* against row *i* |
| `get_distance("euclidean", X)` | pairwise | `(n, n)` matrix |

`axis=0` (default) compares rows; `axis=1` compares columns. Every mode gives
the same value for a given pair: an array-to-array result is the loop of
point-to-point calls over the row pairs, and a pairwise matrix is the table of
them, which the test suite checks for every registered measure. The cross mode,
every row of X against every row of Y, is `cross_distance` (below).

Some measures read their inputs differently:

- The **structure** measures (strings, trees, graphs), the **text** and
  **time-series** measures and `ncd` compare two objects, and in pairwise mode
  take a list of objects. A list cannot also be read as an array of points,
  since a list is itself a sequence, so they have no point-to-array or
  array-to-array mode. Time series may have different lengths.
- For the **information** measures (`mutual_information`, `joint_entropy`,
  `variation_of_information`) each row is one discrete variable, a 1-D array of
  paired observations. For a data matrix with variables in columns, pass
  `axis=1`.
- For the **sample** measures (`wasserstein`, `energy`, `mmd`) each argument
  is a sample of observations, and the result compares the two distributions.
- The **geographic** measures take (latitude, longitude) pairs in degrees.

Inputs can be numpy arrays, lists, tuples, ranges, generators and other
iterables of numbers, scalars, or anything numpy can convert, such as a pandas
Series. Sets and dicts are rejected: a set has no order to pair its elements
with another vector's. The categorical measures also take categories as text
or a DataFrame, and the mixed-data measures take records of mixed types.
scipy sparse matrices are accepted by the binary measures and by `cosine`,
`angular_distance` and `inner_product`; the other measures reject them with a
message naming `toarray()`. Parameters such as `V`, `cov` or `weights` take
arrays or lists. Names ignore case, and dashes or spaces may replace
underscores (`"Jaro-Winkler"` works). An unknown name gets a suggestion of the
closest registered ones.

**Measure-specific arguments** are passed as keywords:

```python
get_distance("minkowski", u, v, p=3)
get_distance("mahalanobis", u, v, cov=my_cov)
get_distance("kullback_leibler", p, q, base="2")     # bits instead of nats
get_distance("dtw", s, t, window=10)                 # Sakoe-Chiba window
get_distance("vincenty", a, b, unit="m")
```

### Dataset statistics

Some measures need a statistic of the whole dataset the points came from,
which a single pair of points cannot supply. Seven categorical measures score
a match by how common the matching value is, `eskin` scores a mismatch by the
number of distinct values of the attribute, and `gower` and `heom` scale
numeric differences by each feature's range. Compute the statistics once and
pass them in:

```python
from distmeasures import dataset_statistics

stats = dataset_statistics("goodall", X)        # {"freq_dicts": ...}
get_distance("goodall", X[0], X[1], **stats)
```

Called without them these measures still return a value, estimated from
whatever they were given, and warn that two points are not a sample to
estimate frequencies from. The values then depend on the mode, since each mode
gives them a different sample. `cross_distance`, `nearest` and the
scikit-learn classifier estimate them once from the data they are given.

Classes are also importable directly when you want to hold state, for example
the learned measures, which must be fitted first:

```python
from distmeasures.learned import LMNNDistance

lmnn = LMNNDistance().fit(X_train, y_train)
lmnn.compute(a, b)
lmnn.save("lmnn.npz")                    # pickle-free; LMNNDistance.load reads it
```

### Similarity or distance?

The name says which, and the metadata states it. Measures named for a
*similarity* coefficient return similarity (higher = more alike, `jaccard`,
`cosine`, `dice`, most of the categorical family); measures named for a
*distance* or *divergence* return distance (higher = more different). Where a
family convention exists, this package follows it rather than scipy's uniform
"return a dissimilarity" rule, so `get_distance("jaccard", ...)` is
`1 - scipy.spatial.distance.jaccard(...)`.

```python
from distmeasures import get_metric_info, find_metrics, to_distance

get_metric_info("jaccard")      # family, kind, range, metric axioms, reference...
find_metrics(family="timeseries", metric=True)    # ['erp']
to_distance("jaccard", 0.75)    # 0.25
```

Pairwise matrices for similarity measures have their maximum on the diagonal;
for distance measures the diagonal is 0. A few measures are unbounded
(`sokal_sneath_iii`, `smirnov`) or asymmetric (`kullback_leibler`,
`monge_elkan`, and the learned `local` measure, which measures from the region
of its first argument), and their metadata and docstrings say so.

### Missing and degenerate input

Categorical measures encode missing values as `-1` (or `None` and NaN in text
data) and exclude those positions from the comparison; `gower` excludes
missing features the same way, while `heom` and `hvdm` count them as 1. When
nothing valid remains, or when a quantity is genuinely undefined, the result is
`NaN` rather than a fabricated number: the cosine of a zero vector, the
correlation of a constant one, Cole's coefficient on a constant vector. An
empty array gives `NaN` with a warning, in every family that takes arrays.

The binary measures follow one rule where their formula is 0/0. Measures that
compare the 1s (`jaccard`, `dice`, `ochiai_i`, `sokal_sneath_i`, `mountford`
and both Baroni-Urbani measures) treat two all-zero vectors as identical empty
sets and return their value at identity, as SciPy does for Jaccard and Dice;
an empty set against a non-empty one shares nothing. `ochiai_ii`, the product
of Ochiai's coefficient on the 1s and on the 0s, reads both parts this way:
two all-zero or two all-one vectors score 1, and a constant vector against a
different one scores 0. The association coefficients
(`cole`, `yule_q`, `yule_w`, `goodman_kruskal`) return `NaN`: their 0/0 comes
from a constant vector, which has no association with anything. The other
binary measures cannot reach 0/0; `sokal_sneath_iii`, (a + d)/(b + c), is
infinite for identical vectors. An empty string or graph is a valid object, and its
distances are defined (two empty strings are 0 apart).

## Mixed data

`gower`, `heom` and `hvdm` compare records whose features are numbers,
categories and binary flags. A DataFrame states the feature types through its
dtypes: number columns are numeric, ordered categories are ranked as ordinal,
and `object`, `category` and `bool` columns are categorical. A dict such as
`feature_types={"smoker": "binary"}` overrides a column; for arrays and lists,
pass one type per feature:

```python
import pandas as pd

people = pd.DataFrame({"age": [25, 40, 33],
                       "job": ["nurse", "teacher", "nurse"],
                       "smoker": [True, False, False]})
get_distance("gower", people)            # 3 x 3 matrix, values in [0, 1]
get_distance("gower", rows, feature_types=["numeric", "categorical", "binary"])
```

`hvdm` is fitted on labelled records, since it sets two categories as far
apart as the class distributions they occur with:
`HVDMDistance().fit(X, y).compute(a, b)`, with `HVDMDistance` from
`distmeasures.mixed`.

## Cross distances and nearest neighbours

```python
from distmeasures import cross_distance, nearest

D = cross_distance("canberra", X, Y)              # (len(X), len(Y))
D = cross_distance("dtw", series_a, series_b, n_jobs=-1)
idx, values = nearest("levenshtein_similarity", "kitchen", names, k=2)
```

`cross_distance` works for every measure and fills the matrix a block of
rows at a time. `n_jobs` runs the blocks in parallel, and float32
input gives a float32 result (`dtype=` chooses). `nearest` knows from the
metadata whether the closest item has the smallest or the largest value, and
`batch=True` answers one query per row.

## scikit-learn

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from distmeasures import DistanceKNNClassifier, as_sklearn_metric
from distmeasures.learned import NCADistance

KNeighborsClassifier(metric=as_sklearn_metric("canberra"), algorithm="brute")
DistanceKNNClassifier(metric="levenshtein_similarity", n_neighbors=3).fit(names, labels)
make_pipeline(NCADistance(), KNeighborsClassifier())
```

`as_sklearn_metric` turns a vector measure into the callable that
scikit-learn's `metric=` arguments take, converting a bounded similarity into
a distance. `DistanceKNNClassifier` is a k-nearest-neighbours classifier for
every measure, including strings, time series and mixed records, and works
with `GridSearchCV` (`metric` and `n_neighbors` are parameters). The learned
measures (`lmnn`, `nca`, `rca`, `kernel`, `local`) are scikit-learn
estimators, so they also fit into pipelines as transformers.

## Which measure?

```python
from distmeasures import compare_metrics

report = compare_metrics(X, y)      # 5-fold cross-validation of a 5-NN classifier
report.best()                       # 'seuclidean' on the wine data
report.plot()
```

`compare_metrics` scores the measures suited to the data (or those listed in
`metrics=`) by the cross-validated accuracy of a k-NN classifier, and reports
the mean, the standard deviation and the time of each. A measure that fails on
the data is listed as failed rather than stopping the comparison.

## Loading data

The `io` module handles files and encoding, separately from the measures
themselves: `compute` never touches the filesystem.

```python
from distmeasures import prepare_data, prepare_categorical_data

X, Y = prepare_data("a.csv", "b.csv")              # numeric, header auto-detected
X, Y = prepare_categorical_data("a.csv", "b.csv")  # strings -> integer codes
```

`prepare_distribution_data`, also importable from `distmeasures`, additionally
normalises and validates probability vectors, with optional smoothing.

A file whose rows have different numbers of fields raises a `ValueError`
rather than being read as something else. Text files are read as UTF-8, with or
without a byte-order mark, the same way on every operating system, and
extensions are matched without regard to case (`DATA.CSV` loads like
`data.csv`). For a categorical CSV saved by Excel on
Windows as "CSV (Comma delimited)", pass `encoding="cp1252"`.

## Demos

Every measure has a demo that prints its formula, small sample data, and its
result in each computation mode:

```bash
python -m distmeasures.demo        # menu of all 91; 'all' runs every one
```

```python
from distmeasures import run_demo

run_demo("jaccard")
```

The [`examples/`](https://github.com/Hosnim-tech/pydistance/tree/main/examples)
directory holds ten longer scripts, one representative measure each.

## The measures

**numeric** (12): `bray_curtis`, `canberra`, `chebyshev`, `chi_squared`,
`euclidean`, `l1_log`, `mahalanobis`, `manhattan`, `minkowski`, `seuclidean`,
`soergel`, `squared_euclidean`

**angular** (5): `angular_distance`, `correlation`, `cosine`, `inner_product`,
`pearson`

**binary** (19): `baroni_urbani_i`, `baroni_urbani_ii`, `cole`, `dice`,
`goodman_kruskal`, `hamann`, `hamming`, `jaccard`, `mountford`, `ochiai_i`,
`ochiai_ii`, `roger_tanimoto`, `russell_rao`, `simple_matching`,
`sokal_sneath_i`, `sokal_sneath_ii`, `sokal_sneath_iii`, `yule_q`, `yule_w`

**categorical** (11): `eskin`, `gambaryan`, `goodall`, `gower_categorical`,
`iof`, `lin`, `lin_normalized`, `match_mismatch`, `of`,
`overlap_coefficient`, `smirnov`

**mixed** (3): `gower`, `heom`, `hvdm`

**distribution** (8): `bhattacharyya`, `hellinger`, `jeffrey`,
`jensen_shannon`, `kullback_leibler`, `total_variation`,
`vicis_symmetric_chi_square`, `vicis_wave_hedges`

**sample** (3): `energy`, `mmd`, `wasserstein`

**information** (4): `joint_entropy`, `mutual_information`, `ncd`,
`variation_of_information`

**structure** (10): `damerau_levenshtein`, `edit_distance`, `graph_edit`,
`jaro`, `jaro_winkler`, `lcs`, `normalized_edit_max`, `normalized_edit_sum`,
`smith_waterman`, `tree_edit`

**text** (5): `levenshtein_similarity`, `monge_elkan`, `ngram_cosine`,
`ngram_jaccard`, `string_hamming`

**timeseries** (4): `discrete_frechet`, `dtw`, `erp`, `lcss`

**geographic** (2): `haversine`, `vincenty`

**learned** (5): `kernel`, `lmnn`, `local`, `nca`, `rca`. These require
`fit(X, y)` before use, as does `hvdm`.

## Notes on specific measures

Some measures have more than one published definition. Where that happens the
package picks one, names it, and documents the choice:

- **`gower`** is Gower's (1971) general coefficient as a distance, one minus
  his similarity, over the features both records have. Binary features are
  asymmetric (two absences are not counted) and numeric differences are scaled
  by the feature's range. **`gower_categorical`** is his similarity for
  categorical attributes coded as integers.
- **`lin`** aggregates per dos Santos & Zárate (2015) Eq. (4) with unit attribute
  weights; **`lin_normalized`** uses the Boriah, Chandola & Kumar (2008)
  normalisation instead, which bounds the result to `(0, 1]` with
  `S(x, x) = 1` exactly.
- **`cole`** is Cole's coefficient of interspecific association C₇ (Cole 1949,
  eqs. 4, 6, 7), stated order-independently. Note that the formula printed as
  "S_COLE" in Choi et al.'s survey is a different measure (Cole's C₆, mean square
  contingency) with a sign error: its radicand is never positive, so as printed
  it has no finite real value for any 2×2 table.
- **`damerau_levenshtein`** is the Optimal String Alignment variant, which
  restricts transpositions to non-overlapping adjacent pairs and therefore does
  not satisfy the triangle inequality. Use `edit_distance` if you need a metric.
- **`hamming`** is normalised (mismatches / length), matching scikit-learn;
  **`string_hamming`** counts differing positions between strings of equal
  length (`normalize=True` gives the proportion).
- **`jaro`** takes t, the transpositions, as half the number of matched
  characters out of order, without rounding, and **`jaro_winkler`** adds the
  prefix bonus whatever the Jaro similarity. rapidfuzz, like Winkler's strcmp95,
  rounds t down and adds the bonus only above a Jaro similarity of 0.7, so the
  values can differ.
- **`levenshtein_similarity`** is 1 - lev(x, y) / max(|x|, |y|), as rapidfuzz's
  `Levenshtein.normalized_similarity`, not the InDel ratio of `rapidfuzz.fuzz`.
- **`dtw`** is the square root of the least sum of squared differences along a
  warping path, as in tslearn. With a `window`, observations i and j may be
  matched only when |i - j| <= window, widened to the difference in length; for
  series of different lengths tslearn draws its band along the diagonal
  instead, so the two can differ.
- **`jensen_shannon`** defaults to base 2, giving the `[0, 1]` range;
  `kullback_leibler` defaults to base e (nats). Both accept `base=`.
- **`angular_distance`** returns radians in `[0, π]`, not a normalised fraction.
- **`vicis_symmetric_chi_square`** is Cha (2007)'s VSDF1, `Σ (p−q)²/min(p,q)²`.
- **`graph_edit`** is the bipartite approximation of Riesen & Bunke (2009). An
  optimal assignment fixes a node mapping, and the result is the exact cost of
  the edit path that mapping induces: an upper bound on the exact graph edit
  distance, which it equals on most small graphs. The assignment is solved in
  both directions and the smaller cost kept, so the value is symmetric when
  insertions and deletions cost the same.
- **`ncd`** is exactly 0 for identical inputs and exactly symmetric: C(xy) is
  the smaller compressed size of the two concatenation orders.
- **`haversine`** treats the Earth as a sphere of radius 6371.0088 km and is
  within 0.5% of the ellipsoidal distance; **`vincenty`** computes that
  distance on the WGS-84 ellipsoid, and returns `NaN` with a warning for
  nearly antipodal points, where its iteration does not converge.

## Performance

The pairwise and cross matrices of `euclidean`, `squared_euclidean`,
`manhattan`, `chebyshev` and `minkowski` come from SciPy's compiled
`pdist` and `cdist`, which share their definitions: as fast as SciPy, and
exact. Those of `cosine`, `angular_distance`, `pearson` and `correlation` are
one matrix product of normalised rows, and the binary measures are computed
from their contingency counts, also by matrix products, which sparse input
keeps sparse.

The edit distances and the time-series measures are dynamic programs. With
numba installed (the `fast` extra) their loops are compiled; without it, a
vectorised numpy formulation of the same recurrence runs instead, and the
tests check that both give identical values.

The [benchmarks](https://hosnim-tech.github.io/pydistance/benchmarks.html) give
the times against SciPy, rapidfuzz and tslearn, from
[`benchmarks/run_benchmarks.py`](https://github.com/Hosnim-tech/pydistance/blob/main/benchmarks/run_benchmarks.py):
the vector measures match or beat SciPy's `cdist`, `dtw` with numba is faster than
tslearn, and rapidfuzz, a specialised C++ library, is about a hundred times faster
on its string measures.

The other measures pick between a broadcasting path and a chunked path based on
estimated memory use, so large inputs do not allocate an `n × n × d`
intermediate. The choice is an optimisation only: both paths must produce
identical results, and
[`tests/test_pairwise_consistency.py`](https://github.com/Hosnim-tech/pydistance/blob/main/tests/test_pairwise_consistency.py)
enforces that across the registry.

## Tests

```bash
python -m pytest tests/ -q
```

9,271 tests, at 100% line coverage, which CI enforces on Linux, Windows and macOS;
the compiled kernels are tested with numba on Linux and Windows. CI also runs every example
and all 91 demos on each of them, fails if any prints a warning, and prints a
fingerprint of the demo output in every job so the three can be compared; it is
identical on all of them. Measures with a scipy or scikit-learn counterpart are
cross-checked against it, including the pairwise paths against `pdist`/`cdist`,
and the learned measures and the classifier pass scikit-learn's
`check_estimator`; the rest are checked against the closed forms in the source
papers.

## References

The measures are drawn from, among others:

- Cha, S.-H. (2007). *Comprehensive Survey on Distance/Similarity Measures
  between Probability Density Functions.*
- Choi, S.-S., Cha, S.-H. & Tappert, C. (2010). *A Survey of Binary Similarity
  and Distance Measures.*
- Cole, L. C. (1949). *The Measurement of Interspecific Association.* Ecology
  30(4), 411–424.
- Boriah, S., Chandola, V. & Kumar, V. (2008). *Similarity Measures for
  Categorical Data: A Comparative Evaluation.*
- dos Santos, T. R. L. & Zárate, L. E. (2015). *Categorical data clustering:
  What similarity measure to recommend?* Expert Systems with Applications 42,
  1247–1260.
- Gower, J. C. (1971). *A general coefficient of similarity and some of its
  properties.* Biometrics 27(4), 857–871.
- Riesen, K. & Bunke, H. (2009). *Approximate graph edit distance computation by
  means of bipartite graph matching.* Image and Vision Computing 27(7),
  950–959.
- Sakoe, H. & Chiba, S. (1978). *Dynamic programming algorithm optimization
  for spoken word recognition.* IEEE Transactions on Acoustics, Speech, and
  Signal Processing 26(1), 43–49.
- Vincenty, T. (1975). *Direct and inverse solutions of geodesics on the
  ellipsoid with application of nested equations.* Survey Review 23(176),
  88–93.
- Wilson, D. R. & Martinez, T. R. (1997). *Improved heterogeneous distance
  functions.* Journal of Artificial Intelligence Research 6, 1–34.

`get_metric_info(name).reference` names the source of each measure.
