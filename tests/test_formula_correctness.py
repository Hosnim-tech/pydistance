# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Check that the documented formulas actually produce the documented metric.

The demo quotes each metric's ``Formula:`` line, and test_demo asserts the
quote matches the docstring - but the docstrings are written by hand, so that
only proves nothing is invented at display time. It cannot catch a formula that
is simply wrong.

These tests close that gap for every metric with a closed form: the formula is
re-implemented independently here and its output compared against the metric.
That catches, for example, angular distance documented as arccos/pi when the
code returns radians, or Mountford's ratio stated without the clipping the
implementation applies.

Metrics defined by a recurrence (the sequence distances, tree and graph edit
distance) and the learned metrics are excluded: their documented form is a
procedure, not an expression that can be evaluated here. Jaro is the exception
- it has a genuine closed form, so it is reimplemented in full.
"""

import gzip
import itertools
import warnings

import numpy as np
import pytest

from distmeasures import get_distance

# --- shared fixtures --------------------------------------------------------

_BINARY_VECTORS = [np.array(v) for v in itertools.product([0, 1], repeat=5)][1:-1][:12]
_RNG = np.random.default_rng(11)
_REAL = _RNG.random((10, 5)) + 0.5


def _contingency(x, y):
    """The 2x2 table (a, b, c, d) the binary formulas are written in."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    return (np.sum(x & y), np.sum(x & ~y), np.sum(~x & y), np.sum(~x & ~y))


def _assert_binary_formula(name, formula, skip_if=None):
    """Compare a contingency formula against the metric over every vector pair."""
    checked = 0
    for x in _BINARY_VECTORS:
        for y in _BINARY_VECTORS:
            a, b, c, d = _contingency(x, y)
            if skip_if is not None and skip_if(a, b, c, d):
                continue
            expected = formula(a, b, c, d)
            if expected is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                actual = float(np.asarray(get_distance(name, x, y), dtype=float))
            if np.isnan(expected) and np.isnan(actual):
                checked += 1
                continue
            assert np.isclose(float(expected), actual, rtol=1e-10, atol=1e-12), (
                f"{name}: a={a} b={b} c={c} d={d} -> formula {expected}, metric {actual}"
            )
            checked += 1
    assert checked > 20, f"{name}: only {checked} cases exercised the formula"


# --- binary -----------------------------------------------------------------

BINARY_FORMULAS = {
    "jaccard":          lambda a, b, c, d: a / (a + b + c) if a + b + c else None,
    "dice":             lambda a, b, c, d: 2 * a / (2 * a + b + c) if 2 * a + b + c else None,
    "simple_matching":  lambda a, b, c, d: (a + d) / (a + b + c + d),
    "russell_rao":      lambda a, b, c, d: a / (a + b + c + d),
    "roger_tanimoto":   lambda a, b, c, d: (a + d) / (a + 2 * b + 2 * c + d),
    "hamann":           lambda a, b, c, d: ((a + d) - (b + c)) / (a + b + c + d),
    "sokal_sneath_i":   lambda a, b, c, d: a / (a + 2 * (b + c)),
    "sokal_sneath_ii":  lambda a, b, c, d: 2 * (a + d) / (2 * (a + d) + b + c),
    "sokal_sneath_iii": lambda a, b, c, d: (a + d) / (b + c) if b + c else None,
    "ochiai_i":         lambda a, b, c, d: (a / np.sqrt((a + b) * (a + c))
                                            if (a + b) * (a + c) else None),
    "ochiai_ii":        lambda a, b, c, d: ((a * d) / np.sqrt((a + b) * (a + c) * (d + b) * (d + c))
                                            if (a + b) * (a + c) * (d + b) * (d + c) else None),
    "baroni_urbani_i":  lambda a, b, c, d: (np.sqrt(a * d) + a) / (np.sqrt(a * d) + a + b + c),
    "baroni_urbani_ii": lambda a, b, c, d: ((np.sqrt(a * d) + a - (b + c))
                                            / (np.sqrt(a * d) + a + (b + c))),
}


@pytest.mark.parametrize("name", sorted(BINARY_FORMULAS))
def test_binary_formula_reproduces_the_metric(name):
    _assert_binary_formula(name, BINARY_FORMULAS[name])


def test_mountford_formula_including_its_clipping():
    """The documented ratio exceeds 1 for some tables; the code clips it, and
    the docstring says so. Without the clip this mismatches 36 of 86 cases."""
    _assert_binary_formula(
        "mountford",
        lambda a, b, c, d: (min(a / (0.5 * (a * b + a * c) + b * c), 1.0)
                            if 0.5 * (a * b + a * c) + b * c else None),
        # the four documented edge cases override the general formula
        skip_if=lambda a, b, c, d: (b == 0 and c == 0) or a == 0,
    )


def test_cole_is_the_1949_c7_coefficient():
    def c7(a, b, c, d):
        numerator = a * d - b * c
        denominator = (min((a + b) * (b + d), (a + c) * (c + d)) if numerator >= 0
                       else min((a + b) * (a + c), (b + d) * (c + d)))
        return np.clip(numerator / denominator, -1, 1) if denominator > 0 else np.nan

    _assert_binary_formula("cole", c7)


def test_goodman_kruskal_formula():
    def lambda_coefficient(a, b, c, d):
        row_max = max(a, b) + max(c, d)
        col_max = max(a, c) + max(b, d)
        max_row_margin = max(a + b, c + d)
        max_col_margin = max(a + c, b + d)
        denominator = 2 * (a + b + c + d) - max_row_margin - max_col_margin
        if denominator <= 0:
            return None
        return (row_max + col_max - max_row_margin - max_col_margin) / denominator

    _assert_binary_formula("goodman_kruskal", lambda_coefficient)


# --- angular and numeric ----------------------------------------------------

VECTOR_FORMULAS = {
    "cosine":        lambda x, y: np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)),
    "inner_product": lambda x, y: np.dot(x, y),
    "pearson":       lambda x, y: np.corrcoef(x, y)[0, 1],
    "correlation":   lambda x, y: 1 - np.corrcoef(x, y)[0, 1],
    "euclidean":     lambda x, y: np.sqrt(np.sum((x - y) ** 2)),
    "manhattan":     lambda x, y: np.sum(np.abs(x - y)),
    "chebyshev":     lambda x, y: np.max(np.abs(x - y)),
    "squared_euclidean": lambda x, y: np.sum((x - y) ** 2),
    "canberra":      lambda x, y: np.sum(np.abs(x - y) / (np.abs(x) + np.abs(y))),
}


@pytest.mark.parametrize("name", sorted(VECTOR_FORMULAS))
def test_vector_formula_reproduces_the_metric(name):
    formula = VECTOR_FORMULAS[name]
    for x, y in itertools.combinations(_REAL, 2):
        expected = float(formula(x, y))
        actual = float(np.asarray(get_distance(name, x, y), dtype=float))
        assert np.isclose(expected, actual, rtol=1e-10, atol=1e-12), name


def test_angular_distance_is_in_radians_not_normalised():
    """The metric returns the angle itself, not arccos/pi, which would be
    wrong by a factor of pi."""
    for x, y in itertools.combinations(_REAL[:5], 2):
        cosine = np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))
        expected = float(np.arccos(np.clip(cosine, -1, 1)))
        actual = float(get_distance("angular_distance", x, y))
        assert np.isclose(expected, actual, rtol=1e-10)


def test_minkowski_formula_at_several_orders():
    for p in (1, 2, 3, 5):
        for x, y in itertools.combinations(_REAL[:4], 2):
            expected = float(np.sum(np.abs(x - y) ** p) ** (1 / p))
            actual = float(get_distance("minkowski", x, y, p=p))
            assert np.isclose(expected, actual, rtol=1e-10), f"p={p}"


def test_l1_log_formula():
    epsilon = 1e-8
    for x, y in itertools.combinations(_REAL[:5], 2):
        expected = float(np.sum(np.abs(np.log(x + epsilon) - np.log(y + epsilon))))
        actual = float(get_distance("l1_log", x, y, epsilon=epsilon))
        assert np.isclose(expected, actual, rtol=1e-10)


def test_mahalanobis_formula():
    covariance = np.cov(_REAL, rowvar=False)
    inverse = np.linalg.inv(covariance)
    for x, y in itertools.combinations(_REAL[:5], 2):
        difference = x - y
        expected = float(np.sqrt(difference @ inverse @ difference))
        actual = float(get_distance("mahalanobis", x, y, cov=covariance))
        assert np.isclose(expected, actual, rtol=1e-9)


def test_seuclidean_formula():
    variances = np.var(_REAL, axis=0, ddof=1)
    for x, y in itertools.combinations(_REAL[:5], 2):
        expected = float(np.sqrt(np.sum((x - y) ** 2 / variances)))
        actual = float(get_distance("seuclidean", x, y, V=variances))
        assert np.isclose(expected, actual, rtol=1e-10)


# --- information ------------------------------------------------------------

def test_joint_entropy_formula():
    x = _RNG.integers(0, 3, 300)
    y = _RNG.integers(0, 3, 300)
    table = np.zeros((3, 3))
    for i, j in zip(x, y):
        table[i, j] += 1
    probabilities = table / table.sum()
    nonzero = probabilities[probabilities > 0]
    expected = float(-np.sum(nonzero * np.log(nonzero)))
    assert np.isclose(expected, float(get_distance("joint_entropy", x, y)), rtol=1e-9)


def test_mutual_information_formula():
    x = _RNG.integers(0, 3, 300)
    y = _RNG.integers(0, 3, 300)
    table = np.zeros((3, 3))
    for i, j in zip(x, y):
        table[i, j] += 1
    joint = table / table.sum()
    px, py = joint.sum(axis=1), joint.sum(axis=0)
    expected = sum(joint[i, j] * np.log(joint[i, j] / (px[i] * py[j]))
                   for i in range(3) for j in range(3) if joint[i, j] > 0)
    assert np.isclose(float(expected),
                      float(get_distance("mutual_information", x, y)), rtol=1e-9)


def test_ncd_formula_uses_gzip_level_nine():
    """The reference is gzip at level 9. zlib compresses differently, so a
    check against it would make the ratio disagree."""
    def compressed(text):
        return len(gzip.compress(text.encode(), 9))

    left, right = "the quick brown fox " * 3, "the quick brown cat " * 3
    expected = ((compressed(left + right) - min(compressed(left), compressed(right)))
                / max(compressed(left), compressed(right)))
    assert np.isclose(expected, float(get_distance("ncd", left, right)), rtol=1e-9)


# --- sequence ---------------------------------------------------------------

WORDS = ["kitten", "sitting", "mitten", "dwayne", "duane", "martha", "marhta"]


def _jaro(first, second):
    """Independent implementation of the closed form the docstring states."""
    if first == second:
        return 1.0
    n, m = len(first), len(second)
    if n == 0 or m == 0:
        return 0.0
    window = max(n, m) // 2 - 1
    matched_first, matched_second = [False] * n, [False] * m
    matches = 0
    for i in range(n):
        for j in range(max(0, i - window), min(m, i + window + 1)):
            if not matched_second[j] and first[i] == second[j]:
                matched_first[i] = matched_second[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    k = transpositions = 0
    for i in range(n):
        if matched_first[i]:
            while not matched_second[k]:
                k += 1
            if first[i] != second[k]:
                transpositions += 1
            k += 1
    transpositions //= 2
    return (matches / n + matches / m + (matches - transpositions) / matches) / 3


def test_jaro_formula():
    for a, b in itertools.combinations(WORDS, 2):
        assert np.isclose(_jaro(a, b), float(get_distance("jaro", a, b)), rtol=1e-10), (a, b)


def test_jaro_winkler_formula():
    for a, b in itertools.combinations(WORDS, 2):
        base = _jaro(a, b)
        prefix = 0
        for left, right in zip(a, b):
            if left == right and prefix < 4:
                prefix += 1
            else:
                break
        expected = base + prefix * 0.1 * (1 - base)
        assert np.isclose(expected, float(get_distance("jaro_winkler", a, b)), rtol=1e-10)


def test_edit_distance_recurrence():
    """The documented recurrence, filled out as a full DP table."""
    for a, b in itertools.combinations(WORDS, 2):
        n, m = len(a), len(b)
        table = np.zeros((n + 1, m + 1))
        table[:, 0] = np.arange(n + 1)
        table[0, :] = np.arange(m + 1)
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                table[i, j] = min(table[i - 1, j] + 1, table[i, j - 1] + 1,
                                  table[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
        assert table[n, m] == float(get_distance("edit_distance", a, b)), (a, b)
