# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for the boundary cases every metric has but few callers reach.

Three shapes of input sit at the edge of the API and were, until these tests,
almost entirely uncovered:

* a pairwise call whose input holds a single row,
* the point-to-array callbacks the chunked pairwise path uses, called with a
  1-D point rather than the 2-D one that path always passes,
* the zero-attribute guards inside the pairwise methods, which dispatch
  intercepts before they can run.

The first of those is checked as a property rather than a snapshot: a pairwise
matrix of one row must hold the same value as the diagonal entry the same
metric produces for two rows, because both are the metric comparing a row with
itself. Pinning the literal numbers instead would have accepted the four
disagreements this file was written alongside - Yule raising IndexError,
Russell-Rao and Cole and Sokal-Sneath I returning 1.0 where their own diagonal
says otherwise.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.registry import DISTANCE_REGISTRY, _load_distance_class
from test_mode_agreement import MIXED, MIXED_TYPES

# --------------------------------------------------------------------------
# Family-appropriate inputs
# --------------------------------------------------------------------------

FAMILY = {
    name: str(spec[0] if isinstance(spec, (tuple, list)) else spec).split(".")[1]
    for name, spec in DISTANCE_REGISTRY.items()
}

ONE_ROW = {
    "numeric": np.array([1.0, 2.0, 3.0, 4.0]),
    "angular": np.array([1.0, 2.0, 3.0, 4.0]),
    "binary": np.array([1, 0, 1, 1]),
    "categorical": np.array([0, 1, 0, 2]),
    "distribution": np.array([0.1, 0.2, 0.3, 0.4]),
    "information": np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0]),
    "learned": np.array([1.0, 2.0, 3.0, 4.0]),
    "structure": ["abcd"],
    "timeseries": [[0.0, 1.0, 2.0]],
    "text": ["john smith"],
    "sample": [[0.0, 1.0, 3.0]],
    "geographic": np.array([48.8566, 2.3522]),
    "mixed": np.array([25, 31000.0, 0, "red", 0], dtype=object),
}

# Pairwise mode is genuinely undefined for these: the two graph/tree measures
# raise NotImplementedError by design, the local metric is asymmetric, and NCD
# takes byte strings rather than a numeric row.
NO_PAIRWISE = {"graph_edit", "tree_edit", "local", "ncd"}

# Measures whose value for a row depends on the rest of the dataset - attribute
# frequencies or a joint distribution - so a one-row call and a two-row call are
# not comparing like with like. Their single-row path is still exercised below,
# just without the cross-check.
DATA_DEPENDENT = {
    "goodall", "lin", "lin_normalized", "smirnov", "iof", "of", "gambaryan",
    "eskin", "joint_entropy", "mutual_information", "variation_of_information",
}

_TRAIN_X = np.random.default_rng(20240607).random((30, 4))
_TRAIN_Y = np.array([0] * 15 + [1] * 15)


def _call(name, data):
    """Run a metric in pairwise mode, fitting it first if it is a learned one."""
    if FAMILY[name] == "learned":
        metric = _load_distance_class(name)()
        metric.fit(_TRAIN_X, _TRAIN_Y)
        return metric.compute(data)
    if name == "hvdm":
        metric = _load_distance_class(name)()
        metric.fit(MIXED, [0, 1, 1, 0, 1, 0], feature_types=MIXED_TYPES)
        return metric.compute(data)
    if FAMILY[name] == "mixed":
        return get_distance(name, data, feature_types=MIXED_TYPES)
    return get_distance(name, data)


def _duplicated(name):
    """The one-row input repeated, so the diagonal is a self-comparison."""
    one = ONE_ROW[FAMILY[name]]
    if isinstance(one, list):
        return one * 2
    return np.vstack([one, one])


PAIRWISE_METRICS = sorted(set(DISTANCE_REGISTRY) - NO_PAIRWISE)


class TestSingleRowPairwise:
    """A pairwise call on one row returns that row compared with itself."""

    @pytest.mark.parametrize("name", PAIRWISE_METRICS)
    def test_returns_a_one_by_one_matrix(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = _call(name, ONE_ROW[FAMILY[name]])
        assert np.shape(result) == (1, 1), f"{name} returned shape {np.shape(result)}"

    # Loose on purpose. The learned metrics build their pairwise matrix from
    # ||x||^2 + ||y||^2 - 2x.y, which cancels catastrophically on the diagonal:
    # the residual is around 1e-14, and taking its square root lifts that to
    # 1e-7. How much survives depends on the BLAS - Accelerate returns exactly
    # 0.0 where OpenBLAS returns 1.19e-07 - so a tighter bound would pass on one
    # machine and fail on another. It still leaves the check with a wide margin:
    # the smallest genuine disagreement this test was written to catch is
    # Russell-Rao's 1.0 against 0.75, and NaN never compares close to anything.
    SELF_DISTANCE_TOLERANCE = 1e-6

    @pytest.mark.parametrize(
        "name", [n for n in PAIRWISE_METRICS if n not in DATA_DEPENDENT]
    )
    def test_agrees_with_the_two_row_diagonal(self, name):
        """The value must be the one the same metric puts on its own diagonal.

        This is the assertion that catches a hardcoded trivial constant: a
        fixed value here, where the same comparison one row further down gives
        NaN, 0.0 or a/n.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            single = np.ravel(_call(name, ONE_ROW[FAMILY[name]]))[0]
            diagonal = np.diag(np.atleast_2d(_call(name, _duplicated(name))))[0]
        assert np.isclose(
            single, diagonal,
            rtol=self.SELF_DISTANCE_TOLERANCE, atol=self.SELF_DISTANCE_TOLERANCE,
            equal_nan=True,
        ), (
            f"{name}: one-row pairwise gave {single!r}, "
            f"but its own two-row diagonal gives {diagonal!r}"
        )


class TestDegenerateBinaryVectors:
    """All-zero and all-one rows are where a fixed trivial value goes wrong.

    A vector with no ones leaves a = b = c = 0, which several of these measures
    divide by; a vector with no zeros does the same to d. Both are ordinary
    inputs, and the single-row path must report what the measure actually says
    for them, not a perfect self-match.
    """

    BINARY = [n for n in PAIRWISE_METRICS if FAMILY[n] == "binary"]

    @pytest.mark.parametrize("vector", [[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 0, 0]])
    @pytest.mark.parametrize("name", BINARY)
    def test_single_row_matches_diagonal_on_degenerate_input(self, name, vector):
        row = np.array(vector)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            single = np.ravel(get_distance(name, row))[0]
            diagonal = np.diag(np.atleast_2d(get_distance(name, np.vstack([row, row]))))[0]
        assert np.isclose(single, diagonal, equal_nan=True), (
            f"{name} on {vector}: single={single!r} diagonal={diagonal!r}"
        )

    def test_russell_rao_self_similarity_counts_only_the_ones(self):
        """S(x, x) = a/n, so it is 1 only when every attribute is set."""
        assert get_distance("russell_rao", np.array([1, 1, 1, 1]))[0, 0] == 1.0
        assert get_distance("russell_rao", np.array([1, 0, 1, 1]))[0, 0] == 0.75
        assert get_distance("russell_rao", np.array([0, 0, 0, 0]))[0, 0] == 0.0

    def test_yule_leaves_a_constant_vector_undefined(self):
        """No variation means nothing to associate: 0/0, NaN. A varying vector gives 1."""
        for name in ("yule_q", "yule_w"):
            assert np.isnan(get_distance(name, np.array([1, 1, 1, 1]))[0, 0])
            assert np.isnan(get_distance(name, np.array([0, 0, 0, 0]))[0, 0])
            assert get_distance(name, np.array([1, 0, 1, 1]))[0, 0] == 1.0

    def test_undefined_self_comparisons_stay_undefined(self):
        """Cole divides by zero on a constant row; Sokal-Sneath I scores an all-zero row 1."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.isnan(get_distance("cole", np.array([0, 0, 0, 0]))[0, 0])
            assert np.isnan(get_distance("cole", np.array([1, 1, 1, 1]))[0, 0])
        assert get_distance("sokal_sneath_i", np.array([0, 0, 0, 0]))[0, 0] == 1.0


class TestStructureSingleSequence:
    """One sequence goes through distance_fn like any other diagonal entry.

    The pairwise helper used to short-circuit at n == 1 and return 0.0, which is
    right for the edit distances and wrong for the similarities beside them.
    """

    def test_similarities_report_a_self_match(self):
        assert get_distance("jaro", ["abcd"])[0, 0] == 1.0
        assert get_distance("jaro_winkler", ["abcd"])[0, 0] == 1.0

    def test_smith_waterman_reports_its_self_alignment_score(self):
        single = get_distance("smith_waterman", ["abcd"])[0, 0]
        assert single == get_distance("smith_waterman", ["abcd", "abcd"])[0, 0]
        assert single > 0

    @pytest.mark.parametrize(
        "name",
        ["edit_distance", "damerau_levenshtein", "lcs",
         "normalized_edit_max", "normalized_edit_sum"],
    )
    def test_distances_report_zero(self, name):
        assert get_distance(name, ["abcd"])[0, 0] == 0.0


class TestLearnedSingleRow:
    """A fitted learned metric handles a lone point without an axis error."""

    @pytest.mark.parametrize("name", ["kernel", "lmnn", "nca", "rca"])
    def test_one_point_pairwise(self, name):
        metric = _load_distance_class(name)()
        metric.fit(_TRAIN_X, _TRAIN_Y)
        result = metric.compute(np.array([1.0, 2.0, 3.0, 4.0]))
        assert np.shape(result) == (1, 1)
        assert result[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_ncd_pairwise_of_nothing_is_an_empty_matrix():
    """The one pairwise input with no rows at all rather than one."""
    result = get_distance("ncd", [])
    assert result.shape == (0, 0)
