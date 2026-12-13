# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for the last branches no ordinary call arrives at.

What is left after the boundary and callback sweeps is not one pattern but a
list: weight-length checks, the special-cased Minkowski exponents, the
covariance bookkeeping in Mahalanobis, the chunk-size arithmetic, and the
degenerate inputs (constant vectors, all-missing rows, zero-sum distributions)
that each metric answers in its own way.

Two groups need saying out loud:

* Several are reached only by calling a private method. Where that is so, the
  test says which public route is blocked and why - usually because dispatch
  answers the case first, or because the public API rejects the argument.
* The verification harnesses under tests/verification run in a subprocess, so
  the lines they exercise never appeared in the coverage report. A few tests
  here duplicate ground those harnesses already walk, on purpose: a line no
  in-process test touches is a line nothing here would notice breaking.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance, io as dio
from distmeasures.registry import _load_distance_class

RNG = np.random.default_rng(20240608)


# ---------------------------------------------------------------------------
# Gower weights
# ---------------------------------------------------------------------------

class TestGowerWeights:
    """Every entry point checks the weight vector against the attribute count."""

    X = np.array([[0, 1, 0], [1, 0, 1], [0, 0, 2]])
    POINT = np.array([0, 1, 1])

    def _gower(self):
        return _load_distance_class("gower_categorical")()

    def test_point_to_array_rejects_a_mismatched_weight_vector(self):
        with pytest.raises(ValueError, match="must match number of attributes"):
            self._gower()._compute_point_to_array(self.POINT, self.X, np.ones(2))

    def test_array_to_array_rejects_a_mismatched_weight_vector(self):
        with pytest.raises(ValueError, match="must match number of attributes"):
            self._gower()._compute_array_to_array(self.X, self.X, np.ones(5))

    def test_pairwise_rejects_a_mismatched_weight_vector(self):
        with pytest.raises(ValueError, match="must match number of attributes"):
            self._gower()._compute_pairwise(self.X, weights=np.ones(2))

    def test_weighted_comparison_of_two_vectors(self):
        """The 1-D branch of the weighted denominator, which sums a flat mask."""
        weights = np.array([1.0, 2.0, 3.0])
        result = self._gower()._compute_array_to_array(self.POINT, self.POINT, weights)
        assert float(np.ravel(result)[0]) == pytest.approx(1.0)

    def test_weighted_comparison_ignores_missing_attributes(self):
        """A -1 drops out of both the score and the weight total."""
        gower = self._gower()
        weights = np.array([1.0, 1.0, 1.0])
        with_missing = np.array([0, -1, 1])
        result = gower._compute_array_to_array(with_missing, with_missing, weights)
        assert float(np.ravel(result)[0]) == pytest.approx(1.0)

    def test_weighted_point_to_array_callback(self):
        """The weighted branch of the chunked callback, with a 1-D point."""
        gower = self._gower()
        weights = np.array([1.0, 2.0, 3.0])
        flat = gower._point_to_array_similarity_func(self.POINT, self.X, weights)
        as_row = gower._point_to_array_similarity_func(
            self.POINT[np.newaxis, :], self.X, weights
        )
        assert flat.shape == (3,)
        np.testing.assert_allclose(flat, as_row)
        # Attribute 3 carries half the total weight, so weighting must move the
        # answer away from the unweighted one.
        unweighted = gower._point_to_array_similarity_func(self.POINT, self.X)
        assert not np.allclose(flat, unweighted)


class TestEskinDistinctCounts:
    """Eskin takes the per-attribute cardinality m_k, checked the same way."""

    X = np.array([[0, 1], [1, 0], [0, 0]])
    POINT = np.array([0, 1])

    @pytest.mark.parametrize(
        "method,args",
        [
            ("_compute_point_to_point", ("POINT", "POINT")),
            ("_compute_point_to_array", ("POINT", "X")),
            ("_compute_array_to_array", ("X", "X")),
        ],
    )
    def test_a_mismatched_m_k_is_rejected(self, method, args):
        eskin = _load_distance_class("eskin")()
        resolved = [getattr(self, a) for a in args]
        with pytest.raises(ValueError, match=r"Length of m_k"):
            getattr(eskin, method)(*resolved, np.array([3, 3, 3]))

    def test_pairwise_rejects_a_mismatched_m_k(self):
        eskin = _load_distance_class("eskin")()
        with pytest.raises(ValueError, match=r"Length of m_k"):
            eskin._compute_pairwise(self.X, m_k=np.array([3, 3, 3]))

    def test_distinct_counts_are_derived_from_both_inputs_when_omitted(self):
        """The default path, which counts the distinct values itself."""
        from distmeasures.utils.categorical_utils import (
            compute_eskin_similarity_scores,
            get_attribute_distinct_counts,
        )

        x = np.array([0, 1])
        y = np.array([1, 1])
        derived = compute_eskin_similarity_scores(x, y)
        explicit = compute_eskin_similarity_scores(
            x, y, get_attribute_distinct_counts(x, y)
        )
        np.testing.assert_allclose(derived, explicit)


# ---------------------------------------------------------------------------
# Minkowski exponent specialisations
# ---------------------------------------------------------------------------

class TestMinkowskiSpecialExponents:
    """p in {1, 2, inf} take shortcuts that must agree with the general formula."""

    A = np.array([1.0, 4.0, 2.0])
    B = np.array([3.0, 1.0, 5.0])
    ARRAY = np.array([[1.0, 4.0, 2.0], [0.0, 2.0, 7.0], [3.0, 3.0, 3.0]])

    @staticmethod
    def _general(x, y, p):
        return np.sum(np.abs(x - y) ** p) ** (1.0 / p)

    @pytest.mark.parametrize("p", [1.0, 2.0])
    def test_vector_shortcut_matches_the_general_formula(self, p):
        """_compute_array_to_array on 1-D input.

        Dispatch sends a 1-D pair to point-to-point, so this branch is only
        reachable directly - but it is the one the array path falls back on for
        a single row, and it has its own copy of the exponent shortcuts.
        """
        minkowski = _load_distance_class("minkowski")()
        got = minkowski._compute_array_to_array(self.A, self.B, p)
        assert float(got) == pytest.approx(self._general(self.A, self.B, p))

    def test_chebyshev_shortcut_matches_the_maximum(self):
        minkowski = _load_distance_class("minkowski")()
        got = minkowski._compute_array_to_array(self.A, self.B, np.inf)
        assert float(got) == pytest.approx(np.max(np.abs(self.A - self.B)))

    @pytest.mark.parametrize("p", [1.0, 2.0, np.inf, 3.0])
    def test_pairwise_rows_match_point_to_array(self, p):
        """The pairwise matrix comes from scipy's pdist, the rows from numpy;
        for every exponent they must be the same numbers."""
        matrix = get_distance("minkowski", self.ARRAY, p=p)
        for i, row in enumerate(self.ARRAY):
            np.testing.assert_allclose(
                matrix[i], get_distance("minkowski", row, self.ARRAY, p=p), rtol=1e-12)


# ---------------------------------------------------------------------------
# Mahalanobis covariance bookkeeping
# ---------------------------------------------------------------------------

class TestMahalanobisCovariance:

    X = RNG.random((40, 3))
    Y = RNG.random((40, 3))

    def _mahalanobis(self):
        return _load_distance_class("mahalanobis")()

    def test_regularization_is_added_to_a_supplied_covariance(self):
        """A caller-supplied matrix still gets the ridge term."""
        cov = np.cov(self.X, rowvar=False)
        plain = get_distance("mahalanobis", self.X, self.Y, cov=cov)
        ridged = get_distance("mahalanobis", self.X, self.Y, cov=cov, regularization=0.5)
        assert not np.allclose(plain, ridged)
        # A ridge shrinks the inverse, so every distance must come down.
        assert np.all(ridged < plain)

    @pytest.mark.parametrize(
        "mode,expected_rows",
        [("pairwise", 40), ("array_to_array", 40), ("no_such_mode", 40)],
    )
    def test_covariance_source_by_mode(self, mode, expected_rows):
        """With no y, every mode estimates from x alone."""
        chosen = self._mahalanobis()._prepare_data_for_covariance(self.X, None, mode)
        assert chosen.shape == (expected_rows, 3)

    def test_array_to_array_stacks_both_inputs(self):
        chosen = self._mahalanobis()._prepare_data_for_covariance(
            self.X, self.Y, "array_to_array"
        )
        assert chosen.shape == (80, 3)

    def test_two_vectors_go_through_the_scalar_return(self):
        """_compute_array_to_array on 1-D input returns a float, not an array."""
        cov = np.cov(self.X, rowvar=False)
        got = self._mahalanobis()._compute_array_to_array(self.X[0], self.X[1], cov)
        assert isinstance(got, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = get_distance("mahalanobis", self.X[0], self.X[1], cov=cov)
        assert got == pytest.approx(expected)

    def test_single_row_pairwise_can_return_its_covariance(self):
        result, cov = get_distance(
            "mahalanobis", np.array([1.0, 2.0, 3.0]), return_cov=True
        )
        assert result.shape == (1, 1) and result[0, 0] == 0.0
        assert cov.shape == (1, 1) and cov[0, 0] == 1.0

    def test_large_input_takes_the_chunked_pairwise_path(self):
        """Above 1000 samples the pairwise matrix is built in chunks.

        Kept small in the other dimension so the 1001x1001 result stays cheap;
        the point is which branch runs, and that it agrees with the direct one.
        """
        big = RNG.random((1001, 2))
        distances = get_distance("mahalanobis", big)
        assert distances.shape == (1001, 1001)
        # Loose for the reason test_boundary_paths sets out: a self-distance
        # obtained by taking the square root of a near-cancelling quadratic form
        # has a noise floor around sqrt(machine epsilon), and how much of it
        # survives depends on the BLAS.
        assert np.allclose(np.diag(distances), 0.0, atol=1e-6)
        assert np.allclose(distances, distances.T, atol=1e-6)


# ---------------------------------------------------------------------------
# Memory-strategy plumbing
# ---------------------------------------------------------------------------

class TestMemoryStrategyPlumbing:

    def test_an_impossible_budget_falls_back_to_one_row_chunks(self):
        """The discriminant guard in the chunk-size quadratic.

        Only a negative budget makes the quadratic have no real root, which no
        caller inside the package produces - it is a guard against a bad value
        arriving from configuration.
        """
        from distmeasures.utils.memory_utils import calculate_optimal_chunk_size_advanced

        assert calculate_optimal_chunk_size_advanced(100, 1, -1_000_000_000) == 1

    def test_a_normal_budget_gives_a_usable_chunk_size(self):
        from distmeasures.utils.memory_utils import calculate_optimal_chunk_size_advanced

        size = calculate_optimal_chunk_size_advanced(100, 4, 8 * 1024 ** 2)
        assert 1 <= size <= 100

    def test_large_chunks_trigger_the_collection_step(self):
        """Chunk pairs over 10 000 cells release memory between blocks."""
        from distmeasures.utils.memory_utils import symmetric_chunked_pairwise_computation

        data = RNG.random((240, 2))

        def block_distance(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        result = symmetric_chunked_pairwise_computation(
            data, block_distance, chunk_size=120
        )
        assert result.shape == (240, 240)
        np.testing.assert_allclose(result, block_distance(data, data), atol=1e-12)

    @pytest.mark.parametrize("use_symmetry", [True, False])
    @pytest.mark.parametrize("strategy", ["chunked", "memory_efficient"])
    def test_each_strategy_reaches_the_same_answer(self, monkeypatch, strategy, use_symmetry):
        """The dispatch in memory_efficient_pairwise, all four combinations.

        The strategy is forced rather than provoked with a small budget: the
        real chooser reads the host's free memory, which would make the branch
        taken depend on the machine.
        """
        from distmeasures.utils import memory_utils

        monkeypatch.setattr(
            memory_utils,
            "get_optimal_memory_strategy",
            lambda *a, **k: (strategy, {"chunk_size": 3, "max_memory_gb": 1.0}),
        )
        data = RNG.random((12, 2))

        def block_distance(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        result = memory_utils.memory_efficient_pairwise(
            data=data, point_distance_func=block_distance,
            max_memory_gb=1.0, use_symmetry=use_symmetry,
        )
        assert result.shape == (12, 12)
        np.testing.assert_allclose(result, block_distance(data, data), atol=1e-10)

    @pytest.mark.parametrize("factory", ["distance", "similarity"])
    def test_a_scalar_returning_callback_is_broadcast_across_the_row(self, factory):
        """Both block adapters accept a callback that returns a plain number.

        Every callback in the package returns an array, so the scalar arm only
        runs for a caller supplying their own - which is what the factories are
        for.
        """
        from distmeasures.utils.memory_utils import (
            create_pairwise_distance_func,
            create_pairwise_similarity_func,
        )

        create = (
            create_pairwise_distance_func if factory == "distance"
            else create_pairwise_similarity_func
        )
        block = create(lambda point, array: 2.5)
        result = block(RNG.random((4, 2)), RNG.random((3, 2)))
        assert result.shape == (4, 3)
        assert np.all(result == 2.5)


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------

class TestMathHelpers:

    def test_safe_log10_refuses_a_value_the_offset_cannot_rescue(self):
        from distmeasures.utils.math_utils import safe_log10

        with pytest.raises(ValueError, match="too negative"):
            safe_log10(np.array([1.0, -5.0]), epsilon=1e-10)

    def test_safe_log10_returns_an_array_for_array_input(self):
        from distmeasures.utils.math_utils import safe_log10

        got = safe_log10(np.array([1.0, 10.0, 100.0]), epsilon=1e-12)
        assert isinstance(got, np.ndarray)
        np.testing.assert_allclose(got, [0.0, 1.0, 2.0], atol=1e-10)

    def test_safe_log10_returns_a_float_for_scalar_input(self):
        from distmeasures.utils.math_utils import safe_log10

        assert isinstance(safe_log10(10.0, epsilon=1e-12), float)

    @pytest.mark.parametrize(
        "L,b,expected",
        [
            (np.array(2.0), np.array([4.0, 6.0]), [2.0, 3.0]),
            (np.array([[4.0]]), np.array([8.0]), [2.0]),
        ],
    )
    def test_triangular_solve_handles_degenerate_shapes(self, L, b, expected):
        """A 0-d or 1x1 left-hand side is a division, not a substitution loop."""
        from distmeasures.utils.math_utils import solve_triangular_lower

        np.testing.assert_allclose(np.ravel(solve_triangular_lower(L, b)), expected)

    def test_scalar_covariance_quadratic_form(self):
        """A one-feature problem stores the covariance as a bare number."""
        from distmeasures.utils.math_utils import cholesky_solve_distances

        one_dimensional = cholesky_solve_distances(np.array(4.0), np.array([2.0, 2.0]))
        assert float(one_dimensional) == pytest.approx(8.0 / 4.0)

        stacked = cholesky_solve_distances(
            np.array(4.0), np.array([[2.0, 2.0], [0.0, 4.0]])
        )
        np.testing.assert_allclose(stacked, [2.0, 4.0])


# ---------------------------------------------------------------------------
# Correlation metrics on degenerate input
# ---------------------------------------------------------------------------

class TestCorrelationDegenerateInput:
    """A constant vector has no variance, so correlation is undefined."""

    def test_pearson_of_a_constant_vector_is_nan(self):
        assert np.isnan(get_distance("pearson", np.array([2.0, 2.0, 2.0]))[0, 0])

    def test_pearson_of_a_single_element_is_nan(self):
        assert np.isnan(get_distance("pearson", np.array([7.0]))[0, 0])

    def test_rounding_residue_is_not_mistaken_for_variance(self):
        """[0.1, 0.1, 0.1] centres to residues of 1e-17, not zeros.

        A test on the standard deviation sees spread there and reports a
        correlation for a vector that has none; constancy is decided on the
        raw values instead.
        """
        assert np.isnan(get_distance("pearson", [0.1, 0.1, 0.1], [1.0, 2.0, 4.0]))

    @pytest.mark.parametrize("name", ["pearson", "correlation"])
    def test_a_single_feature_leaves_every_pair_undefined(self, name):
        """One column per row means no spread to correlate."""
        result = get_distance(name, np.array([[1.0], [2.0], [3.0]]))
        assert result.shape == (3, 3)
        assert np.isnan(result).all()

    @pytest.mark.parametrize("name", ["pearson", "correlation"])
    def test_point_to_array_requires_a_two_dimensional_array(self, name):
        """Point-to-array takes a 2-D array: the validation rejects a 1-D one
        before any computation runs."""
        metric = _load_distance_class(name)()
        with pytest.raises(ValueError, match="Array must be 2-dimensional"):
            metric._compute_point_to_array(
                np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 7.0])
            )

    @pytest.mark.parametrize("name", ["pearson", "correlation"])
    def test_mismatched_lengths_are_rejected(self, name):
        with pytest.raises(ValueError, match="Vector length mismatch"):
            get_distance(name, np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))

    def test_a_non_finite_row_is_undefined(self):
        data = np.array([[1.0, 2.0, 3.0], [1.0, np.inf, 3.0], [2.0, 1.0, 4.0]])
        result = get_distance("pearson", data)
        assert np.isnan(result[1]).all() and np.isnan(result[:, 1]).all()
        assert result[0, 0] == 1.0 and result[2, 2] == 1.0

    def test_pearson_pairwise_sets_its_own_diagonal(self):
        data = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0], [2.0, 1.0, 4.0]])
        result = _load_distance_class("pearson")()._compute_pairwise(data)
        assert result[0, 0] == 1.0
        assert np.isnan(result[1, 1]), "the constant row correlates with nothing, itself included"
        assert result[2, 2] == 1.0

    def test_the_module_level_correlation_function(self):
        """The public alias, as opposed to reaching it through the registry."""
        from distmeasures.angular.correlation_distance import correlation_distance

        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.0, 4.0, 7.0])
        assert correlation_distance(x, y) == pytest.approx(get_distance("correlation", x, y))

    def test_the_module_level_lin_normalized_function(self):
        from distmeasures.categorical.lin import lin_normalized_similarity

        x = np.array([[0, 1], [1, 0], [0, 0]])
        assert lin_normalized_similarity(x, x) == pytest.approx(
            get_distance("lin_normalized", x, x)
        )


# ---------------------------------------------------------------------------
# Missing values in the categorical family
# ---------------------------------------------------------------------------

class TestAllMissingCategoricalRows:
    """A row of -1 has nothing to compare, so its similarity is undefined."""

    ALL_MISSING = np.array([-1, -1, -1])

    @pytest.mark.parametrize(
        "name", ["match_mismatch", "overlap_coefficient", "smirnov", "lin",
                 "goodall", "gambaryan", "iof", "of", "eskin", "gower_categorical"],
    )
    def test_a_single_all_missing_row_is_undefined(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = get_distance(name, self.ALL_MISSING)
        assert result.shape == (1, 1)
        assert np.isnan(result[0, 0]), f"{name} scored a row with no observed values"

    @pytest.mark.parametrize("name", ["match_mismatch", "overlap_coefficient"])
    def test_an_all_missing_row_is_undefined_against_itself_in_a_matrix(self, name):
        data = np.array([[0, 1, 0], [-1, -1, -1], [1, 0, 1]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = get_distance(name, data)
        assert np.isnan(result[1, 1])
        assert not np.isnan(result[0, 0])

    def test_an_attribute_no_sample_observes_is_skipped(self):
        """A frequency dict that sums to zero contributes nothing.

        compute_attribute_frequencies never produces one, so the guard is only
        visible when the dicts are supplied by the caller - which is the whole
        reason they can be.
        """
        from distmeasures.utils.categorical_utils import (
            compute_of_scores,
            compute_smirnov_scores,
        )

        x = np.array([0, 1])
        empty_second = {0: {0: 2, 1: 2}, 1: {}}
        zero_second = {0: {0: 2, 1: 2}, 1: {0: 0, 1: 0}}
        for scorer in (compute_of_scores, compute_smirnov_scores):
            np.testing.assert_allclose(
                scorer(x, x, empty_second), scorer(x, x, zero_second),
                err_msg=f"{scorer.__name__} counted an unobserved attribute",
            )


# ---------------------------------------------------------------------------
# Distributions and information theory
# ---------------------------------------------------------------------------

class TestDistributionEdges:

    def test_a_zero_sum_column_normalises_to_uniform(self):
        """The axis=0 half of the zero-sum rescue; axis=1 is the common one."""
        with pytest.warns(UserWarning, match="zero-sum"):
            result = dio.normalize_distribution(
                np.array([[1.0, 0.0], [3.0, 0.0]]), axis=0
            )
        np.testing.assert_allclose(result[:, 0], [0.25, 0.75])
        np.testing.assert_allclose(result[:, 1], [0.5, 0.5])

    def test_bhattacharyya_coefficient_requires_matching_shapes(self):
        from distmeasures.utils.distribution_utils import compute_bhattacharyya_coefficient

        with pytest.raises(ValueError, match="shapes must match"):
            compute_bhattacharyya_coefficient(np.array([0.5, 0.5]), np.array([1.0]))

    DISJOINT_P = np.array([1.0, 0.0, 0.0])
    DISJOINT_Q = np.array([0.0, 0.5, 0.5])

    def test_disjoint_distributions_are_infinitely_far_apart(self):
        """Zero overlap gives a coefficient of 0, and -log 0 is infinite."""
        assert np.isinf(get_distance("bhattacharyya", self.DISJOINT_P, self.DISJOINT_Q))

    def test_disjoint_distributions_paired_row_wise(self):
        """The 1-D arm of _compute_array_to_array, reached by calling it directly."""
        metric = _load_distance_class("bhattacharyya")()
        result = metric._compute_array_to_array(self.DISJOINT_P, self.DISJOINT_Q)
        assert result.shape == (1,)
        assert np.isinf(result[0])

    def test_disjoint_distributions_in_the_chunked_callback(self):
        metric = _load_distance_class("bhattacharyya")()
        array = np.array([[0.0, 0.5, 0.5], [0.5, 0.25, 0.25]])
        result = metric._point_to_array_func(self.DISJOINT_P, array)
        assert np.isinf(result[0])
        assert np.isfinite(result[1])

    def test_disjoint_distributions_against_an_array(self):
        array = np.array([[0.0, 0.5, 0.5], [0.5, 0.25, 0.25]])
        result = get_distance("bhattacharyya", self.DISJOINT_P, array)
        assert np.isinf(result[0])
        assert np.isfinite(result[1])

    def test_kl_array_to_point_checks_its_shapes(self):
        kl = _load_distance_class("kullback_leibler")()
        with pytest.raises(ValueError, match=r"Expected P.ndim=2"):
            kl._compute_array_to_point(np.array([0.5, 0.5]), np.array([0.5, 0.5]))
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            kl._compute_array_to_point(
                np.array([[0.5, 0.5], [0.2, 0.8]]), np.array([0.3, 0.3, 0.4])
            )


class TestInformationEdges:

    def test_entropy_requires_a_flat_non_empty_sample(self):
        from distmeasures.utils.information_utils import compute_entropy_from_samples

        with pytest.raises(ValueError, match="must be 1D"):
            compute_entropy_from_samples(np.array([[0, 1], [1, 0]]))
        with pytest.raises(ValueError, match="cannot be empty"):
            compute_entropy_from_samples(np.array([]))

    def test_normalised_variation_of_information_of_two_constants_is_zero(self):
        """Both entropies vanish, so the normaliser would be 0/0."""
        from distmeasures.utils.information_utils import compute_variation_of_information

        constant = np.array([3, 3, 3, 3])
        assert compute_variation_of_information(constant, constant, normalize=True) == 0.0

    def test_compression_distance_of_two_empty_inputs_is_zero(self):
        """Nothing to compress means no size to divide by."""
        from distmeasures.utils.information_utils import compute_ncd

        assert compute_ncd(b"", b"", lambda data: b"") == 0.0

    @pytest.mark.parametrize(
        "name", ["mutual_information", "variation_of_information", "joint_entropy"]
    )
    def test_pairwise_over_rows_transposes_the_sample_matrix(self, name):
        """axis=1 treats rows as variables.

        The public entry point resolves the axis before this runs, so the
        transpose is exercised through the pairwise method itself; the result
        must match feeding it the transposed matrix directly.
        """
        metric = _load_distance_class(name)()
        data = np.array([[0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]])
        by_row = metric._compute_pairwise(data, axis=1)
        by_column = metric._compute_pairwise(data.T, axis=0)
        np.testing.assert_allclose(by_row, by_column)

    @pytest.mark.parametrize("name", ["mutual_information", "variation_of_information"])
    def test_pairwise_rejects_more_than_two_dimensions(self, name):
        with pytest.raises(ValueError, match="takes 1-D or 2-D arrays"):
            get_distance(name, np.zeros((2, 2, 2)))

    def test_normalised_self_information_is_one(self):
        metric = _load_distance_class("mutual_information")()
        result = metric._compute_pairwise(np.array([0, 1, 0, 1]), normalize="arithmetic")
        assert result.shape == (1, 1)
        assert result[0, 0] == 1.0


# ---------------------------------------------------------------------------
# Learned metrics
# ---------------------------------------------------------------------------

class TestLearnedMetricGuards:

    X = RNG.random((30, 4))
    LABELS = np.array([0] * 15 + [1] * 15)

    def _fitted(self, name):
        metric = _load_distance_class(name)()
        metric.fit(self.X, self.LABELS)
        return metric

    @pytest.mark.parametrize("name", ["lmnn", "nca", "rca"])
    @pytest.mark.parametrize("shape", [(3,), (5, 3)])
    def test_a_wrong_feature_count_is_rejected(self, name, shape):
        with pytest.raises(ValueError, match="features, expected 4"):
            self._fitted(name)._validate_compute_input(np.zeros(shape))

    def test_lmnn_rejects_shapes_it_cannot_pair_up(self):
        """Three dimensions clear the feature check but match no computation mode."""
        stacked = np.zeros((2, 2, 4))
        with pytest.raises(ValueError, match="Unsupported input shapes"):
            self._fitted("lmnn").compute(stacked, stacked)

    @pytest.mark.parametrize("name", ["lmnn", "nca", "rca"])
    def test_pairwise_over_columns_transposes_first(self, name):
        """axis=1 inside the pairwise method.

        compute() refuses axis=1 for a fitted learned metric - that refusal is
        tested separately - so this is the only way to show the transpose does
        what it says.
        """
        metric = self._fitted(name)
        data = RNG.random((4, 4))
        np.testing.assert_allclose(
            metric._compute_pairwise(data, axis=1),
            metric._compute_pairwise(data.T, axis=0),
        )

    def test_local_metric_falls_back_to_the_region_of_x(self):
        """An input of more than two dimensions matches no shaped branch.

        One flat point, one point against many, and row-wise arrays are each
        handled above; anything else lands on the fallback, which picks the
        region x belongs to and hands the call to that region's metric. Every
        base metric a region can hold is a learned one, and those reject a 3-D
        input - so what the fallback does is visible in where the refusal comes
        from: the region's metric, having been reached, rather than the local
        metric's own shape dispatch.
        """
        metric = self._fitted("local")
        stacked = self.X[0].reshape(1, 1, 4)

        region = metric._get_region(stacked)
        assert 0 <= region < len(metric.region_metrics_)

        with pytest.raises(ValueError, match="Unsupported input shapes"):
            metric.compute(stacked, self.X[1])

    def test_kernel_distance_between_two_points(self):
        """The 1-D/1-D arm of the whitened-space distance."""
        metric = self._fitted("kernel")
        a, b = metric.transform(self.X[:2])
        assert metric._compute_euclidean_dist(a, b) == pytest.approx(
            float(np.linalg.norm(a - b))
        )

    def test_kernel_distance_of_an_unshaped_pair_falls_back_to_a_flat_norm(self):
        """Anything but the four named shape pairs collapses to one number."""
        metric = self._fitted("kernel")
        stacked = np.ones((2, 2, 2))
        assert metric._compute_euclidean_dist(stacked, stacked) == 0.0

    def test_a_self_referencing_neighbour_is_skipped(self):
        """Both LMNN loops drop a neighbour index equal to the point's own.

        find_target_neighbors never emits one, so a hand-built table is the
        only way to reach the guard - and without it a point would be pulled
        towards itself, contributing a zero distance to every term.
        """
        from distmeasures.utils.learned_utils import (
            compute_triplet_loss,
            compute_pull_gradient,
        )

        X = RNG.random((6, 3))
        labels = np.array([0, 0, 0, 1, 1, 1])
        L = np.eye(3)
        self_referencing = np.array([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3]])
        without_self = np.array([[1, 2], [1, 2], [0, 1], [4, 5], [4, 5], [3, 4]])

        loss_with_self, triplets_with_self = compute_triplet_loss(
            X, L, self_referencing, labels
        )
        loss_plain, _ = compute_triplet_loss(X, L, without_self, labels)
        assert np.isfinite(loss_with_self)
        assert loss_with_self != loss_plain, "the self index was counted, not dropped"
        assert all(i != j for i, j, _ in triplets_with_self), (
            "no triplet may pair a point with itself"
        )

        gradient = compute_pull_gradient(X, L, self_referencing)
        assert gradient.shape == L.shape
        assert np.all(np.isfinite(gradient))

    def test_a_kernel_matrix_against_itself(self):
        """Y defaults to X, the Gram-matrix case."""
        from distmeasures.utils.learned_utils import pairwise_kernels

        X = RNG.random((5, 3))
        np.testing.assert_allclose(
            pairwise_kernels(X, None, metric="linear"),
            pairwise_kernels(X, X, metric="linear"),
        )


# ---------------------------------------------------------------------------
# Remaining one-offs
# ---------------------------------------------------------------------------

class TestAbstractBaseDeclarations:
    """The two methods BaseDistance declares and leaves to its subclasses.

    Both are abstract, so no instance reaches their bodies through ordinary
    use; invoking them unbound is what shows they are declarations with nothing
    behind them, rather than a default a subclass might inherit by accident.
    """

    def test_the_name_property_has_no_implementation(self):
        from distmeasures.base import BaseDistance

        assert BaseDistance.name.fget(object()) is None

    def test_the_compute_method_has_no_implementation(self):
        from distmeasures.base import BaseDistance

        assert BaseDistance.compute(object(), np.array([1.0])) is None

    def test_the_class_cannot_be_instantiated_directly(self):
        from distmeasures.base import BaseDistance

        with pytest.raises(TypeError, match="abstract"):
            BaseDistance()


class TestAssortedGuards:

    def test_categorical_input_must_be_an_array_or_a_path(self):
        for bad in (42, 3.5, {"a": 1}):
            with pytest.raises(TypeError, match="must be numpy array or file path"):
                dio.prepare_categorical_data(bad)
        with pytest.raises(TypeError, match="y must be"):
            dio.prepare_categorical_data(np.array([[0, 1]]), 42)

    def test_summing_over_the_last_axis_of_a_stacked_array(self):
        """Three dimensions reach the general branch of the summing helper."""
        from distmeasures.utils.binary_utils import _sum_along_last_axis

        cube = np.ones((2, 3, 4), dtype=np.uint8)
        np.testing.assert_array_equal(_sum_along_last_axis(cube), np.full((2, 3), 4))

    @pytest.mark.parametrize(
        "x_shape,y_shape", [((2, 2, 2), (2, 2, 2)), ((2, 2, 2), (3,)), ((), ())]
    )
    def test_cosine_similarity_rejects_shapes_it_cannot_align(self, x_shape, y_shape):
        """The rejection comes from dot_product, which runs first.

        safe_cosine_similarity used to repeat the same guard underneath, with
        the same message, where nothing could reach it.
        """
        from distmeasures.utils.angular_utils import safe_cosine_similarity

        with pytest.raises(ValueError, match="Unsupported input dimensions"):
            safe_cosine_similarity(np.ones(x_shape), np.ones(y_shape))

    def test_computation_mode_rejects_shapes_it_cannot_classify(self):
        from distmeasures.utils.preprocessing import get_computation_mode

        with pytest.raises(ValueError, match="Unsupported input dimensions"):
            get_computation_mode(np.ones((2, 2, 2)), np.ones((2, 2, 2)), 0)

    def test_row_normalisation_leaves_ordinary_rows_alone(self):
        from distmeasures.utils.angular_utils import normalize_vectors_safe

        vectors = np.array([[3.0, 4.0], [0.0, 0.0], [1e-8, 0.0]])
        normalized = normalize_vectors_safe(vectors, axis=1)
        assert np.linalg.norm(normalized[0]) == pytest.approx(1.0, abs=1e-12)
        assert np.all(normalized[1] == 0.0), "a zero vector has no direction to keep"
        assert np.linalg.norm(normalized[2]) == pytest.approx(1.0, abs=1e-12)

    def test_row_normalisation_repairs_a_drifted_norm(self, monkeypatch):
        """The corrective divide that ordinary arithmetic never asks for.

        Dividing a row by its own norm leaves the result within about 2e-16 of
        unit length - a search over several thousand random rows found none
        worse - so nothing reaches the 1e-14 the guard reacts to. Understating
        the norms fed to the division manufactures the drift; what is under
        test is that the pass afterwards removes it.
        """
        from distmeasures.utils.angular_utils import normalize_vectors_safe

        true_norm = np.linalg.norm

        def understated(a, *args, **kwargs):
            value = true_norm(a, *args, **kwargs)
            # Only the initial per-row pass takes keepdims; the verification
            # call inside the fix-up measures the row honestly.
            return value * (1 - 1e-9) if kwargs.get("keepdims") else value

        monkeypatch.setattr(np.linalg, "norm", understated)
        normalized = normalize_vectors_safe(np.array([[3.0, 4.0], [1.0, 1.0]]), axis=1)
        monkeypatch.undo()

        for row in normalized:
            assert np.linalg.norm(row) == pytest.approx(1.0, abs=1e-12)

    def test_graph_edges_cannot_be_read_from_a_non_mapping(self):
        from distmeasures.utils.structure_utils import default_get_edges

        with pytest.raises(TypeError, match="Cannot extract edges"):
            default_get_edges(["A", "B"])

    @pytest.mark.parametrize("method", ["_compute_point_to_point", "_compute_array_to_array"])
    def test_dice_of_two_empty_sets_is_a_perfect_match(self, method):
        """Neither side sets an attribute, so the denominator vanishes.

        Both flat entry points answer 1.0 - two empty sets agree completely -
        rather than dividing 0 by 0.
        """
        dice = _load_distance_class("dice")()
        empty = np.zeros(4, dtype=bool)
        assert float(getattr(dice, method)(empty, empty)) == 1.0

    def test_mountford_reports_zero_when_its_denominator_underflows(self):
        """The general case with a denominator too small to divide by.

        0.5(ab + ac) + bc is positive whenever the general case applies, so the
        only way past the validity check is for the products to underflow -
        which counts cannot do, but the formula helper takes floats.
        """
        mountford = _load_distance_class("mountford")()
        tiny = np.array([1e-10])
        result = mountford._compute_mountford_safe(
            tiny, tiny, np.array([0.0]), np.array([5.0])
        )
        assert result.shape == (1,)
        assert result[0] == 0.0

    def test_mountford_divides_normally_when_the_denominator_is_usable(self):
        """The positive control for the test above."""
        mountford = _load_distance_class("mountford")()
        result = mountford._compute_mountford_safe(
            np.array([2.0]), np.array([1.0]), np.array([1.0]), np.array([4.0])
        )
        assert result[0] == pytest.approx(2.0 / (0.5 * (2.0 + 2.0) + 1.0))

    @pytest.mark.parametrize("name", ["mountford", "sokal_sneath_iii"])
    def test_zero_attribute_guard_on_a_flat_pair(self, name):
        """The 1-D arm of _compute_array_to_array, distinct from the 2-D one."""
        metric = _load_distance_class(name)()
        empty = np.zeros(0, dtype=bool)
        with pytest.warns(UserWarning, match="zero attributes"):
            result = metric._compute_array_to_array(empty, empty)
        assert np.isnan(result)

    def test_seuclidean_of_two_vectors_returns_a_float(self):
        """The 1-D arm of _compute_array_to_array."""
        seuclidean = _load_distance_class("seuclidean")()
        V = np.array([1.0, 4.0, 9.0])
        got = seuclidean._compute_array_to_array(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0]), V
        )
        assert isinstance(got, float)
        assert got == pytest.approx(np.sqrt(1 / 1 + 4 / 4 + 9 / 9))

    def test_a_metric_without_a_stated_formula_reports_none(self, monkeypatch):
        """The demo quotes a Formula: line and never guesses one.

        Every registered metric states one today, so the absent case needs a
        stand-in - and it is worth keeping, because guessing from a docstring
        was tried and produced variable glossaries dressed up as formulas.
        """
        import importlib

        # distmeasures exports demo() the function, which shadows the submodule
        # of the same name on the package.
        demo_module = importlib.import_module("distmeasures.demo")

        class Undocumented:
            """A metric whose docstring says nothing about how it is computed."""

        monkeypatch.setitem(
            demo_module.DISTANCE_REGISTRY, "undocumented",
            ("stand_in_module", "Undocumented"),
        )
        monkeypatch.setattr(
            demo_module.importlib, "import_module",
            lambda path: type("StandIn", (), {"Undocumented": Undocumented}),
        )
        assert demo_module._formula_for("undocumented") is None
