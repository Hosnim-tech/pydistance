# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for the utility modules' validation, warning and variant branches.

The per-family suites drive these helpers through the metrics that use them,
which only ever takes the happy path. Everything here needs an argument the
metrics never produce: a malformed shape, an unknown option name, a degenerate
distribution, or a base other than the default.
"""

import warnings

import numpy as np
import pytest

from distmeasures.utils.distribution_utils import (
    add_smoothing,
    compute_bhattacharyya_coefficient,
    compute_distribution_summary,
    is_valid_distribution,
    normalize_distribution,
    safe_chi_square_ratio,
    safe_log_ratio,
    safe_ratio_with_min,
    validate_distribution,
    validate_distribution_pair,
)
from distmeasures.utils.information_utils import (
    compute_contingency_table,
    compute_entropy,
    compute_entropy_from_samples,
    compute_joint_entropy,
    compute_mutual_information,
    compute_ncd,
    compress_data,
    validate_discrete_samples,
)
from distmeasures.utils.structure_utils import (
    check_empty_sequences,
    normalize_sequence,
    validate_sequence_input,
    validate_sequence_pair,
    validate_sequences_for_pairwise,
)


class TestDistributionValidation:

    def test_rejects_three_dimensional(self):
        with pytest.raises(ValueError, match="must be 1D or 2D"):
            validate_distribution(np.ones((2, 2, 2)) / 8)

    def test_rejects_negative_values(self):
        with pytest.raises(ValueError):
            validate_distribution(np.array([0.5, 0.7, -0.2]))

    def test_rejects_rows_not_summing_to_one(self):
        with pytest.raises(ValueError, match="sum to 1"):
            validate_distribution(np.array([0.2, 0.2, 0.2]))

    def test_accepts_two_dimensional_stack(self):
        validate_distribution(np.array([[0.5, 0.5], [0.25, 0.75]]))

    def test_named_in_the_error(self):
        with pytest.raises(ValueError, match="MyDist"):
            validate_distribution(np.array([0.2, 0.2]), name="MyDist")

    def test_pair_must_agree_in_shape(self):
        with pytest.raises(ValueError):
            validate_distribution_pair(np.array([0.5, 0.5]),
                                       np.array([0.3, 0.3, 0.4]))

    def test_is_valid_distribution_reports_without_raising(self):
        assert is_valid_distribution(np.array([0.5, 0.5]))
        assert not is_valid_distribution(np.array([0.5, 0.2]))
        assert not is_valid_distribution(np.array([-0.5, 1.5]))


class TestNormalizeDistribution:

    def test_one_dimensional(self):
        np.testing.assert_allclose(normalize_distribution([50, 30, 20]),
                                   [0.5, 0.3, 0.2])

    def test_two_dimensional_defaults_to_rows(self):
        result = normalize_distribution([[1, 1], [1, 3]])
        np.testing.assert_allclose(result.sum(axis=1), 1.0)

    def test_axis_zero_normalizes_columns(self):
        result = normalize_distribution([[1, 2], [3, 4]], axis=0)
        np.testing.assert_allclose(result.sum(axis=0), 1.0)

    def test_zero_sum_row_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            normalize_distribution([[0, 0], [1, 1]])
        assert any("zero-sum" in str(w.message) for w in caught)

    def test_epsilon_removes_exact_zeros(self):
        result = normalize_distribution([100, 0, 0], epsilon=1e-10)
        assert (result > 0).all()

    def test_rejects_three_dimensional(self):
        with pytest.raises(ValueError, match="Only 1D and 2D"):
            normalize_distribution(np.ones((2, 2, 2)))

    def test_rejects_negative_input(self):
        with pytest.raises(ValueError):
            normalize_distribution([1.0, -1.0])


class TestSmoothing:

    def test_additive(self):
        result = add_smoothing([1.0, 0.0, 0.0], epsilon=0.1, method="additive")
        assert (result > 0).all()

    def test_unknown_method_rejected(self):
        with pytest.raises(ValueError, match="Unknown smoothing method"):
            add_smoothing([1.0, 0.0], method="nonsense")


class TestDistributionHelpers:

    def test_summary_reports_shape_and_totals(self):
        summary = compute_distribution_summary(np.array([[0.5, 0.5], [0.2, 0.8]]))
        assert isinstance(summary, dict)
        assert summary

    def test_bhattacharyya_coefficient_of_identical_is_one(self):
        p = np.array([0.25, 0.25, 0.5])
        assert compute_bhattacharyya_coefficient(p, p) == pytest.approx(1.0)

    def test_safe_log_ratio_covers_its_four_documented_cases(self):
        """p=0 contributes nothing; p>0 against q=0 is infinite divergence,
        which is the mathematically right answer for KL, not an oversight."""
        p = np.array([0.0, 0.0, 0.5, 0.5])
        q = np.array([0.0, 0.5, 0.0, 0.5])
        result = safe_log_ratio(p, q)
        assert result[0] == 0.0            # p=0, q=0
        assert result[1] == 0.0            # p=0, q>0
        assert np.isinf(result[2])         # p>0, q=0
        assert result[3] == pytest.approx(0.0)   # p=q

    @pytest.mark.parametrize("base,expected", [("e", np.log(2)), ("2", 1.0),
                                               ("10", np.log10(2))])
    def test_safe_log_ratio_bases(self, base, expected):
        result = safe_log_ratio(np.array([0.5]), np.array([0.25]), base=base)
        assert result[0] == pytest.approx(expected)

    def test_safe_log_ratio_rejects_unknown_base(self):
        with pytest.raises(ValueError, match="Unknown base"):
            safe_log_ratio(np.array([0.5]), np.array([0.5]), base="7")

    def test_safe_ratio_with_min_avoids_zero_denominator(self):
        result = safe_ratio_with_min(np.array([0.5, 0.5]), np.array([0.0, 0.5]))
        assert np.all(np.isfinite(result))

    def test_safe_chi_square_ratio_avoids_zero_denominator(self):
        result = safe_chi_square_ratio(np.array([0.5, 0.5]), np.array([0.0, 0.5]))
        assert np.all(np.isfinite(result))


class TestInformationUtils:

    @pytest.mark.parametrize("base,expected", [
        ("e", np.log(2)), ("2", 1.0), ("10", np.log10(2)),
    ])
    def test_entropy_in_each_base(self, base, expected):
        assert compute_entropy(np.array([1, 1]), base=base) == pytest.approx(expected)

    def test_entropy_rejects_unknown_base(self):
        with pytest.raises(ValueError, match="Unknown base"):
            compute_entropy(np.array([1, 1]), base="7")

    def test_joint_entropy_rejects_unknown_base(self):
        with pytest.raises(ValueError, match="Unknown base"):
            compute_joint_entropy(np.array([[1, 1], [1, 1]]), base="7")

    def test_joint_entropy_rejects_one_dimensional(self):
        with pytest.raises(ValueError, match="must be 2D"):
            compute_joint_entropy(np.array([1, 2, 3]))

    def test_joint_entropy_rejects_negative_counts(self):
        with pytest.raises(ValueError, match="non-negative"):
            compute_joint_entropy(np.array([[1, -1], [1, 1]]))

    def test_samples_must_be_one_dimensional(self):
        with pytest.raises(ValueError, match="must be 1D"):
            validate_discrete_samples(np.array([1, 2]), np.array([[1], [2]]))

    def test_samples_must_agree_in_length(self):
        with pytest.raises(ValueError):
            validate_discrete_samples(np.array([1, 2, 3]), np.array([1, 2]))

    def test_contingency_table_shape(self):
        table, x_vals, y_vals = compute_contingency_table(
            np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]))
        assert table.shape == (len(x_vals), len(y_vals))
        assert table.sum() == 4

    @pytest.mark.parametrize("scheme", ["arithmetic", "geometric", "min", "max"])
    def test_each_normalization_scheme(self, scheme):
        rng = np.random.default_rng(0)
        x = rng.integers(0, 3, 200)
        y = rng.integers(0, 3, 200)
        value = compute_mutual_information(x, y, normalize=scheme)
        assert 0.0 <= value <= 1.0 + 1e-9

    @pytest.mark.parametrize("scheme", ["arithmetic", "geometric", "min", "max"])
    def test_normalization_with_constant_labels(self, scheme):
        """Both entropies are zero, so every scheme divides by zero and must
        fall back rather than raise."""
        constant = np.zeros(50, dtype=int)
        assert compute_mutual_information(constant, constant, normalize=scheme) == 0.0

    def test_unknown_normalization_rejected(self):
        x = np.array([0, 1, 0, 1])
        with pytest.raises(ValueError, match="Unknown normalization"):
            compute_mutual_information(x, x, normalize="nonsense")

    def test_entropy_from_samples_of_constant_is_zero(self):
        assert compute_entropy_from_samples(np.zeros(20, dtype=int)) == pytest.approx(0.0)


class TestNormalizedCompressionDistance:

    def test_identical_inputs_are_near_zero(self):
        text = "the quick brown fox " * 10
        assert compute_ncd(text, text) < 0.3

    def test_different_inputs_are_larger(self):
        a = "aaaaaaaaaaaaaaaaaaaa" * 10
        b = "zxcvbnmqwertyuiop" * 10
        assert compute_ncd(a, b) > compute_ncd(a, a)

    @pytest.mark.parametrize("value", [b"bytes", "text", [1, 2, 3], np.array([1, 2])])
    def test_accepts_several_input_types(self, value):
        assert compress_data(value) > 0


class TestSequenceValidation:

    def test_rejects_none(self):
        with pytest.raises((TypeError, ValueError)):
            validate_sequence_input(None)

    def test_rejects_multidimensional_array(self):
        with pytest.raises((TypeError, ValueError)):
            validate_sequence_input(np.ones((2, 2)))

    def test_accepts_string_list_and_1d_array(self):
        validate_sequence_input("abc")
        validate_sequence_input([1, 2, 3])
        validate_sequence_input(np.array([1, 2, 3]))

    def test_pair_validation(self):
        validate_sequence_pair("abc", "abd")
        with pytest.raises((TypeError, ValueError)):
            validate_sequence_pair("abc", None)

    def test_normalize_sequence_forms(self):
        assert normalize_sequence("abc") == ["a", "b", "c"]
        assert normalize_sequence([1, 2]) == [1, 2]
        assert normalize_sequence(np.array([1, 2])) == [1, 2]

    def test_empty_sequences_detected(self):
        assert check_empty_sequences("", "abc") is not False

    def test_pairwise_collection_rejects_none(self):
        with pytest.raises(TypeError, match="cannot be None"):
            validate_sequences_for_pairwise(None)

    def test_pairwise_collection_accepts_a_list(self):
        assert len(validate_sequences_for_pairwise(["ab", "cd"])) == 2


class TestASingularCovarianceDoesNotProduceNaN:
    """np.linalg.inv not raising is not the same as np.linalg.inv working.

    LAPACK raises LinAlgError only for an exactly zero pivot. A matrix that is
    singular to working precision usually inverts without complaint, returning
    entries of order 1/eps; the quadratic form built from those is dominated by
    rounding and comes out negative, so the caller's square root yields NaN.

    For example, Mahalanobis over four samples of five features gives a
    covariance of rank 3 and condition number 1e17, and without a condition
    check the point-to-array row comes out as [nan nan nan nan]. Waiting for
    an exception does not catch it, because none is raised.
    """

    @staticmethod
    def _rank_deficient():
        """Four samples in five dimensions: rank 3, condition number ~1e17."""
        return np.array([
            [0.878, 1.301, 1.446, 0.615, 1.032],
            [1.357, 1.471, 0.542, 1.056, 0.530],
            [1.134, 0.649, 1.100, 1.292, 1.192],
            [0.528, 0.979, 1.085, 0.648, 0.644],
        ])

    def test_the_matrix_really_is_the_awkward_case(self):
        """Guards the fixture: inv must not raise, or this proves nothing."""
        cov = np.cov(self._rank_deficient().T)
        assert np.linalg.matrix_rank(cov) < cov.shape[0]
        assert np.linalg.cond(cov) > 1e15
        np.linalg.inv(cov)  # must NOT raise; that is the whole point

    def test_point_to_array_is_finite(self):
        from distmeasures import get_distance
        y = self._rank_deficient()
        x = np.array([0.810, 0.800, 0.778, 0.757, 0.843])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = np.asarray(get_distance("mahalanobis", x, y))
        assert np.all(np.isfinite(d)), f"expected finite distances, got {d}"
        assert np.all(d >= 0)
        # sqrt of the pseudo-inverse quadratic forms
        np.testing.assert_allclose(
            d, [2.617546, 2.118719, 1.823373, 0.869646], rtol=1e-5)

    def test_pairwise_is_finite(self):
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pw = np.asarray(get_distance("mahalanobis", self._rank_deficient()))
        assert np.all(np.isfinite(pw)), f"NaN in the pairwise matrix:\n{pw}"
        np.testing.assert_allclose(np.diag(pw), 0.0, atol=1e-9)

    def test_the_substitution_is_reported(self):
        """Silently returning a pseudo-inverse answer would be its own defect."""
        from distmeasures import get_distance
        y = self._rank_deficient()
        with pytest.warns(UserWarning, match="pseudo-inverse"):
            get_distance("mahalanobis", np.array([0.81, 0.8, 0.778, 0.757, 0.843]), y)


class TestInvertCovarianceBranches:
    """The three ways invert_covariance can be asked for an inverse."""

    def test_a_well_conditioned_matrix_uses_the_true_inverse(self):
        """Not positive definite, so Cholesky fails, but cond = 1.

        This is the only route to the plain np.linalg.inv branch: anything
        ill-conditioned is diverted to the pseudo-inverse before reaching it.
        """
        from distmeasures.utils.math_utils import invert_covariance
        A = np.array([[1.0, 0.0], [0.0, -1.0]])
        with pytest.raises(np.linalg.LinAlgError):
            np.linalg.cholesky(A)
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # no substitution, so no warning
            inv = invert_covariance(A)
        np.testing.assert_allclose(A @ inv, np.eye(2), atol=1e-12)

    def test_a_non_finite_matrix_is_refused_with_a_useful_message(self):
        """pinv raises 'SVD did not converge' on NaN, which explains nothing.

        The problem is the input data, and the error should say so rather than
        surfacing a numpy internal from two layers down.
        """
        from distmeasures.utils.math_utils import invert_covariance
        with pytest.raises(ValueError, match="non-finite"):
            invert_covariance(np.array([[1.0, np.nan], [np.nan, 1.0]]))

    def test_a_singular_matrix_is_diverted_to_the_pseudo_inverse(self):
        from distmeasures.utils.math_utils import invert_covariance
        singular = np.array([[1.0, 1.0], [1.0, 1.0]])
        with pytest.warns(UserWarning, match="pseudo-inverse"):
            inv = invert_covariance(singular)
        np.testing.assert_allclose(inv, np.linalg.pinv(singular))


class TestCholeskyDoesNotMaskIllConditioning:
    """A Cholesky factorisation that succeeds is not proof the matrix is usable.

    The condition test in invert_covariance used to run only after Cholesky
    raised. Cholesky succeeds on this matrix (its second pivot is about 1.5e-8),
    so the distances came back as 1e16-scale numbers with no warning.
    """

    NEAR_SINGULAR = np.array([[1.0, 1.0 - 1e-16], [1.0 - 1e-16, 1.0]])

    def test_the_precondition_holds(self):
        """Cholesky really does succeed here; otherwise the tests below prove nothing."""
        np.linalg.cholesky(self.NEAR_SINGULAR)
        assert np.linalg.cond(self.NEAR_SINGULAR) > 1.0 / np.finfo(float).eps

    def test_point_distances_use_the_pseudo_inverse(self):
        from distmeasures.utils.math_utils import cholesky_solve_distances
        diff = np.array([[1.0, -1.0], [2.0, 1.0]])
        with pytest.warns(UserWarning, match="pseudo-inverse"):
            result = cholesky_solve_distances(self.NEAR_SINGULAR, diff)
        expected = np.sum((diff @ np.linalg.pinv(self.NEAR_SINGULAR)) * diff, axis=1)
        np.testing.assert_allclose(result, expected, atol=1e-12)
        # [1, -1] lies in the null space: zero, not a rounding -5.6e-17
        assert np.all(result >= 0)

    def test_pairwise_distances_use_the_pseudo_inverse(self):
        from distmeasures.utils.math_utils import compute_pairwise_cholesky
        X = np.array([[0.0, 0.0], [1.0, -1.0], [2.0, 1.0]])
        with pytest.warns(UserWarning, match="pseudo-inverse"):
            result = compute_pairwise_cholesky(X, self.NEAR_SINGULAR)
        inv = np.linalg.pinv(self.NEAR_SINGULAR)
        expected = np.array([[np.sqrt(max((a - b) @ inv @ (a - b), 0.0)) for b in X]
                             for a in X])
        np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_the_public_call_reports_the_substitution(self):
        from distmeasures import get_distance
        with pytest.warns(UserWarning, match="pseudo-inverse"):
            d = get_distance("mahalanobis", [0.0, 0.0], [2.0, 1.0],
                             cov=self.NEAR_SINGULAR)
        assert np.isfinite(d)
        assert d < 10

    def test_a_non_finite_matrix_names_the_data_as_the_cause(self):
        from distmeasures.utils.math_utils import cholesky_solve_distances
        with pytest.raises(ValueError, match="non-finite"):
            cholesky_solve_distances(np.array([[1.0, np.nan], [np.nan, 1.0]]),
                                     np.array([1.0, 1.0]))


class TestWellConditionedButIndefinite:
    """The one route left to the LinAlgError fallbacks: cond = 1, not positive definite.

    No warning is due (the true inverse is used), and a genuinely negative
    quadratic form is not clipped away, because it reports that the matrix
    supplied was not a covariance.
    """

    INDEFINITE = np.array([[1.0, 0.0], [0.0, -1.0]])

    def test_point_distances_fall_back_to_the_true_inverse(self):
        from distmeasures.utils.math_utils import cholesky_solve_distances
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = cholesky_solve_distances(self.INDEFINITE,
                                              np.array([[2.0, 1.0], [1.0, 2.0]]))
        np.testing.assert_allclose(result, [3.0, -3.0])

    def test_pairwise_distances_fall_back_to_the_true_inverse(self):
        from distmeasures.utils.math_utils import compute_pairwise_cholesky
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = compute_pairwise_cholesky(np.array([[0.0, 0.0], [2.0, 1.0]]),
                                               self.INDEFINITE)
        root3 = np.sqrt(3.0)
        np.testing.assert_allclose(result, [[0.0, root3], [root3, 0.0]])


class TestRoundingNegativesAreZeroed:
    """A pseudo-inverse quadratic form that is zero in exact arithmetic is zero."""

    def test_a_rounding_negative_becomes_zero(self):
        from distmeasures.utils.math_utils import _clip_rounding_negatives
        inv = np.eye(2)
        diff = np.array([1.0, 1.0])
        assert _clip_rounding_negatives(np.float64(-1e-17), diff, inv) == 0.0

    def test_a_real_negative_is_kept(self):
        from distmeasures.utils.math_utils import _clip_rounding_negatives
        inv = np.eye(2)
        diff = np.array([1.0, 1.0])
        assert _clip_rounding_negatives(np.float64(-0.5), diff, inv) == -0.5
