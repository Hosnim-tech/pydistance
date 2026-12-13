# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Cosine similarity holds across the whole range of a double, not part of it.

Cosine is scale-invariant: multiplying both vectors by any positive constant
leaves the answer alone. The implementation was not, because np.linalg.norm
forms sum(v*v) and that squaring has half the exponent range of the values
going into it. Below about 1e-162 the squares underflowed, the norm came back
as zero, and the zero-vector path reported a similarity of 0.0 - a wrong answer
that looks exactly like a genuinely orthogonal pair. Above about 1e155 they
overflowed to infinity and the result was NaN.

These tests fix the range rather than the two thresholds, so a future change to
how the norms are taken has to keep the whole span working.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.utils.angular_utils import (
    normalize_vectors_safe,
    rescale_for_norm,
    safe_cosine_similarity,
)

# Deliberately not round numbers, so a wrong answer is unlikely to coincide
# with the right one.
U = np.array([1.0, 2.0, 3.0])
V = np.array([4.0, 5.0, 6.0])

# 32 / (sqrt(14) * sqrt(77)), independent of any code under test.
TRUE_COSINE = float(np.dot(U, V) / (np.sqrt(14.0) * np.sqrt(77.0)))

# Spans the double range either side of the points where squaring a component
# underflows (about 1e-162) or overflows (about 1e155).
SCALES = [1e-300, 1e-250, 1e-200, 1e-170, 1e-160, 1e-100, 1e-30,
          1.0, 1e30, 1e100, 1e150, 1e160, 1e200, 1e250, 1e300]


class TestCosineIsScaleInvariant:

    @pytest.mark.parametrize("scale", SCALES)
    def test_scaling_both_vectors_leaves_the_answer_alone(self, scale):
        got = get_distance("cosine", U * scale, V * scale)
        assert got == pytest.approx(TRUE_COSINE, abs=1e-12), (
            f"cosine at scale {scale:g} gave {got}, expected {TRUE_COSINE}"
        )

    @pytest.mark.parametrize("scale", SCALES)
    def test_scaling_one_vector_leaves_the_answer_alone(self, scale):
        """The asymmetric case, where only one side leaves the safe range."""
        assert get_distance("cosine", U * scale, V) == pytest.approx(
            TRUE_COSINE, abs=1e-12
        )

    @pytest.mark.parametrize("scale", SCALES)
    def test_angular_distance_follows(self, scale):
        """Built on the same helper, so it inherits the fix and the arccos."""
        assert get_distance("angular_distance", U * scale, V * scale) == pytest.approx(
            float(np.arccos(TRUE_COSINE)), abs=1e-12
        )

    @pytest.mark.parametrize("scale", [1e-300, 1e-200, 1.0, 1e200, 1e300])
    def test_the_pairwise_matrix_is_scale_invariant_too(self, scale):
        rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [1.0, 0.0, 0.0]])
        np.testing.assert_allclose(
            get_distance("cosine", rows * scale),
            get_distance("cosine", rows),
            atol=1e-12,
        )

    @pytest.mark.parametrize("scale", [1e-300, 1e200])
    def test_point_to_array_is_scale_invariant_too(self, scale):
        rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [1.0, 0.0, 0.0]])
        np.testing.assert_allclose(
            get_distance("cosine", U * scale, rows * scale),
            get_distance("cosine", U, rows),
            atol=1e-12,
        )

    def test_a_tiny_vector_is_not_mistaken_for_a_zero_one(self):
        """The failure this was written for.

        A vector of 1e-200 has a perfectly good direction. Reporting it as
        undefined is not a rounding error - NaN is the answer reserved for a
        vector that has no direction at all.
        """
        tiny = get_distance("cosine", U * 1e-200, V * 1e-200)
        genuinely_zero = get_distance("cosine", np.zeros(3), V)
        assert np.isnan(genuinely_zero)
        assert np.isfinite(tiny)
        assert tiny == pytest.approx(TRUE_COSINE, abs=1e-12)

    def test_a_huge_vector_does_not_produce_nan(self):
        assert np.isfinite(get_distance("cosine", U * 1e300, V * 1e300))


class TestPreservedBehaviour:
    """What the rescaling must leave exactly as it was."""

    def test_a_zero_vector_is_undefined(self):
        """No direction, so no cosine: NaN, as scipy gives, and no warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert np.isnan(get_distance("cosine", np.zeros(3), V))
            assert np.isnan(get_distance("cosine", np.zeros(3), np.zeros(3)))

    def test_identical_and_opposite_are_still_exact(self):
        assert get_distance("cosine", U, U) == 1.0
        assert get_distance("cosine", U, -U) == -1.0

    def test_orthogonal_is_still_exact(self):
        assert get_distance("cosine", np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0

    def test_non_finite_values_still_propagate(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.isnan(get_distance("cosine", np.array([1.0, np.nan, 3.0]), V))
            assert np.isnan(get_distance("cosine", np.array([1.0, np.inf, 3.0]), V))

    def test_the_result_stays_within_bounds(self):
        rng = np.random.default_rng(5150)
        for _ in range(300):
            n = int(rng.integers(2, 9))
            scale_x = 10.0 ** int(rng.integers(-300, 300))
            scale_y = 10.0 ** int(rng.integers(-300, 300))
            got = get_distance("cosine", rng.standard_normal(n) * scale_x,
                               rng.standard_normal(n) * scale_y)
            assert -1.0 <= got <= 1.0, f"out of range: {got}"


class TestRescaleHelper:

    def test_it_divides_a_vector_by_its_largest_element(self):
        np.testing.assert_allclose(rescale_for_norm(np.array([2.0, -8.0, 4.0])),
                                   [0.25, -1.0, 0.5])

    def test_it_works_row_by_row(self):
        rows = np.array([[2.0, -8.0], [1e-300, 5e-301]])
        rescaled = rescale_for_norm(rows)
        np.testing.assert_allclose(rescaled[0], [0.25, -1.0])
        np.testing.assert_allclose(rescaled[1], [1.0, 0.5])

    def test_it_leaves_a_zero_vector_alone(self):
        """So the zero-vector path downstream still recognises it."""
        np.testing.assert_array_equal(rescale_for_norm(np.zeros(4)), np.zeros(4))
        rows = np.array([[0.0, 0.0], [3.0, 4.0]])
        np.testing.assert_array_equal(rescale_for_norm(rows)[0], [0.0, 0.0])

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_it_leaves_a_non_finite_vector_alone(self, bad):
        """Scaling by inf or NaN would erase the values that must propagate."""
        v = np.array([1.0, bad, 3.0])
        np.testing.assert_array_equal(rescale_for_norm(v), v)

    def test_it_handles_an_empty_vector(self):
        assert rescale_for_norm(np.array([])).size == 0

    def test_normalisation_reaches_unit_length_at_any_scale(self):
        for scale in (1e-300, 1.0, 1e300):
            rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]) * scale
            unit = normalize_vectors_safe(rows, axis=1)
            np.testing.assert_allclose(np.linalg.norm(unit, axis=1), [1.0, 1.0],
                                       atol=1e-12)

    def test_safe_cosine_similarity_accepts_every_shape_pairing(self):
        rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert np.ndim(safe_cosine_similarity(U, V)) == 0
        assert safe_cosine_similarity(U, rows).shape == (2,)
        assert safe_cosine_similarity(rows, U).shape == (2,)
        assert safe_cosine_similarity(rows, rows).shape == (2,)


class TestVectorLengthIsCheckedOnBothAxes:
    """axis=1 skipped the length check, so np.dot reported the mismatch.

    Two 1-D vectors are one sample each, so there is no sample count to
    reconcile - but they are still compared element by element, and three of
    the five angular metrics do not re-check that themselves.
    """

    MISMATCHED = (np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))

    @pytest.mark.parametrize(
        "name",
        ["cosine", "angular_distance", "inner_product", "correlation", "pearson",
         "euclidean", "manhattan", "bray_curtis"],
    )
    @pytest.mark.parametrize("axis", [0, 1])
    def test_the_message_names_the_lengths(self, name, axis):
        x, y = self.MISMATCHED
        with pytest.raises(ValueError, match=r"[Vv]ector length"):
            get_distance(name, x, y, axis=axis)

    @pytest.mark.parametrize("axis", [0, 1])
    def test_matching_lengths_are_untouched(self, axis):
        assert np.isfinite(get_distance("cosine", U, V, axis=axis))
