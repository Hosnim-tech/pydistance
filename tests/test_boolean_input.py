# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Boolean arrays are accepted wherever the integer 0/1 encoding is.

A bool array is the obvious way to write binary data, and it was refused by
every metric that could have used it. The binary family rejected it outright -
"Binary data must be numeric" - while converting its input to bool one line
later, so it was refusing the very dtype it computes in. The numeric family
failed differently, with numpy's own complaint that boolean subtraction is not
an operator, which says nothing about distances.

The property is the same throughout: a bool array must give exactly what the
same values give as integers. Not approximately - these are the same numbers.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.registry import DISTANCE_REGISTRY

FAMILY = {
    name: str(spec[0] if isinstance(spec, (tuple, list)) else spec).split(".")[1]
    for name, spec in DISTANCE_REGISTRY.items()
}

# Distributions must sum to 1, so a bool array is not one; structure metrics
# take sequences; learned metrics need fitting first. None of those is about
# the dtype.
ACCEPTS_BOOL = sorted(
    n for n in DISTANCE_REGISTRY
    if FAMILY[n] in {"binary", "numeric", "angular", "categorical"}
)

VEC_A = np.array([True, False, True, True])
VEC_B = np.array([False, True, True, False])
ARR = np.array([[True, False, True], [False, True, True], [True, True, False]])


class TestBooleanMatchesTheIntegerEncoding:

    @pytest.mark.parametrize("name", ACCEPTS_BOOL)
    def test_two_vectors(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            as_bool = get_distance(name, VEC_A, VEC_B)
            as_int = get_distance(name, VEC_A.astype(int), VEC_B.astype(int))
        np.testing.assert_array_equal(np.ravel(as_bool), np.ravel(as_int))

    @pytest.mark.parametrize("name", ACCEPTS_BOOL)
    def test_pairwise(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.testing.assert_array_equal(
                get_distance(name, ARR), get_distance(name, ARR.astype(int))
            )

    @pytest.mark.parametrize("name", ACCEPTS_BOOL)
    def test_point_to_array(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.testing.assert_array_equal(
                np.ravel(get_distance(name, ARR[0], ARR)),
                np.ravel(get_distance(name, ARR[0].astype(int), ARR.astype(int))),
            )

    def test_the_sweep_covers_the_four_families(self):
        """A guard on the list above, which is derived rather than written out."""
        assert len(ACCEPTS_BOOL) >= 45
        assert {FAMILY[n] for n in ACCEPTS_BOOL} == {
            "binary", "numeric", "angular", "categorical"
        }


class TestWhatStillRejectsBoolean:
    """Refusals that are about the metric rather than about the dtype."""

    def test_a_distribution_must_still_sum_to_one(self):
        with pytest.raises(ValueError, match="sum to 1"):
            get_distance("kullback_leibler", VEC_A, VEC_B)

    def test_the_binary_validator_still_refuses_non_binary_numbers(self):
        with pytest.raises(ValueError, match="only 0 and 1"):
            get_distance("jaccard", np.array([1, 2, 0]), np.array([0, 1, 1]))

    def test_the_binary_validator_still_refuses_strings(self):
        with pytest.raises(TypeError, match="must be numeric"):
            get_distance("jaccard", np.array(["1", "0"]), np.array(["0", "1"]))


class TestNormalisationDetails:

    def test_a_boolean_list_is_widened_too(self):
        """Lists become arrays first, so the dtype check has to run after that."""
        from distmeasures.utils.preprocessing import normalize_input

        assert normalize_input([True, False, True]).dtype == np.float64

    def test_widening_preserves_the_values(self):
        from distmeasures.utils.preprocessing import normalize_input

        np.testing.assert_array_equal(
            normalize_input(np.array([True, False, True])), [1.0, 0.0, 1.0]
        )

    def test_other_dtypes_are_passed_through_untouched(self):
        from distmeasures.utils.preprocessing import normalize_input

        for dtype in (np.int32, np.int64, np.float32, np.float64):
            given = np.array([1, 0, 1], dtype=dtype)
            assert normalize_input(given).dtype == dtype

    def test_the_binary_validator_accepts_a_bool_array_directly(self):
        """It is called on already-normalised input, and by other callers."""
        from distmeasures.utils.binary_utils import validate_binary_data

        validate_binary_data(np.array([True, False, True]))
