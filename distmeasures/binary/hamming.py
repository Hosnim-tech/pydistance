# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Hamming distance implementation for binary data (normalized, scikit-learn style)."""

import numpy as np
from ..base import BaseDistance
from ._counts import BinaryCountsMixin
from ..utils.preprocessing import _is_scipy_sparse
from ..utils import (
    normalize_input,
    get_computation_mode,
    validate_vectors,
    prepare_axis_computation,
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    validate_binary_data,
    validate_binary_shapes_for_similarity,
    compute_binary_differences,
    to_bool_array,
    check_empty_inputs,
    memory_efficient_pairwise,
    get_optimal_memory_strategy,
)


class HammingDistance(BinaryCountsMixin, BaseDistance):
    """
    Memory-efficient Hamming distance implementation for binary data.

    This follows the scikit-learn convention: normalized Hamming distance.

    For binary vectors of length n:
        Formula: d(x, y) = (# mismatches) / n

    Range: [0, 1] (for n > 0)
    """

    @property
    def name(self) -> str:
        return "hamming"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        return (b + c) / (a + b + c + d)

    def compute(
        self,
        x: np.ndarray | list | int | float,
        y: np.ndarray | list | int | float | None = None,
        axis: int = 0,
    ) -> float | np.ndarray:
        if _is_scipy_sparse(x) or _is_scipy_sparse(y):
            return self._dispatch(x, y, axis)
        x_norm = normalize_input(x)
        y_norm = None if y is None else normalize_input(y)

        if check_empty_inputs(x_norm, y_norm):
            return np.nan

        mode = get_computation_mode(x_norm, y_norm, axis)

        validate_binary_data(x_norm)
        x_norm = to_bool_array(x_norm)
        if y_norm is not None:
            validate_binary_data(y_norm)
            y_norm = to_bool_array(y_norm)

        if y_norm is None:
            # The same decision as mode == "pairwise", and the one that shows
            # y is a real array from here on.
            return self._compute_pairwise(x_norm, axis)

        x_norm, y_norm = validate_vectors(x_norm, y_norm, axis)
        x_prep, y_prep = prepare_axis_computation(x_norm, y_norm, axis)

        if mode in {"point_to_point", "vector_to_vector"}:
            return self._compute_point_to_point(x_prep, y_prep)
        if mode == "point_to_array":
            return self._compute_point_to_array(x_prep, y_prep)
        if mode == "array_to_point":
            return self._compute_point_to_array(y_prep, x_prep)
        if mode in {"array_to_array", "column_to_column"}:
            return self._compute_array_to_array(x_prep, y_prep)

        raise ValueError(f"Unknown computation mode: {mode}")

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        validate_binary_shapes_for_similarity(x, y)
        n_attributes = x.size

        mismatches = compute_binary_differences(x, y)
        return float(mismatches / n_attributes)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        n_attributes = point.size

        mismatches = compute_binary_differences(array, point[np.newaxis, :])
        # asarray, not a cast: the shared binary helpers are declared
        # float | ndarray because they serve the point-to-point paths
        # too, so the array-wise contract has to be made good here. It
        # is a no-op on something that is already an array.
        return np.asarray(mismatches / n_attributes)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        validate_array_shapes(x, y)
        mismatches = compute_binary_differences(x, y)

        if x.ndim == 1:
            n_attributes = x.size
            return np.array(mismatches / n_attributes)

        n_attributes = x.shape[1]
        return np.asarray(mismatches / n_attributes)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return np.array([[0.0]])

        n_samples, n_features = x.shape

        strategy, _params = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x)

        return memory_efficient_pairwise(
            data=x,
            point_distance_func=self._point_to_array_distance_func,
            max_memory_gb=2.0,
            use_symmetry=True,
        )

    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        n_attributes = x.shape[1]
        x_expanded = x[:, np.newaxis, :]
        x_broadcasted = x[np.newaxis, :, :]
        mismatches = np.sum(x_expanded != x_broadcasted, axis=2)
        return np.asarray(mismatches / n_attributes)

    def _point_to_array_distance_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        if point.ndim == 1:
            point = point[np.newaxis, :]
        n_attributes = point.shape[1]
        mismatches = compute_binary_differences(array, point)
        return np.asarray(mismatches / n_attributes)


def hamming_distance(
    x: np.ndarray | list | int | float,
    y: np.ndarray | list | int | float | None = None,
    axis: int = 0,
) -> float | np.ndarray:
    """
    Compute normalized Hamming distance for binary data.

    d(x, y) = (# mismatches) / n

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Distance as float or array (values in [0, 1] for n>0)
    """
    return HammingDistance().compute(x, y, axis)

