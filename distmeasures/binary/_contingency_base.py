# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Shared machinery for the contingency-table binary measures.

Most binary similarity measures in this package are the same program: build the
2x2 contingency table (a, b, c, d) for the requested computation mode, then feed
it to a per-measure formula. Only that formula differs, so it is the only thing
a subclass must supply.

Subclasses provide ``_compute_safe``; the class attributes below cover the small
ways individual measures diverge, and any measure needing more can still
override a method outright.
"""

import numpy as np

from ..base import BaseDistance, BinaryInputMixin
from ._counts import BinaryCountsMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_binary_shapes_for_similarity,
    binary_contingency_matrix,
    prepare_pairwise_computation,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy
)


class BinaryContingencyBase(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Computation modes shared by the contingency-table binary measures."""

    #: Warning text emitted by the pairwise path when the inputs carry no
    #: attributes at all. ``None`` leaves that case unguarded.
    zero_attribute_warning = None

    def _compute_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Evaluate the measure from contingency counts.

        Args:
            a: Count of positions where both vectors are 1
            b: Count where the first is 1 and the second 0
            c: Count where the first is 0 and the second 1
            d: Count where both vectors are 0

        Returns:
            Measure value(s)
        """
        raise NotImplementedError

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        return self._compute_safe(a, b, c, d)

    def _trivial_pairwise(self, x: np.ndarray) -> np.ndarray:
        """
        Result of a pairwise call whose input holds a single row.

        Taken from the measure itself rather than fixed at 1.0. For two or more
        rows the diagonal is _compute_safe applied to a row against itself, so
        the single-row matrix has to be that same value. Most of these measures
        score 1 there, but not all: the association coefficients (Cole, Yule,
        Goodman and Kruskal) leave a constant vector undefined (NaN).

        Args:
            x: The single-row input

        Returns:
            1x1 matrix
        """
        a, b, c, d = binary_contingency_matrix(x, x)
        return np.atleast_2d(np.asarray(self._compute_safe(a, b, c, d), dtype=float))

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute the measure between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        a, b, c, d = binary_contingency_matrix(x, y)
        result = self._compute_safe(a, b, c, d)
        return float(result[0] if result.ndim > 0 else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute the measure between one vector and an array of vectors."""
        validate_point_to_array_dimensions(point, array)
        point_broadcast = np.broadcast_to(point, array.shape)
        a, b, c, d = binary_contingency_matrix(array, point_broadcast)
        return self._compute_safe(a, b, c, d)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute the measure row-wise between two arrays of vectors."""
        validate_binary_shapes_for_similarity(x, y)
        a, b, c, d = binary_contingency_matrix(x, y)
        return self._compute_safe(a, b, c, d)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute the pairwise matrix with memory-strategy selection.

        Args:
            x: Input binary data
            axis: Computation axis

        Returns:
            Pairwise matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return self._trivial_pairwise(x)

        if self.zero_attribute_warning is not None and x.shape[1] == 0:
            import warnings
            warnings.warn(self.zero_attribute_warning, UserWarning, stacklevel=4)
            return np.full((x.shape[0], x.shape[0]), np.nan)

        n_samples, n_features = x.shape
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)

        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x)
        return memory_efficient_pairwise_similarity(
            data=x,
            point_similarity_func=self._point_to_array_similarity_func,
            max_memory_gb=2.0,
            use_symmetry=True   # contingency measures are symmetric in x and y
        )

    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting, for smaller datasets.

        Args:
            x: Input binary data of shape (n_samples, n_features)

        Returns:
            Pairwise matrix
        """
        x_expanded = x[:, np.newaxis, :]
        x_broadcasted = x[np.newaxis, :, :]

        a = np.sum(x_expanded & x_broadcasted, axis=2)          # both 1
        b = np.sum(x_expanded & ~x_broadcasted, axis=2)         # first 1, second 0
        c = np.sum(~x_expanded & x_broadcasted, axis=2)         # first 0, second 1
        d = np.sum(~x_expanded & ~x_broadcasted, axis=2)        # both 0

        return self._compute_safe(a, b, c, d)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Point-to-array callback used by the chunked pairwise path.

        Args:
            point: Single binary point, shape (1, n_features) or (n_features,)
            array: Array of binary points, shape (n_points, n_features)

        Returns:
            Array of measure values of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        point_broadcast = np.broadcast_to(point, array.shape)
        a, b, c, d = binary_contingency_matrix(array, point_broadcast)
        return self._compute_safe(a, b, c, d)
