# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Correlation distance implementation (SciPy-style: 1 - Pearson correlation)."""

import numpy as np
from ..base import BaseDistance
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    pearson_paired,
    pearson_pairwise_matrix,
)


class CorrelationDistance(BaseDistance):
    """
    Correlation distance derived from Pearson correlation (SciPy convention).

        Formula: d(x, y) = 1 - r(x, y)

    where r is the Pearson correlation coefficient in [-1, 1].
    The resulting distance is in [0, 2] (after clipping).

    Edge cases:
    - Constant or single-element vectors: r is undefined, so the distance is
      NaN, as in scipy.spatial.distance.correlation
    - Pairwise/self-distance: exactly 0.0 on the diagonal for every vector
      whose correlation is defined
    """

    @property
    def name(self) -> str:
        return "correlation"

    def compute(
        self,
        x: np.ndarray | list | int | float,
        y: np.ndarray | list | int | float | None = None,
        axis: int = 0,
    ) -> float | np.ndarray:
        """
        Compute correlation distance, 1 - Pearson's r.

        Args:
            x: First input (array-like)
            y: Second input (array-like, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)

        Returns:
            Distance as float or array (values in [0, 2], or NaN)
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(1.0 - pearson_paired(x, y)[0])

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        return 1.0 - pearson_paired(point, array)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        validate_array_shapes(x, y)
        return 1.0 - pearson_paired(x, y)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            x = x[np.newaxis, :]
        # The correlation matrix has an exact 1 on the diagonal of every
        # defined row, so 1 - r gives the exact 0 there.
        return 1.0 - pearson_pairwise_matrix(x)


def correlation_distance(
    x: np.ndarray | list | int | float,
    y: np.ndarray | list | int | float | None = None,
    axis: int = 0,
) -> float | np.ndarray:
    """
    Compute correlation distance (SciPy convention).

        d(x, y) = 1 - r(x, y)
    """
    return CorrelationDistance().compute(x, y, axis)
