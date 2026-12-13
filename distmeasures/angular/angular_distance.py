# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Angular distance implementation for measuring angles between vectors"""

import numpy as np
from ..base import BaseDistance
from ..utils.angular_utils import cosine_cross, cosine_rowwise
from ..utils.sparse import SparseInputMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    safe_cosine_similarity,
    compute_pairwise_cosine_broadcasting,
    safe_arccos
)


class AngularDistance(SparseInputMixin, BaseDistance):
    """Angular distance metric implementation
    Formula: d(x, y) = arccos(cos(x, y))   [radians]
    
    Angular distance measures the angle between two vectors in radians.
    It is computed as arccos(cosine_similarity(x, y)).
    
    Properties:
    - Range: [0, π] radians
    - Symmetric: d(x, y) = d(y, x)
    - Zero distance when vectors point in same direction
    - Maximum distance (π) when vectors point in opposite directions
    - π/2 distance when vectors are orthogonal
    """

    @property
    def name(self) -> str:
        return "angular_distance"

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute angular distance between vectors.
        
        Angular distance = arccos(cosine_similarity(x, y))
        
        A zero vector has no direction, so its angle to any vector is
        undefined and the result is NaN.
        Results are clipped to [0, π] for numerical stability.

        Args:
            x: First input (array-like)
            y: Second input (array-like, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Angular distance as float or array (values in [0, π] radians)
        """
        return self._dispatch(x, y, axis)

    def _compute_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The angle between every row of x and every row of y, from one matrix product."""
        return np.asarray(safe_arccos(cosine_cross(x, y)))

    def _sparse_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._compute_cross(x, y)

    def _sparse_rowwise(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.asarray(safe_arccos(cosine_rowwise(x, y)))

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute angular distance between two vectors."""
        cosine_sim = safe_cosine_similarity(x, y)
        # float() rather than a bare return: safe_arccos mirrors whatever shape
        # it is given, and two vectors give one number. Converting here makes
        # the declared return type true instead of merely claimed.
        return float(safe_arccos(cosine_sim))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute angular distance between a vector and an array of vectors."""
        validate_point_to_array_dimensions(point, array)
        cosine_similarities = safe_cosine_similarity(point, array)
        return np.asarray(safe_arccos(cosine_similarities))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute angular distance between two arrays of vectors."""
        validate_array_shapes(x, y)
        cosine_similarities = safe_cosine_similarity(x, y)
        return np.asarray(safe_arccos(cosine_similarities))

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise angular distances from the pairwise cosine matrix.
        
        Args:
            x: Input data
            axis: Computation axis
            
        Returns:
            Pairwise angular distance matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            x = x[np.newaxis, :]
        cosine_similarities = compute_pairwise_cosine_broadcasting(x)
        distances = np.asarray(safe_arccos(cosine_similarities))
        # The distance from a vector to itself is exactly 0, but only for a
        # vector that has a direction: a zero vector's row stays NaN.
        diagonal = np.diagonal(distances)
        np.fill_diagonal(distances, np.where(np.isnan(diagonal), np.nan, 0.0))
        return distances


def angular_distance(x: np.ndarray | list | int | float, 
                    y: np.ndarray | list | int | float | None = None, 
                    axis: int = 0) -> float | np.ndarray:
    """
    Compute angular distance between vectors.
    
    Angular distance = arccos(cosine_similarity(x, y))
    
    This implementation:
    - Returns NaN for zero vectors, whose angle is undefined
    - Clips cosine similarity to [-1, 1] before arccos for numerical stability
    - Results are in range [0, π] radians
    - Handles all input combinations: scalar, vector, matrix
    
    Args:
        x: First input (array-like)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Angular distance as float or array (values in [0, π] radians)
        
    Notes:
        - Angular distance is the natural distance metric on the unit sphere
        - It's invariant to positive scaling of vectors
        - For unit vectors, it equals the great circle distance on the sphere
        - Use np.degrees() to convert radians to degrees if needed
    """
    distance_calculator = AngularDistance()
    return distance_calculator.compute(x, y, axis)