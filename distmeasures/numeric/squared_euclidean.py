# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized Squared Euclidean distance implementation"""

import numpy as np
from ..base import BaseDistance
from ..utils import (validate_point_to_array_dimensions, validate_array_shapes,
                     prepare_pairwise_computation, compiled_pairwise, compiled_cross)

class SquaredEuclideanDistance(BaseDistance):
    """Optimized Squared Euclidean distance metric implementation

    Formula: d(x, y) = Σ (x_i - y_i)²
    """
    
    @property
    def name(self) -> str:
        return "squared_euclidean"
    
    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Squared Euclidean distance.
        
        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Squared distance as float or array
        """
        return self._dispatch(x, y, axis)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute squared distance between two points."""
        diff = x - y
        return float(np.sum(diff * diff))
    
    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute squared distance from a point to multiple points."""
        validate_point_to_array_dimensions(point, array)
        
        diff = array - point[np.newaxis, :]
        return np.sum(diff * diff, axis=1)
    
    def _compute_array_to_array(self, x: np.ndarray,
                                y: np.ndarray) -> float | np.ndarray:
        """Compute element-wise squared distances between arrays.

        Returns one distance per row for 2-D input, and a single distance for
        1-D input - which is what the vector-to-vector mode routes here for.
        """
        validate_array_shapes(x, y)
        
        diff = x - y
        if x.ndim == 2:
            return np.sum(diff * diff, axis=1)
        return float(np.sum(diff * diff))
    

    def _compute_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Cross matrix between the rows of x and y, with scipy's compiled cdist."""
        return compiled_cross(x, y, "sqeuclidean", self._compute_point_to_array)
    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute the pairwise distance matrix with scipy's compiled pdist.

        Its definition is this one, and it differences every pair directly,
        so the result is exact and needs no n x n x d intermediate.
        
        Args:
            x: Input data
            axis: Computation axis
            
        Returns:
            Pairwise distance matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            x = x[np.newaxis, :]
        return compiled_pairwise(x, "sqeuclidean", self._compute_point_to_array)


def squared_euclidean_distance(x: np.ndarray | list | int | float, 
                              y: np.ndarray | list | int | float | None = None, 
                              axis: int = 0) -> float | np.ndarray:
    """
    Compute Squared Euclidean distance.
    
    d²(x, y) = Σ(x_i - y_i)²
    
    Note: Squared Euclidean distance is not a metric as it doesn't satisfy
    the triangle inequality, but it's computationally more efficient than
    Euclidean distance and preserves ordering for nearest neighbor searches.
    
    Pairwise matrices come from scipy's compiled pdist, whose definition
    of this distance is the same.
    
    Args:
        x: First input (array-like or scalar)
        y: Second input (optional)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Squared distance as float or array
    """
    distance_calculator = SquaredEuclideanDistance()
    return distance_calculator.compute(x, y, axis)