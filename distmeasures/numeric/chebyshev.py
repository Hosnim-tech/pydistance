# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized Chebyshev distance implementation"""

import numpy as np
from ..base import BaseDistance
from ..utils import (validate_point_to_array_dimensions, validate_array_shapes,
                     prepare_pairwise_computation, compiled_pairwise, compiled_cross)

class ChebyshevDistance(BaseDistance):
    """Optimized Chebyshev distance metric implementation

    Formula: d(x, y) = max_i |x_i - y_i|
    """
    
    @property
    def name(self) -> str:
        return "chebyshev"
    
    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Chebyshev distance.
        
        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Distance as float or array
        """
        return self._dispatch(x, y, axis)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        # initial=0.0 on every max below: a maximum over nothing has no
        # identity, so an empty input raised where the other eleven numeric
        # metrics return 0 - they sum, and a sum over nothing is 0. Two vectors
        # with no coordinates differ on none of them, so 0 is the same answer,
        # and the initial value is inert for real input because an absolute
        # difference is never negative.
        diff = np.abs(x - y)
        return float(np.max(diff, initial=0.0))
    
    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        
        diff = np.abs(array - point[np.newaxis, :])
        return np.max(diff, axis=1, initial=0.0)
    
    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        validate_array_shapes(x, y)
        
        diff = np.abs(x - y)
        if x.ndim == 2:
            return np.max(diff, axis=1, initial=0.0)
        return np.max(diff, initial=0.0)
    

    def _compute_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Cross matrix between the rows of x and y, with scipy's compiled cdist."""
        return compiled_cross(x, y, "chebyshev", self._compute_point_to_array)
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
        return compiled_pairwise(x, "chebyshev", self._compute_point_to_array)


def chebyshev_distance(x: np.ndarray | list | int | float, 
                      y: np.ndarray | list | int | float | None = None, 
                      axis: int = 0) -> float | np.ndarray:
    """
    Compute Chebyshev distance.
    
    d(x, y) = max(|x_i - y_i|)
    
    Pairwise matrices come from scipy's compiled pdist, whose definition
    of this distance is the same.
    
    Args:
        x: First input (array-like or scalar)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Distance as float or array
    """
    distance_calculator = ChebyshevDistance()
    return distance_calculator.compute(x, y, axis)