# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized Minkowski distance implementation"""

import numpy as np
import warnings
from ..base import BaseDistance
from ..utils import (validate_point_to_array_dimensions, validate_array_shapes,
                     prepare_pairwise_computation, compiled_pairwise, compiled_cross)

class MinkowskiDistance(BaseDistance):
    """Optimized Minkowski distance metric implementation

    Formula: d(x, y) = (Σ |x_i - y_i|^p)^(1/p)
    """
    
    def __init__(self, p: float = 2.0):
        """
        Initialize Minkowski distance with parameter p.
        
        Args:
            p: The order of the norm (default: 2.0 for Euclidean)
        """
        self.p = self._validate_p(p)
    
    @property
    def name(self) -> str:
        return "minkowski"
    
    @staticmethod
    def _validate_p(p: float) -> float:
        """Validate the p parameter."""
        if p <= 0:
            raise ValueError(f"p must be positive, got {p}")
        if p < 1:
            warnings.warn(
                f"p={p} < 1 does not satisfy triangle inequality. "
                "This may not be a proper metric.",
                UserWarning
            )
        return float(p)
    
    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0, p: float | None = None) -> float | np.ndarray:
        """
        Compute Minkowski distance.
        
        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            p: Order of the norm (overrides instance p if provided)
        
        Returns:
            Distance as float or array
        """
        # Use runtime p if provided, otherwise use instance p
        p_value = self._validate_p(p) if p is not None else self.p
        return self._dispatch(x, y, axis, p=p_value)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray, p: float) -> float:
        """Compute Minkowski distance between two points."""
        diff = np.abs(x - y)
        
        # Optimize for special cases
        if p == 1.0:
            return float(np.sum(diff))
        elif p == 2.0:
            return float(np.sqrt(np.sum(diff * diff)))
        elif np.isinf(p):
            return float(np.max(diff))
        else:
            return float(np.sum(diff ** p) ** (1.0 / p))
    
    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray, p: float) -> np.ndarray:
        """Compute Minkowski distance from a point to multiple points."""
        validate_point_to_array_dimensions(point, array)
        
        diff = np.abs(array - point[np.newaxis, :])
        
        # Optimize for special cases
        if p == 1.0:
            return np.sum(diff, axis=1)
        elif p == 2.0:
            return np.sqrt(np.sum(diff * diff, axis=1))
        elif np.isinf(p):
            return np.max(diff, axis=1)
        else:
            return np.sum(diff ** p, axis=1) ** (1.0 / p)
    
    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray, p: float) -> float | np.ndarray:
        """Compute element-wise Minkowski distances between arrays."""
        validate_array_shapes(x, y)
        
        diff = np.abs(x - y)
        
        # Optimize for special cases
        if p == 1.0:
            if x.ndim == 2:
                return np.sum(diff, axis=1)
            return np.sum(diff)
        elif p == 2.0:
            if x.ndim == 2:
                return np.sqrt(np.sum(diff * diff, axis=1))
            return np.sqrt(np.sum(diff * diff))
        elif np.isinf(p):
            if x.ndim == 2:
                return np.max(diff, axis=1)
            return np.max(diff)
        else:
            if x.ndim == 2:
                return np.sum(diff ** p, axis=1) ** (1.0 / p)
            return float(np.sum(diff ** p) ** (1.0 / p))
    

    def _compute_cross(self, x: np.ndarray, y: np.ndarray, p: float | None = None) -> np.ndarray:
        """Cross matrix between the rows of x and y, with scipy's compiled cdist."""
        p_value = self._validate_p(p) if p is not None else self.p
        return compiled_cross(x, y, "minkowski", self._compute_point_to_array, p=p_value)
    def _compute_pairwise(self, x: np.ndarray, axis: int = 0, p: float = 2.0) -> np.ndarray:
        """
        Compute the pairwise distance matrix with scipy's compiled pdist.

        Its definition is this one, and it differences every pair directly,
        so the result is exact and needs no n x n x d intermediate.
        
        Args:
            x: Input data
            axis: Computation axis
            p: Order of the norm
            
        Returns:
            Pairwise distance matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            x = x[np.newaxis, :]
        return compiled_pairwise(x, "minkowski", self._compute_point_to_array, p=p)


def minkowski_distance(x: np.ndarray | list | int | float, 
                      y: np.ndarray | list | int | float | None = None, 
                      axis: int = 0, p: float = 2.0) -> float | np.ndarray:
    """
    Compute Minkowski distance.
    
    d(x, y) = (∑|x_i - y_i|^p)^(1/p)
    
    Pairwise matrices come from scipy's compiled pdist, whose definition
    of this distance is the same.
    
    Special cases:
    - p=1: Manhattan distance
    - p=2: Euclidean distance (default)
    - p=∞: Chebyshev distance
    
    Args:
        x: First input (array-like or scalar)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        p: Order of the norm (default: 2.0)
    
    Returns:
        Distance as float or array
    """
    distance_calculator = MinkowskiDistance(p=p)
    return distance_calculator.compute(x, y, axis)