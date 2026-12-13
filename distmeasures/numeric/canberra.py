# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized Canberra distance implementation"""

import numpy as np
from ..base import BaseDistance
from ..utils import (validate_point_to_array_dimensions, validate_array_shapes,
                     prepare_pairwise_computation, safe_divide, memory_efficient_pairwise, 
                     get_optimal_memory_strategy)

class CanberraDistance(BaseDistance):
    """Optimized Canberra distance metric implementation with smart memory management

    Formula: d(x, y) = Σ |x_i - y_i| / (|x_i| + |y_i|)
    """
    
    @property
    def name(self) -> str:
        return "canberra"
    
    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Canberra distance with automatic memory management.
        
        The Canberra distance is defined as:
        d(p, q) = ∑(|p_i - q_i| / (|p_i| + |q_i|))
        
        When both p_i and q_i are zero, the term 0/0 is treated as 0.
        
        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Distance as float or array
        """
        return self._dispatch(x, y, axis)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        numerator = np.abs(x - y)
        denominator = np.abs(x) + np.abs(y)
        
        distances = safe_divide(numerator, denominator, 0.0)
        return float(np.sum(distances))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        
        point_broadcasted = point[np.newaxis, :]
        numerator = np.abs(array - point_broadcasted)
        denominator = np.abs(array) + np.abs(point_broadcasted)
        
        distances = safe_divide(numerator, denominator, 0.0)
        return np.sum(distances, axis=1)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        validate_array_shapes(x, y)
        
        numerator = np.abs(x - y)
        denominator = np.abs(x) + np.abs(y)
        
        distances = safe_divide(numerator, denominator, 0.0)
        
        if x.ndim == 2:
            return np.sum(distances, axis=1)
        return np.sum(distances)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Canberra distances with intelligent memory management.
        
        Args:
            x: Input data
            axis: Computation axis
            
        Returns:
            Pairwise distance matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return np.array([[0.0]])
        
        n_samples, n_features = x.shape
        
        # Use default memory budget (1.0 GB) for strategy determination
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            # Use fast broadcasting approach
            return self._compute_pairwise_broadcasting(x)
        else:
            # Use memory-efficient chunked approach with default settings
            return memory_efficient_pairwise(
                data=x,
                point_distance_func=self._point_to_array_distance_func,
                max_memory_gb=2.0,  # Use reasonable default
                use_symmetry=True   # Canberra distance is symmetric
            )
    
    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Args:
            x: Input data of shape (n_samples, n_features)
            
        Returns:
            Pairwise distance matrix
        """
        # Use broadcasting for direct computation
        x_expanded = x[:, np.newaxis, :]      # (n, 1, d)
        x_broadcasted = x[np.newaxis, :, :]   # (1, n, d)
        
        numerator = np.abs(x_expanded - x_broadcasted)
        denominator = np.abs(x_expanded) + np.abs(x_broadcasted)
        
        distances = safe_divide(numerator, denominator, 0.0)
        return np.sum(distances, axis=2)
    
    def _point_to_array_distance_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Canberra distance from a single point to an array of points.
        
        Args:
            point: Single point of shape (1, n_features) or (n_features,)
            array: Array of points of shape (n_points, n_features)
            
        Returns:
            Array of distances of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcasted = point
        numerator = np.abs(array - point_broadcasted)
        denominator = np.abs(array) + np.abs(point_broadcasted)
        
        distances = safe_divide(numerator, denominator, 0.0)
        return np.sum(distances, axis=1)


def canberra_distance(x: np.ndarray | list | int | float, 
                     y: np.ndarray | list | int | float | None = None, 
                     axis: int = 0) -> float | np.ndarray:
    """
    Compute Canberra distance with automatic memory management.
    
    The Canberra distance is defined as:
    d(p, q) = ∑(|p_i - q_i| / (|p_i| + |q_i|))
    
    This is a weighted version of Manhattan distance where each dimension
    is normalized by the sum of the absolute values of the coordinates.
    When both coordinates are zero, the term is treated as 0.
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Args:
        x: First input (array-like or scalar)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Distance as float or array
    
    Notes:
        - Handles 0/0 cases gracefully by treating them as 0
        - More sensitive to small changes near zero than other metrics
        - Automatically manages memory to prevent crashes with large datasets
        - Particularly useful for sparse data with many zeros
    """
    distance_calculator = CanberraDistance()
    return distance_calculator.compute(x, y, axis)