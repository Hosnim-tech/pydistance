# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized L1-log distance implementation"""

import numpy as np
from ..base import BaseDistance
from ..utils import (
    safe_log,
    validate_non_negative,
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    memory_efficient_pairwise,
    get_optimal_memory_strategy,
)

class L1LogDistance(BaseDistance):
    """Optimized L1-log distance metric implementation with smart memory management

    Formula: d(x, y) = Σ |log(x_i + ε) - log(y_i + ε)|
    """
    
    @property
    def name(self) -> str:
        return "l1_log"
    
    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0, 
                epsilon: float = 1e-10) -> float | np.ndarray:
        """
        Compute L1-log distance with automatic memory management.
        
        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            epsilon: Small positive offset for logarithm (default: 1e-10)
        
        Returns:
            Distance as float or array
        """
        return self._dispatch(x, y, axis, epsilon=epsilon)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray, epsilon: float) -> float:
        """Compute L1-log distance between two points."""
        # Checked here rather than left to safe_log, which reports the indices
        # of the offending values and the epsilon it added - true, but about
        # the logarithm helper rather than about this metric. The three other
        # numeric measures that need non-negative input all say so this way.
        validate_non_negative(x, "L1-log")
        validate_non_negative(y, "L1-log")
        log_x = safe_log(x, epsilon)
        log_y = safe_log(y, epsilon)
        return float(np.sum(np.abs(log_x - log_y)))
    
    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray, epsilon: float) -> np.ndarray:
        """Compute L1-log distance from a point to each row in an array."""
        validate_point_to_array_dimensions(point, array)
        validate_non_negative(point, "L1-log")
        validate_non_negative(array, "L1-log")

        # asarray: safe_log mirrors its input, and these paths index the result
        # as an array, which a bare float would not support.
        log_point = np.asarray(safe_log(point, epsilon))
        log_array = np.asarray(safe_log(array, epsilon))
        
        # Broadcast point to match array dimensions
        log_point_broadcast = log_point[np.newaxis, :]
        diff = np.abs(log_array - log_point_broadcast)
        return np.sum(diff, axis=1)
    
    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray, epsilon: float) -> np.ndarray:
        """Compute L1-log distance between corresponding rows of two arrays."""
        validate_array_shapes(x, y)
        validate_non_negative(x, "L1-log")
        validate_non_negative(y, "L1-log")

        log_x = safe_log(x, epsilon)
        log_y = safe_log(y, epsilon)
        diff = np.abs(log_x - log_y)
        
        if x.ndim == 2:
            return np.sum(diff, axis=1)
        return np.sum(diff)
    
    def _compute_pairwise(self, x: np.ndarray, axis: int = 0, epsilon: float = 1e-10) -> np.ndarray:
        """
        Compute pairwise distances with intelligent memory management.
        
        Args:
            x: Input data
            axis: Computation axis
            epsilon: Small positive offset for logarithm
            
        Returns:
            Pairwise distance matrix
        """
        validate_non_negative(x, "L1-log")
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return np.array([[0.0]])
        
        n_samples, n_features = x.shape
        
        # Use default memory budget (1.0 GB) for strategy determination
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            # Use fast broadcasting approach
            return self._compute_pairwise_broadcasting(x, epsilon)
        else:
            # Use memory-efficient chunked approach with default settings
            # Create a lambda that captures epsilon for the memory-efficient computation
            def point_distance_func_with_epsilon(point: np.ndarray, array: np.ndarray) -> np.ndarray:
                return self._point_to_array_distance_func(point, array, epsilon)
            
            return memory_efficient_pairwise(
                data=x,
                point_distance_func=point_distance_func_with_epsilon,
                max_memory_gb=2.0,  # Use reasonable default
                use_symmetry=True   # L1-log distance is symmetric
            )
    
    def _compute_pairwise_broadcasting(self, x: np.ndarray, epsilon: float) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Args:
            x: Input data of shape (n_samples, n_features)
            epsilon: Small positive offset for logarithm
            
        Returns:
            Pairwise distance matrix
        """
        # Use broadcasting for direct computation
        log_x = np.asarray(safe_log(x, epsilon))
        
        # Vectorized computation using broadcasting
        log_x_expanded = log_x[:, np.newaxis, :]        # (n, 1, d)
        log_x_broadcasted = log_x[np.newaxis, :, :]     # (1, n, d)
        diff = np.abs(log_x_expanded - log_x_broadcasted)
        return np.sum(diff, axis=2)
    
    def _point_to_array_distance_func(self, point: np.ndarray, array: np.ndarray, epsilon: float) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes L1-log distance from a single point to an array of points.
        
        Args:
            point: Single point of shape (1, n_features) or (n_features,)
            array: Array of points of shape (n_points, n_features)
            epsilon: Small positive offset for logarithm
            
        Returns:
            Array of distances of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        log_point = safe_log(point, epsilon)
        log_array = safe_log(array, epsilon)
        
        # Broadcast point to match array dimensions
        diff = np.abs(log_array - log_point)
        return np.sum(diff, axis=1)


def l1_log_distance(x: np.ndarray | list | int | float, 
                   y: np.ndarray | list | int | float | None = None, 
                   axis: int = 0, 
                   epsilon: float = 1e-10) -> float | np.ndarray:
    """
    Compute L1-log distance with automatic memory management.
    
    d(x, y) = Σ|log(x_i + ε) - log(y_i + ε)|
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Args:
        x: First input (array-like or scalar)
        y: Second input (optional)
        axis: Axis for computation (0=rows, 1=columns)
        epsilon: Small positive offset for logarithm (default: 1e-10)
    
    Returns:
        Distance as float or array
    """
    distance_calculator = L1LogDistance()
    return distance_calculator.compute(x, y, axis, epsilon)