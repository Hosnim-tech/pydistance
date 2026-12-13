# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized Bray-Curtis distance implementation"""

import numpy as np
from ..base import BaseDistance
from ..utils import (validate_non_negative,  
                     validate_point_to_array_dimensions, validate_array_shapes,
                     prepare_pairwise_computation, safe_divide, memory_efficient_pairwise, 
                     get_optimal_memory_strategy)

class BrayCurtisDistance(BaseDistance):
    """Optimized Bray-Curtis distance metric implementation with smart memory management
    
    The Bray-Curtis dissimilarity is commonly used in ecology and biology
    to quantify the dissimilarity in species composition between sites.
    
    Formula: d(x, y) = ∑|x_i - y_i| / ∑(x_i + y_i)
    
    Range: [0, 1] where 0 indicates identical composition and 1 indicates 
    completely different composition.
    
    Note: If both vectors are zero, the distance is defined as 0.
    """
    
    @property
    def name(self) -> str:
        return "bray_curtis"
    

    def _prepare(self, x, y, axis, mode):
        """Bray-Curtis is defined only for non-negative input."""
        validate_non_negative(x, "Bray-Curtis")
        if y is not None:
            validate_non_negative(y, "Bray-Curtis")
        return x, y

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Bray-Curtis distance with automatic memory management.
        
        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Distance as float or array (range [0, 1])
        
        Raises:
            ValueError: If inputs contain negative values (Bray-Curtis expects non-negative data)
        """
        return self._dispatch(x, y, axis)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        numerator = np.sum(np.abs(x - y))
        denominator = float(np.sum(x + y))
        return float(safe_divide(numerator, denominator, 0.0))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        
        point_broadcasted = point[np.newaxis, :]
        numerator = np.sum(np.abs(array - point_broadcasted), axis=1)
        denominator = np.sum(array + point_broadcasted, axis=1)
        
        return np.asarray(safe_divide(numerator, denominator, 0.0))

    # Returns a float for two vectors and an array for two stacks. Dispatch
    # sends a 1-D pair to point-to-point, so the float arm is only reached by
    # a direct call - but it is reached, and the signature has to admit it.
    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> float | np.ndarray:
        validate_array_shapes(x, y)
        
        if x.ndim == 2:
            numerator = np.sum(np.abs(x - y), axis=1)
            denominator = np.sum(x + y, axis=1)
            return safe_divide(numerator, denominator, 0.0)
        else:
            numerator = np.sum(np.abs(x - y))
            denominator = float(np.sum(x + y))
            return float(safe_divide(numerator, denominator, 0.0))

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Bray-Curtis distances with intelligent memory management.
        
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
                use_symmetry=True   # Bray-Curtis distance is symmetric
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
        x_expanded = x[:, np.newaxis, :]        # Shape: (n, 1, d)
        x_broadcasted = x[np.newaxis, :, :]     # Shape: (1, n, d)
        
        numerator = np.sum(np.abs(x_expanded - x_broadcasted), axis=2)
        denominator = np.sum(x_expanded + x_broadcasted, axis=2)
        
        return np.asarray(safe_divide(numerator, denominator, 0.0))
    
    def _point_to_array_distance_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Bray-Curtis distance from a single point to an array of points.
        
        Args:
            point: Single point of shape (1, n_features) or (n_features,)
            array: Array of points of shape (n_points, n_features)
            
        Returns:
            Array of distances of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcasted = point
        numerator = np.sum(np.abs(array - point_broadcasted), axis=1)
        denominator = np.sum(array + point_broadcasted, axis=1)
        
        return np.asarray(safe_divide(numerator, denominator, 0.0))

def bray_curtis_distance(x: np.ndarray | list | int | float, 
                        y: np.ndarray | list | int | float | None = None, 
                        axis: int = 0) -> float | np.ndarray:
    """
    Compute Bray-Curtis distance with automatic memory management.
    
    The Bray-Curtis dissimilarity is commonly used in ecology to measure
    compositional dissimilarity between sites based on species abundance.
    
    Formula: d(x, y) = ∑|x_i - y_i| / ∑(x_i + y_i)
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Args:
        x: First input (array-like or scalar, non-negative values)
        y: Second input (optional, non-negative values, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Distance as float or array (range [0, 1])
    
    Notes:
        - Requires non-negative input values (typical for species abundance data)
        - Returns 0 when both vectors are zero (perfect similarity)
        - Range is [0, 1] where 0 = identical, 1 = completely different
        - Commonly used in ecological community analysis
        - Memory management protects against large feature dimensions
    """
    distance_calculator = BrayCurtisDistance()
    return distance_calculator.compute(x, y, axis)