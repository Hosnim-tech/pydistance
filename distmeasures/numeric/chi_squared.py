# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized Chi-squared distance implementation"""

import numpy as np
from ..base import BaseDistance
from ..utils import (validate_non_negative,
                     validate_point_to_array_dimensions, validate_array_shapes,
                     prepare_pairwise_computation, safe_divide, memory_efficient_pairwise,
                     get_optimal_memory_strategy)

class ChiSquaredDistance(BaseDistance):
    """Optimized Chi-squared distance metric implementation with smart memory management
    
    The Chi-squared distance is commonly used in computer vision and statistics
    to compare histograms and probability distributions. It's particularly useful
    for comparing bag-of-visual-words representations and histogram data.
    
    Formula: d(x, y) = Σ(x_i - y_i)² / (x_i + y_i)
    
    Range: [0, âˆž) where 0 indicates identical distributions and larger values
    indicate greater dissimilarity.
    
    Note: If both corresponding elements are zero, their contribution to the 
    distance is defined as 0. The distance requires non-negative values as it's
    typically used with histogram/frequency data.
    """
    
    @property
    def name(self) -> str:
        return "chi_squared"
    

    def _prepare(self, x, y, axis, mode):
        """Chi-squared is defined only for non-negative input."""
        validate_non_negative(x, "Chi-squared")
        if y is not None:
            validate_non_negative(y, "Chi-squared")
        return x, y

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Chi-squared distance with automatic memory management.
        
        Args:
            x: First input (array-like or scalar, non-negative values)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Distance as float or array (range [0, âˆž))
        
        Raises:
            ValueError: If inputs contain negative values (Chi-squared expects non-negative data)
        """
        return self._dispatch(x, y, axis)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        numerator = (x - y) ** 2
        denominator = x + y
        distances = safe_divide(numerator, denominator, 0.0)
        return float(np.sum(distances))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        
        point_broadcasted = point[np.newaxis, :]
        numerator = (array - point_broadcasted) ** 2
        denominator = array + point_broadcasted
        
        distances = safe_divide(numerator, denominator, 0.0)
        return np.sum(distances, axis=1)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> float | np.ndarray:
        validate_array_shapes(x, y)
        
        numerator = (x - y) ** 2
        denominator = x + y
        distances = safe_divide(numerator, denominator, 0.0)
        
        if x.ndim == 2:
            return np.sum(distances, axis=1)
        else:
            return float(np.sum(distances))

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise distances with intelligent memory management.
        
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
                use_symmetry=True   # Chi-squared distance is symmetric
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
        x_expanded = x[:, np.newaxis, :]        # (n, 1, d)
        x_broadcasted = x[np.newaxis, :, :]     # (1, n, d)
        
        numerator = (x_expanded - x_broadcasted) ** 2
        denominator = x_expanded + x_broadcasted
        
        distances = safe_divide(numerator, denominator, 0.0)
        return np.sum(distances, axis=2)
    
    def _point_to_array_distance_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Chi-squared distance from a single point to an array of points.
        
        Args:
            point: Single point of shape (1, n_features) or (n_features,)
            array: Array of points of shape (n_points, n_features)
            
        Returns:
            Array of distances of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        numerator = (array - point) ** 2
        denominator = array + point
        
        distances = safe_divide(numerator, denominator, 0.0)
        return np.sum(distances, axis=1)


def chi_squared_distance(x: np.ndarray | list | int | float, 
                        y: np.ndarray | list | int | float | None = None, 
                        axis: int = 0) -> float | np.ndarray:
    """
    Compute Chi-squared distance with automatic memory management.
    
    The Chi-squared distance is commonly used in computer vision and statistics
    to compare histograms and probability distributions. It's particularly effective
    for comparing bag-of-visual-words representations and frequency data.
    
    Formula: d(x, y) = Σ(x_i - y_i)² / (x_i + y_i)
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Args:
        x: First input (array-like or scalar, non-negative values)
        y: Second input (optional, non-negative values)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Distance as float or array (range [0, âˆž))
    
    Notes:
        - Requires non-negative input values (typical for histogram/frequency data)
        - Returns 0 when both vectors are zero at corresponding positions
        - Range is [0, âˆž) where 0 = identical, larger values = more different
        - Commonly used in computer vision for histogram comparison
        - Derived from Pearson's chi-squared test statistic but made symmetric
    """
    distance_calculator = ChiSquaredDistance()
    return distance_calculator.compute(x, y, axis)