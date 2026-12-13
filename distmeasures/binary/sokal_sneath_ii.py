# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Sokal and Sneath II similarity implementation for binary data"""

import numpy as np
from ..base import BaseDistance, BinaryInputMixin
from ._counts import BinaryCountsMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_binary_shapes_for_similarity,
    prepare_pairwise_computation,
    binary_contingency_matrix,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy
)


class SokalSneathIISimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Sokal and Sneath II similarity metric implementation for binary data

    Formula: S = 2(a + d) / (2(a + d) + b + c)
    """

    @property
    def name(self) -> str:
        return "sokal_sneath_ii"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        denominator = 2 * (a + d) + b + c
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(denominator == 0, np.nan, (2 * (a + d)) / denominator)

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Sokal and Sneath II similarity for binary data.
        
        Sokal and Sneath II similarity = (2a + 2d) / (2a + 2d + b + c)
        = 2 * (a + d) / (2 * (a + d) + b + c)
        where:
        - a = both vectors have 1 (intersection)
        - b = first vector has 1, second has 0
        - c = first vector has 0, second has 1
        - d = both vectors have 0 (negative matches)
        
        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Sokal and Sneath II similarity between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        
        a, b, c, d = binary_contingency_matrix(x, y)
        # Convert to scalar values for point-to-point computation
        a, b, c, d = float(a[0]), float(b[0]), float(c[0]), float(d[0])
        
        denominator = 2 * (a + d) + b + c
        if denominator == 0:
            import warnings
            warnings.warn("No matches or differences found. Returning NaN.", 
                         UserWarning, stacklevel=4)
            return np.nan
        
        return (2 * (a + d)) / denominator

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Sokal and Sneath II similarity between a binary vector and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        
        
        # Expand point to match array for contingency computation
        point_expanded = np.tile(point, (array.shape[0], 1))
        a, b, c, d = binary_contingency_matrix(point_expanded, array)
        
        denominator = 2 * (a + d) + b + c
        
        # Handle zero denominator cases
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.where(denominator == 0, np.nan, (2 * (a + d)) / denominator)
        
        return result

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Sokal and Sneath II similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        
        a, b, c, d = binary_contingency_matrix(x, y)
        denominator = 2 * (a + d) + b + c
        
        # Handle zero denominator cases
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.where(denominator == 0, np.nan, (2 * (a + d)) / denominator)
        
        # Return scalar for 1D case
        if x.ndim == 1:
            return result[0] if result.ndim > 0 else result
        
        return result

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Sokal and Sneath II similarities with intelligent memory management.
        
        Args:
            x: Input binary data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return np.array([[1.0]])


        n_samples, n_features = x.shape
        
        # Use default memory budget (1.0 GB) for strategy determination
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            # Use fast broadcasting approach
            return self._compute_pairwise_broadcasting(x)
        else:
            # Use memory-efficient chunked approach with default settings
            return memory_efficient_pairwise_similarity(
                data=x,
                point_similarity_func=self._point_to_array_similarity_func,
                max_memory_gb=2.0,  # reasonable default
                use_symmetry=True   # Sokal-Sneath II similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Args:
            x: Input binary data of shape (n_samples, n_features)
            
        Returns:
            Pairwise similarity matrix
        """
        # Direct broadcast computation
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        # Compute contingency values using broadcasting
        a = np.sum(x_expanded & x_broadcasted, axis=2)  # Both 1
        b = np.sum(x_expanded & (~x_broadcasted), axis=2)  # First 1, second 0
        c = np.sum((~x_expanded) & x_broadcasted, axis=2)  # First 0, second 1
        d = np.sum((~x_expanded) & (~x_broadcasted), axis=2)  # Both 0
        
        # Sokal-Sneath II: (2 * (a + d)) / (2 * (a + d) + b + c)
        denominator = 2 * (a + d) + b + c
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.where(denominator == 0, np.nan, (2 * (a + d)) / denominator)
        
        return result

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Sokal and Sneath II similarity from a single binary point to an array of binary points.
        
        Args:
            point: Single binary point of shape (1, n_features) or (n_features,)
            array: Array of binary points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        # Expand point to match array for contingency computation
        point_expanded = np.tile(point, (array.shape[0], 1))
        a, b, c, d = binary_contingency_matrix(point_expanded, array)
        
        denominator = 2 * (a + d) + b + c
        
        # Handle zero denominator cases
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.where(denominator == 0, np.nan, (2 * (a + d)) / denominator)
        
        return result


def sokal_sneath_ii_similarity(x: np.ndarray | list | int | float, 
                              y: np.ndarray | list | int | float | None = None, 
                              axis: int = 0) -> float | np.ndarray:
    """
    Compute Sokal and Sneath II similarity for binary data using optimized vectorized operations with automatic memory management.

    Sokal and Sneath II similarity = (2a + 2d) / (2a + 2d + b + c)
    = 2 * (a + d) / (2 * (a + d) + b + c)
    
    where:
    - a = both vectors have 1 (intersection)
    - b = first vector has 1, second has 0
    - c = first vector has 0, second has 1
    - d = both vectors have 0 (negative matches)

    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.

    The Sokal and Sneath II coefficient gives equal weight to both positive matches (a)
    and negative matches (d), making it more balanced than Sokal-Sneath I. It emphasizes
    overall agreement (both positive and negative) while still penalizing disagreements.
    The coefficient doubles the weight of matches relative to mismatches.

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Similarity as float or array (values between 0 and 1)

    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).

        Sokal and Sneath II similarity is particularly useful when both positive
        and negative matches are considered equally important, and you want to
        emphasize overall agreement while maintaining some penalty for disagreements.
    """
    similarity_calculator = SokalSneathIISimilarity()
    return similarity_calculator.compute(x, y, axis)