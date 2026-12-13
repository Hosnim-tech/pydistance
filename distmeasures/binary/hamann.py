# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Hamann similarity implementation for binary data"""

import numpy as np
from ..base import BaseDistance, BinaryInputMixin
from ._counts import BinaryCountsMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_binary_shapes_for_similarity,
    prepare_pairwise_computation,
    compute_binary_matches,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy
)


class HamannSimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Hamann similarity metric implementation for binary data

    Formula: S = ((a + d) - (b + c)) / (a + b + c + d)
    """

    @property
    def name(self) -> str:
        return "hamann"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        n = a + b + c + d
        return (2 * (a + d) - n) / n

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Hamann similarity for binary data.
        
        Hamann similarity = (matches - mismatches) / total_attributes
                         = (a + d - b - c) / n
                         = (2 * matches - total_attributes) / total_attributes
        where:
        - a: both vectors have 1
        - b: first has 1, second has 0
        - c: first has 0, second has 1
        - d: both vectors have 0
        - n: total number of attributes (vector length)
        
        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (values between -1 and 1)
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Hamann similarity between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        n_attributes = x.size
        
        matches = compute_binary_matches(x, y)
        return float((2 * matches - n_attributes) / n_attributes)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Hamann similarity between a binary vector and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        n_attributes = point.size
        
        matches = compute_binary_matches(array, point[np.newaxis, :])
        # asarray, not a cast: the shared binary helpers are declared
        # float | ndarray because they serve the point-to-point paths
        # too, so the array-wise contract has to be made good here. It
        # is a no-op on something that is already an array.
        return np.asarray((2 * matches - n_attributes) / n_attributes)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Hamann similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        matches = compute_binary_matches(x, y)
        
        if x.ndim == 1:
            n_attributes = x.size
            return np.array((2 * matches - n_attributes) / n_attributes)
        else:
            n_attributes = x.shape[1]
            return np.asarray((2 * matches - n_attributes) / n_attributes)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Hamann similarities with intelligent memory management.
        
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
                use_symmetry=True   # Hamann similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Args:
            x: Input binary data of shape (n_samples, n_features)
            
        Returns:
            Pairwise similarity matrix
        """
        n_attributes = x.shape[1]
        
        # Direct broadcast computation
        x_expanded = x[:, np.newaxis, :]
        x_broadcasted = x[np.newaxis, :, :]
        matches = np.sum(x_expanded == x_broadcasted, axis=2)
        return np.asarray((2 * matches - n_attributes) / n_attributes)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Hamann similarity from a single binary point to an array of binary points.
        
        Args:
            point: Single binary point of shape (1, n_features) or (n_features,)
            array: Array of binary points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_attributes = point.shape[1]
        matches = compute_binary_matches(array, point)
        return np.asarray((2 * matches - n_attributes) / n_attributes)


def hamann_similarity(x: np.ndarray | list | int | float, 
                     y: np.ndarray | list | int | float | None = None, 
                     axis: int = 0) -> float | np.ndarray:
    """
    Compute Hamann similarity for binary data using optimized vectorized operations with automatic memory management.

    Hamann similarity = (matches - mismatches) / total_attributes
                      = (a + d - b - c) / n
                      = (2 * matches - total_attributes) / total_attributes
    
    where:
    - a: both vectors have 1 (positive matches)
    - b: first has 1, second has 0 (mismatches)
    - c: first has 0, second has 1 (mismatches)  
    - d: both vectors have 0 (negative matches)
    - n: total number of attributes (vector length)
    - matches = a + d (total matches)
    - mismatches = b + c (total mismatches)

    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.

    The Hamann similarity ranges from -1 to +1, where:
    - +1: perfect agreement (all attributes match)
    - 0: equal number of matches and mismatches
    - -1: perfect disagreement (no attributes match)

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Similarity as float or array (values between -1 and 1)

    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).

        The Hamann similarity is particularly useful when both positive matches (1-1)
        and negative matches (0-0) are considered equally important, and when you want
        to account for the balance between agreement and disagreement.
    """
    similarity_calculator = HamannSimilarity()
    return similarity_calculator.compute(x, y, axis)