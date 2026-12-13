# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Simple Matching similarity implementation for binary data"""

import numpy as np
from ..base import BaseDistance, BinaryInputMixin
from ._counts import BinaryCountsMixin
from ..utils import (
    validate_point_to_array_dimensions,
    prepare_pairwise_computation,
    validate_binary_shapes_for_similarity,
    compute_binary_matches,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy
)


class SimpleMatchingSimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Simple Matching similarity metric implementation for binary data

    Formula: S = (a + d) / (a + b + c + d)
    """

    @property
    def name(self) -> str:
        return "simple_matching"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        return (a + d) / (a + b + c + d)

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Simple Matching similarity for binary data.
        
        Simple Matching similarity = (matches) / (total attributes)
        where matches = number of positions where both vectors have the same value (0 or 1)

        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Simple Matching similarity between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        matches = compute_binary_matches(x, y)
        total = len(x)
        return float(matches / total) if total > 0 else 1.0

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Simple Matching similarity between a binary vector and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        matches = compute_binary_matches(array, point[np.newaxis, :])
        total = array.shape[1]
        # asarray, not a cast: the shared binary helpers are declared
        # float | ndarray because they serve the point-to-point paths
        # too, so the array-wise contract has to be made good here. It
        # is a no-op on something that is already an array.
        return np.asarray(matches / total if total > 0
                          else np.ones_like(matches, dtype=float))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Simple Matching similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        matches = compute_binary_matches(x, y)
        
        if x.ndim == 1:
            total = len(x)
            return np.array(matches / total if total > 0 else 1.0)
        else:
            total = x.shape[1]
            return np.asarray(matches / total if total > 0
                          else np.ones_like(matches, dtype=float))

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Simple Matching similarities with intelligent memory management.
        
        Args:
            x: Input binary data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return np.array([[1.0]])

        # Check for zero attributes case
        n_samples, n_attributes = x.shape

        # Use default memory budget (1.0 GB) for strategy determination
        strategy, _ = get_optimal_memory_strategy(n_samples, n_attributes, 1.0)
        
        if strategy == "broadcasting":
            # Use fast broadcasting approach
            return self._compute_pairwise_broadcasting(x)
        else:
            # Use memory-efficient chunked approach with default settings
            return memory_efficient_pairwise_similarity(
                data=x,
                point_similarity_func=self._point_to_array_similarity_func,
                max_memory_gb=2.0,  # Use reasonable default
                use_symmetry=True   # Simple Matching similarity is symmetric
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
        n_attributes = x.shape[1]
        x_expanded = x[:, np.newaxis, :]
        x_broadcasted = x[np.newaxis, :, :]
        matches = np.sum(x_expanded == x_broadcasted, axis=2)
        return matches / n_attributes

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Simple Matching similarity from a single binary point to an array of binary points.
        
        Args:
            point: Single binary point of shape (1, n_features) or (n_features,)
            array: Array of binary points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        matches = compute_binary_matches(array, point)
        total = array.shape[1]
        return np.asarray(matches / total if total > 0
                          else np.ones_like(matches, dtype=float))


def simple_matching_similarity(x: np.ndarray | list | int | float, 
                              y: np.ndarray | list | int | float | None = None, 
                              axis: int = 0) -> float | np.ndarray:
    """
    Compute Simple Matching similarity for binary data using optimized vectorized operations with automatic memory management.
    
    Simple Matching similarity = (matches) / (total attributes)
    where matches = number of positions where both vectors have the same value (0 or 1)
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Similarity as float or array
        
    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).
        Unlike Jaccard similarity, Simple Matching considers both 0-0 and 1-1 matches.
    """
    similarity_calculator = SimpleMatchingSimilarity()
    return similarity_calculator.compute(x, y, axis)