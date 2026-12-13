# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Russell-Rao similarity implementation for binary data"""

import numpy as np
from ..base import BaseDistance, BinaryInputMixin
from ._counts import BinaryCountsMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_binary_shapes_for_similarity,
    prepare_pairwise_computation,
    compute_binary_intersections,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy
)


class RussellRaoSimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Russell-Rao similarity metric implementation for binary data

    Formula: S = a / (a + b + c + d)
    """

    @property
    def name(self) -> str:
        return "russell_rao"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        return a / (a + b + c + d)

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Russell-Rao similarity for binary data.
        
        Russell-Rao similarity = |A ∩ B| / n
        where n is the total number of attributes (vector length)
        
        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Russell-Rao similarity between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        n_attributes = x.size
        
        intersection = compute_binary_intersections(x, y)
        return float(intersection / n_attributes)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Russell-Rao similarity between a binary vector and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        n_attributes = point.size
        
        intersections = compute_binary_intersections(array, point[np.newaxis, :])
        # asarray, not a cast: the shared binary helpers are declared
        # float | ndarray because they serve the point-to-point paths
        # too, so the array-wise contract has to be made good here. It
        # is a no-op on something that is already an array.
        return np.asarray(intersections / n_attributes)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Russell-Rao similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        intersections = compute_binary_intersections(x, y)
        
        if x.ndim == 1:
            n_attributes = x.size
            return np.array(intersections / n_attributes)
        else:
            n_attributes = x.shape[1]
            return np.asarray(intersections / n_attributes)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Russell-Rao similarities with intelligent memory management.
        
        Args:
            x: Input binary data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            # Russell-Rao is the one binary measure here whose self-similarity
            # is not 1: S(x, x) = a/n counts only the attributes where x is 1,
            # so an all-zero vector scores 0 against itself. The n >= 2 diagonal
            # computes that, and the single-row case has to agree with it.
            return np.array([[float(np.sum(x)) / x.shape[-1]]])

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
                use_symmetry=True   # Russell-Rao similarity is symmetric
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
        intersections = np.sum(x_expanded & x_broadcasted, axis=2)
        return np.asarray(intersections / n_attributes)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Russell-Rao similarity from a single binary point to an array of binary points.
        
        Args:
            point: Single binary point of shape (1, n_features) or (n_features,)
            array: Array of binary points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_attributes = point.shape[1]
        intersections = compute_binary_intersections(array, point)
        return np.asarray(intersections / n_attributes)


def russell_rao_similarity(x: np.ndarray | list | int | float, 
                          y: np.ndarray | list | int | float | None = None, 
                          axis: int = 0) -> float | np.ndarray:
    """
    Compute Russell-Rao similarity for binary data using optimized vectorized operations with automatic memory management.

    Russell-Rao similarity = |A ∩ B| / n
    where n is the total number of attributes (vector length)

    The Russell-Rao coefficient focuses only on positive matches (both vectors have 1) 
    and normalizes by the total number of attributes. Unlike Jaccard similarity, 
    it doesn't consider the union and is affected by the total vector length.
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Similarity as float or array (values between 0 and 1)

    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).

        Russell-Rao similarity is particularly useful when the absence of features
        (0-0 matches) should not contribute to similarity, and when you want to
        normalize by the total feature space rather than just active features.
    """
    similarity_calculator = RussellRaoSimilarity()
    return similarity_calculator.compute(x, y, axis)