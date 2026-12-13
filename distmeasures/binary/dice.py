# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Dice similarity implementation for binary data"""

import numpy as np
from ..base import BaseDistance, BinaryInputMixin
from ._counts import BinaryCountsMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_binary_shapes_for_similarity,
    prepare_pairwise_computation,
    compute_binary_intersections,
    compute_binary_cardinalities,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy
)


class DiceSimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Dice similarity metric implementation for binary data

    Formula: S(x, y) = 2 * |A ∩ B| / (|A| + |B|)
    """

    @property
    def name(self) -> str:
        return "dice"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        denominator = 2 * a + b + c
        return np.divide(2.0 * a, denominator, out=np.ones_like(denominator, dtype=float),
                         where=denominator != 0)

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Dice similarity for binary data.
        
        Dice similarity = 2 * |A ∩ B| / (|A| + |B|)
        
        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Dice similarity for two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        intersection = compute_binary_intersections(x, y)
        cardinality_x = compute_binary_cardinalities(x)
        cardinality_y = compute_binary_cardinalities(y)

        if cardinality_x + cardinality_y == 0:
            return 1.0  # Perfect similarity when both empty

        return float(2.0 * intersection / (cardinality_x + cardinality_y))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Dice similarity between a point and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        intersections = compute_binary_intersections(array, point[np.newaxis, :])
        cardinality_point = compute_binary_cardinalities(point)
        cardinalities_array = compute_binary_cardinalities(array)

        denominators = cardinalities_array + cardinality_point

        return np.divide(
            2.0 * intersections,
            denominators,
            out=np.ones_like(denominators, dtype=float),
            where=denominators != 0,
        )

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Dice similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        intersections = compute_binary_intersections(x, y)
        cardinalities_x = compute_binary_cardinalities(x)
        cardinalities_y = compute_binary_cardinalities(y)

        denominators = cardinalities_x + cardinalities_y

        if x.ndim == 1:
            if denominators == 0:
                return np.array(1.0)
            return np.array(2.0 * intersections / denominators)

        return np.divide(
            2.0 * intersections,
            denominators,
            out=np.ones_like(denominators, dtype=float),
            where=denominators != 0,
        )

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Dice similarities with intelligent memory management.
        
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
                max_memory_gb=2.0,  # Use reasonable default
                use_symmetry=True   # Dice similarity is symmetric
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
        x_expanded = x[:, np.newaxis, :]
        x_broadcasted = x[np.newaxis, :, :]
        intersections = np.sum(x_expanded & x_broadcasted, axis=2)
        cardinalities = np.sum(x, axis=1)  # compute_binary_cardinalities(x) equivalent
        denominators = cardinalities[:, np.newaxis] + cardinalities[np.newaxis, :]
        return np.divide(
            2.0 * intersections,
            denominators,
            out=np.ones_like(denominators, dtype=float),
            where=denominators != 0,
        )

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Dice similarity from a single binary point to an array of binary points.
        
        Args:
            point: Single binary point of shape (1, n_features) or (n_features,)
            array: Array of binary points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        intersections = compute_binary_intersections(array, point)
        cardinality_point = compute_binary_cardinalities(point)
        cardinalities_array = compute_binary_cardinalities(array)
        
        denominators = cardinalities_array + cardinality_point
        
        return np.divide(
            2.0 * intersections,
            denominators,
            out=np.ones_like(denominators, dtype=float),
            where=denominators != 0,
        )


def dice_similarity(x: np.ndarray | list | int | float, 
                   y: np.ndarray | list | int | float | None = None, 
                   axis: int = 0) -> float | np.ndarray:
    """
    Compute Dice similarity for binary data using optimized vectorized operations with automatic memory management.

    Dice similarity = 2 * |A ∩ B| / (|A| + |B|)

    Also known as Sørensen-Dice coefficient or F1 score for binary classification.
    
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

        The Dice coefficient is closely related to the F1 score and is often used
        in image segmentation and information retrieval tasks.
    """
    similarity_calculator = DiceSimilarity()
    return similarity_calculator.compute(x, y, axis)