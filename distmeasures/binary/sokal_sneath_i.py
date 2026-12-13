# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Sokal and Sneath I similarity implementation for binary data"""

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


def _sokal_sneath_i(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """a / (a + 2(b + c)), and 1 for two vectors without a single 1.

    The formula is 0/0 there. Two all-zero vectors are two identical empty
    sets, so they score the measure's value at identity, as Jaccard and Dice
    do (and SciPy does for those two). This is the rule every binary measure
    that compares the 1s follows. Vectors with no elements at all are not
    data, and give NaN as an empty input does everywhere.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    denominator = a + 2 * (b + c)
    result = np.divide(a, denominator, out=np.ones_like(denominator), where=denominator != 0)
    result[(a + b + c + np.asarray(d, dtype=np.float64)) == 0] = np.nan
    return result


class SokalSneathISimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Sokal and Sneath I similarity metric implementation for binary data

    Formula: S = a / (a + 2(b + c)); two all-zero vectors score 1.
    """

    @property
    def name(self) -> str:
        return "sokal_sneath_i"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        return _sokal_sneath_i(a, b, c, d)

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Sokal and Sneath I similarity for binary data.
        
        Sokal and Sneath I similarity = |A ∩ B| / (|A ∩ B| + 2 * (|A - B| + |B - A|))
        = a / (a + 2 * (b + c))
        where:
        - a = both vectors have 1 (intersection)
        - b = first vector has 1, second has 0
        - c = first vector has 0, second has 1
        
        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Sokal and Sneath I similarity between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        
        a, b, c, d = binary_contingency_matrix(x, y)
        return float(_sokal_sneath_i(a, b, c, d)[0])

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Sokal and Sneath I similarity between a binary vector and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        
        
        # Expand point to match array for contingency computation
        point_expanded = np.tile(point, (array.shape[0], 1))
        a, b, c, d = binary_contingency_matrix(point_expanded, array)
        return _sokal_sneath_i(a, b, c, d)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Sokal and Sneath I similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        
        a, b, c, d = binary_contingency_matrix(x, y)
        result = _sokal_sneath_i(a, b, c, d)

        # Return scalar for 1D case
        if x.ndim == 1:
            return result[0] if result.ndim > 0 else result
        
        return result

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Sokal and Sneath I similarities with intelligent memory management.
        
        Args:
            x: Input binary data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            # The row against itself, as on the diagonal of a larger matrix:
            # 1, an all-zero row included.
            return np.atleast_2d(self._compute_point_to_point(x, x))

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
                use_symmetry=True   # Sokal-Sneath I similarity is symmetric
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
        return _sokal_sneath_i(a, b, c, d)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Sokal and Sneath I similarity from a single binary point to an array of binary points.
        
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
        return _sokal_sneath_i(a, b, c, d)


def sokal_sneath_i_similarity(x: np.ndarray | list | int | float, 
                             y: np.ndarray | list | int | float | None = None, 
                             axis: int = 0) -> float | np.ndarray:
    """
    Compute Sokal and Sneath I similarity for binary data using optimized vectorized operations with automatic memory management.

    Sokal and Sneath I similarity = |A ∩ B| / (|A ∩ B| + 2 * (|A - B| + |B - A|))
    = a / (a + 2 * (b + c))
    
    where:
    - a = both vectors have 1 (intersection)
    - b = first vector has 1, second has 0
    - c = first vector has 0, second has 1

    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.

    The Sokal and Sneath I coefficient gives double weight to mismatches compared 
    to matches, making it more conservative than simple matching or Jaccard similarity.
    It only considers positive matches in the numerator and heavily penalizes 
    disagreements in the denominator.

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Similarity as float or array (values between 0 and 1). Two all-zero
        vectors score 1: the formula is 0/0 there, and two identical empty
        sets take the value at identity, as for Jaccard and Dice.

    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).

        Sokal and Sneath I similarity is particularly useful when mismatches
        should be heavily penalized and you want to emphasize agreement on
        positive attributes while being conservative about overall similarity.
    """
    similarity_calculator = SokalSneathISimilarity()
    return similarity_calculator.compute(x, y, axis)