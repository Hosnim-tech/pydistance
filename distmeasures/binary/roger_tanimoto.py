# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Roger and Tanimoto similarity implementation for binary data"""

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


class RogerTanimotoSimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Roger and Tanimoto similarity metric implementation for binary data

    Formula: S = (a + d) / (a + 2b + 2c + d)
    """

    @property
    def name(self) -> str:
        return "roger_tanimoto"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        return (a + d) / (a + 2 * b + 2 * c + d)

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Roger and Tanimoto similarity for binary data.
        
        Roger and Tanimoto similarity = (a + d) / (a + 2b + 2c + d)
        where:
        - a: both vectors have 1
        - b: first has 1, second has 0
        - c: first has 0, second has 1
        - d: both vectors have 0
        
        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (values between 0 and 1)
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Roger and Tanimoto similarity between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        a, b, c, d = binary_contingency_matrix(x, y)
        a, b, c, d = a[0], b[0], c[0], d[0]  # Extract scalar values
        
        # The denominator is a + 2b + 2c + d = n + b + c, so it is at least n
        # and cannot vanish for any input with attributes. Zero-width input is
        # intercepted at dispatch, so no zero-denominator branch is reachable.
        denominator = a + 2*b + 2*c + d
        return float((a + d) / denominator)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Roger and Tanimoto similarity between a binary vector and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        
        a, b, c, d = binary_contingency_matrix(array, point[np.newaxis, :])
        denominator = a + 2*b + 2*c + d
        return (a + d) / denominator

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Roger and Tanimoto similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        # Reached only for two 2-D inputs; get_computation_mode routes a 1-D
        # pair to point_to_point, so no flat branch is needed here.
        a, b, c, d = binary_contingency_matrix(x, y)
        denominator = a + 2*b + 2*c + d
        return (a + d) / denominator

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Roger and Tanimoto similarities with intelligent memory management.
        
        Args:
            x: Input binary data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            return np.array([[1.0]])

        # Unreachable through compute(), which rejects zero-size input at
        # dispatch, but kept so a direct call still yields NaN rather than the
        # 1.0 that the self-similarity diagonal would otherwise leave behind.
        n_attributes = x.shape[1]
        if n_attributes == 0:
            import warnings
            warnings.warn(
                "Cannot compute Roger and Tanimoto similarity with zero attributes. Returning NaN.",
                UserWarning, stacklevel=4)
            return np.full((x.shape[0], x.shape[0]), np.nan)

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
                use_symmetry=True   # Roger-Tanimoto similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Args:
            x: Input binary data of shape (n_samples, n_features)
            
        Returns:
            Pairwise similarity matrix
        """
        n_vectors = x.shape[0]
        result = np.full((n_vectors, n_vectors), np.nan, dtype=float)
        
        # Direct broadcast computation
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        # Compute contingency values using broadcasting
        a = np.sum(x_expanded & x_broadcasted, axis=2)  # Both 1
        b = np.sum(x_expanded & (~x_broadcasted), axis=2)  # First 1, second 0
        c = np.sum((~x_expanded) & x_broadcasted, axis=2)  # First 0, second 1
        d = np.sum((~x_expanded) & (~x_broadcasted), axis=2)  # Both 0
        
        denominator = a + 2*b + 2*c + d
        
        # Handle zero denominators
        valid_mask = denominator != 0
        if np.any(valid_mask):
            result[valid_mask] = (a[valid_mask] + d[valid_mask]) / denominator[valid_mask]
        
        # Set diagonal to 1.0 (self-similarity)
        np.fill_diagonal(result, 1.0)
        
        # Check if any similarities are NaN and warn
        if np.any(np.isnan(result)) and not np.all(np.isnan(result)):
            import warnings
            warnings.warn("Some pairwise Roger and Tanimoto similarity computations have zero denominator. Returning NaN for those cases.", 
                         UserWarning, stacklevel=4)
        
        return result

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Roger and Tanimoto similarity from a single binary point to an array of binary points.
        
        Args:
            point: Single binary point of shape (1, n_features) or (n_features,)
            array: Array of binary points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]

        # point is already 2-D here; adding another axis would make it 3-D and
        # break broadcasting against array.
        a, b, c, d = binary_contingency_matrix(array, point)
        denominator = a + 2*b + 2*c + d
        
        # Handle zero denominators
        result = np.full_like(denominator, np.nan, dtype=float)
        valid_mask = denominator != 0
        if np.any(valid_mask):
            result[valid_mask] = (a[valid_mask] + d[valid_mask]) / denominator[valid_mask]
        
        return result


def roger_tanimoto_similarity(x: np.ndarray | list | int | float, 
                             y: np.ndarray | list | int | float | None = None, 
                             axis: int = 0) -> float | np.ndarray:
    """
    Compute Roger and Tanimoto similarity for binary data using optimized vectorized operations with automatic memory management.

    Roger and Tanimoto similarity = (a + d) / (a + 2b + 2c + d)
    
    where:
    - a: both vectors have 1 (positive matches)
    - b: first has 1, second has 0 (mismatches)
    - c: first has 0, second has 1 (mismatches)  
    - d: both vectors have 0 (negative matches)

    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.

    The Roger and Tanimoto similarity ranges from 0 to 1, where:
    - 1: perfect agreement (all attributes match)
    - 0: complete disagreement or when denominator approaches infinity due to mismatches

    This similarity metric gives double weight to mismatches (b and c) in the denominator,
    making it more conservative than simple matching coefficient and more sensitive to 
    disagreements between vectors.

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Similarity as float or array (values between 0 and 1)

    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).

        The Roger and Tanimoto similarity is particularly useful when you want to 
        penalize mismatches more heavily than simple agreement measures, making it
        suitable for applications where disagreements are more significant than agreements.
    """
    similarity_calculator = RogerTanimotoSimilarity()
    return similarity_calculator.compute(x, y, axis)