# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Mountford similarity implementation for binary data"""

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


_ZERO_ATTRIBUTES_WARNING = "Cannot compute Mountford similarity with zero attributes. Returning NaN."


class MountfordSimilarity(BinaryCountsMixin, BinaryInputMixin, BaseDistance):
    """Memory-efficient Mountford similarity metric implementation for binary data

    Formula: S = a / (0.5(ab + ac) + bc), clipped to [0, 1]
    """

    @property
    def name(self) -> str:
        return "mountford"

    def _from_counts(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """The measure on arrays of contingency counts, for the cross and sparse paths."""
        return self._compute_mountford_safe(a, b, c, d)

    def _compute_mountford_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute Mountford similarity coefficient safely handling edge cases.
        
        Mountford = a / (0.5(ab + ac) + bc)
        
        Edge case handling:
        1. Perfect overlap (a > 0, b = c = 0): M* = 1
        2. No overlap, both non-empty (a = 0, b > 0, c > 0): M* = 0
        3. One empty, no intersection (a = 0, (b = 0, c > 0) or (b > 0, c = 0)): M* = 0
        4. Both empty sets (a = b = c = 0): M* = 1
        5. General case: Use formula directly
        
        Args:
            a, b, c, d: Contingency table values
            
        Returns:
            Mountford similarity coefficient(s) with proper handling of edge cases
        """
        # Ensure all inputs are float arrays to prevent overflow
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)

        # Initialize result array
        result = np.zeros_like(a, dtype=np.float64)

        # Define epsilon for zero checks
        eps = np.finfo(np.float64).eps

        # Case 4: Both empty sets (a = b = c = 0) -> M* = 1
        both_empty_mask = (np.abs(a) <= eps) & (np.abs(b) <= eps) & (np.abs(c) <= eps)
        if np.any(both_empty_mask):
            result[both_empty_mask] = 1.0

        # Case 1: Perfect overlap (a > 0, b = c = 0) -> M* = 1
        perfect_overlap_mask = (a > eps) & (np.abs(b) <= eps) & (np.abs(c) <= eps)
        if np.any(perfect_overlap_mask):
            result[perfect_overlap_mask] = 1.0

        # Case 3: One empty, no intersection (a = 0, (b = 0, c > 0) or (b > 0, c = 0)) -> M* = 0
        one_empty_mask = (np.abs(a) <= eps) & (
            ((np.abs(b) <= eps) & (c > eps)) |  # x is empty, y is not
            ((b > eps) & (np.abs(c) <= eps))   # y is empty, x is not
        ) & ~both_empty_mask
        if np.any(one_empty_mask):
            result[one_empty_mask] = 0.0

        # Case 2: No overlap, both non-empty (a = 0, b > 0, c > 0) -> M* = 0
        no_overlap_mask = (np.abs(a) <= eps) & (b > eps) & (c > eps)
        if np.any(no_overlap_mask):
            result[no_overlap_mask] = 0.0

        # Case 5: General case - use formula directly
        # This includes cases where a > 0 and at least one of b, c > 0
        general_mask = ~(both_empty_mask | perfect_overlap_mask | one_empty_mask | no_overlap_mask)
        if np.any(general_mask):
            # Compute denominator: 0.5(ab + ac) + bc
            denominator = 0.5 * (a[general_mask] * b[general_mask] + a[general_mask] * c[general_mask]) + b[general_mask] * c[general_mask]
            
            # Additional safety check for denominator
            valid_denom_mask = denominator > eps
            if np.any(valid_denom_mask):
                valid_indices = np.where(general_mask)[0][valid_denom_mask]
                result[valid_indices] = a[valid_indices] / denominator[valid_denom_mask]
            
            # Handle any remaining edge cases in general mask with zero denominator
            invalid_denom_mask = denominator <= eps
            if np.any(invalid_denom_mask):
                invalid_indices = np.where(general_mask)[0][invalid_denom_mask]
                # If denominator is 0 but we're in general case, likely means a = 0
                result[invalid_indices] = 0.0

        # Final safety: clamp all results to valid range [0, 1]
        result = np.clip(result, 0.0, 1.0)
        
        return result

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Mountford similarity for binary data.
        
        Mountford = a / (0.5(ab + ac) + bc)
        
        Where a, b, c, d are from the 2x2 contingency table:
        - a: both vectors have 1
        - b: x has 1, y has 0
        - c: x has 0, y has 1
        - d: both vectors have 0

        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (range: [0, 1])
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Mountford similarity between two binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        if x.size == 0:
            import warnings
            warnings.warn(_ZERO_ATTRIBUTES_WARNING, 
                         UserWarning, stacklevel=4)
            return np.nan
        
        a, b, c, d = binary_contingency_matrix(x, y)
        result = self._compute_mountford_safe(a, b, c, d)
        return float(result[0] if result.ndim > 0 else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Mountford similarity between a binary vector and an array of binary vectors."""
        validate_point_to_array_dimensions(point, array)
        
        if point.size == 0:
            import warnings
            warnings.warn(_ZERO_ATTRIBUTES_WARNING, 
                         UserWarning, stacklevel=4)
            return np.full(array.shape[0], np.nan)
        
        # Expand point to match array for contingency computation
        point_expanded = np.tile(point, (array.shape[0], 1))
        a, b, c, d = binary_contingency_matrix(point_expanded, array)
        
        return self._compute_mountford_safe(a, b, c, d)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Mountford similarity between two arrays of binary vectors."""
        validate_binary_shapes_for_similarity(x, y)
        
        if x.ndim == 1:
            if x.size == 0:
                import warnings
                warnings.warn(_ZERO_ATTRIBUTES_WARNING, 
                             UserWarning, stacklevel=4)
                return np.array(np.nan)
        else:
            if x.shape[1] == 0:
                import warnings
                warnings.warn(_ZERO_ATTRIBUTES_WARNING, 
                             UserWarning, stacklevel=4)
                return np.full(x.shape[0], np.nan)
        
        a, b, c, d = binary_contingency_matrix(x, y)
        result = self._compute_mountford_safe(a, b, c, d)
        
        # Return scalar for 1D case
        if x.ndim == 1:
            return result[0] if result.ndim > 0 else result
        
        return result

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Mountford similarities with intelligent memory management.
        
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
        if x.shape[1] == 0:
            import warnings
            warnings.warn(_ZERO_ATTRIBUTES_WARNING, 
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
                use_symmetry=True   # Mountford similarity is symmetric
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
        
        # Compute contingency values using broadcast
        a = np.sum(x_expanded & x_broadcasted, axis=2)  # both 1
        b = np.sum(x_expanded & ~x_broadcasted, axis=2)  # first 1, second 0
        c = np.sum(~x_expanded & x_broadcasted, axis=2)  # first 0, second 1
        
        # Apply Mountford formula directly using broadcast operations
        # Mountford = a / (0.5(ab + ac) + bc)
        eps = np.finfo(np.float64).eps
        
        # Initialize result array
        result = np.zeros_like(a, dtype=np.float64)
        
        # Case 4: Both empty sets (a = b = c = 0) -> M* = 1
        both_empty_mask = (np.abs(a) <= eps) & (np.abs(b) <= eps) & (np.abs(c) <= eps)
        result[both_empty_mask] = 1.0
        
        # Case 1: Perfect overlap (a > 0, b = c = 0) -> M* = 1
        perfect_overlap_mask = (a > eps) & (np.abs(b) <= eps) & (np.abs(c) <= eps)
        result[perfect_overlap_mask] = 1.0
        
        # For all other cases, try to apply the general formula first
        # Compute denominator: 0.5(ab + ac) + bc  
        denominator = 0.5 * (a * b + a * c) + b * c
        
        # Where denominator > 0, apply the formula
        valid_denom_mask = denominator > eps
        result[valid_denom_mask] = a[valid_denom_mask] / denominator[valid_denom_mask]
        
        # Handle special cases where denominator is 0 but we haven't covered them
        zero_denom_mask = (denominator <= eps) & ~both_empty_mask & ~perfect_overlap_mask
        
        # Case 3: One empty, no intersection (a = 0, (b = 0, c > 0) or (b > 0, c = 0)) -> M* = 0
        one_empty_mask = (np.abs(a) <= eps) & (
            ((np.abs(b) <= eps) & (c > eps)) |  # x is empty, y is not
            ((b > eps) & (np.abs(c) <= eps))   # y is empty, x is not
        )
        result[zero_denom_mask & one_empty_mask] = 0.0
        
        # Case 2: No overlap, both non-empty (a = 0, b > 0, c > 0) -> M* = 0
        no_overlap_mask = (np.abs(a) <= eps) & (b > eps) & (c > eps)
        result[zero_denom_mask & no_overlap_mask] = 0.0
        
        # Any remaining zero denominator cases should also be 0
        result[zero_denom_mask & ~one_empty_mask & ~no_overlap_mask] = 0.0
        
        # Final safety: clamp all results to valid range [0, 1]
        return np.clip(result, 0.0, 1.0)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Mountford similarity from a single binary point to an array of binary points.
        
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
        
        return self._compute_mountford_safe(a, b, c, d)


def mountford_similarity(x: np.ndarray | list | int | float, 
                        y: np.ndarray | list | int | float | None = None, 
                        axis: int = 0) -> float | np.ndarray:
    """
    Compute Mountford similarity for binary data using optimized vectorized operations with automatic memory management.

    Mountford = a / (0.5(ab + ac) + bc)
    
    where:
    - a = both vectors have 1 (intersection)
    - b = first vector has 1, second has 0
    - c = first vector has 0, second has 1
    - d = both vectors have 0 (not used in calculation)

    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.

    The Mountford coefficient is designed to measure similarity between binary vectors
    with emphasis on shared presence (positive matches) while accounting for the 
    asymmetric contribution of disagreements through a weighted denominator.

    Edge case handling:
    1. Perfect overlap (a > 0, b = c = 0): M* = 1 (identical non-empty sets)
    2. No overlap, both non-empty (a = 0, b > 0, c > 0): M* = 0 (no shared features)
    3. One empty, no intersection (a = 0, one of b,c = 0): M* = 0 (no similarity with empty)
    4. Both empty sets (a = b = c = 0): M* = 1 (identical empty sets)
    5. General case: Use formula directly

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)

    Returns:
        Similarity as float or array (values from 0 to 1)

    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).
        Empty inputs return NaN.

        The Mountford similarity is particularly useful for ecological and biological
        applications where you want to weight the importance of shared presence
        relative to the pattern of absences and disagreements.
    """
    similarity_calculator = MountfordSimilarity()
    return similarity_calculator.compute(x, y, axis)