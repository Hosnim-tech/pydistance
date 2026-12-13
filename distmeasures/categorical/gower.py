# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Gower similarity implementation for categorical data"""

import numpy as np
from ..base import BaseDistance, CategoricalInputMixin
from ..utils import (
    validate_point_to_array_dimensions,
    prepare_pairwise_computation,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy,
    validate_categorical_shapes_for_similarity,
    compute_gower_similarity_scores,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)


class GowerSimilarity(CategoricalInputMixin, BaseDistance):
    """Memory-efficient Gower similarity metric implementation for categorical data
    Formula: S = Σ_k w_k S_k / Σ_k w_k, with S_k = 1 on a match and 0 otherwise
    
    The Gower coefficient (Gower, 1971) is a Type 1 similarity measure that is simple, 
    dynamic, and flexible. It has the ability to compare two different variable types: 
    numerical and categorical. This implementation considers the application of the 
    coefficient only for databases containing categorical variables.
    
    The measure is based on the average value obtained from comparing the attributes 
    between two objects.
    
    Formula for categorical attributes:
    - S_k(x_k, y_k) = 1.0 if x_k == y_k (match)
    - S_k(x_k, y_k) = 0.0 if x_k != y_k (mismatch)
    
    Overall similarity: S(x, y) = sum(w_k * S_k(x_k, y_k)) / n
    where w_k are optional attribute weights (default: all 1.0)
    
    Properties:
    - Range: [0, 1]
    - Symmetric: similarity(x, y) = similarity(y, x)
    - Type 1 measure: matches score 1.0, mismatches score 0.0
    - Supports optional attribute weighting
    - NaN when no valid comparisons exist
    
    Missing value handling:
    - Missing values are represented as -1
    - Positions with missing values in either vector are excluded from calculation
    - Weights are adjusted to account for missing values
    """

    @property
    def name(self) -> str:
        return "gower_categorical"

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                weights: np.ndarray | None = None) -> float | np.ndarray:
        """
        Compute Gower similarity for categorical data.
        
        Gower similarity = sum of weighted attribute similarities / number of attributes
        
        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            weights: Optional array of attribute weights. If None, all weights are 1.0.
                    Length must match the number of attributes.
        
        Returns:
            Similarity as float or array (range: [0, 1], NaN for undefined cases)
        """
        # Validate weights if provided
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            if np.any(weights < 0):
                raise ValueError("Weights must be non-negative")

        return self._dispatch(x, y, axis, weights=weights)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray,
                               weights: np.ndarray | None = None) -> float:
        """Compute Gower similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        # Validate weights length if provided
        if weights is not None and len(weights) != len(x):
            raise ValueError(f"Length of weights ({len(weights)}) must match number of attributes ({len(x)})")
        
        weighted_scores = compute_gower_similarity_scores(x, y, weights)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        # For Gower, we divide by the number of attributes (n), not valid comparisons
        # But we need to adjust for missing values by using weighted valid comparisons
        if weights is not None:
            # Create mask for valid comparisons
            valid_mask = (x != -1) & (y != -1)
            # Sum of weights for valid attributes
            valid_weight_sum = np.sum(weights * valid_mask)
            result = safe_categorical_divide(weighted_scores, valid_weight_sum, nan_value=np.nan)
        else:
            # Unweighted case: divide by number of valid comparisons
            result = safe_categorical_divide(weighted_scores, valid_comparisons, nan_value=np.nan)
        
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                               weights: np.ndarray | None = None) -> np.ndarray:
        """Compute Gower similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        # Validate weights length if provided
        if weights is not None and len(weights) != len(point):
            raise ValueError(f"Length of weights ({len(weights)}) must match number of attributes ({len(point)})")
        
        point_broadcast = np.broadcast_to(point, array.shape)
        weighted_scores = compute_gower_similarity_scores(array, point_broadcast, weights)
        
        # Compute denominator based on valid comparisons and weights
        if weights is not None:
            # Create mask for valid comparisons
            valid_mask = (array != -1) & (point_broadcast != -1)
            # Sum of weights for valid attributes per sample
            weights_broadcast = np.broadcast_to(weights, array.shape)
            valid_weight_sums = np.sum(weights_broadcast * valid_mask, axis=1)
            return np.asarray(safe_categorical_divide(weighted_scores, valid_weight_sums, nan_value=np.nan))
        else:
            # Unweighted case
            valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
            return np.asarray(safe_categorical_divide(weighted_scores, valid_comparisons, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                               weights: np.ndarray | None = None) -> np.ndarray:
        """Compute Gower similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        # Validate weights length if provided
        expected_attrs = x.shape[1] if x.ndim > 1 else len(x)
        if weights is not None and len(weights) != expected_attrs:
            raise ValueError(f"Length of weights ({len(weights)}) must match number of attributes ({expected_attrs})")
        
        weighted_scores = compute_gower_similarity_scores(x, y, weights)
        
        # Compute denominator based on valid comparisons and weights
        if weights is not None:
            # Create mask for valid comparisons
            valid_mask = (x != -1) & (y != -1)
            if x.ndim > 1:
                # Broadcast weights to match array shape
                weights_broadcast = np.broadcast_to(weights, x.shape)
                valid_weight_sums = np.sum(weights_broadcast * valid_mask, axis=1)
            else:
                valid_weight_sums = np.sum(weights * valid_mask)
            result = safe_categorical_divide(weighted_scores, valid_weight_sums, nan_value=np.nan)
        else:
            # Unweighted case
            valid_comparisons = compute_categorical_valid_comparisons(x, y)
            result = safe_categorical_divide(weighted_scores, valid_comparisons, nan_value=np.nan)
        
        # Handle single vector case consistently
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         weights: np.ndarray | None = None) -> np.ndarray:
        """Compute pairwise Gower similarities with intelligent memory management."""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            valid_count = np.sum(x != -1)
            return np.array([[np.nan]]) if valid_count == 0 else np.array([[1.0]])

        n_attributes = x.shape[1]

        # Validate weights length if provided
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            if len(weights) != n_attributes:
                raise ValueError(f"Length of weights ({len(weights)}) must match number of attributes ({n_attributes})")

        n_samples, n_features = x.shape
        
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x, weights)
        else:
            return memory_efficient_pairwise_similarity(
                data=x,
                point_similarity_func=lambda point, array: self._point_to_array_similarity_func(point, array, weights),
                max_memory_gb=2.0,
                use_symmetry=True  # Gower similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray, 
                                      weights: np.ndarray | None = None) -> np.ndarray:
        """Fast pairwise computation using broadcasting for smaller datasets."""
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        weighted_scores = compute_gower_similarity_scores(x_expanded, x_broadcasted, weights)
        
        # Compute denominator based on valid comparisons and weights
        if weights is not None:
            # Create mask for valid comparisons
            valid_mask = (x_expanded != -1) & (x_broadcasted != -1)
            # Broadcast weights to match shape
            weights_broadcast = weights.reshape(1, 1, -1)
            valid_weight_sums = np.sum(weights_broadcast * valid_mask, axis=2)
            similarities = np.asarray(safe_categorical_divide(weighted_scores, valid_weight_sums, nan_value=np.nan))
        else:
            # Unweighted case
            valid_comparisons = compute_categorical_valid_comparisons(x_expanded, x_broadcasted)
            similarities = np.asarray(safe_categorical_divide(weighted_scores, valid_comparisons, nan_value=np.nan))
        
        # Set diagonal to 1.0 where samples have valid attributes, NaN where all attributes are missing
        n_samples = x.shape[0]
        for i in range(n_samples):
            valid_attrs = np.sum(x[i] != -1)
            similarities[i, i] = 1.0 if valid_attrs > 0 else np.nan
        
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray,
                                       weights: np.ndarray | None = None) -> np.ndarray:
        """Helper function for memory-efficient pairwise computation."""
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcast = np.broadcast_to(point, array.shape)
        weighted_scores = compute_gower_similarity_scores(array, point_broadcast, weights)
        
        # Compute denominator based on valid comparisons and weights
        if weights is not None:
            # Create mask for valid comparisons
            valid_mask = (array != -1) & (point_broadcast != -1)
            # Sum of weights for valid attributes per sample
            weights_broadcast = np.broadcast_to(weights, array.shape)
            valid_weight_sums = np.sum(weights_broadcast * valid_mask, axis=1)
            return np.asarray(safe_categorical_divide(weighted_scores, valid_weight_sums, nan_value=np.nan))
        else:
            # Unweighted case
            valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
            return np.asarray(safe_categorical_divide(weighted_scores, valid_comparisons, nan_value=np.nan))


def gower_similarity(x: np.ndarray | list | int | float, 
                    y: np.ndarray | list | int | float | None = None, 
                    axis: int = 0,
                    weights: np.ndarray | None = None) -> float | np.ndarray:
    """
    Compute Gower similarity for categorical data with automatic memory management.
    
    The Gower coefficient (Gower, 1971) is a Type 1 similarity measure that is simple,
    dynamic, and flexible. It has the ability to compare two different variable types:
    numerical and categorical. This implementation considers the application of the
    coefficient only for databases containing categorical variables.
    
    Formula for categorical attributes:
    - S_k(x_k, y_k) = 1.0 if x_k == y_k (match)
    - S_k(x_k, y_k) = 0.0 if x_k != y_k (mismatch)
    
    Overall similarity: S(x, y) = sum(w_k * S_k(x_k, y_k)) / sum(w_k for valid attributes)
    
    This implementation:
    - Handles missing values (represented as -1) by excluding them from calculations
    - Returns NaN when no valid comparisons exist
    - Works with both single-attribute and multi-attribute categorical data
    - Supports optional attribute weighting (default: uniform weights of 1.0)
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Range: [0, 1] where 1.0 means perfect match, 0.0 means no matches
    
    The Gower similarity is based on the average value obtained from comparing 
    attributes between two objects. For categorical variables, it counts the 
    proportion of matching attributes, similar to Match-Mismatch but with optional 
    weighting support.
    
    Missing value handling:
    - Missing values are represented as -1
    - Comparisons involving missing values are excluded from both numerator and denominator
    - Weights are adjusted to account for missing values
    - If no valid comparisons exist (all attributes missing), returns NaN
    
    Input interpretation:
    - Single integers: Treated as single-element categorical vectors
    - Lists/arrays: Each element is a categorical code (integer)
    - 2D arrays: Each row is a sample, each column is a categorical attribute
    - For axis=0: Compares samples (rows)
    - For axis=1: Compares attributes (columns) across samples
    
    Args:
        x: First input (array-like, categorical integer codes)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        weights: Optional array of attribute weights. If None, all weights are 1.0.
                Length must match the number of attributes. All weights must be non-negative.
    
    Returns:
        Similarity as float or array (values in [0, 1], NaN for undefined cases)
        
    Notes:
        - All inputs must contain only integer values (categorical codes)
        - Missing values are represented as -1
        - This is a Type 1 similarity measure (matches = 1.0, mismatches = 0.0)
        - Supports optional attribute weighting for giving different importance to attributes
        - The Gower coefficient can handle mixed data types, but this implementation
          focuses on categorical variables only
    """
    similarity_calculator = GowerSimilarity()
    return similarity_calculator.compute(x, y, axis, weights)