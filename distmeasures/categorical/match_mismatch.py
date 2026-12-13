# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Match-Mismatch similarity implementation for categorical data"""

import numpy as np
from ..base import BaseDistance, CategoricalInputMixin
from ..utils import (
    validate_point_to_array_dimensions,
    prepare_pairwise_computation,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy,
    validate_categorical_shapes_for_similarity,
    compute_categorical_matches,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)


class MatchMismatchSimilarity(CategoricalInputMixin, BaseDistance):
    """Memory-efficient Match-Mismatch similarity metric implementation for categorical data
    
    Match-Mismatch similarity measures the proportion of attributes that match exactly
    between two categorical vectors, excluding missing values from the calculation.
    
    Formula: Match-Mismatch similarity = (number of matching attributes) / (number of valid comparisons)
    
    Properties:
    - Range: [0, 1]
    - Symmetric: similarity(x, y) = similarity(y, x)
    - 1.0 indicates perfect match (all compared attributes are identical)
    - 0.0 indicates no matches (all compared attributes differ)
    - NaN when no valid comparisons exist (all attributes are missing)
    - Only considers positions where both vectors have valid (non-missing) values
    
    Missing value handling:
    - Missing values are represented as -1
    - Positions with missing values in either vector are excluded from calculation
    - If no valid comparisons exist, returns NaN
    
    Edge cases handled:
    - Empty inputs: returns NaN with warning
    - All missing values: returns NaN
    - Single-element vectors: returns 1.0 if match, 0.0 if mismatch, NaN if missing
    - Zero attributes: returns NaN with warning
    """

    @property
    def name(self) -> str:
        return "match_mismatch"

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Match-Mismatch similarity for categorical data.
        
        Match-Mismatch similarity = (number of matching attributes) / (number of valid comparisons)
        
        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (range: [0, 1], NaN for undefined cases)
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Match-Mismatch similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        matches = compute_categorical_matches(x, y)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        # Safe division handling zero valid comparisons
        result = safe_categorical_divide(matches, valid_comparisons, nan_value=np.nan)
        
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Match-Mismatch similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        # Broadcast point against each row of array
        point_broadcast = np.broadcast_to(point, array.shape)
        
        matches = compute_categorical_matches(array, point_broadcast)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(matches, valid_comparisons, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Match-Mismatch similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        matches = compute_categorical_matches(x, y)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        result = safe_categorical_divide(matches, valid_comparisons, nan_value=np.nan)
        
        # Handle single vector case consistently
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Match-Mismatch similarities with intelligent memory management.
        
        Args:
            x: Input categorical data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            # Single vector case: check if it has valid values
            valid_count = np.sum(x != -1)
            if valid_count == 0:
                return np.array([[np.nan]])  # All missing values
            else:
                return np.array([[1.0]])  # Perfect self-similarity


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
                point_similarity_func=lambda point, array: self._point_to_array_similarity_func(point, array),
                max_memory_gb=2.0,  # reasonable default
                use_symmetry=True   # Match-Mismatch similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Args:
            x: Input categorical data of shape (n_samples, n_features)
            
        Returns:
            Pairwise similarity matrix
        """
        # Direct broadcast computation
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        # Compute matches and valid comparisons using broadcasting
        matches = compute_categorical_matches(x_expanded, x_broadcasted)
        valid_comparisons = compute_categorical_valid_comparisons(x_expanded, x_broadcasted)
        
        # Use the safe categorical division function
        similarities = np.asarray(safe_categorical_divide(matches, valid_comparisons, nan_value=np.nan))
        
        # Set diagonal to 1.0 where samples have valid attributes, NaN where all attributes are missing
        n_samples = x.shape[0]
        for i in range(n_samples):
            valid_attrs = np.sum(x[i] != -1)
            if valid_attrs > 0:
                similarities[i, i] = 1.0  # Perfect self-similarity
            else:
                similarities[i, i] = np.nan  # All attributes missing
        
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Match-Mismatch similarity from a single categorical point to an array of categorical points.
        
        Args:
            point: Single categorical point of shape (1, n_features) or (n_features,)
            array: Array of categorical points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        # Broadcast point against each row of array
        point_broadcast = np.broadcast_to(point, array.shape)
        
        matches = compute_categorical_matches(array, point_broadcast)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(matches, valid_comparisons, nan_value=np.nan))


def match_mismatch_similarity(x: np.ndarray | list | int | float, 
                             y: np.ndarray | list | int | float | None = None, 
                             axis: int = 0) -> float | np.ndarray:
    """
    Compute Match-Mismatch similarity for categorical data with automatic memory management.
    
    Match-Mismatch similarity = (number of matching attributes) / (number of valid comparisons)
    
    This implementation:
    - Handles missing values (represented as -1) by excluding them from calculations
    - Returns NaN when no valid comparisons exist
    - Works with both single-attribute and multi-attribute categorical data
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Range: [0, 1] where 1.0 means perfect match, 0.0 means no matches
    
    The Match-Mismatch similarity is the simplest and most interpretable measure for 
    categorical similarity. It counts the proportion of attributes where both vectors
    have the same category, excluding any positions where either vector has missing data.
    
    Missing value handling:
    - Missing values are represented as -1
    - Comparisons involving missing values are excluded from both numerator and denominator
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
    
    Returns:
        Similarity as float or array (values in [0, 1], NaN for undefined cases)
        
    Notes:
        - All inputs must contain only integer values (categorical codes)
        - Missing values are represented as -1
        - For multi-attribute data, each row represents a sample with multiple categorical features
        - The similarity is computed as the proportion of attributes that match exactly
        - This is the most basic and interpretable categorical similarity measure
    """
    similarity_calculator = MatchMismatchSimilarity()
    return similarity_calculator.compute(x, y, axis)