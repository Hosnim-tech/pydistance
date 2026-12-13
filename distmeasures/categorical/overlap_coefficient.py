# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Overlap Coefficient similarity implementation for categorical data"""

import numpy as np
from ..base import BaseDistance, CategoricalInputMixin
from ..utils import (
    validate_point_to_array_dimensions,
    prepare_pairwise_computation,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy,
    validate_categorical_shapes_for_similarity,
    compute_categorical_matches,
    get_valid_attribute_count,
    safe_categorical_divide
)


class OverlapCoefficientSimilarity(CategoricalInputMixin, BaseDistance):
    """Memory-efficient Overlap Coefficient similarity metric implementation for categorical data
    
    Overlap Coefficient similarity measures the proportion of matching attributes
    normalized by the minimum number of valid attributes in either vector.
    
    Formula: Overlap Coefficient = (number of matching attributes) / min(valid_count_x, valid_count_y)
    
    Properties:
    - Range: [0, 1]
    - Asymmetric normalization: normalizes by the smaller object size
    - 1.0 indicates that the smaller object is completely contained in the larger one
    - 0.0 indicates no matches between the objects
    - NaN when either object has no valid attributes
    - Only considers positions where both vectors have valid (non-missing) values for matching
    - Normalization considers all valid attributes in each vector independently
    
    Missing value handling:
    - Missing values are represented as -1
    - Missing values are excluded from valid attribute counts
    - Matches are only counted where both vectors have valid values
    - If either vector has no valid attributes, returns NaN
    
    Edge cases handled:
    - Empty inputs: returns NaN with warning
    - All missing values in either vector: returns NaN
    - Single-element vectors: returns 1.0 if match, 0.0 if mismatch, NaN if either missing
    - Zero attributes: returns NaN with warning
    
    The Overlap Coefficient is particularly useful when comparing objects of different sizes
    or when you want to measure how much the smaller object overlaps with the larger one.
    """

    @property
    def name(self) -> str:
        return "overlap_coefficient"

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Overlap Coefficient similarity for categorical data.
        
        Overlap Coefficient = (number of matching attributes) / min(valid_count_x, valid_count_y)
        
        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (range: [0, 1], NaN for undefined cases)
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Overlap Coefficient similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        matches = compute_categorical_matches(x, y)
        valid_count_x = get_valid_attribute_count(x)
        valid_count_y = get_valid_attribute_count(y)
        
        # Overlap coefficient normalizes by minimum valid count
        min_valid_count = min(valid_count_x, valid_count_y)
        
        # Safe division handling zero minimum valid count
        result = safe_categorical_divide(matches, min_valid_count, nan_value=np.nan)
        
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Overlap Coefficient similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        # Broadcast point against each row of array
        point_broadcast = np.broadcast_to(point, array.shape)
        
        matches = compute_categorical_matches(array, point_broadcast)
        valid_count_point = get_valid_attribute_count(point)
        valid_count_array = get_valid_attribute_count(array)
        
        # Compute minimum valid counts
        min_valid_counts = np.minimum(valid_count_point, valid_count_array)
        
        return np.asarray(safe_categorical_divide(matches, min_valid_counts, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Overlap Coefficient similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        matches = compute_categorical_matches(x, y)
        valid_count_x = get_valid_attribute_count(x)
        valid_count_y = get_valid_attribute_count(y)
        
        # Compute minimum valid counts
        min_valid_counts = np.minimum(valid_count_x, valid_count_y)
        
        result = safe_categorical_divide(matches, min_valid_counts, nan_value=np.nan)
        
        # Handle single vector case consistently
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Overlap Coefficient similarities with intelligent memory management.
        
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
                use_symmetry=True   # Overlap Coefficient similarity is symmetric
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
        
        # Compute matches using broadcasting
        matches = compute_categorical_matches(x_expanded, x_broadcasted)
        
        # Compute valid counts for each sample
        # asarray: the helper counts along the last axis, giving one number for a
        # vector and one per row for a stack. This path is the stack.
        valid_counts = np.asarray(get_valid_attribute_count(x))  # Shape: (n_samples,)
        
        # Broadcast valid counts to create minimum matrix
        valid_counts_expanded = valid_counts[:, np.newaxis]  # Shape: (n_samples, 1)
        valid_counts_broadcasted = valid_counts[np.newaxis, :]  # Shape: (1, n_samples)
        min_valid_counts = np.minimum(valid_counts_expanded, valid_counts_broadcasted)
        
        # Use the safe categorical division function
        similarities = np.asarray(safe_categorical_divide(matches, min_valid_counts, nan_value=np.nan))
        
        # Set diagonal to 1.0 where samples have valid attributes, NaN where all attributes are missing
        n_samples = x.shape[0]
        for i in range(n_samples):
            valid_attrs = valid_counts[i]
            if valid_attrs > 0:
                similarities[i, i] = 1.0  # Perfect self-similarity
            else:
                similarities[i, i] = np.nan  # All attributes missing
        
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Overlap Coefficient similarity from a single categorical point to an array of categorical points.
        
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
        valid_count_point = get_valid_attribute_count(point)
        valid_count_array = get_valid_attribute_count(array)
        
        # Compute minimum valid counts
        min_valid_counts = np.minimum(valid_count_point, valid_count_array)
        
        return np.asarray(safe_categorical_divide(matches, min_valid_counts, nan_value=np.nan))


def overlap_coefficient_similarity(x: np.ndarray | list | int | float, 
                                 y: np.ndarray | list | int | float | None = None, 
                                 axis: int = 0) -> float | np.ndarray:
    """
    Compute Overlap Coefficient similarity for categorical data with automatic memory management.
    
    Overlap Coefficient similarity = (number of matching attributes) / min(valid_count_x, valid_count_y)
    where valid_count_x and valid_count_y are the counts of non-missing values in x and y respectively.
    
    This implementation:
    - Handles missing values by excluding them from calculations
    - Returns NaN when no valid values exist in either input
    - Works with both single-attribute and multi-attribute categorical data
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Range: [0, 1] where 1.0 means perfect overlap, 0.0 means no matches
    - Normalizes by the smaller object size (asymmetric normalization)
    
    The Overlap Coefficient is particularly useful when comparing objects of different sizes
    or when you want to measure how much the smaller object overlaps with the larger one.
    Unlike Match-Mismatch similarity which normalizes by valid comparisons, Overlap Coefficient
    normalizes by the minimum number of valid attributes, making it more suitable for comparing
    objects with significantly different numbers of valid attributes.
    
    Missing value handling:
    - Missing values are represented as -1
    - Missing values are excluded from valid attribute counts
    - Matches are only counted where both vectors have valid values
    - If either vector has no valid attributes, returns NaN
    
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
        - The similarity is computed as the proportion of matching attributes relative to the smaller object
        - This measure is useful when objects have different numbers of valid attributes
        - Unlike Match-Mismatch, this normalizes by object size rather than comparison opportunities
    """
    similarity_calculator = OverlapCoefficientSimilarity()
    return similarity_calculator.compute(x, y, axis)