# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Occurrence Frequency (OF) similarity implementation for categorical data"""

from typing import Any

import numpy as np
import warnings
from ..base import BaseDistance, CategoricalInputMixin
from ..utils import (
    validate_point_to_array_dimensions,
    prepare_pairwise_computation,
    memory_efficient_pairwise_similarity,
    get_optimal_memory_strategy,
    validate_categorical_shapes_for_similarity,
    compute_attribute_frequencies,
    compute_of_scores,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)


_DICTS_TYPE_ERROR = "freq_dicts must be a dictionary"


class OFSimilarity(CategoricalInputMixin, BaseDistance):
    """Memory-efficient Occurrence Frequency (OF) similarity metric for categorical data
    Formula: S = Σ_k S_k, with S_k = 1 on a match and 1 / (1 + log10(n_k/f_k(x_k)) * log10(n_k/f_k(y_k))) otherwise
    
    OF similarity weighs matches and mismatches based on value frequencies in the dataset,
    with the opposite weighting scheme to IOF (rare values contribute less to similarity).
    
    Formula: 
    - S_k(x_k, y_k) = 1.0 if x_k == y_k (match)
    - S_k(x_k, y_k) = 1 / (1 + log10(n_k/f_k(x_k)) * log10(n_k/f_k(y_k))) if x_k != y_k (mismatch)
    
    where:
    - n_k is the number of objects with a valid value for attribute k
    - f_k(v) is the frequency count of value v in attribute k

    Logarithms are base 10. Boriah, Chandola & Kumar (2008) leave the base
    unspecified and nomclust uses the natural log; because the formula multiplies
    two logarithms, the base changes the values, not only their scale.
    
    Properties:
    - Range: [0, 1]
    - Symmetric: similarity(x, y) = similarity(y, x)
    - Type 2 measure: matches always score 1.0
    - Weighs mismatches by occurrence frequency (common value mismatches score higher)
    - NaN when no valid comparisons exist
    """

    @property
    def name(self) -> str:
        return "of"

    _keyed_statistics = ("freq_dicts",)

    def _statistics_of_codes(self, rows: np.ndarray) -> dict[str, Any]:
        """freq_dicts, from all rows of the data; see CategoricalInputMixin."""
        return {"freq_dicts": compute_attribute_frequencies(rows)}

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                freq_dicts: dict[int, dict[int, int]] | None = None) -> float | np.ndarray:
        """
        Compute OF similarity for categorical data.
        
        OF similarity = sum of weighted scores / number of valid comparisons
        
        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            freq_dicts: Optional pre-computed frequency dictionaries. If None, computed from data.
                       For point-to-point comparisons, providing freq_dicts is recommended.
        
        Returns:
            Similarity as float or array (range: [0, 1], NaN for undefined cases)
        """
        return self._dispatch(x, y, axis, freq_dicts=freq_dicts)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> float:
        """Compute OF similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if freq_dicts is None:
            warnings.warn(
                "Computing OF similarity for point-to-point comparison without provided frequency dictionaries. "
                "The frequencies calculated from just two points may not be representative.",
                UserWarning, stacklevel=4)
            freq_dicts = compute_attribute_frequencies(x, y)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        
        similarity_scores = compute_of_scores(x, y, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute OF similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        if freq_dicts is None:
            freq_dicts = compute_attribute_frequencies(point, array)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_of_scores(array, point_broadcast, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute OF similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if freq_dicts is None:
            freq_dicts = compute_attribute_frequencies(x, y)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        
        similarity_scores = compute_of_scores(x, y, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute pairwise OF similarities with intelligent memory management."""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            valid_count = np.sum(x != -1)
            return np.array([[np.nan]]) if valid_count == 0 else np.array([[1.0]])


        n_samples, n_features = x.shape
        
        # Compute frequency dictionaries if not provided
        if freq_dicts is None:
            freq_dicts = compute_attribute_frequencies(x)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x, freq_dicts)
        else:
            return memory_efficient_pairwise_similarity(
                data=x,
                point_similarity_func=lambda point, array: self._point_to_array_similarity_func(
                    point, array, freq_dicts
                ),
                max_memory_gb=2.0,
                use_symmetry=True  # OF similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray, 
                                      freq_dicts: dict[int, dict[int, int]]) -> np.ndarray:
        """Fast pairwise computation using broadcasting for smaller datasets."""
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        similarity_scores = compute_of_scores(x_expanded, x_broadcasted, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x_expanded, x_broadcasted)
        similarities = np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))
        
        # Set diagonal to 1.0 where samples have valid attributes, NaN where all attributes are missing
        n_samples = x.shape[0]
        for i in range(n_samples):
            valid_attrs = np.sum(x[i] != -1)
            similarities[i, i] = 1.0 if valid_attrs > 0 else np.nan
        
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray,
                                       freq_dicts: dict[int, dict[int, int]]) -> np.ndarray:
        """Helper function for memory-efficient pairwise computation."""
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_of_scores(array, point_broadcast, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))


def of_similarity(x: np.ndarray | list | int | float, 
                  y: np.ndarray | list | int | float | None = None, 
                  axis: int = 0,
                  freq_dicts: dict[int, dict[int, int]] | None = None) -> float | np.ndarray:
    """
    Compute Occurrence Frequency (OF) similarity for categorical data with automatic memory management.
    
    OF similarity weighs categorical similarities based on value frequencies in the dataset,
    with the opposite philosophy to IOF: common values contribute more to similarity.
    Matches always score 1.0, while mismatches are weighted by the product of log occurrence frequencies.
    
    Formula: 
    - S_k(x_k, y_k) = 1.0 if x_k == y_k (match)
    - S_k(x_k, y_k) = 1 / (1 + log10(n_k/f_k(x_k)) * log10(n_k/f_k(y_k))) if x_k != y_k (mismatch)
    
    where:
    - n_k is the number of objects with a valid value for attribute k
    - f_k(v) is the frequency count of value v in attribute k
    
    This implementation:
    - Handles missing values (represented as -1) by excluding them from calculations
    - Returns NaN when no valid comparisons exist
    - Works with both single-attribute and multi-attribute categorical data
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Range: [0, 1] where 1.0 means perfect match
    - Weighs mismatches based on occurrence frequency (common value mismatches get higher scores)
    
    The OF similarity gives more weight to common value comparisons than rare value comparisons,
    making it complementary to IOF and useful when common categorical patterns are more meaningful.
    
    Missing value handling:
    - Missing values are represented as -1
    - Comparisons involving missing values are excluded from calculations
    - If no valid comparisons exist, returns NaN
    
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
        freq_dicts: Optional pre-computed frequency dictionaries mapping attribute index
                   to {value: frequency} dictionaries. If None, computed from data.
    
    Returns:
        Similarity as float or array (values in [0, 1], NaN for undefined cases)
        
    Notes:
        - All inputs must contain only integer values (categorical codes)
        - Missing values are represented as -1
        - This is a Type 2 similarity measure (matches always equal 1.0)
        - Frequency dictionaries should map: attribute_index -> {value: frequency_count}
        - Complementary to IOF: OF favors common values, IOF favors rare values
    """
    similarity_calculator = OFSimilarity()
    return similarity_calculator.compute(x, y, axis, freq_dicts)