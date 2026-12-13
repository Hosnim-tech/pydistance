# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Smirnov similarity implementation for categorical data"""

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
    compute_smirnov_scores,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)


_DICTS_TYPE_ERROR = "freq_dicts must be a dictionary"


class SmirnovSimilarity(CategoricalInputMixin, BaseDistance):
    r"""Smirnov similarity metric for categorical data.
    Formula: S = Σ_k S_k, with S_k = 2 + (m - f_k(x_k))/f_k(x_k) + Σ_{s != x_k} f_k(s)/(m - f_k(s)) on a match, and Σ_{s not in {x_k,y_k}} f_k(s)/(m - f_k(s)) otherwise
    
    The Smirnov measure (Smirnov, 1968) is a Type 3 similarity that considers both
    the frequency of attribute values and the distribution of other values from the
    same attribute. It uses probability theory and assigns high values when the
    frequency of the matching value is low.
    
    Formula:
    - For matches (x_k == y_k):
      S_k = 2 + ((m - f_k(x_k)) / f_k(x_k)) + Σ[f_k(s) / (m - f_k(s))] for s ∈ {x_k \ x_k}
    - For mismatches (x_k != y_k):
      S_k = Σ[f_k(s) / (m - f_k(s))] for s ∈ {x_k \ {x_k, y_k}}
    
    where:
    - m is the total number of samples
    - f_k(v) is the frequency count of value v in attribute k
    
    Properties:
    - Type 3 measure: considers value frequencies and distribution
    - Match range: [2, 2m]
    - Mismatch range: [0, (m/2) - 1]
    - Assigns high values when matching value frequency is low
    - Missing values (-1) are excluded from calculations
    - Returns NaN when no valid comparisons exist
    """

    @property
    def name(self) -> str:
        return "smirnov"

    _keyed_statistics = ("freq_dicts",)

    def _statistics_of_codes(self, rows: np.ndarray) -> dict[str, Any]:
        """freq_dicts, from all rows of the data; see CategoricalInputMixin."""
        return {"freq_dicts": compute_attribute_frequencies(rows)}

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                freq_dicts: dict[int, dict[int, int]] | None = None) -> float | np.ndarray:
        """
        Compute Smirnov similarity for categorical data.
        
        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            freq_dicts: Optional pre-computed frequency dictionaries. If None, computed from data.
                       For point-to-point comparisons, providing freq_dicts is recommended.
        
        Returns:
            Similarity as float or array (NaN for undefined cases)
        """
        return self._dispatch(x, y, axis, freq_dicts=freq_dicts)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> float:
        """Compute Smirnov similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if freq_dicts is None:
            warnings.warn(
                "Computing Smirnov similarity for point-to-point comparison without provided frequency dictionaries. "
                "The frequencies calculated from just two points may not be representative.",
                UserWarning, stacklevel=4)
            freq_dicts = compute_attribute_frequencies(x, y)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        similarity_scores = compute_smirnov_scores(x, y, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute Smirnov similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        if freq_dicts is None:
            freq_dicts = compute_attribute_frequencies(point, array)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_smirnov_scores(array, point_broadcast, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute Smirnov similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if freq_dicts is None:
            freq_dicts = compute_attribute_frequencies(x, y)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        similarity_scores = compute_smirnov_scores(x, y, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute pairwise Smirnov similarities with intelligent memory management."""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            valid_count = np.sum(x != -1)
            if valid_count == 0:
                return np.array([[np.nan]])
            # For Smirnov, self-similarity depends on the data distribution
            # We'll compute it properly using the freq_dicts
            if freq_dicts is None:
                freq_dicts = compute_attribute_frequencies(x)
            self_sim = compute_smirnov_scores(x, x, freq_dicts)
            return np.array([[self_sim]], dtype=np.float64)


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
                point_similarity_func=lambda point, array: self._point_to_array_similarity_func(point, array, freq_dicts),
                max_memory_gb=2.0,
                use_symmetry=True  # Smirnov similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray, 
                                      freq_dicts: dict[int, dict[int, int]]) -> np.ndarray:
        """Fast pairwise computation using broadcasting for smaller datasets."""
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        similarity_scores = compute_smirnov_scores(x_expanded, x_broadcasted, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x_expanded, x_broadcasted)
        similarities = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        # The diagonal is left to the formula rather than being overwritten, so
        # it is divided by the number of valid comparisons like every other
        # entry and agrees with the chunked path and point-to-point calls. Rows
        # that are entirely missing divide by zero valid comparisons and come
        # out as NaN on their own.
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray,
                                       freq_dicts: dict[int, dict[int, int]]) -> np.ndarray:
        """Helper function for memory-efficient pairwise computation."""
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_smirnov_scores(array, point_broadcast, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))


def smirnov_similarity(x: np.ndarray | list | int | float, 
                      y: np.ndarray | list | int | float | None = None, 
                      axis: int = 0,
                      freq_dicts: dict[int, dict[int, int]] | None = None) -> float | np.ndarray:
    r"""
    Compute Smirnov similarity for categorical data with automatic memory management.
    
    The Smirnov measure (Smirnov, 1968) is a Type 3 similarity metric that considers
    both the frequency of attribute values and the distribution of other values from
    the same attribute. It uses probability theory and assigns high values when the
    frequency of the matching value is low.
    
    Formula:
    - For matches (x_k == y_k):
      S_k = 2 + [(m - f_k(x_k)) / f_k(x_k)] + Σ[f_k(s) / (m - f_k(s))] for s ∈ {x_k \ x_k}
    - For mismatches (x_k != y_k):
      S_k = Σ[f_k(s) / (m - f_k(s))] for s ∈ {x_k \ {x_k, y_k}}
    
    where:
    - m is the total number of samples
    - f_k(v) is the frequency count of value v in attribute k
    
    Properties:
    - Type 3 measure: considers both value frequencies and distribution
    - Match range: [2, 2m] where m is the number of samples
    - Mismatch range: [0, (m/2) - 1]
    - Assigns high similarity values when matching on rare values
    - The minimum matching value occurs when the attribute value appears m times
    - The maximum matching value occurs when there are two values for the attribute,
      one occurring once and the other occurring m-1 times
    - For mismatches, minimum value is reached with only two attribute values compared
    - For mismatches, maximum value is reached when the k-th attribute frequency
      approaches 100%
    
    This implementation:
    - Handles missing values (represented as -1) by excluding them from calculations
    - Returns NaN when no valid comparisons exist
    - Works with both single-attribute and multi-attribute categorical data
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Uses frequency-based weighting for both matches and mismatches
    
    The Smirnov similarity is particularly useful when you want to emphasize
    rare categorical matches and consider the overall distribution of values
    within each attribute.
    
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
                   Recommended to provide for small datasets to ensure representative frequencies.
    
    Returns:
        Similarity as float or array (NaN for undefined cases)
        
    Notes:
        - All inputs must contain only integer values (categorical codes)
        - Missing values are represented as -1
        - This is a Type 3 similarity measure (considers frequency distribution)
        - Frequency dictionaries should map: attribute_index -> {value: frequency_count}
        - Higher values indicate greater similarity
        - Match values range from 2 to 2m, mismatch values range from 0 to (m/2)-1
    """
    similarity_calculator = SmirnovSimilarity()
    return similarity_calculator.compute(x, y, axis, freq_dicts)