# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Gambaryan similarity implementation for categorical data"""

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
    compute_attribute_probabilities,
    compute_gambaryan_scores,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)


_DICTS_TYPE_ERROR = "prob_dicts must be a dictionary"


class GambaryanSimilarity(CategoricalInputMixin, BaseDistance):
    """Memory-efficient Gambaryan similarity metric for categorical data
    Formula: S = Σ_k S_k, with S_k = -[p_k log2 p_k + (1 - p_k) log2 (1 - p_k)] on a match and 0 otherwise
    
    Gambaryan similarity (Gambaryan, 1964) is based on information theory principles
    and uses entropy to weight matches based on their probability distribution.
    
    Formula:
    - S_k(x_k, y_k) = -[p_k(x_k) * log2(p_k(x_k)) + (1 - p_k(x_k)) * log2(1 - p_k(x_k))] if x_k == y_k (match)
    - S_k(x_k, y_k) = 0 if x_k != y_k (mismatch)
    
    where p_k(x_k) is the probability of value x_k in attribute k.
    
    Properties:
    - Range: [0, 1]
    - Symmetric: similarity(x, y) = similarity(y, x)
    - Type 1 measure: weighs matches based on probability distribution
    - Maximum value when probability is 0.5 (maximum entropy/uncertainty)
    - Minimum value (0) when probability approaches 0 or 1 (no uncertainty)
    - NaN when no valid comparisons exist
    - Only matches contribute to similarity; mismatches always score 0
    
    The Gambaryan measure reaches its maximum when the frequency of the matching value
    is equal to m/2 (where m is the number of objects), and minimum when frequency
    equals m (all objects have the same value).
    
    Missing value handling:
    - Missing values are represented as -1
    - Positions with missing values in either vector are excluded from calculation
    - If no valid comparisons exist, returns NaN
    
    Edge cases handled:
    - Empty inputs: returns NaN with warning
    - All missing values: returns NaN
    - Single-element vectors: computes similarity based on formula
    - Zero attributes: returns NaN with warning
    """

    @property
    def name(self) -> str:
        return "gambaryan"

    _keyed_statistics = ("prob_dicts",)

    def _statistics_of_codes(self, rows: np.ndarray) -> dict[str, Any]:
        """prob_dicts, from all rows of the data; see CategoricalInputMixin."""
        return {"prob_dicts": compute_attribute_probabilities(rows)}

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                prob_dicts: dict[int, dict[int, float]] | None = None) -> float | np.ndarray:
        """
        Compute Gambaryan similarity for categorical data.
        
        Gambaryan similarity = sum of entropy-weighted match scores / number of valid comparisons
        
        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            prob_dicts: Optional pre-computed probability dictionaries. If None, computed from data.
                       For point-to-point comparisons, providing prob_dicts is recommended.
        
        Returns:
            Similarity as float or array (range: [0, 1], NaN for undefined cases)
        """
        return self._dispatch(x, y, axis, prob_dicts=prob_dicts)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray,
                               prob_dicts: dict[int, dict[int, float]] | None = None) -> float:
        """Compute Gambaryan similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if prob_dicts is None:
            warnings.warn(
                "Computing Gambaryan similarity for point-to-point comparison without provided probability dictionaries. "
                "The probabilities calculated from just two points may not be representative.",
                UserWarning, stacklevel=4)
            prob_dicts = compute_attribute_probabilities(x, y)
        
        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        similarity_scores = compute_gambaryan_scores(x, y, prob_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                               prob_dicts: dict[int, dict[int, float]] | None = None) -> np.ndarray:
        """Compute Gambaryan similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        if prob_dicts is None:
            prob_dicts = compute_attribute_probabilities(point, array)
        
        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_gambaryan_scores(array, point_broadcast, prob_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                               prob_dicts: dict[int, dict[int, float]] | None = None) -> np.ndarray:
        """Compute Gambaryan similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if prob_dicts is None:
            prob_dicts = compute_attribute_probabilities(x, y)
        
        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        similarity_scores = compute_gambaryan_scores(x, y, prob_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         prob_dicts: dict[int, dict[int, float]] | None = None) -> np.ndarray:
        """Compute pairwise Gambaryan similarities with intelligent memory management."""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            valid_count = np.sum(x != -1)
            return np.array([[np.nan]]) if valid_count == 0 else np.array([[1.0]])


        n_samples, n_features = x.shape
        
        # Compute probability dictionaries if not provided
        if prob_dicts is None:
            prob_dicts = compute_attribute_probabilities(x)
        
        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x, prob_dicts)
        else:
            return memory_efficient_pairwise_similarity(
                data=x,
                point_similarity_func=lambda point, array: self._point_to_array_similarity_func(point, array, prob_dicts),
                max_memory_gb=2.0,
                use_symmetry=True  # Gambaryan similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray, 
                                      prob_dicts: dict[int, dict[int, float]]) -> np.ndarray:
        """Fast pairwise computation using broadcasting for smaller datasets."""
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        similarity_scores = compute_gambaryan_scores(x_expanded, x_broadcasted, prob_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x_expanded, x_broadcasted)
        similarities = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        # The diagonal is left to the formula rather than being overwritten, so
        # this path agrees with the chunked path and with point-to-point calls.
        # Eq. (22) scores a match by the binary entropy of p_k(x_k), which
        # reaches 1.0 only when p_k(x_k) is exactly 0.5, so self-similarity is
        # not a fixed constant. Rows that are entirely missing divide by zero
        # valid comparisons and come out as NaN on their own.
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray,
                                       prob_dicts: dict[int, dict[int, float]]) -> np.ndarray:
        """Helper function for memory-efficient pairwise computation."""
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_gambaryan_scores(array, point_broadcast, prob_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))


def gambaryan_similarity(x: np.ndarray | list | int | float, 
                        y: np.ndarray | list | int | float | None = None, 
                        axis: int = 0,
                        prob_dicts: dict[int, dict[int, float]] | None = None) -> float | np.ndarray:
    """
    Compute Gambaryan similarity for categorical data with automatic memory management.
    
    Gambaryan similarity (Gambaryan, 1964) uses information theory principles to weight
    categorical matches based on their probability distribution. It is a Type 1 measure
    that reaches maximum value when matching values have probability 0.5 (maximum entropy).
    
    Formula:
    - S_k(x_k, y_k) = -[p_k(x_k) * log2(p_k(x_k)) + (1 - p_k(x_k)) * log2(1 - p_k(x_k))] if x_k == y_k (match)
    - S_k(x_k, y_k) = 0 if x_k != y_k (mismatch)
    
    where p_k(x_k) is the probability of value x_k in attribute k.
    
    This implementation:
    - Handles missing values (represented as -1) by excluding them from calculations
    - Returns NaN when no valid comparisons exist
    - Works with both single-attribute and multi-attribute categorical data
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Range: [0, 1] where higher values indicate more informative matches
    - Type 1 measure: weighs matches by their entropy (information content)
    
    The Gambaryan similarity gives higher weight to matches with balanced probabilities
    (around 0.5) compared to matches with extreme probabilities (near 0 or 1). This
    reflects the principle that matching on a value with balanced occurrence is more
    informative than matching on a very rare or very common value.
    
    Maximum value occurs when p = 0.5: -[0.5 * log2(0.5) + 0.5 * log2(0.5)] = 1.0
    Minimum value occurs when p → 0 or p → 1: entropy approaches 0
    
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
        prob_dicts: Optional pre-computed probability dictionaries mapping attribute index
                   to {value: probability} dictionaries. If None, computed from data.
    
    Returns:
        Similarity as float or array (values in [0, 1], NaN for undefined cases)
        
    Notes:
        - All inputs must contain only integer values (categorical codes)
        - Missing values are represented as -1
        - This is a Type 1 similarity measure (entropy-weighted matches)
        - Probability dictionaries should map: attribute_index -> {value: probability}
        - Only matches contribute to similarity; mismatches always score 0
        - The measure is based on Shannon entropy and information theory
    """
    similarity_calculator = GambaryanSimilarity()
    return similarity_calculator.compute(x, y, axis, prob_dicts)