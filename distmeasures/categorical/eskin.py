# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Eskin similarity for categorical data."""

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
    get_attribute_distinct_counts,
    compute_eskin_similarity_scores,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)


class EskinSimilarity(CategoricalInputMixin, BaseDistance):
    """Eskin similarity metric for categorical data.
    
    Formula: S_k(x_k, y_k) = 1 if match, m_k^2/(m_k^2+2) if mismatch
    where m_k is the number of distinct values in attribute k.
    
    Range: [m^2/(m^2+2), 1.0], returns NaN for no valid comparisons.
    Missing values (-1) are excluded from calculations.
    """

    @property
    def name(self) -> str:
        return "eskin"

    def _statistics_of_codes(self, rows: np.ndarray) -> dict[str, Any]:
        """m_k, from all rows of the data; see CategoricalInputMixin."""
        return {"m_k": get_attribute_distinct_counts(rows)}

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                m_k: np.ndarray | None = None) -> float | np.ndarray:
        """
        Compute Eskin similarity for categorical data.
        
        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            m_k: Optional array of distinct value counts per attribute. If None, computed from data.
                 For point-to-point comparisons, providing m_k is recommended.
        
        Returns:
            Similarity as float or array (range: [m^2/(m^2+2), 1.0], NaN for undefined cases)
        """
        return self._dispatch(x, y, axis, m_k=m_k)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray, 
                               m_k: np.ndarray | None = None) -> float:
        """Compute Eskin similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if m_k is None:
            warnings.warn(
                "Computing Eskin similarity for point-to-point comparison without provided m_k values. "
                "The cardinality calculated from just two points may not be representative.",
                UserWarning, stacklevel=4)
        
        if m_k is None:
            distinct_counts = get_attribute_distinct_counts(x, y)
        else:
            distinct_counts = np.asarray(m_k)
            if len(distinct_counts) != len(x):
                raise ValueError(f"Length of m_k ({len(distinct_counts)}) must match number of attributes ({len(x)})")
        
        similarity_scores = compute_eskin_similarity_scores(x, y, distinct_counts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                               m_k: np.ndarray | None = None) -> np.ndarray:
        """Compute Eskin similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        if m_k is None:
            distinct_counts = get_attribute_distinct_counts(point, array)
        else:
            distinct_counts = np.asarray(m_k)
            if len(distinct_counts) != len(point):
                raise ValueError(f"Length of m_k ({len(distinct_counts)}) must match number of attributes ({len(point)})")
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_eskin_similarity_scores(array, point_broadcast, distinct_counts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                               m_k: np.ndarray | None = None) -> np.ndarray:
        """Compute Eskin similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if m_k is None:
            distinct_counts = get_attribute_distinct_counts(x, y)
        else:
            distinct_counts = np.asarray(m_k)
            expected_attrs = x.shape[1] if x.ndim > 1 else len(x)
            if len(distinct_counts) != expected_attrs:
                raise ValueError(f"Length of m_k ({len(distinct_counts)}) must match number of attributes ({expected_attrs})")
        
        similarity_scores = compute_eskin_similarity_scores(x, y, distinct_counts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         m_k: np.ndarray | None = None) -> np.ndarray:
        """Compute pairwise Eskin similarities with intelligent memory management."""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            valid_count = np.sum(x != -1)
            return np.array([[np.nan]]) if valid_count == 0 else np.array([[1.0]])


        n_samples, n_features = x.shape
        
        if m_k is None:
            distinct_counts = get_attribute_distinct_counts(x)
        else:
            distinct_counts = np.asarray(m_k)
            if len(distinct_counts) != n_features:
                raise ValueError(f"Length of m_k ({len(distinct_counts)}) must match number of attributes ({n_features})")
        
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x, distinct_counts)
        else:
            return memory_efficient_pairwise_similarity(
                data=x,
                point_similarity_func=lambda point, array: self._point_to_array_similarity_func(point, array, distinct_counts),
                max_memory_gb=2.0,
                use_symmetry=True
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray, distinct_counts: np.ndarray) -> np.ndarray:
        """Fast pairwise computation using broadcasting for smaller datasets."""
        x_expanded = x[:, np.newaxis, :]
        x_broadcasted = x[np.newaxis, :, :]
        
        similarity_scores = compute_eskin_similarity_scores(x_expanded, x_broadcasted, distinct_counts)
        valid_comparisons = compute_categorical_valid_comparisons(x_expanded, x_broadcasted)
        similarities = np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))
        
        n_samples = x.shape[0]
        for i in range(n_samples):
            valid_attrs = np.sum(x[i] != -1)
            similarities[i, i] = 1.0 if valid_attrs > 0 else np.nan
        
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray, 
                                       distinct_counts: np.ndarray) -> np.ndarray:
        """Helper function for memory-efficient pairwise computation."""
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_eskin_similarity_scores(array, point_broadcast, distinct_counts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))


def eskin_similarity(x: np.ndarray | list | int | float, 
                    y: np.ndarray | list | int | float | None = None, 
                    axis: int = 0,
                    m_k: np.ndarray | None = None) -> float | np.ndarray:
    """
    Compute Eskin similarity for categorical data.
    
    Formula: S_k(x_k, y_k) = 1 if match, m_k^2/(m_k^2+2) if mismatch
    where m_k is the number of distinct values in attribute k.
    
    Range: [m^2/(m^2+2), 1.0], returns NaN for no valid comparisons.
    Missing values (-1) are excluded from calculations.
    
    Args:
        x: First input (array-like, categorical integer codes)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        m_k: Optional array of distinct value counts per attribute. Recommended for small datasets.
    
    Returns:
        Similarity as float or array
    """
    similarity_calculator = EskinSimilarity()
    return similarity_calculator.compute(x, y, axis, m_k)