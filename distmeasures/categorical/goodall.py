# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Goodall similarity implementation for categorical data"""

import functools
from collections.abc import Callable
from typing import Any, TypeVar, cast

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
    compute_goodall_scores,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)


_DICTS_TYPE_ERROR = "freq_dicts must be a dictionary"

_NOT_PROB_DICTS = (
    "goodall takes freq_dicts, the count of each category ({value: count} for "
    "each attribute), not prob_dicts as lin and gambaryan do: the estimator of "
    "Boriah, Chandola and Kumar (2008) needs the counts, which probabilities do "
    "not carry. dataset_statistics('goodall', X) returns freq_dicts."
)

F = TypeVar("F", bound=Callable[..., Any])


def _without_prob_dicts(function: F) -> F:
    """Say what goodall takes when a caller passes prob_dicts, as lin takes.

    Python's own error says only that prob_dicts is unexpected (3.13 and later
    add a guess). The signature is unchanged: inspect follows __wrapped__, so
    the documented parameters stay as they are.
    """
    @functools.wraps(function)
    def checked(*args: Any, **kwargs: Any) -> Any:
        if "prob_dicts" in kwargs:
            raise TypeError(_NOT_PROB_DICTS)
        return function(*args, **kwargs)
    return cast(F, checked)


class GoodallSimilarity(CategoricalInputMixin, BaseDistance):
    """Memory-efficient Goodall similarity metric for categorical data
    Formula: S = Σ_k S_k, with S_k = 1 - D(x_k) on a match and 0 otherwise
    
    Goodall similarity (Goodall, 1966) is based on the principle that by analyzing
    the differences between two objects, it is possible to determine their similarity.
    
    Formula:
    - S_k(x_k, y_k) = 1 - D(x_k) if x_k == y_k (match)
    - S_k(x_k, y_k) = 0 if x_k != y_k (mismatch)
    
    where D(x_k) = Σ p_k²(s) for all s ∈ MSFVS(x_k), with
    p_k²(s) = f_k(s) (f_k(s) - 1) / (N_k (N_k - 1))
    
    p_k²(s) is the probability that two records drawn without replacement both
    take the value s (Boriah, Chandola and Kumar, 2008; dos Santos and Zárate,
    2015, Eq. 7): f_k(s) is the frequency of s in attribute k and N_k the number
    of records with a valid value there. A value seen once contributes 0.
    MSFVS(x_k) is the "More Similar Attribute Value Set" containing all values
    from attribute k whose frequency is ≤ f_k(x_k).
    
    Properties:
    - Range: [0, 1]
    - Symmetric: similarity(x, y) = similarity(y, x)
    - Type 1 measure: values matching values with rare frequencies receive higher scores
    - Weighs matches inversely by frequency (rare value matches score higher)
    - NaN when no valid comparisons exist
    - Only matches contribute to similarity; mismatches always score 0
    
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
        return "goodall"

    _keyed_statistics = ("freq_dicts",)

    def _statistics_of_codes(self, rows: np.ndarray) -> dict[str, Any]:
        """freq_dicts, from all rows of the data; see CategoricalInputMixin."""
        return {"freq_dicts": compute_attribute_frequencies(rows)}

    @_without_prob_dicts
    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                freq_dicts: dict[int, dict[int, int]] | None = None) -> float | np.ndarray:
        """
        Compute Goodall similarity for categorical data.
        
        Goodall similarity = sum of weighted match scores / number of valid comparisons
        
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
        """Compute Goodall similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if freq_dicts is None:
            warnings.warn(
                "Computing Goodall similarity for point-to-point comparison without provided frequency dictionaries. "
                "The frequencies counted from just two points may not be representative.",
                UserWarning, stacklevel=4)
            freq_dicts = compute_attribute_frequencies(x, y)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        similarity_scores = compute_goodall_scores(x, y, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute Goodall similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)
        
        if freq_dicts is None:
            freq_dicts = compute_attribute_frequencies(point, array)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_goodall_scores(array, point_broadcast, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                               freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute Goodall similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)
        
        if freq_dicts is None:
            freq_dicts = compute_attribute_frequencies(x, y)
        
        # Validate freq_dicts structure
        if not isinstance(freq_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        similarity_scores = compute_goodall_scores(x, y, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x, y)
        result = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         freq_dicts: dict[int, dict[int, int]] | None = None) -> np.ndarray:
        """Compute pairwise Goodall similarities with intelligent memory management."""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            valid_count = np.sum(x != -1)
            return np.array([[np.nan]]) if valid_count == 0 else np.array([[1.0]])


        n_samples, n_features = x.shape
        
        # Count the frequencies if not provided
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
                use_symmetry=True  # Goodall similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray, 
                                      freq_dicts: dict[int, dict[int, int]]) -> np.ndarray:
        """Fast pairwise computation using broadcasting for smaller datasets."""
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)
        
        similarity_scores = compute_goodall_scores(x_expanded, x_broadcasted, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(x_expanded, x_broadcasted)
        similarities = safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan)
        
        # The diagonal is left to the formula rather than being overwritten, so
        # this path agrees with the chunked path and with point-to-point calls.
        # Eq. (21) gives S_k = 1 - D(x_k) for a match, so self-similarity is
        # mean_k(1 - D(x_k)), which is below 1.0 whenever D(x_k) > 0 -- it is not
        # a fixed constant. Rows that are entirely missing divide by zero valid
        # comparisons and come out as NaN on their own.
        return np.asarray(similarities)

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray,
                                       freq_dicts: dict[int, dict[int, int]]) -> np.ndarray:
        """Helper function for memory-efficient pairwise computation."""
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_goodall_scores(array, point_broadcast, freq_dicts)
        valid_comparisons = compute_categorical_valid_comparisons(array, point_broadcast)
        
        return np.asarray(safe_categorical_divide(similarity_scores, valid_comparisons, nan_value=np.nan))


@_without_prob_dicts
def goodall_similarity(x: np.ndarray | list | int | float, 
                      y: np.ndarray | list | int | float | None = None, 
                      axis: int = 0,
                      freq_dicts: dict[int, dict[int, int]] | None = None) -> float | np.ndarray:
    """
    Compute Goodall similarity for categorical data with automatic memory management.
    
    Goodall similarity (Goodall, 1966) is based on the principle that by analyzing
    the differences between two objects, it is possible to determine their similarity.
    It is a Type 1 measure that gives higher weight to matches on rare values.
    
    Formula:
    - S_k(x_k, y_k) = 1 - D(x_k) if x_k == y_k (match)
    - S_k(x_k, y_k) = 0 if x_k != y_k (mismatch)
    
    where D(x_k) = Σ p_k²(s) for all s ∈ MSFVS(x_k), with
    p_k²(s) = f_k(s) (f_k(s) - 1) / (N_k (N_k - 1))
    
    p_k²(s) is the probability that two records drawn without replacement both
    take the value s, f_k(s) the frequency of s in attribute k and N_k the
    number of records with a valid value there. MSFVS(x_k) is the "More Similar
    Attribute Value Set" containing all values from attribute k whose frequency
    is less than or equal to f_k(x_k).
    
    This implementation:
    - Handles missing values (represented as -1) by excluding them from calculations
    - Returns NaN when no valid comparisons exist
    - Works with both single-attribute and multi-attribute categorical data
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Range: [0, 1] where 1.0 means perfect match with maximum weight
    - Type 1 measure: rare value matches receive higher scores than common value matches
    
    The Goodall similarity gives more weight to rare value matches than common value matches.
    Two objects matching on a rare value are considered more similar than two objects
    matching on a common value. Mismatches always contribute zero to the similarity.
    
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
                   to {value: count} dictionaries. If None, computed from data.
    
    Returns:
        Similarity as float or array (values in [0, 1], NaN for undefined cases)
        
    Notes:
        - All inputs must contain only integer values (categorical codes)
        - Missing values are represented as -1
        - This is a Type 1 similarity measure (rare matches weighted higher)
        - Frequency dictionaries should map: attribute_index -> {value: count}
        - Only matches contribute to similarity; mismatches always score 0
    """
    similarity_calculator = GoodallSimilarity()
    return similarity_calculator.compute(x, y, axis, freq_dicts)