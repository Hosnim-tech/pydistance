# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Lin similarity implementation for categorical data"""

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
    compute_lin_scores,
    compute_lin_weights,
    compute_categorical_valid_comparisons,
    safe_categorical_divide
)

VALID_VARIANTS = ("sum", "normalized")


def _validate_variant(variant: str) -> None:
    """Validate the Lin aggregation variant."""
    if variant not in VALID_VARIANTS:
        raise ValueError(
            f"Unknown Lin variant '{variant}'. Valid options: {', '.join(VALID_VARIANTS)}"
        )


_DICTS_TYPE_ERROR = "prob_dicts must be a dictionary"


class LinSimilarity(CategoricalInputMixin, BaseDistance):
    """Memory-efficient Lin similarity metric for categorical data
    Formula: S = Σ_k S_k, with S_k = -2 log10 p_k(x_k) on a match and -2 log10 (p_k(x_k) + p_k(y_k)) otherwise

    Lin similarity (Lin, 1998) is a Type 3 information-theoretic similarity measure
    based on the relationship between common and different information components.

    Per-attribute score (identical in both variants below):
    - S_k(x_k, y_k) = -2 log10 p_k(x_k) if x_k == y_k (match)
    - S_k(x_k, y_k) = -2 log10 (p_k(x_k) + p_k(y_k)) if x_k != y_k (mismatch)

    where p_k(v) is the probability of value v in attribute k. Logarithms are
    base 10, as in iof and of: the 'sum' variant is the natural-log value divided
    by ln 10, and the base cancels in the 'normalized' variant. The leading minus
    sign follows dos Santos & Zarate (2015) Eq. (26), which negates Lin's original
    score so that higher values indicate greater similarity.

    Two published aggregation variants are supported via the `variant` argument:

    variant='sum' (default) - dos Santos & Zarate (2015), Eq. (4) with all
        attribute weights set to 1, divided by the number of valid comparisons:

            S(x, y) = sum_k S_k / n_valid

        Range: [0, inf). Self-similarity is NOT a fixed constant - it equals
        (1/n) * sum_k -2 log10 p_k(x_k), so it depends on how rare x's values are.
        This is the variant used by the other categorical measures in this package.

    variant='normalized' - Boriah, Chandola & Kumar (2008), which normalizes by
        the total information content of the pair:

            S(x, y) = sum_k S_k / sum_k -(log10 p_k(x_k) + log10 p_k(y_k))

        Range: (0, 1], with S(x, x) = 1.0 exactly. The upper bound holds because
        2 log(p + q) >= log p + log q for all p, q >= 0.

    Properties:
    - Symmetric: similarity(x, y) = similarity(y, x)
    - Type 3 measure: based on information theory and probability
    - Information gain: less frequent values have higher information gain
    - NaN when no valid comparisons exist
    - Weighs both matches and mismatches inversely by frequency

    Missing value handling:
    - Missing values are represented as -1
    - Positions with missing values in either vector are excluded from calculation
    - If no valid comparisons exist, returns NaN

    Edge cases handled:
    - Empty inputs: returns NaN with warning
    - All missing values: returns NaN
    - Single-element vectors: computes similarity based on formula
    - Zero attributes: returns NaN with warning
    - variant='normalized' with an all-constant attribute set: weight is 0, NaN
    """

    @property
    def name(self) -> str:
        return "lin"

    _keyed_statistics = ("prob_dicts",)

    def _statistics_of_codes(self, rows: np.ndarray) -> dict[str, Any]:
        """prob_dicts, from all rows of the data; see CategoricalInputMixin."""
        return {"prob_dicts": compute_attribute_probabilities(rows)}

    def compute(self, x: np.ndarray | list | int | float,
                y: np.ndarray | list | int | float | None = None,
                axis: int = 0,
                prob_dicts: dict[int, dict[int, float]] | None = None,
                variant: str = "sum") -> float | np.ndarray:
        """
        Compute Lin similarity for categorical data.

        Args:
            x: First input (array-like, categorical integer codes)
            y: Second input (array-like, categorical integer codes, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            prob_dicts: Optional pre-computed probability dictionaries. If None, computed from data.
                       For point-to-point comparisons, providing prob_dicts is recommended.
            variant: Aggregation variant (default: 'sum')
                     - 'sum': dos Santos & Zarate (2015), divided by valid comparison
                       count. Range [0, inf), self-similarity is not constant.
                     - 'normalized': Boriah, Chandola & Kumar (2008), divided by the
                       pair's total information content. Range (0, 1], S(x, x) = 1.0.

        Returns:
            Similarity as float or array (NaN for undefined cases)
        """
        _validate_variant(variant)
        return self._dispatch(x, y, axis, prob_dicts=prob_dicts, variant=variant)

    @staticmethod
    def _divisor(x: np.ndarray, y: np.ndarray,
                 prob_dicts: dict[int, dict[int, float]],
                 variant: str) -> float | np.ndarray:
        """Return the aggregation denominator for the requested variant."""
        if variant == "normalized":
            return compute_lin_weights(x, y, prob_dicts)
        return compute_categorical_valid_comparisons(x, y)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray,
                               prob_dicts: dict[int, dict[int, float]] | None = None,
                               variant: str = "sum") -> float:
        """Compute Lin similarity between two categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)

        if prob_dicts is None:
            warnings.warn(
                "Computing Lin similarity for point-to-point comparison without provided probability dictionaries. "
                "The probabilities calculated from just two points may not be representative.",
                UserWarning, stacklevel=4)
            prob_dicts = compute_attribute_probabilities(x, y)

        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)

        similarity_scores = compute_lin_scores(x, y, prob_dicts)
        divisor = self._divisor(x, y, prob_dicts, variant)

        result = safe_categorical_divide(similarity_scores, divisor, nan_value=np.nan)
        return float(result[0] if isinstance(result, np.ndarray) else result)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                               prob_dicts: dict[int, dict[int, float]] | None = None,
                               variant: str = "sum") -> np.ndarray:
        """Compute Lin similarity between a categorical vector and an array of categorical vectors."""
        validate_point_to_array_dimensions(point, array)

        if prob_dicts is None:
            prob_dicts = compute_attribute_probabilities(point, array)

        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)

        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_lin_scores(array, point_broadcast, prob_dicts)
        divisor = self._divisor(array, point_broadcast, prob_dicts, variant)

        return np.asarray(safe_categorical_divide(similarity_scores, divisor, nan_value=np.nan))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                               prob_dicts: dict[int, dict[int, float]] | None = None,
                               variant: str = "sum") -> np.ndarray:
        """Compute Lin similarity between two arrays of categorical vectors."""
        validate_categorical_shapes_for_similarity(x, y)

        if prob_dicts is None:
            prob_dicts = compute_attribute_probabilities(x, y)

        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)

        similarity_scores = compute_lin_scores(x, y, prob_dicts)
        divisor = self._divisor(x, y, prob_dicts, variant)
        result = safe_categorical_divide(similarity_scores, divisor, nan_value=np.nan)

        if x.ndim == 1:
            return np.asarray(np.array([result]) if np.isscalar(result) else result)
        return np.asarray(result)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         prob_dicts: dict[int, dict[int, float]] | None = None,
                         variant: str = "sum") -> np.ndarray:
        """Compute pairwise Lin similarities with intelligent memory management."""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            valid_count = np.sum(x != -1)
            if valid_count == 0:
                return np.array([[np.nan]])
            # A lone point makes every attribute probability 1, so every log term
            # is 0. For 'sum' that is genuinely 0.0; for 'normalized' the ratio is
            # the removable 0/0 singularity at x == y, whose limit is 1.0.
            return np.array([[1.0]]) if variant == "normalized" else np.array([[0.0]])


        n_samples, n_features = x.shape
        
        # Compute probability dictionaries if not provided
        if prob_dicts is None:
            prob_dicts = compute_attribute_probabilities(x)
        
        # Validate prob_dicts structure
        if not isinstance(prob_dicts, dict):
            raise TypeError(_DICTS_TYPE_ERROR)
        
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(x, prob_dicts, variant)
        else:
            return memory_efficient_pairwise_similarity(
                data=x,
                point_similarity_func=lambda point, array: self._point_to_array_similarity_func(point, array, prob_dicts, variant),
                max_memory_gb=2.0,
                use_symmetry=True  # Lin similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray,
                                      prob_dicts: dict[int, dict[int, float]],
                                      variant: str = "sum") -> np.ndarray:
        """Fast pairwise computation using broadcasting for smaller datasets.

        The diagonal is left to the formula rather than being overwritten, so this
        path agrees with the chunked path in _point_to_array_similarity_func().
        Under variant='normalized' the diagonal comes out to exactly 1.0; under
        variant='sum' it is the per-row self-information, which is not constant.
        """
        x_expanded = x[:, np.newaxis, :]  # Shape: (n_samples, 1, n_attributes)
        x_broadcasted = x[np.newaxis, :, :]  # Shape: (1, n_samples, n_attributes)

        similarity_scores = compute_lin_scores(x_expanded, x_broadcasted, prob_dicts)
        divisor = self._divisor(x_expanded, x_broadcasted, prob_dicts, variant)

        return np.asarray(safe_categorical_divide(similarity_scores, divisor, nan_value=np.nan))

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray,
                                       prob_dicts: dict[int, dict[int, float]],
                                       variant: str = "sum") -> np.ndarray:
        """Helper function for memory-efficient pairwise computation."""
        if point.ndim == 1:
            point = point[np.newaxis, :]

        point_broadcast = np.broadcast_to(point, array.shape)
        similarity_scores = compute_lin_scores(array, point_broadcast, prob_dicts)
        divisor = self._divisor(array, point_broadcast, prob_dicts, variant)

        return np.asarray(safe_categorical_divide(similarity_scores, divisor, nan_value=np.nan))


def lin_similarity(x: np.ndarray | list | int | float,
                  y: np.ndarray | list | int | float | None = None,
                  axis: int = 0,
                  prob_dicts: dict[int, dict[int, float]] | None = None,
                  variant: str = "sum") -> float | np.ndarray:
    """
    Compute Lin similarity for categorical data with automatic memory management.

    Lin similarity (Lin, 1998) is a Type 3 information-theoretic similarity measure
    based on the relationship between common and different information components.

    Per-attribute score:
    - S_k(x_k, y_k) = -2 log10 p_k(x_k) if x_k == y_k (match)
    - S_k(x_k, y_k) = -2 log10 (p_k(x_k) + p_k(y_k)) if x_k != y_k (mismatch)

    where p_k(v) is the probability of value v in attribute k. Logarithms are
    base 10: the 'sum' variant is the natural-log value divided by ln 10, and the
    base cancels in the 'normalized' variant.

    Aggregation depends on `variant`:
    - 'sum' (default): dos Santos & Zarate (2015) Eq. (4) with unit attribute
      weights, divided by the number of valid comparisons. Range [0, inf).
      Higher values indicate greater similarity, but the scale is not comparable
      across pairs and self-similarity is not a fixed constant.
    - 'normalized': Boriah, Chandola & Kumar (2008), divided by the pair's total
      information content. Range (0, 1] with S(x, x) = 1.0 exactly, which makes
      values directly comparable across pairs.

    This implementation:
    - Handles missing values (represented as -1) by excluding them from calculations
    - Returns NaN when no valid comparisons exist
    - Works with both single-attribute and multi-attribute categorical data
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Type 3 measure: based on information theory and probability

    The Lin similarity gives more weight to rare value comparisons than common ones.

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
        variant: Aggregation variant, 'sum' (default) or 'normalized'. See above.

    Returns:
        Similarity as float or array (NaN for undefined cases)

    Notes:
        - All inputs must contain only integer values (categorical codes)
        - Missing values are represented as -1
        - This is a Type 3 similarity measure (information-theoretic)
        - Probability dictionaries should map: attribute_index -> {value: probability}
        - Both matches and mismatches contribute to the similarity score
    """
    similarity_calculator = LinSimilarity()
    return similarity_calculator.compute(x, y, axis, prob_dicts, variant)


class LinNormalizedSimilarity(LinSimilarity):
    """Lin similarity using the Boriah, Chandola & Kumar (2008) normalization.
    Formula: as Lin, divided by Σ_k -(log10 p_k(x_k) + log10 p_k(y_k))

    Identical to LinSimilarity with variant='normalized' as the default: the
    per-attribute scores are divided by the pair's total information content
    rather than by the attribute count, giving a similarity in (0, 1] that is
    exactly 1.0 for identical objects. See LinSimilarity for full details.
    """

    @property
    def name(self) -> str:
        return "lin_normalized"

    def compute(self, x: np.ndarray | list | int | float,
                y: np.ndarray | list | int | float | None = None,
                axis: int = 0,
                prob_dicts: dict[int, dict[int, float]] | None = None,
                variant: str = "normalized") -> float | np.ndarray:
        """Compute Lin similarity, defaulting to the normalized variant."""
        return super().compute(x, y, axis, prob_dicts, variant)


def lin_normalized_similarity(x: np.ndarray | list | int | float,
                              y: np.ndarray | list | int | float | None = None,
                              axis: int = 0,
                              prob_dicts: dict[int, dict[int, float]] | None = None) -> float | np.ndarray:
    """
    Compute Lin similarity using the Boriah, Chandola & Kumar (2008) normalization.

    Convenience wrapper equivalent to lin_similarity(..., variant='normalized').
    Range is (0, 1] with S(x, x) = 1.0 exactly.

    Args:
        x: First input (array-like, categorical integer codes)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        prob_dicts: Optional pre-computed probability dictionaries

    Returns:
        Similarity as float or array in (0, 1] (NaN for undefined cases)
    """
    return LinNormalizedSimilarity().compute(x, y, axis, prob_dicts)