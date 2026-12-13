# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Vicis-Wave Hedges distance implementation for probability distributions"""

import numpy as np
from ..base import BaseDistance
from ..utils.distribution_utils import _warn_if_terms_excluded
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    memory_efficient_pairwise,
    get_optimal_memory_strategy,
    validate_distribution,
    validate_distribution_pair,
    safe_ratio_with_min
)


class VicisWaveHedgesDistance(BaseDistance):
    """
    Vicis-Wave Hedges distance metric for probability distributions.
    
    The Vicis-Wave Hedges distance is a ratio-based distance that emphasizes
    relative differences between distributions:
    
    Formula: D_VWHD(P, Q) = Σ |p_i - q_i| / min(p_i, q_i)
    
    where the sum is over all i where min(p_i, q_i) > 0.
    
    This metric is particularly sensitive to relative differences in probability
    mass, making it useful for applications where small absolute differences in
    small probabilities are important.
    
    Properties:
    - **Symmetric**: D_VWHD(P, Q) = D_VWHD(Q, P)
    - **Non-negative**: D_VWHD(P, Q) ≥ 0
    - **Zero for identical**: D = 0 when P = Q - but NOT only then. See below.
    - **A pseudo-distance, not a distance**: zero does not imply equality.
    - **Not a metric**: the triangle inequality fails. With P = (0.1, 0.9),
      Q = (0.5, 0.5), R = (0.9, 0.1): D(P, R) = 16, while
      D(P, Q) + D(Q, R) = 4.8 + 4.8 = 9.6. About 22% of random triples on
      positive support violate it, so this is a divergence called a distance
      by convention, not a measure you can build a metric tree on.
    - **Unbounded**: Range [0, +inf]
    - **Ratio-based**: Emphasizes relative rather than absolute differences
    
    Edge Cases:
    The Vicis-Wave Hedges distance has special handling for zero probabilities:
    - p=0, q=0: Contributes 0 (both zero, no difference)
    - p>0, q=0 or p=0, q>0: skipped (min(p, q) = 0)
    - p>0, q>0: |p - q| / min(p, q) (normal computation)

    Zero does not imply equality:
        Positions where only one distribution has mass are excluded from the
        sum, because min(p, q) is zero there and the ratio has no value. That
        exclusion is deliberate - it is what lets the measure be used on sparse
        data at all - but it has a consequence worth stating plainly: two
        distributions with no support in common have every term excluded, and
        score 0, the same as two identical ones.

        The effect is not gradual. Moving mass off a shared support raises the
        distance steeply and then drops it to zero at the moment the supports
        finally separate:

            shared mass   1.00   0.80   0.60   0.40   0.20   0.00
            distance         0    0.75      2    4.5     12      0

        A result of 0 therefore means either "identical" or "nothing in
        common", and the two cannot be told apart from the value alone. Where
        that distinction matters, either compare the supports directly or add a
        small amount to every bin first - distmeasures.io.add_smoothing does
        this - so that no denominator vanishes.

        Whether excluding those terms is what Cha (2007) intends is not settled
        here: the closed-form check in tests/verification compares this measure
        against the paper's formula on strictly positive vectors only, so it
        never exercises the zero case. Treat the convention as this package's
        choice rather than as the source's, until someone checks the paper.
    
    Pairwise Mode:
    When computing pairwise VWHD (y=None), the resulting matrix IS symmetric.
    Element [i,j] = D_VWHD(P_i, P_j) = D_VWHD(P_j, P_i) = [j,i].
    Memory-efficient computation can leverage this symmetry.
    
    Comparison with Other Metrics:
    - **vs Total Variation**: TV uses |p - q| directly, VWHD uses |p - q| / min(p, q)
    - **vs Hellinger**: Hellinger is bounded [0,1], VWHD is unbounded
    - **vs JS distance**: JS is bounded and symmetric, VWHD emphasizes small probabilities more
    - **vs KL divergence**: Both unbounded, but KL uses log ratios, VWHD uses direct ratios
    
    Applications:
    - Comparing distributions where relative differences in small probabilities matter
    - Pattern recognition with emphasis on rare events
    - Information retrieval where tail behavior is important
    """
    
    @property
    def name(self) -> str:
        return "vicis_wave_hedges"
    
    def _prepare(self, x, y, axis, mode):
        """Validate that the inputs are probability distributions (axis=0)."""
        if self._validate_flag and axis == 0:
            if mode != "pairwise":
                validate_distribution(x, name="P (first argument)")
            if y is not None:
                validate_distribution(y, name="Q (second argument)")
        return x, y

    def _prepare_transposed(self, x, y, axis, mode):
        """Under axis=1 the distributions are the original columns, so they can
        only be checked once prepare_axis_computation has transposed them."""
        if self._validate_flag and axis == 1:
            if x.ndim == 2:
                for i in range(x.shape[0]):
                    validate_distribution(x[i], name=f"P column {i}")
            if y.ndim == 2:
                for i in range(y.shape[0]):
                    validate_distribution(y[i], name=f"Q column {i}")
        return x, y

    def compute(self, 
                x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                validate: bool = True) -> float | np.ndarray:
        """
        Compute Vicis-Wave Hedges distance for probability distributions.
        
        IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
        Use normalize_distribution() from io module to prepare raw data.
        
        Args:
            x: First distribution P (array-like, must sum to 1)
            y: Second distribution Q (array-like, must sum to 1, or None for pairwise)
            axis: Axis along which to compute (0=rows, 1=columns)
            validate: Whether to validate distributions sum to 1 (default: True)
        
        Returns:
            Vicis-Wave Hedges distance D_VWHD(P, Q) as float or array, range [0, ∞]
        
        Raises:
            ValueError: If distributions are invalid or not normalized
        
        Notes:
            - Returns 0 for identical distributions
            - Unbounded: can return very large values for distributions with small overlap
            - More sensitive to differences in small probabilities than Total Variation
            - Symmetric: D_VWHD(P, Q) = D_VWHD(Q, P)
        """
        # _prepare/_prepare_transposed read this; validation is two-phase
        # because under axis=1 the distributions are the transposed columns.
        self._validate_flag = validate
        return self._dispatch(x, y, axis,
                              pairwise_kwargs={'validate': validate},
                              point_kwargs={'validate': False})
    
    def _compute_point_to_point(self, p: np.ndarray, q: np.ndarray, validate: bool = True) -> float:
        if validate:
            validate_distribution_pair(p, q)
        ratios = safe_ratio_with_min(p, q)
        return float(np.sum(ratios))
    
    def _compute_point_to_array(self, p: np.ndarray, Q: np.ndarray) -> np.ndarray:
        validate_point_to_array_dimensions(p, Q)
        n_distributions = Q.shape[0]
        result = np.zeros(n_distributions)
        for i in range(n_distributions):
            ratios = safe_ratio_with_min(p, Q[i])
            result[i] = np.sum(ratios)
        return result
    
    def _compute_array_to_array(self, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        validate_array_shapes(P, Q)
        if P.ndim == 1:
            ratios = safe_ratio_with_min(P, Q)
            result = np.sum(ratios)
            return np.array([result])
        n_distributions = P.shape[0]
        result = np.zeros(n_distributions)
        for i in range(n_distributions):
            ratios = safe_ratio_with_min(P[i], Q[i])
            result[i] = np.sum(ratios)
        return result
    
    def _compute_pairwise(self, X: np.ndarray, axis: int = 0, validate: bool = True) -> np.ndarray:
        X, is_trivial = prepare_pairwise_computation(X, axis)
        if is_trivial:
            return np.array([[0.0]])
        
        n_samples, n_features = X.shape
        if validate:
            for i in range(n_samples):
                validate_distribution(X[i], name=f"Distribution {i}")
        
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(X)
        else:
            return memory_efficient_pairwise(
                data=X,
                point_distance_func=lambda p, Q: self._point_to_array_func(p, Q),
                max_memory_gb=2.0,
                use_symmetry=True
            )
    
    def _compute_pairwise_broadcasting(self, X: np.ndarray) -> np.ndarray:
        X_i = X[:, np.newaxis, :]
        X_j = X[np.newaxis, :, :]
        abs_diff = np.abs(X_i - X_j)
        min_X = np.minimum(X_i, X_j)
        valid_mask = min_X > 0
        ratios = np.zeros_like(abs_diff)
        ratios[valid_mask] = abs_diff[valid_mask] / min_X[valid_mask]
        _warn_if_terms_excluded(~valid_mask & (abs_diff > 0))
        result = np.sum(ratios, axis=2)
        np.fill_diagonal(result, 0.0)
        return result
    
    def _point_to_array_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        if point.ndim == 1:
            point = point[np.newaxis, :]
        n_distributions = array.shape[0]
        result = np.zeros(n_distributions)
        for i in range(n_distributions):
            ratios = safe_ratio_with_min(point[0], array[i])
            result[i] = np.sum(ratios)
        return result


def vicis_wave_hedges_distance(x: np.ndarray | list | int | float, 
                               y: np.ndarray | list | int | float | None = None, 
                               axis: int = 0,
                               validate: bool = True) -> float | np.ndarray:
    """
    Compute Vicis-Wave Hedges distance for probability distributions.
    
    Formula:
        D_VWHD(P, Q) = Σ |p_i - q_i| / min(p_i, q_i)
    
    The Vicis-Wave Hedges distance is a ratio-based distance that emphasizes
    relative differences between probability distributions. Unlike absolute
    difference measures (like Total Variation), it gives more weight to
    differences in small probabilities.
    
    IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
    Use normalize_distribution() from the io module to prepare raw counts/data.
    
    Properties:
    - **Symmetric**: D_VWHD(P, Q) = D_VWHD(Q, P)
    - **Non-negative**: D_VWHD(P, Q) ≥ 0
    - **Zero for identical**: D = 0 when P = Q - but NOT only then. See below.
    - **A pseudo-distance, not a distance**: zero does not imply equality.
    - **Unbounded**: Range [0, +inf]
    - **Ratio-based**: Emphasizes relative differences
    
    When min(p_i, q_i) = 0, terms are skipped (no contribution).
    
    Args:
        x: First distribution P (array-like, must sum to 1)
        y: Second distribution Q (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        validate: Whether to validate inputs sum to 1 (default: True)
    
    Returns:
        Vicis-Wave Hedges distance as float or array, range [0, ∞]
        
    Notes:
        - In pairwise mode, returns symmetric matrix (can exploit for efficiency)
        - Can return very large values for distributions with minimal overlap
        - More sensitive to small probability differences than Total Variation
    """
    distance_calculator = VicisWaveHedgesDistance()
    return distance_calculator.compute(x, y, axis, validate)