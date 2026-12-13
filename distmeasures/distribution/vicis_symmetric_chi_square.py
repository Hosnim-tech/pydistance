# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Vicis-Wave Hedges Chi-Square distance implementation for probability distributions"""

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
    safe_chi_square_ratio
)


class VicisSymmetricChiSquareDistance(BaseDistance):
    """
    Vicis-Wave Hedges Chi-Square distance metric for probability distributions.
    
    The Vicis-Wave Hedges Chi-Square distance is a squared variant of the standard
    Vicis-Wave Hedges distance that emphasizes relative differences even more strongly:
    
    Formula: D_VWHD-χ²(P, Q) = Σ (p_i - q_i)² / [min(p_i, q_i)]²
    
    This can also be written as:
    D_VWHD-χ²(P, Q) = Σ (|p_i - q_i| / min(p_i, q_i))²
    
    where the sum is over all i where min(p_i, q_i) > 0.
    
    The squaring operation has two key effects:
    1. **Aggressive weighting**: Small probabilities are weighted even more heavily
    2. **Quadratic sensitivity**: Relative differences are penalized quadratically
    
    This makes the metric extremely sensitive to differences in tail probabilities,
    potentially more so than the standard Vicis-Wave Hedges distance.
    
    Properties:
    - **Symmetric**: D_VWHD-χ²(P, Q) = D_VWHD-χ²(Q, P)
    - **Non-negative**: D_VWHD-χ²(P, Q) ≥ 0
    - **Zero for identical**: D = 0 when P = Q - but NOT only then. See below.
    - **A pseudo-distance, not a distance**: zero does not imply equality.
    - **Not a metric**: the triangle inequality fails. With P = (0.1, 0.9),
      Q = (0.5, 0.5), R = (0.9, 0.1): D(P, R) = 128, while
      D(P, Q) + D(Q, R) = 16.64 + 16.64 = 33.28. About 30% of random triples
      on positive support violate it.
    - **Unbounded**: Range [0, +inf]
    - **Quadratically ratio-based**: Emphasizes relative differences more than VWHD
    
    Edge Cases:
    The Vicis-Wave Hedges Chi-Square distance has special handling for zero probabilities:
    - p=0, q=0: Contributes 0 (both zero, no difference)
    - p>0, q=0 or p=0, q>0: Skipped (min(p, q) = 0)
    - p>0, q>0: (p - q)² / [min(p, q)]² (normal computation)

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
    When computing pairwise VWHD-χ² (y=None), the resulting matrix IS symmetric.
    Element [i,j] = D_VWHD-χ²(P_i, P_j) = D_VWHD-χ²(P_j, P_i) = [j,i].
    Memory-efficient computation can leverage this symmetry.
    
    Comparison with Other Metrics:
    - **vs VWHD**: Chi-square variant is more aggressive (squared terms)
    - **vs Chi-squared distance**: Standard χ² uses (p-q)²/q, this uses (p-q)²/min(p,q)²
    - **vs Hellinger**: Hellinger is bounded [0,1], VWHD-χ² is unbounded
    - **vs KL divergence**: Both unbounded, but KL uses log ratios, this uses squared ratios
    
    Relationship to Standard VWHD:
    For each component: χ²_term = (VWHD_term)²
    Therefore: D_VWHD-χ²(P, Q) = Σ[D_VWHD_component(P, Q)]²
    
    Applications:
    - Extreme sensitivity to differences in rare events
    - Pattern recognition where tail behavior dominates
    - Anomaly detection in probability distributions
    - Scenarios where quadratic penalties for relative differences are desired
    
    Warnings:
    - Can produce very large values when comparing distributions with small probabilities
    - More prone to numerical instability than bounded metrics
    - May overemphasize tail differences in some applications
    """
    
    @property
    def name(self) -> str:
        return "vicis_symmetric_chi_square"
    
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
        Compute Vicis-Wave Hedges Chi-Square distance for probability distributions.
        
        IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
        Use normalize_distribution() from io module to prepare raw data.
        
        Args:
            x: First distribution P (array-like, must sum to 1)
            y: Second distribution Q (array-like, must sum to 1, or None for pairwise)
            axis: Axis along which to compute (0=rows, 1=columns)
            validate: Whether to validate distributions sum to 1 (default: True)
                     Set to False for performance if you're certain inputs are valid
        
        Returns:
            Vicis-Wave Hedges Chi-Square distance D_VWHD-χ²(P, Q) as float or array,
            range [0, ∞]
        
        Raises:
            ValueError: If distributions are invalid or not normalized
        
        Notes:
            - Returns 0 for identical distributions
            - Unbounded: can return very large values for distributions with small overlap
            - Extremely sensitive to differences in small probabilities
            - Symmetric: D_VWHD-χ²(P, Q) = D_VWHD-χ²(Q, P)
            - More aggressive than standard VWHD due to squaring
        
        Examples:
            >>> import numpy as np
            >>> from distancia.distributions import vicis_wave_hedges_chi_square_distance
            
            >>> # Identical distributions
            >>> p = np.array([0.5, 0.3, 0.2])
            >>> vicis_wave_hedges_chi_square_distance(p, p)
            0.0
            
            >>> # Similar distributions
            >>> p = np.array([0.5, 0.3, 0.2])
            >>> q = np.array([0.4, 0.4, 0.2])
            >>> vicis_wave_hedges_chi_square_distance(p, q)
            0.194...  # Larger than VWHD due to squaring
            
            >>> # Distributions with small probability differences
            >>> p = np.array([0.01, 0.98, 0.01])
            >>> q = np.array([0.02, 0.97, 0.01])
            >>> vicis_wave_hedges_chi_square_distance(p, q)
            # Very large value due to squared ratio with small min
        """
        # _prepare/_prepare_transposed read this; validation is two-phase
        # because under axis=1 the distributions are the transposed columns.
        self._validate_flag = validate
        return self._dispatch(x, y, axis,
                              pairwise_kwargs={'validate': validate},
                              point_kwargs={'validate': False})
    
    def _compute_point_to_point(self, p: np.ndarray, q: np.ndarray, 
                                validate: bool = True) -> float:
        """
        Compute Vicis-Wave Hedges Chi-Square distance between two distributions.
        
        D_VWHD-χ²(P, Q) = Σ (p_i - q_i)² / [min(p_i, q_i)]²
        """
        if validate:
            validate_distribution_pair(p, q)
        
        # Compute squared ratios using safe function
        chi_square_ratios = safe_chi_square_ratio(p, q)
        
        return float(np.sum(chi_square_ratios))
    
    def _compute_point_to_array(self, p: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute VWHD-χ² from point P to array of distributions Q.
        
        Returns array of D_VWHD-χ²(P, Q_i) for each Q_i in Q.
        """
        validate_point_to_array_dimensions(p, Q)
        
        n_distributions = Q.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute D_VWHD-χ²(P, Q_i) for each distribution Q_i
        for i in range(n_distributions):
            chi_square_ratios = safe_chi_square_ratio(p, Q[i])
            result[i] = np.sum(chi_square_ratios)
        
        return result
    
    def _compute_array_to_array(self, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute VWHD-χ² between two arrays of distributions.
        
        Returns array of D_VWHD-χ²(P_i, Q_i) for corresponding pairs.
        """
        validate_array_shapes(P, Q)
        
        if P.ndim == 1:
            # Single pair of distributions
            chi_square_ratios = safe_chi_square_ratio(P, Q)
            result = np.sum(chi_square_ratios)
            return np.array([result])
        
        # Multiple pairs: compute element-wise
        n_distributions = P.shape[0]
        result = np.zeros(n_distributions)
        
        for i in range(n_distributions):
            chi_square_ratios = safe_chi_square_ratio(P[i], Q[i])
            result[i] = np.sum(chi_square_ratios)
        
        return result
    
    def _compute_pairwise(self, X: np.ndarray, axis: int = 0, 
                         validate: bool = True) -> np.ndarray:
        """
        Compute pairwise VWHD-χ² with intelligent memory management.
        
        Returns symmetric NxN matrix where element [i,j] = D_VWHD-χ²(P_i, P_j).
        Note: [i,j] = [j,i] due to symmetry of VWHD-χ².
        
        Diagonal elements are always 0 (D_VWHD-χ²(P, P) = 0).
        """
        X, is_trivial = prepare_pairwise_computation(X, axis)
        if is_trivial:
            return np.array([[0.0]])
        
        n_samples, n_features = X.shape
        
        # Validate all distributions if requested
        if validate:
            for i in range(n_samples):
                validate_distribution(X[i], name=f"Distribution {i}")
        
        # Use default memory budget for strategy determination
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            return self._compute_pairwise_broadcasting(X)
        else:
            # Use memory-efficient chunked approach
            # Note: We CAN use symmetry because VWHD-χ² is symmetric!
            return memory_efficient_pairwise(
                data=X,
                point_distance_func=lambda p, Q: self._point_to_array_func(p, Q),
                max_memory_gb=2.0,
                use_symmetry=True  # VWHD-χ² distance is symmetric!
            )
    
    def _compute_pairwise_broadcasting(self, X: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Computes full symmetric NxN matrix efficiently.
        """
        
        # Reshape for broadcasting: (n, 1, d) and (1, n, d)
        X_i = X[:, np.newaxis, :]
        X_j = X[np.newaxis, :, :]
        
        # Compute squared differences
        squared_diff = (X_i - X_j) ** 2  # (n, n, d)
        
        # Compute minimum values
        min_X = np.minimum(X_i, X_j)  # (n, n, d)
        
        # Only compute ratios where min > 0
        valid_mask = min_X > 0
        chi_square_ratios = np.zeros_like(squared_diff)
        chi_square_ratios[valid_mask] = squared_diff[valid_mask] / (min_X[valid_mask] ** 2)
        _warn_if_terms_excluded(~valid_mask & (squared_diff > 0))
        
        # Sum over features
        result = np.sum(chi_square_ratios, axis=2)
        
        # Explicitly set diagonal to 0 (should already be 0)
        np.fill_diagonal(result, 0.0)
        
        return result
    
    def _point_to_array_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes VWHD-χ² from a single distribution to an array of distributions.
        
        Args:
            point: Single distribution of shape (1, n_features) or (n_features,)
            array: Array of distributions of shape (n_distributions, n_features)
            
        Returns:
            Array of VWHD-χ² distances of shape (n_distributions,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_distributions = array.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute D_VWHD-χ²(point, array[i]) for each distribution
        for i in range(n_distributions):
            chi_square_ratios = safe_chi_square_ratio(point[0], array[i])
            result[i] = np.sum(chi_square_ratios)
        
        return result


def vicis_symmetric_chi_square_distance(
    x: np.ndarray | list | int | float, 
    y: np.ndarray | list | int | float | None = None, 
    axis: int = 0,
    validate: bool = True
) -> float | np.ndarray:
    """
    Compute Vicis-Wave Hedges Chi-Square distance for probability distributions.
    
    Formula:
        D_VWHD-χ²(P, Q) = Σ (p_i - q_i)² / [min(p_i, q_i)]²
    
    Equivalent formulation:
        D_VWHD-χ²(P, Q) = Σ (|p_i - q_i| / min(p_i, q_i))²
    
    The Vicis-Wave Hedges Chi-Square distance is a squared variant of the standard
    VWHD that provides even stronger emphasis on relative differences, especially
    for small probabilities. The squaring operation makes it quadratically sensitive
    to relative differences.
    
    IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
    Use normalize_distribution() from the io module to prepare raw counts/data.
    
    Properties:
    - **Symmetric**: D_VWHD-χ²(P, Q) = D_VWHD-χ²(Q, P)
    - **Non-negative**: D_VWHD-χ²(P, Q) ≥ 0
    - **Zero for identical**: D = 0 when P = Q - but NOT only then. See below.
    - **A pseudo-distance, not a distance**: zero does not imply equality.
    - **Unbounded**: Range [0, +inf]
    - **Quadratically ratio-based**: Squared relative differences
    
    Comparison with Other Metrics:
    - **vs VWHD**: Chi-square variant squares each term, making it more aggressive
    - **vs Standard χ² distance**: Uses min(p,q)² instead of q in denominator
    - **vs Total Variation**: Much more sensitive to small probability differences
    - **vs Hellinger**: Hellinger is bounded [0,1], VWHD-χ² is unbounded
    - **vs KL divergence**: Both unbounded, but different sensitivity profiles
    
    Relationship to VWHD:
    Each component term is the square of the corresponding VWHD term:
        χ²_component(p, q) = [VWHD_component(p, q)]²
    
    Therefore, VWHD-χ² will always be ≥ VWHD when terms ≥ 1, and ≤ VWHD when terms < 1.
    
    When to Use:
    - Extreme sensitivity to tail probabilities is desired
    - Quadratic penalties for relative differences are appropriate
    - Comparing distributions where rare events are critical
    - Applications requiring unbounded, symmetric measures
    
    When NOT to Use:
    - Need bounded metrics → use Hellinger or JS distance
    - Want to avoid excessive emphasis on small probabilities
    - Concerned about numerical stability with very small values
    - Linear rather than quadratic sensitivity is more appropriate
    
    Args:
        x: First distribution P (array-like, must sum to 1)
        y: Second distribution Q (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        validate: Whether to validate inputs sum to 1 (default: True)
                 Set to False for performance if you're certain inputs are valid
    
    Returns:
        Vicis-Wave Hedges Chi-Square distance as float or array, range [0, ∞]
        
    Raises:
        ValueError: If distributions are invalid or not normalized
        
    Notes:
        - In pairwise mode, returns symmetric matrix (can exploit for efficiency)
        - Can return very large values for distributions with minimal overlap
        - More aggressive than standard VWHD due to squaring
        - Terms where min(p, q) = 0 are skipped (contribute 0)
        - Extremely sensitive to differences in small probabilities
    """
    distance_calculator = VicisSymmetricChiSquareDistance()
    return distance_calculator.compute(x, y, axis, validate)