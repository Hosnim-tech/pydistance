# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Jeffrey divergence (symmetric KL divergence) implementation for probability distributions"""

import numpy as np
from ..base import BaseDistance
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    memory_efficient_pairwise,
    get_optimal_memory_strategy,
    validate_distribution,
    validate_distribution_pair,
    safe_log_ratio
)


class JeffreyDivergence(BaseDistance):
    """
    Jeffrey divergence (J-divergence) metric for probability distributions.
    
    Formula: J(P||Q) = D_KL(P||Q) + D_KL(Q||P)
    
    Expanded form: J(P, Q) = Σ (p_i - q_i) * log(p_i / q_i)
    
    The Jeffrey divergence is a symmetrized version of KL divergence. Unlike
    standard KL divergence, it treats both distributions equally, making it
    useful when there's no clear "reference" distribution.
    
    Properties:
    - **Symmetric**: J(P||Q) = J(Q||P)
    - **Non-negative**: J(P||Q) ≥ 0, with equality iff P = Q
    - **Not a metric**: Doesn't satisfy triangle inequality
    - **Unbounded**: Range [0, +∞]
    - **Sensitive to zeros**: Returns +∞ if supports don't overlap
    
    Edge Cases:
    The Jeffrey divergence inherits KL divergence's sensitivity to zero probabilities:
    - P(x) = 0, Q(x) = 0: Contributes 0 (no contribution)
    - P(x) > 0, Q(x) = 0: Returns +∞ (from D_KL(P||Q) term)
    - P(x) = 0, Q(x) > 0: Returns +∞ (from D_KL(Q||P) term)
    - P(x) > 0, Q(x) > 0: Normal computation (p - q) * log(p/q)
    
    Unlike KL divergence, Jeffrey divergence is undefined if EITHER distribution
    has zero probability where the other has positive probability.
    
    Comparison with Other Metrics:
    - **vs KL divergence**: Symmetric but still unbounded and sensitive to zeros
    - **vs JS distance**: JS is bounded [0,1] and handles zeros better
    - **vs Hellinger**: Hellinger is bounded and handles zeros gracefully
    
    Pairwise Mode:
    When computing pairwise Jeffrey divergences (y=None), the resulting matrix IS symmetric.
    Element [i,j] = J(P_i||P_j) = J(P_j||P_i) = [j,i].
    Memory-efficient computation can leverage this symmetry.
    
    Use Cases:
    - When you need symmetry but can tolerate unbounded values
    - Comparing distributions with full support overlap
    - Information theory applications requiring symmetric divergence
    """
    
    @property
    def name(self) -> str:
        return "jeffrey"
    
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
                base: str = 'e',
                validate: bool = True) -> float | np.ndarray:
        """
        Compute Jeffrey divergence for probability distributions.
        
        IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
        Use normalize_distribution() from io module to prepare raw data.
        
        Args:
            x: First distribution P (array-like, must sum to 1)
            y: Second distribution Q (array-like, must sum to 1, or None for pairwise)
            axis: Axis along which to compute (0=rows, 1=columns)
            base: Logarithm base - 'e' (nats), '2' (bits), or '10' (default: 'e')
            validate: Whether to validate distributions sum to 1 (default: True)
                     Set to False for performance if you're certain inputs are valid
        
        Returns:
            Jeffrey divergence J(P||Q) as float or array
            Returns +inf if supports don't overlap (either direction)
        
        Raises:
            ValueError: If distributions are invalid or not normalized
        
        Notes:
            - Symmetric: J(P||Q) = J(Q||P)
            - Returns +inf if either distribution has zero where the other is positive
            - The base determines the unit: 'e' gives nats, '2' gives bits
        """
        # _prepare/_prepare_transposed read this; validation is two-phase
        # because under axis=1 the distributions are the transposed columns.
        self._validate_flag = validate
        return self._dispatch(x, y, axis, base=base,
                              pairwise_kwargs={'base': base, 'validate': validate},
                              point_kwargs={'validate': False})
    
    def _compute_point_to_point(self, p: np.ndarray, q: np.ndarray, 
                                base: str = 'e', validate: bool = True) -> float:
        """
        Compute Jeffrey divergence between two probability distributions.
        
        J(P||Q) = D_KL(P||Q) + D_KL(Q||P)
                = Σ p_i * log(p_i/q_i) + Σ q_i * log(q_i/p_i)
                = Σ (p_i - q_i) * log(p_i/q_i)
        """
        if validate:
            validate_distribution_pair(p, q)
        
        # Compute log ratios: log(P/Q) and log(Q/P)
        log_ratio_pq = safe_log_ratio(p, q, base=base)
        log_ratio_qp = safe_log_ratio(q, p, base=base)
        
        # Jeffrey divergence: D_KL(P||Q) + D_KL(Q||P)
        kl_pq = np.sum(p * log_ratio_pq)
        kl_qp = np.sum(q * log_ratio_qp)
        
        jeffrey_div = kl_pq + kl_qp
        
        return float(jeffrey_div)
    
    def _compute_point_to_array(self, p: np.ndarray, Q: np.ndarray, 
                                base: str = 'e') -> np.ndarray:
        """
        Compute Jeffrey divergence from point P to array of distributions Q.
        
        Returns array of J(P||Q_i) for each Q_i in Q.
        """
        validate_point_to_array_dimensions(p, Q)
        
        n_distributions = Q.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute J(P||Q_i) for each distribution Q_i
        for i in range(n_distributions):
            q = Q[i]
            
            # Compute log ratios
            log_ratio_pq = safe_log_ratio(p, q, base=base)
            log_ratio_qp = safe_log_ratio(q, p, base=base)
            
            # KL divergences
            kl_pq = np.sum(p * log_ratio_pq)
            kl_qp = np.sum(q * log_ratio_qp)
            
            # Jeffrey divergence
            result[i] = kl_pq + kl_qp
        
        return result
    
    def _compute_array_to_array(self, P: np.ndarray, Q: np.ndarray, 
                                base: str = 'e') -> np.ndarray:
        """
        Compute Jeffrey divergence between two arrays of distributions.
        
        Returns array of J(P_i||Q_i) for corresponding pairs.
        """
        validate_array_shapes(P, Q)
        
        if P.ndim == 1:
            # Single pair of distributions
            log_ratio_pq = safe_log_ratio(P, Q, base=base)
            log_ratio_qp = safe_log_ratio(Q, P, base=base)
            
            kl_pq = np.sum(P * log_ratio_pq)
            kl_qp = np.sum(Q * log_ratio_qp)
            
            jeffrey_div = kl_pq + kl_qp
            return np.array([jeffrey_div])
        
        # Multiple pairs: compute element-wise
        n_distributions = P.shape[0]
        result = np.zeros(n_distributions)
        
        for i in range(n_distributions):
            # Compute log ratios
            log_ratio_pq = safe_log_ratio(P[i], Q[i], base=base)
            log_ratio_qp = safe_log_ratio(Q[i], P[i], base=base)
            
            # KL divergences
            kl_pq = np.sum(P[i] * log_ratio_pq)
            kl_qp = np.sum(Q[i] * log_ratio_qp)
            
            # Jeffrey divergence
            result[i] = kl_pq + kl_qp
        
        return result
    
    def _compute_pairwise(self, X: np.ndarray, axis: int = 0, 
                         base: str = 'e', validate: bool = True) -> np.ndarray:
        """
        Compute pairwise Jeffrey divergences with intelligent memory management.
        
        Returns symmetric NxN matrix where element [i,j] = J(P_i||P_j).
        Note: [i,j] = [j,i] due to symmetry of Jeffrey divergence.
        
        Diagonal elements are always 0 (J(P||P) = 0).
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
            return self._compute_pairwise_broadcasting(X, base)
        else:
            # Use memory-efficient chunked approach
            # Note: We CAN use symmetry because Jeffrey divergence is symmetric!
            return memory_efficient_pairwise(
                data=X,
                point_distance_func=lambda p, Q: self._point_to_array_func(p, Q, base),
                max_memory_gb=2.0,
                use_symmetry=True  # Jeffrey divergence is symmetric!
            )
    
    def _compute_pairwise_broadcasting(self, X: np.ndarray, base: str = 'e') -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Computes full symmetric NxN matrix efficiently.
        """
        
        # Reshape for broadcasting: (n, 1, d) and (1, n, d)
        X_i = X[:, np.newaxis, :]  # P distributions
        X_j = X[np.newaxis, :, :]  # Q distributions
        
        # Compute log(P/Q) and log(Q/P) for all pairs
        log_ratio_pq = safe_log_ratio(X_i, X_j, base=base)
        log_ratio_qp = safe_log_ratio(X_j, X_i, base=base)
        
        # KL divergences: D_KL(P||Q) and D_KL(Q||P)
        kl_pq = np.sum(X_i * log_ratio_pq, axis=2)
        kl_qp = np.sum(X_j * log_ratio_qp, axis=2)
        
        # Jeffrey divergence
        jeffrey_div = kl_pq + kl_qp
        
        # Explicitly set diagonal to 0 (should already be close to 0)
        np.fill_diagonal(jeffrey_div, 0.0)
        
        return jeffrey_div
    
    def _point_to_array_func(self, point: np.ndarray, array: np.ndarray, 
                            base: str = 'e') -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Jeffrey divergence from a single distribution to an array of distributions.
        
        Args:
            point: Single distribution of shape (1, n_features) or (n_features,)
            array: Array of distributions of shape (n_distributions, n_features)
            base: Logarithm base
            
        Returns:
            Array of Jeffrey divergences of shape (n_distributions,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_distributions = array.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute J(point||array[i]) for each distribution
        for i in range(n_distributions):
            q = array[i]
            p = point[0]
            
            # Compute log ratios
            log_ratio_pq = safe_log_ratio(p, q, base=base)
            log_ratio_qp = safe_log_ratio(q, p, base=base)
            
            # KL divergences
            kl_pq = np.sum(p * log_ratio_pq)
            kl_qp = np.sum(q * log_ratio_qp)
            
            # Jeffrey divergence
            result[i] = kl_pq + kl_qp
        
        return result


def jeffrey_divergence(x: np.ndarray | list | int | float, 
                       y: np.ndarray | list | int | float | None = None, 
                       axis: int = 0,
                       base: str = 'e',
                       validate: bool = True) -> float | np.ndarray:
    """
    Compute Jeffrey divergence (symmetric KL divergence) for probability distributions.
    
    Formula:
        J(P||Q) = D_KL(P||Q) + D_KL(Q||P)
                = Σ p_i * log(p_i/q_i) + Σ q_i * log(q_i/p_i)
                = Σ (p_i - q_i) * log(p_i/q_i)
    
    The Jeffrey divergence is a symmetrized version of KL divergence that treats
    both distributions equally. It's useful when there's no clear "reference"
    distribution.
    
    IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
    Use normalize_distribution() from the io module to prepare raw counts/data.
    
    Properties:
    - **Symmetric**: J(P||Q) = J(Q||P)
    - **Non-negative**: J(P||Q) ≥ 0, zero iff P = Q
    - **Unbounded**: Range [0, +∞]
    - **Not a metric**: Doesn't satisfy triangle inequality
    - **Sensitive to zeros**: Returns +∞ if supports don't overlap
    
    Comparison with Other Metrics:
    - **vs KL divergence**: Symmetric, but still unbounded and zero-sensitive
    - **vs JS distance**: JS is bounded [0,1] and handles zeros better via mixture
    - **vs Hellinger**: Hellinger is bounded and handles zeros gracefully
    
    When to Use:
    - You need symmetric divergence but can tolerate unbounded values
    - Distributions have full overlapping support (no zero mismatches)
    - Information theory applications requiring symmetric measure
    
    When NOT to Use:
    - Distributions may have non-overlapping support → use JS or Hellinger
    - You need bounded values → use JS distance or Hellinger
    - You need a true metric → use Hellinger (satisfies triangle inequality)
    
    Args:
        x: First distribution P (array-like, must sum to 1)
        y: Second distribution Q (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        base: Logarithm base - 'e' (nats), '2' (bits), or '10' (default: 'e')
        validate: Whether to validate inputs sum to 1 (default: True)
    
    Returns:
        Jeffrey divergence as float or array
        
    Notes:
        - The base determines the unit: 'e' gives nats, '2' gives bits
        - In pairwise mode, returns symmetric matrix (can exploit for efficiency)
        - Returns +inf if either distribution has zero where the other is positive
        - More robust than using KL divergence alone, but still unbounded
    """
    divergence_calculator = JeffreyDivergence()
    return divergence_calculator.compute(x, y, axis, base, validate)