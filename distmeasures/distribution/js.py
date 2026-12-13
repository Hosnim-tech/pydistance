# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Jensen-Shannon (JS) distance implementation for probability distributions"""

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


class JensenShannonDistance(BaseDistance):
    """
    Jensen-Shannon (JS) distance metric for probability distributions.
    
    The JS distance is derived from the Jensen-Shannon divergence:
    
    Formula: JSD(P||Q) = (1/2) * D_KL(P||M) + (1/2) * D_KL(Q||M)
    
    where M = (1/2) * (P + Q) is the average distribution, and
    
    d_JS(P, Q) = sqrt(JSD(P||Q))
    
    The JS distance measures the similarity between two probability distributions
    by comparing each to their average distribution. Unlike KL divergence, it is
    symmetric and bounded, making it a true metric.
    
    Properties:
    - **Symmetric**: d_JS(P, Q) = d_JS(Q, P)
    - **True metric**: Satisfies triangle inequality
    - **Bounded**: 0 ≤ d_JS(P, Q) ≤ 1 (when using log base 2)
    - **Smooth**: Handles zero probabilities gracefully due to averaging
    - **Range**: [0, 1] for base 2, [0, sqrt(ln(2))] ≈ [0, 0.833] for base e
    
    Edge Cases:
    Unlike KL divergence, JS distance never returns infinity because the mixture
    distribution M = (P + Q)/2 has non-zero probability wherever either P or Q
    has non-zero probability.
    
    Pairwise Mode:
    When computing pairwise JS distances (y=None), the resulting matrix IS symmetric.
    Element [i,j] = d_JS(P_i, P_j) = d_JS(P_j, P_i) = [j,i].
    Memory-efficient computation can leverage this symmetry.
    """
    
    @property
    def name(self) -> str:
        return "jensen_shannon"
    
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
                base: str = '2',
                validate: bool = True) -> float | np.ndarray:
        """
        Compute Jensen-Shannon distance for probability distributions.
        
        IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
        Use normalize_distribution() from io module to prepare raw data.
        
        Args:
            x: First distribution P (array-like, must sum to 1)
            y: Second distribution Q (array-like, must sum to 1, or None for pairwise)
            axis: Axis along which to compute (0=rows, 1=columns)
            base: Logarithm base - 'e' (nats), '2' (bits), or '10' (default: '2')
                  Base 2 gives range [0, 1], base e gives range [0, sqrt(ln(2))]
            validate: Whether to validate distributions sum to 1 (default: True)
                     Set to False for performance if you're certain inputs are valid
        
        Returns:
            Jensen-Shannon distance d_JS(P, Q) as float or array
        
        Raises:
            ValueError: If distributions are invalid or not normalized
        
        Notes:
            - Base 2 is standard for JS distance, giving normalized range [0, 1]
            - The distance form (with sqrt) is a true metric
        """
        # _prepare/_prepare_transposed read this; validation is two-phase
        # because under axis=1 the distributions are the transposed columns.
        self._validate_flag = validate
        return self._dispatch(x, y, axis, base=base,
                              pairwise_kwargs={'base': base, 'validate': validate},
                              point_kwargs={'validate': False})
    
    def _compute_point_to_point(self, p: np.ndarray, q: np.ndarray, 
                                base: str = '2', validate: bool = True) -> float:
        """
        Compute JS distance between two probability distributions.
        
        JSD(P||Q) = (1/2) * D_KL(P||M) + (1/2) * D_KL(Q||M)
        where M = (P + Q) / 2
        
        d_JS(P, Q) = sqrt(JSD(P||Q))
        """
        if validate:
            validate_distribution_pair(p, q)
        
        # Compute mixture distribution M = (P + Q) / 2
        m = (p + q) / 2.0
        
        # Compute KL divergences: D_KL(P||M) and D_KL(Q||M)
        log_ratio_pm = safe_log_ratio(p, m, base=base)
        log_ratio_qm = safe_log_ratio(q, m, base=base)
        
        kl_pm = np.sum(p * log_ratio_pm)
        kl_qm = np.sum(q * log_ratio_qm)
        
        # Jensen-Shannon divergence
        js_divergence = 0.5 * kl_pm + 0.5 * kl_qm
        
        # Jensen-Shannon distance (metric form)
        return float(np.sqrt(js_divergence))
    
    def _compute_point_to_array(self, p: np.ndarray, Q: np.ndarray, 
                                base: str = '2') -> np.ndarray:
        """
        Compute JS distance from point P to array of distributions Q.
        
        Returns array of d_JS(P, Q_i) for each Q_i in Q.
        """
        validate_point_to_array_dimensions(p, Q)
        
        n_distributions = Q.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute JS(P, Q_i) for each distribution Q_i
        for i in range(n_distributions):
            q = Q[i]
            
            # Mixture distribution
            m = (p + q) / 2.0
            
            # KL divergences
            log_ratio_pm = safe_log_ratio(p, m, base=base)
            log_ratio_qm = safe_log_ratio(q, m, base=base)
            
            kl_pm = np.sum(p * log_ratio_pm)
            kl_qm = np.sum(q * log_ratio_qm)
            
            # JS divergence
            js_div = 0.5 * kl_pm + 0.5 * kl_qm
            
            # Store distance
            result[i] = np.sqrt(js_div)
        
        return result
    
    def _compute_array_to_array(self, P: np.ndarray, Q: np.ndarray, 
                                base: str = '2') -> np.ndarray:
        """
        Compute JS distance between two arrays of distributions.
        
        Returns array of d_JS(P_i, Q_i) for corresponding pairs.
        """
        validate_array_shapes(P, Q)
        
        if P.ndim == 1:
            # Single pair of distributions
            m = (P + Q) / 2.0
            
            log_ratio_pm = safe_log_ratio(P, m, base=base)
            log_ratio_qm = safe_log_ratio(Q, m, base=base)
            
            kl_pm = np.sum(P * log_ratio_pm)
            kl_qm = np.sum(Q * log_ratio_qm)
            
            js_div = 0.5 * kl_pm + 0.5 * kl_qm
            
            result = np.sqrt(js_div)
            return np.array([result])
        
        # Multiple pairs: compute element-wise
        n_distributions = P.shape[0]
        result = np.zeros(n_distributions)
        
        for i in range(n_distributions):
            # Mixture distribution
            m = (P[i] + Q[i]) / 2.0
            
            # KL divergences
            log_ratio_pm = safe_log_ratio(P[i], m, base=base)
            log_ratio_qm = safe_log_ratio(Q[i], m, base=base)
            
            kl_pm = np.sum(P[i] * log_ratio_pm)
            kl_qm = np.sum(Q[i] * log_ratio_qm)
            
            # JS divergence
            js_div = 0.5 * kl_pm + 0.5 * kl_qm
            
            result[i] = np.sqrt(js_div)
        
        return result
    
    def _compute_pairwise(self, X: np.ndarray, axis: int = 0, 
                         base: str = '2', validate: bool = True) -> np.ndarray:
        """
        Compute pairwise JS distances with intelligent memory management.
        
        Returns symmetric NxN matrix where element [i,j] = d_JS(P_i, P_j).
        Note: [i,j] = [j,i] due to symmetry of JS distance.
        
        Diagonal elements are always 0 (d_JS(P, P) = 0).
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
            # Note: We CAN use symmetry because JS is symmetric!
            return memory_efficient_pairwise(
                data=X,
                point_distance_func=lambda p, Q: self._point_to_array_func(p, Q, base),
                max_memory_gb=2.0,
                use_symmetry=True  # JS distance is symmetric!
            )
    
    def _compute_pairwise_broadcasting(self, X: np.ndarray, base: str = '2') -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Computes full symmetric NxN matrix efficiently.
        """
        
        # Reshape for broadcasting: (n, 1, d) and (1, n, d)
        X_i = X[:, np.newaxis, :]  # P distributions
        X_j = X[np.newaxis, :, :]  # Q distributions
        
        # Compute mixture distribution M = (P + Q) / 2 for all pairs
        M = (X_i + X_j) / 2.0
        
        # Compute log(P/M) and log(Q/M) for all pairs
        log_ratio_pm = safe_log_ratio(X_i, M, base=base)
        log_ratio_qm = safe_log_ratio(X_j, M, base=base)
        
        # KL divergences: D_KL(P||M) and D_KL(Q||M)
        kl_pm = np.sum(X_i * log_ratio_pm, axis=2)
        kl_qm = np.sum(X_j * log_ratio_qm, axis=2)
        
        # Jensen-Shannon divergence
        js_divergence = 0.5 * kl_pm + 0.5 * kl_qm
        
        # Convert to distance
        result = np.sqrt(js_divergence)
        
        # Explicitly set diagonal to 0 (should already be close to 0)
        np.fill_diagonal(result, 0.0)
        
        return result
    
    def _point_to_array_func(self, point: np.ndarray, array: np.ndarray, 
                            base: str = '2') -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes JS distance from a single distribution to an array of distributions.
        
        Args:
            point: Single distribution of shape (1, n_features) or (n_features,)
            array: Array of distributions of shape (n_distributions, n_features)
            base: Logarithm base
            
        Returns:
            Array of JS distances of shape (n_distributions,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_distributions = array.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute JS(point, array[i]) for each distribution
        for i in range(n_distributions):
            q = array[i]
            p = point[0]
            
            # Mixture distribution
            m = (p + q) / 2.0
            
            # KL divergences
            log_ratio_pm = safe_log_ratio(p, m, base=base)
            log_ratio_qm = safe_log_ratio(q, m, base=base)
            
            kl_pm = np.sum(p * log_ratio_pm)
            kl_qm = np.sum(q * log_ratio_qm)
            
            # JS divergence
            js_div = 0.5 * kl_pm + 0.5 * kl_qm
            
            result[i] = np.sqrt(js_div)
        
        return result


def jensen_shannon_distance(x: np.ndarray | list | int | float, 
                           y: np.ndarray | list | int | float | None = None, 
                           axis: int = 0,
                           base: str = '2',
                           validate: bool = True) -> float | np.ndarray:
    """
    Compute Jensen-Shannon distance for probability distributions.
    
    Formula:
        JSD(P||Q) = (1/2) * D_KL(P||M) + (1/2) * D_KL(Q||M)
        where M = (P + Q) / 2
        
        d_JS(P, Q) = sqrt(JSD(P||Q))
    
    The JS distance is a symmetric and bounded measure of similarity between
    probability distributions. It is derived from KL divergence but has better
    properties:
    
    IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
    Use normalize_distribution() from the io module to prepare raw counts/data.
    
    Properties:
    - **Symmetric**: d_JS(P, Q) = d_JS(Q, P)
    - **Bounded**: 0 ≤ d_JS ≤ 1 (for base 2)
    - **True metric**: Satisfies triangle inequality
    - **Smooth**: Never returns infinity, handles zeros gracefully
    
    Comparison with KL Divergence:
    - KL is asymmetric, JS is symmetric
    - KL can be infinite, JS is always bounded
    - KL is not a metric, JS distance is a true metric
    - KL penalizes Q=0 where P>0, JS handles this smoothly via mixture
    
    Args:
        x: First distribution P (array-like, must sum to 1)
        y: Second distribution Q (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        base: Logarithm base - 'e' (nats), '2' (bits), or '10' (default: '2')
              Base 2 gives normalized range [0, 1]
        validate: Whether to validate inputs sum to 1 (default: True)
    
    Returns:
        Jensen-Shannon distance as float or array
        
    Notes:
        - Base 2 is standard, giving range [0, 1] where 1 = maximum difference
        - In pairwise mode, returns symmetric matrix (can exploit for efficiency)
        - Never returns infinity, unlike KL divergence
    """
    distance_calculator = JensenShannonDistance()
    return distance_calculator.compute(x, y, axis, base, validate)