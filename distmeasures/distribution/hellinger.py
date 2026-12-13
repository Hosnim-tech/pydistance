# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Hellinger distance implementation for probability distributions"""

import numpy as np
from ..base import BaseDistance
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    memory_efficient_pairwise,
    get_optimal_memory_strategy,
    validate_distribution,
    validate_distribution_pair
)


class HellingerDistance(BaseDistance):
    """
    Hellinger distance metric for probability distributions.
    
    The Hellinger distance uses the formula:
    
    Formula: H(P, Q) = (1/sqrt(2)) * sqrt(Σ (sqrt(p_i) - sqrt(q_i))²)
    
    Equivalently, it can be expressed using the Bhattacharyya coefficient:
    BC(P, Q) = Σ sqrt(p_i * q_i)
    H(P, Q) = sqrt(1 - BC(P, Q))
    
    The Hellinger distance measures the similarity between two probability 
    distributions in a way that is symmetric, bounded, and handles zero 
    probabilities gracefully.
    
    Properties:
    - **Symmetric**: H(P, Q) = H(Q, P)
    - **True metric**: Satisfies triangle inequality
    - **Bounded**: 0 ≤ H(P, Q) ≤ 1
    - **Insensitive to zeros**: Handles zero probabilities safely unlike KL divergence
    - **Smooth**: No infinities, always well-defined
    
    Edge Cases:
    Unlike KL divergence, Hellinger distance handles all edge cases smoothly:
    - p=0, q=0: sqrt(0) - sqrt(0) = 0 (no contribution)
    - p>0, q=0: sqrt(p) - 0 = sqrt(p) (finite contribution)
    - p=0, q>0: 0 - sqrt(q) = -sqrt(q) (finite contribution, squared makes it positive)
    - p>0, q>0: sqrt(p) - sqrt(q) (normal computation)
    
    Pairwise Mode:
    When computing pairwise Hellinger distances (y=None), the resulting matrix IS symmetric.
    Element [i,j] = H(P_i, P_j) = H(P_j, P_i) = [j,i].
    Memory-efficient computation can leverage this symmetry.
    
    Relationship to Other Metrics:
    - For small differences: H²(P, Q) ≈ (1/2) * χ²(P, Q)
    - Related to Total Variation distance: TV(P, Q) ≤ H(P, Q) * sqrt(2)
    - More robust than KL divergence for sparse distributions
    """
    
    @property
    def name(self) -> str:
        return "hellinger"
    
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
        Compute Hellinger distance for probability distributions.
        
        IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
        Use normalize_distribution() from io module to prepare raw data.
        
        Args:
            x: First distribution P (array-like, must sum to 1)
            y: Second distribution Q (array-like, must sum to 1, or None for pairwise)
            axis: Axis along which to compute (0=rows, 1=columns)
            validate: Whether to validate distributions sum to 1 (default: True)
                     Set to False for performance if you're certain inputs are valid
        
        Returns:
            Hellinger distance H(P, Q) as float or array, range [0, 1]
        
        Raises:
            ValueError: If distributions are invalid or not normalized
        
        Notes:
            - Always returns values in [0, 1]
            - H = 0 means identical distributions
            - H = 1 means completely disjoint distributions (no overlap)
            - Safe for sparse distributions (unlike KL divergence)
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
        Compute Hellinger distance between two probability distributions.
        
        Uses direct formula: H = (1/sqrt(2)) * sqrt(Σ(sqrt(p) - sqrt(q))²)
        """
        if validate:
            validate_distribution_pair(p, q)
        
        # Direct formula: (1/sqrt(2)) * sqrt(Σ(sqrt(p) - sqrt(q))²)
        sqrt_p = np.sqrt(p)
        sqrt_q = np.sqrt(q)
        diff = sqrt_p - sqrt_q
        return float(np.sqrt(np.sum(diff * diff)) / np.sqrt(2.0))
    
    def _compute_point_to_array(self, p: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute Hellinger distance from point P to array of distributions Q.
        
        Returns array of H(P, Q_i) for each Q_i in Q.
        """
        validate_point_to_array_dimensions(p, Q)
        
        n_distributions = Q.shape[0]
        result = np.zeros(n_distributions)
        
        sqrt_p = np.sqrt(p)
        
        # Compute H(P, Q_i) for each distribution Q_i
        for i in range(n_distributions):
            sqrt_q = np.sqrt(Q[i])
            diff = sqrt_p - sqrt_q
            result[i] = np.sqrt(np.sum(diff * diff)) / np.sqrt(2.0)
        
        return result
    
    def _compute_array_to_array(self, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute Hellinger distance between two arrays of distributions.
        
        Returns array of H(P_i, Q_i) for corresponding pairs.
        """
        validate_array_shapes(P, Q)
        
        if P.ndim == 1:
            # Single pair of distributions
            sqrt_p = np.sqrt(P)
            sqrt_q = np.sqrt(Q)
            diff = sqrt_p - sqrt_q
            result = np.sqrt(np.sum(diff * diff)) / np.sqrt(2.0)
            return np.array([result])
        
        # Multiple pairs: compute element-wise
        n_distributions = P.shape[0]
        result = np.zeros(n_distributions)
        
        for i in range(n_distributions):
            sqrt_p = np.sqrt(P[i])
            sqrt_q = np.sqrt(Q[i])
            diff = sqrt_p - sqrt_q
            result[i] = np.sqrt(np.sum(diff * diff)) / np.sqrt(2.0)
        
        return result
    
    def _compute_pairwise(self, X: np.ndarray, axis: int = 0, 
                         validate: bool = True) -> np.ndarray:
        """
        Compute pairwise Hellinger distances with intelligent memory management.
        
        Returns symmetric NxN matrix where element [i,j] = H(P_i, P_j).
        Note: [i,j] = [j,i] due to symmetry of Hellinger distance.
        
        Diagonal elements are always 0 (H(P, P) = 0).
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
            # Note: We CAN use symmetry because Hellinger is symmetric!
            return memory_efficient_pairwise(
                data=X,
                point_distance_func=lambda p, Q: self._point_to_array_func(p, Q),
                max_memory_gb=2.0,
                use_symmetry=True  # Hellinger distance is symmetric!
            )
    
    def _compute_pairwise_broadcasting(self, X: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Computes full symmetric NxN matrix efficiently.
        """
        # Compute sqrt once for efficiency
        sqrt_X = np.sqrt(X)  # (n, d)
        
        # Reshape for broadcasting: (n, 1, d) and (1, n, d)
        sqrt_X_i = sqrt_X[:, np.newaxis, :]
        sqrt_X_j = sqrt_X[np.newaxis, :, :]
        
        # Compute differences and Hellinger distances
        diff = sqrt_X_i - sqrt_X_j  # (n, n, d)
        result = np.sqrt(np.sum(diff * diff, axis=2)) / np.sqrt(2.0)
        
        # Explicitly set diagonal to 0 (should already be close to 0)
        np.fill_diagonal(result, 0.0)
        
        return result
    
    def _point_to_array_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Hellinger distance from a single distribution to an array of distributions.
        
        Args:
            point: Single distribution of shape (1, n_features) or (n_features,)
            array: Array of distributions of shape (n_distributions, n_features)
            
        Returns:
            Array of Hellinger distances of shape (n_distributions,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_distributions = array.shape[0]
        result = np.zeros(n_distributions)
        
        sqrt_p = np.sqrt(point[0])
        
        # Compute H(point, array[i]) for each distribution
        for i in range(n_distributions):
            sqrt_q = np.sqrt(array[i])
            diff = sqrt_p - sqrt_q
            result[i] = np.sqrt(np.sum(diff * diff)) / np.sqrt(2.0)
        
        return result


def hellinger_distance(x: np.ndarray | list | int | float, 
                      y: np.ndarray | list | int | float | None = None, 
                      axis: int = 0,
                      validate: bool = True) -> float | np.ndarray:
    """
    Compute Hellinger distance for probability distributions.
    
    Formula:
        H(P, Q) = (1/sqrt(2)) * sqrt(Σ (sqrt(p_i) - sqrt(q_i))²)
    
    Equivalent formulation using Bhattacharyya coefficient:
        BC(P, Q) = Σ sqrt(p_i * q_i)
        H(P, Q) = sqrt(1 - BC(P, Q))
    
    The Hellinger distance is a symmetric and bounded measure of similarity between
    probability distributions. It has several advantages over KL divergence:
    
    IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
    Use normalize_distribution() from the io module to prepare raw counts/data.
    
    Properties:
    - **Symmetric**: H(P, Q) = H(Q, P)
    - **Bounded**: 0 ≤ H ≤ 1 (0 = identical, 1 = disjoint)
    - **True metric**: Satisfies triangle inequality
    - **Handles zeros safely**: No infinities, unlike KL divergence
    - **Smooth**: Always well-defined and differentiable
    
    Comparison with Other Metrics:
    - **vs KL divergence**: Symmetric, bounded, handles zeros gracefully
    - **vs JS distance**: Similar properties, different formulation
    - **vs Total Variation**: TV(P, Q) ≤ H(P, Q) * sqrt(2)
    - **vs Chi-squared**: H²(P, Q) ≈ (1/2) * χ²(P, Q) for small differences
    
    Args:
        x: First distribution P (array-like, must sum to 1)
        y: Second distribution Q (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        validate: Whether to validate inputs sum to 1 (default: True)
    
    Returns:
        Hellinger distance as float or array, always in range [0, 1]
        
    Notes:
        - Always returns values in [0, 1]
        - In pairwise mode, returns symmetric matrix (can exploit for efficiency)
        - Never returns infinity, safe for sparse distributions
        - More robust than KL divergence when distributions have limited overlap
    """
    distance_calculator = HellingerDistance()
    return distance_calculator.compute(x, y, axis, validate)