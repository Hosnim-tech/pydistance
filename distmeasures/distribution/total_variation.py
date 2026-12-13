# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Total Variation (TV) distance implementation for probability distributions"""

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


class TotalVariationDistance(BaseDistance):
    """
    Total Variation (TV) distance metric for probability distributions.
    
    The Total Variation distance uses the formula:
    
    Formula: D_TV(P, Q) = (1/2) * Σ |p_i - q_i|
    
    Equivalently, it can be expressed as:
    D_TV(P, Q) = max_A |P(A) - Q(A)|
    
    where the maximum is taken over all measurable events A.
    
    The Total Variation distance measures the largest possible difference between
    the probabilities that two distributions assign to any event. It represents
    the optimal probability of detecting the difference between P and Q in a
    single sample.
    
    Properties:
    - **Symmetric**: D_TV(P, Q) = D_TV(Q, P)
    - **True metric**: Satisfies triangle inequality
    - **Bounded**: 0 ≤ D_TV(P, Q) ≤ 1
    - **Intuitive**: Direct measure of probability mass difference
    - **Robust**: Handles zero probabilities naturally
    
    Edge Cases:
    Total Variation distance handles all edge cases smoothly:
    - p=0, q=0: |0 - 0| = 0 (no contribution)
    - p>0, q=0: |p - 0| = p (finite contribution)
    - p=0, q>0: |0 - q| = q (finite contribution)
    - p>0, q>0: |p - q| (normal computation)
    
    Pairwise Mode:
    When computing pairwise TV distances (y=None), the resulting matrix IS symmetric.
    Element [i,j] = D_TV(P_i, P_j) = D_TV(P_j, P_i) = [j,i].
    Memory-efficient computation can leverage this symmetry.
    
    Relationship to Other Metrics:
    - Related to L1 (Manhattan) distance: D_TV = (1/2) * L1(P, Q)
    - Related to Hellinger: D_TV(P, Q) ≤ H(P, Q) * sqrt(2)
    - Related to KL divergence: D_TV(P, Q)² ≤ (1/2) * D_KL(P||Q) (Pinsker's inequality)
    - More conservative than KL divergence, more aggressive than Hellinger
    """
    
    @property
    def name(self) -> str:
        return "total_variation"
    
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
        Compute Total Variation distance for probability distributions.
        
        IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
        Use normalize_distribution() from io module to prepare raw data.
        
        Args:
            x: First distribution P (array-like, must sum to 1)
            y: Second distribution Q (array-like, must sum to 1, or None for pairwise)
            axis: Axis along which to compute (0=rows, 1=columns)
            validate: Whether to validate distributions sum to 1 (default: True)
                     Set to False for performance if you're certain inputs are valid
        
        Returns:
            Total Variation distance D_TV(P, Q) as float or array, range [0, 1]
        
        Raises:
            ValueError: If distributions are invalid or not normalized
        
        Notes:
            - Always returns values in [0, 1]
            - D_TV = 0 means identical distributions
            - D_TV = 1 means completely disjoint distributions (no overlap)
            - Represents optimal detection probability in hypothesis testing
            - More conservative than KL divergence (never infinite)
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
        Compute Total Variation distance between two probability distributions.
        
        Uses direct formula: D_TV = (1/2) * Σ |p_i - q_i|
        """
        if validate:
            validate_distribution_pair(p, q)
        
        # Direct formula: (1/2) * Σ |p_i - q_i|
        diff = np.abs(p - q)
        return float(0.5 * np.sum(diff))
    
    def _compute_point_to_array(self, p: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute Total Variation distance from point P to array of distributions Q.
        
        Returns array of D_TV(P, Q_i) for each Q_i in Q.
        """
        validate_point_to_array_dimensions(p, Q)
        
        n_distributions = Q.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute D_TV(P, Q_i) for each distribution Q_i
        for i in range(n_distributions):
            diff = np.abs(p - Q[i])
            result[i] = 0.5 * np.sum(diff)
        
        return result
    
    def _compute_array_to_array(self, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute Total Variation distance between two arrays of distributions.
        
        Returns array of D_TV(P_i, Q_i) for corresponding pairs.
        """
        validate_array_shapes(P, Q)
        
        if P.ndim == 1:
            # Single pair of distributions
            diff = np.abs(P - Q)
            result = 0.5 * np.sum(diff)
            return np.array([result])
        
        # Multiple pairs: compute element-wise
        n_distributions = P.shape[0]
        result = np.zeros(n_distributions)
        
        for i in range(n_distributions):
            diff = np.abs(P[i] - Q[i])
            result[i] = 0.5 * np.sum(diff)
        
        return result
    
    def _compute_pairwise(self, X: np.ndarray, axis: int = 0, 
                         validate: bool = True) -> np.ndarray:
        """
        Compute pairwise Total Variation distances with intelligent memory management.
        
        Returns symmetric NxN matrix where element [i,j] = D_TV(P_i, P_j).
        Note: [i,j] = [j,i] due to symmetry of Total Variation distance.
        
        Diagonal elements are always 0 (D_TV(P, P) = 0).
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
            # Note: We CAN use symmetry because TV is symmetric!
            return memory_efficient_pairwise(
                data=X,
                point_distance_func=lambda p, Q: self._point_to_array_func(p, Q),
                max_memory_gb=2.0,
                use_symmetry=True  # Total Variation distance is symmetric!
            )
    
    def _compute_pairwise_broadcasting(self, X: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Computes full symmetric NxN matrix efficiently.
        """
        # Reshape for broadcasting: (n, 1, d) and (1, n, d)
        X_i = X[:, np.newaxis, :]
        X_j = X[np.newaxis, :, :]
        
        # Compute absolute differences and TV distances
        diff = np.abs(X_i - X_j)  # (n, n, d)
        result = 0.5 * np.sum(diff, axis=2)
        
        # Explicitly set diagonal to 0 (should already be close to 0)
        np.fill_diagonal(result, 0.0)
        
        return result
    
    def _point_to_array_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Total Variation distance from a single distribution to an array of distributions.
        
        Args:
            point: Single distribution of shape (1, n_features) or (n_features,)
            array: Array of distributions of shape (n_distributions, n_features)
            
        Returns:
            Array of Total Variation distances of shape (n_distributions,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_distributions = array.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute D_TV(point, array[i]) for each distribution
        for i in range(n_distributions):
            diff = np.abs(point[0] - array[i])
            result[i] = 0.5 * np.sum(diff)
        
        return result


def total_variation_distance(x: np.ndarray | list | int | float, 
                             y: np.ndarray | list | int | float | None = None, 
                             axis: int = 0,
                             validate: bool = True) -> float | np.ndarray:
    """
    Compute Total Variation distance for probability distributions.
    
    Formula:
        D_TV(P, Q) = (1/2) * Σ |p_i - q_i|
    
    Equivalent formulation:
        D_TV(P, Q) = max_A |P(A) - Q(A)|
    
    The Total Variation distance is the largest possible difference between the
    probabilities assigned to the same event by two distributions. It has a
    direct interpretation in hypothesis testing: D_TV represents the optimal
    probability of correctly distinguishing between P and Q with a single sample.
    
    IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
    Use normalize_distribution() from the io module to prepare raw counts/data.
    
    Properties:
    - **Symmetric**: D_TV(P, Q) = D_TV(Q, P)
    - **Bounded**: 0 ≤ D_TV ≤ 1 (0 = identical, 1 = disjoint)
    - **True metric**: Satisfies triangle inequality
    - **Intuitive**: Direct measure of probability difference
    - **Robust**: Never returns infinity, handles zeros naturally
    
    Comparison with Other Metrics:
    - **vs L1 distance**: D_TV(P, Q) = (1/2) * L1(P, Q)
    - **vs Hellinger**: D_TV(P, Q) ≤ H(P, Q) * sqrt(2)
    - **vs KL divergence**: D_TV² ≤ (1/2) * D_KL(P||Q) (Pinsker's inequality)
    - **vs JS distance**: Both symmetric and bounded, TV is simpler
    - More conservative than KL (never infinite), more aggressive than Hellinger
    
    Interpretation:
    - D_TV = 0.1 means 10% probability mass differs between distributions
    - D_TV = 0.5 means 50% probability mass differs
    - D_TV = 1.0 means distributions are completely disjoint (no overlap)
    
    Args:
        x: First distribution P (array-like, must sum to 1)
        y: Second distribution Q (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        validate: Whether to validate inputs sum to 1 (default: True)
    
    Returns:
        Total Variation distance as float or array, always in range [0, 1]
        
    Notes:
        - Always returns values in [0, 1]
        - In pairwise mode, returns symmetric matrix (can exploit for efficiency)
        - Never returns infinity, safe for all distributions
        - Simpler and more interpretable than KL divergence or Hellinger
        - Optimal statistic for hypothesis testing between two distributions
    """
    distance_calculator = TotalVariationDistance()
    return distance_calculator.compute(x, y, axis, validate)