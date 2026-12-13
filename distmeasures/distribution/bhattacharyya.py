# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Bhattacharyya distance implementation for probability distributions"""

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
    compute_bhattacharyya_coefficient
)


class BhattacharyyaDistance(BaseDistance):
    """
    Bhattacharyya distance metric for probability distributions.
    
    The Bhattacharyya distance is based on the Bhattacharyya coefficient:
    
    Formula: BC(P, Q) = Σ sqrt(p_i * q_i)
    D_B(P, Q) = -ln(BC(P, Q))
    
    The Bhattacharyya coefficient measures the overlap between two probability
    distributions, and the distance is the negative logarithm of this coefficient.
    It is closely related to the Hellinger distance.
    
    Properties:
    - **Symmetric**: D_B(P, Q) = D_B(Q, P)
    - **Non-negative**: D_B(P, Q) ≥ 0
    - **Bounded below**: D_B ≥ 0, with D_B = 0 iff P = Q
    - **Unbounded above**: D_B → ∞ as distributions become disjoint
    - **Smooth**: Handles zero probabilities gracefully
    
    Relationship to Hellinger Distance:
    The Bhattacharyya distance is related to the Hellinger distance H by:
    H²(P, Q) = 1 - BC(P, Q)
    D_B(P, Q) = -ln(BC(P, Q)) = -ln(1 - H²(P, Q))
    
    For small distances: D_B(P, Q) ≈ H²(P, Q)
    
    Edge Cases:
    - p=0, q=0: sqrt(0*0) = 0 (no contribution to BC)
    - p>0, q=0: sqrt(p*0) = 0 (no contribution to BC)
    - p=0, q>0: sqrt(0*q) = 0 (no contribution to BC)
    - p>0, q>0: sqrt(p*q) (normal computation)
    - BC=0 (no overlap): D_B = ∞
    - BC=1 (identical): D_B = 0
    
    Pairwise Mode:
    When computing pairwise Bhattacharyya distances (y=None), the resulting 
    matrix IS symmetric. Element [i,j] = D_B(P_i, P_j) = D_B(P_j, P_i) = [j,i].
    Memory-efficient computation can leverage this symmetry.
    
    Applications:
    - Image classification and feature matching
    - Statistical hypothesis testing
    - Pattern recognition
    - Signal processing
    """
    
    @property
    def name(self) -> str:
        return "bhattacharyya"
    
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
        Compute Bhattacharyya distance for probability distributions.
        
        IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
        Use normalize_distribution() from io module to prepare raw data.
        
        Args:
            x: First distribution P (array-like, must sum to 1)
            y: Second distribution Q (array-like, must sum to 1, or None for pairwise)
            axis: Axis along which to compute (0=rows, 1=columns)
            validate: Whether to validate distributions sum to 1 (default: True)
                     Set to False for performance if you're certain inputs are valid
        
        Returns:
            Bhattacharyya distance D_B(P, Q) as float or array, range [0, ∞]
        
        Raises:
            ValueError: If distributions are invalid or not normalized
        
        Notes:
            - Returns 0 for identical distributions
            - Returns ∞ for completely disjoint distributions (no overlap)
            - Safe for sparse distributions
            - Values in [0, ∞] with typical range [0, ~5] for similar distributions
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
        Compute Bhattacharyya distance between two probability distributions.
        
        D_B(P, Q) = -ln(BC(P, Q)) where BC(P, Q) = Σ sqrt(p_i * q_i)
        """
        if validate:
            validate_distribution_pair(p, q)
        
        # Compute Bhattacharyya coefficient
        bc = compute_bhattacharyya_coefficient(p, q)
        
        # Bhattacharyya distance: -ln(BC)
        # Handle edge case: BC = 0 → D_B = ∞
        if bc == 0:
            return float(np.inf)
        
        return float(-np.log(bc))
    
    def _compute_point_to_array(self, p: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute Bhattacharyya distance from point P to array of distributions Q.
        
        Returns array of D_B(P, Q_i) for each Q_i in Q.
        """
        validate_point_to_array_dimensions(p, Q)
        
        n_distributions = Q.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute D_B(P, Q_i) for each distribution Q_i
        for i in range(n_distributions):
            bc = compute_bhattacharyya_coefficient(p, Q[i])
            
            # Handle BC = 0 case
            if bc == 0:
                result[i] = np.inf
            else:
                result[i] = -np.log(bc)
        
        return result
    
    def _compute_array_to_array(self, P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        """
        Compute Bhattacharyya distance between two arrays of distributions.
        
        Returns array of D_B(P_i, Q_i) for corresponding pairs.
        """
        validate_array_shapes(P, Q)
        
        if P.ndim == 1:
            # Single pair of distributions
            bc = compute_bhattacharyya_coefficient(P, Q)
            
            if bc == 0:
                result = np.inf
            else:
                result = -np.log(bc)
            
            return np.array([result])
        
        # Multiple pairs: compute element-wise
        n_distributions = P.shape[0]
        result = np.zeros(n_distributions)
        
        for i in range(n_distributions):
            bc = compute_bhattacharyya_coefficient(P[i], Q[i])
            
            if bc == 0:
                result[i] = np.inf
            else:
                result[i] = -np.log(bc)
        
        return result
    
    def _compute_pairwise(self, X: np.ndarray, axis: int = 0, 
                         validate: bool = True) -> np.ndarray:
        """
        Compute pairwise Bhattacharyya distances with intelligent memory management.
        
        Returns symmetric NxN matrix where element [i,j] = D_B(P_i, P_j).
        Note: [i,j] = [j,i] due to symmetry of Bhattacharyya distance.
        
        Diagonal elements are always 0 (D_B(P, P) = 0).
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
            # Note: We CAN use symmetry because Bhattacharyya is symmetric!
            return memory_efficient_pairwise(
                data=X,
                point_distance_func=lambda p, Q: self._point_to_array_func(p, Q),
                max_memory_gb=2.0,
                use_symmetry=True  # Bhattacharyya distance is symmetric!
            )
    
    def _compute_pairwise_broadcasting(self, X: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (for smaller datasets).
        
        Computes full symmetric NxN matrix efficiently.
        """
        
        # Reshape for broadcasting: (n, 1, d) and (1, n, d)
        X_i = X[:, np.newaxis, :]
        X_j = X[np.newaxis, :, :]
        
        # Compute element-wise product and sqrt: sqrt(p_i * q_j)
        sqrt_product = np.sqrt(X_i * X_j)
        
        # Sum over features to get Bhattacharyya coefficients
        bc_matrix = np.sum(sqrt_product, axis=2)
        
        # Convert to distances: -ln(BC)
        # Handle BC = 0 case (set to inf)
        with np.errstate(divide='ignore'):
            result = -np.log(bc_matrix)
        
        # Explicitly set diagonal to 0 (should already be 0 since BC(P,P) = 1)
        np.fill_diagonal(result, 0.0)
        
        return result
    
    def _point_to_array_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Bhattacharyya distance from a single distribution to an array of distributions.
        
        Args:
            point: Single distribution of shape (1, n_features) or (n_features,)
            array: Array of distributions of shape (n_distributions, n_features)
            
        Returns:
            Array of Bhattacharyya distances of shape (n_distributions,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        n_distributions = array.shape[0]
        result = np.zeros(n_distributions)
        
        # Compute D_B(point, array[i]) for each distribution
        for i in range(n_distributions):
            bc = compute_bhattacharyya_coefficient(point[0], array[i])
            
            if bc == 0:
                result[i] = np.inf
            else:
                result[i] = -np.log(bc)
        
        return result


def bhattacharyya_distance(x: np.ndarray | list | int | float, 
                          y: np.ndarray | list | int | float | None = None, 
                          axis: int = 0,
                          validate: bool = True) -> float | np.ndarray:
    """
    Compute Bhattacharyya distance for probability distributions.
    
    Formula:
        BC(P, Q) = Σ sqrt(p_i * q_i)  (Bhattacharyya coefficient)
        D_B(P, Q) = -ln(BC(P, Q))      (Bhattacharyya distance)
    
    The Bhattacharyya distance measures the similarity between two probability
    distributions based on their overlap. It is closely related to the Hellinger
    distance and has applications in pattern recognition, classification, and
    statistical hypothesis testing.
    
    IMPORTANT: Inputs must be pre-normalized probability distributions (sum to 1).
    Use normalize_distribution() from the io module to prepare raw counts/data.
    
    Properties:
    - **Symmetric**: D_B(P, Q) = D_B(Q, P)
    - **Non-negative**: D_B(P, Q) ≥ 0
    - **Zero for identical**: D_B(P, Q) = 0 iff P = Q
    - **Unbounded**: D_B → ∞ as distributions become disjoint
    - **Smooth**: Handles zero probabilities gracefully
    
    Relationship to Other Metrics:
    - **vs Hellinger**: H²(P, Q) = 1 - BC(P, Q), so D_B = -ln(1 - H²)
    - **vs KL divergence**: Both unbounded, but D_B is symmetric
    - **Approximation**: For small distances, D_B(P, Q) ≈ H²(P, Q)
    
    Args:
        x: First distribution P (array-like, must sum to 1)
        y: Second distribution Q (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
        validate: Whether to validate inputs sum to 1 (default: True)
    
    Returns:
        Bhattacharyya distance as float or array, range [0, ∞]
        
    Notes:
        - Returns 0 for identical distributions (BC = 1)
        - Returns ∞ for completely disjoint distributions (BC = 0)
        - In pairwise mode, returns symmetric matrix (can exploit for efficiency)
        - Typical values for similar distributions: [0, ~5]
        - More sensitive to differences than Hellinger for larger distances
    """
    distance_calculator = BhattacharyyaDistance()
    return distance_calculator.compute(x, y, axis, validate)