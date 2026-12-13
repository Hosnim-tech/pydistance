# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Neighborhood Components Analysis (NCA) distance metric implementation."""

import numpy as np
from ..utils.learned_utils import (
    validate_iteration_budget,
    initialize_transformation,
)
from ._estimator import training_data
from ._linear_base import (
    LinearMetricBase,
    absent_as_minus_one,
    as_array,
    as_int,
    as_list,
    minus_one_as_absent,
)


class NCADistance(LinearMetricBase):
    """
    Formula: d(x, y) = sqrt((x - y)^T M (x - y)),  M = L^T L learned by maximising expected neighbour accuracy
    Neighborhood Components Analysis (NCA) learned distance metric.
    
    NCA learns a linear transformation L that maximizes the expected 
    leave-one-out k-NN classification accuracy. It defines a soft 
    probability that x_j is the neighbor of x_i:
    
        p_ij = exp(-||Lx_i - Lx_j||²) / Σ_{k≠i} exp(-||Lx_i - Lx_k||²)
    
    The objective maximizes the probability that neighbors share the same label.
    
    Parameters:
        n_components: Dimensionality of the learned space (default: None = n_features)
        max_iter: Maximum number of optimization iterations (default: 100)
        tol: Convergence tolerance for objective change (default: 1e-6)
        learning_rate: Initial step size for gradient descent (default: 0.01)
        init: Initialization method ('identity', 'pca', 'random') (default: 'pca')
        verbose: Print optimization progress (default: False)
        random_state: Random seed for reproducibility
    
    Attributes:
        L_: Learned transformation matrix (n_components, n_features)
        M_: Learned Mahalanobis matrix M = L^T L (n_features, n_features)
        n_features_: Number of features in training data
        classes_: Unique class labels from training
        n_iter_: Number of iterations run
        loss_history_: History of objective values during training
    
    Example:
        >>> from distmeasures.learned import NCADistance
        >>> from sklearn.datasets import load_iris
        >>> X, y = load_iris(return_X_y=True)
        >>> nca = NCADistance(n_components=2, max_iter=50)
        >>> nca.fit(X, y)
        >>> dist = nca.compute(X[0], X[1])
    
    Note:
        NCA has a non-convex objective but is smooth and differentiable.
        The softmax-based probability formulation makes it robust to outliers.
    """
    
    display_name = "NCA"

    #: Written by fit().
    classes_: np.ndarray
    n_iter_: int
    loss_history_: list

    state_fields = {
        "L_": as_array,
        "M_": as_array,
        "n_features_": as_int,
        "classes_": as_array,
        "n_iter_": as_int,
        "loss_history_": as_list,
    }

    init_fields = {
        "n_components": (absent_as_minus_one, minus_one_as_absent),
    }

    def __init__(
        self,
        n_components: int | None = None,
        max_iter: int = 100,
        tol: float = 1e-6,
        learning_rate: float = 0.01,
        init: str = 'pca',
        verbose: bool = False,
        random_state: int | None = None
    ):
        super().__init__()
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.learning_rate = learning_rate
        self.init = init
        self.verbose = verbose
        self.random_state = random_state
        
        # Learned parameters are declared at class level and exist only once
        # fitted, scikit-learn's convention for a trailing-underscore attribute.
        self._is_fitted: bool = False
    
    @property
    def name(self) -> str:
        return "nca"

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'NCADistance':
        """
        Fit the NCA distance metric on labeled training data.
        
        Args:
            X: Training data of shape (n_samples, n_features)
            y: Training labels of shape (n_samples,)
            
        Returns:
            self: The fitted NCADistance instance
        """
        # Validate input
        validate_iteration_budget(self.max_iter, "NCA")
        X, y = training_data(self, X, y)
        self.n_iter_ = 0
        
        _, n_features = X.shape
        self.n_features_ = n_features
        self.classes_ = np.unique(y)

        # random_state is consumed by initialize_transformation, which builds
        # its own Generator from it. Nothing in this fit path reads the global
        # NumPy stream, so it is deliberately not seeded here: doing so had no
        # effect on the fit and silently reset the caller's random state.

        # Initialize transformation matrix
        n_components = self.n_components if self.n_components else n_features
        L = initialize_transformation(X, n_components, self.init, self.random_state)
        
        # Precompute same-class mask
        same_class = (y[:, np.newaxis] == y[np.newaxis, :])  # (n, n)
        np.fill_diagonal(same_class, False)  # Exclude self
        
        # Optimization using gradient ascent (maximize objective)
        self.loss_history_ = []
        prev_obj = -float('inf')
        
        for iteration in range(self.max_iter):
            # Recorded here rather than after the loop: the value is the
            # same, including when the convergence check breaks out, and a
            # reader outside the loop is only bound if the loop ran.
            self.n_iter_ = iteration + 1
            # Compute transformed data
            LX = X @ L.T  # (n_samples, n_components)
            
            # Compute pairwise squared distances in transformed space
            # ||Lx_i - Lx_j||² = ||LX[i] - LX[j]||²
            diff_sq = self._compute_pairwise_sq_distances(LX)
            
            # Compute softmax probabilities p_ij
            # p_ij = exp(-d²_ij) / Σ_{k≠i} exp(-d²_ik)
            exp_neg_dist = np.exp(-diff_sq)
            # a point is never its own neighbour, so the diagonal is zeroed
            np.fill_diagonal(exp_neg_dist, 0)
            
            # Normalize (softmax)
            sum_exp = exp_neg_dist.sum(axis=1, keepdims=True)
            sum_exp = np.maximum(sum_exp, 1e-10)  # Avoid division by zero
            P = exp_neg_dist / sum_exp  # (n, n)
            
            # Compute p_i = probability of correct classification for point i
            # p_i = Σ_{j: y_j = y_i} p_ij
            p_i = (P * same_class).sum(axis=1)  # (n,)
            
            # Objective: maximize Σ_i p_i
            objective = p_i.sum()
            self.loss_history_.append(objective)
            
            if self.verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: objective = {objective:.6f}")
            
            # Check convergence
            if abs(objective - prev_obj) < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                break
            
            prev_obj = objective
            
            # Compute gradient
            gradient = self._compute_gradient(X, LX, P, same_class, p_i)
            
            # Gradient ascent step (we're maximizing)
            L = L + self.learning_rate * gradient
        
        self.L_ = L
        self.M_ = L.T @ L
        self._is_fitted = True
        
        if self.verbose:
            print(f"Optimization completed in {self.n_iter_} iterations")
        
        return self
    
    def _compute_pairwise_sq_distances(self, X: np.ndarray) -> np.ndarray:
        """Compute pairwise squared Euclidean distances."""
        # ||x_i - x_j||² = ||x_i||² + ||x_j||² - 2 * x_i · x_j
        norms_sq = np.sum(X * X, axis=1)
        dist_sq = norms_sq[:, np.newaxis] + norms_sq[np.newaxis, :] - 2 * X @ X.T
        return np.maximum(dist_sq, 0)  # Ensure non-negative
    
    def _compute_gradient(
        self, 
        X: np.ndarray, 
        LX: np.ndarray, 
        P: np.ndarray, 
        same_class: np.ndarray,
        p_i: np.ndarray
    ) -> np.ndarray:
        """
        Compute gradient of the NCA objective with respect to L.
        
        dJ/dL = 2 * Σ_i (p_i * Σ_k p_ik * (Lx_i - Lx_k)(x_i - x_k)^T
                        - Σ_{j: y_j=y_i} p_ij * (Lx_i - Lx_j)(x_i - x_j)^T)
        """
        n_samples = X.shape[0]
        
        gradient = np.zeros((LX.shape[1], X.shape[1]))
        
        for i in range(n_samples):
            # Differences from point i
            diff_X = X[i] - X  # (n, d) - differences in original space
            diff_LX = LX[i] - LX  # (n, n_components) - differences in transformed space
            
            # Term 1: p_i * Σ_k p_ik * outer(Lx_i - Lx_k, x_i - x_k)
            weighted_diff_1 = P[i, :, np.newaxis] * diff_LX  # (n, n_components)
            term1 = p_i[i] * (weighted_diff_1.T @ diff_X)  # (n_components, d)
            
            # Term 2: Σ_{j: y_j=y_i} p_ij * outer(Lx_i - Lx_j, x_i - x_j)
            mask_same = same_class[i]
            weighted_diff_2 = (P[i, :, np.newaxis] * mask_same[:, np.newaxis]) * diff_LX
            term2 = weighted_diff_2.T @ diff_X
            
            gradient += 2 * (term1 - term2)
        
        return gradient
    
def nca_distance(
    x: np.ndarray | list | int | float,
    y: np.ndarray | list | int | float | None = None,
    axis: int = 0,
    fitted_nca: NCADistance | None = None
) -> float | np.ndarray:
    """
    Convenience function for NCA distance computation.
    
    Args:
        x: First input (array-like)
        y: Second input or None for pairwise mode
        axis: Axis for computation
        fitted_nca: Pre-fitted NCADistance instance
        
    Returns:
        Distance(s) as float or array
    """
    if fitted_nca is None:
        raise ValueError(
            "NCA distance requires a fitted model. "
            "Create and fit an NCADistance instance first, then pass it as fitted_nca."
        )
    
    return fitted_nca.compute(x, y, axis)