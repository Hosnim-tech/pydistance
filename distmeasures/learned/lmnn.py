# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Large Margin Nearest Neighbor (LMNN) distance metric implementation."""

import numpy as np
from ..utils.learned_utils import (
    validate_iteration_budget,
    find_target_neighbors,
    compute_squared_distances,
    compute_triplet_loss,
    compute_pull_gradient,
    compute_push_gradient,
    initialize_transformation,
)
from ._estimator import training_data
from ._linear_base import (
    LinearMetricBase,
    as_array,
    as_float,
    as_int,
    as_is,
    as_list,
    absent_as_minus_one,
    minus_one_as_absent,
)


class LMNNDistance(LinearMetricBase):
    """
    Large Margin Nearest Neighbor (LMNN) learned distance metric.
    
    LMNN learns a linear transformation L that optimizes k-NN classification 
    by pulling same-class neighbors close and pushing different-class impostors 
    away by a margin. The learned metric is:
    
        Formula: d_L(x, y) = sqrt((x-y)^T M (x-y))  where M = L^T L
    
    The objective function balances two terms:
    1. Pull term: Minimize distances to target neighbors (same class)
    2. Push term: Enforce margin between target neighbors and impostors
    
    Parameters:
        k: Number of target neighbors (default: 3)
        mu: Weight for the push term vs pull term (default: 0.5)
        n_components: Dimensionality of the learned space (default: None = n_features)
        max_iter: Maximum number of optimization iterations (default: 100)
        tol: Convergence tolerance for objective change (default: 1e-6)
        learning_rate: Step size for gradient descent (default: 1e-4)
        regularization: L2 regularization on L (default: 1e-5)
        margin: Margin for hinge loss (default: 1.0)
        init: Initialization method ('identity', 'pca', 'random') (default: 'identity')
        verbose: Print optimization progress (default: False)
        random_state: Random seed for reproducibility
    
    Attributes:
        L_: Learned transformation matrix (n_components, n_features)
        M_: Learned Mahalanobis matrix M = L^T L (n_features, n_features)
        n_features_: Number of features in training data
        classes_: Unique class labels from training
        target_neighbors_: Indices of target neighbors for training points
        n_iter_: Number of iterations run
        loss_history_: History of objective values during training
    
    Example:
        >>> from distmeasures.learned import LMNNDistance
        >>> from sklearn.datasets import load_iris
        >>> X, y = load_iris(return_X_y=True)
        >>> lmnn = LMNNDistance(k=3, max_iter=50)
        >>> lmnn.fit(X, y)
        >>> dist = lmnn.compute(X[0], X[1])
    """
    
    display_name = "LMNN"

    #: Written by fit().
    classes_: np.ndarray
    n_iter_: int
    loss_history_: list
    target_neighbors_: np.ndarray

    state_fields = {
        "L_": as_array,
        "M_": as_array,
        "n_features_": as_int,
        "classes_": as_array,
        "n_iter_": as_int,
        "loss_history_": as_list,
    }

    # n_components goes through the -1 sentinel, as for the other two:
    # storing None as-is would put an object array in the archive.
    init_fields = {
        "k": (as_is, as_int),
        "mu": (as_is, as_float),
        "n_components": (absent_as_minus_one, minus_one_as_absent),
    }

    def __init__(
        self,
        k: int = 3,
        mu: float = 0.5,
        n_components: int | None = None,
        max_iter: int = 100,
        tol: float = 1e-6,
        learning_rate: float = 1e-4,
        regularization: float = 1e-5,
        margin: float = 1.0,
        init: str = 'identity',
        verbose: bool = False,
        random_state: int | None = None
    ):
        super().__init__()
        self.k = k
        self.mu = mu
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.margin = margin
        self.init = init
        self.verbose = verbose
        self.random_state = random_state
        
        # Learned parameters are declared at class level and exist only once
        # fitted, scikit-learn's convention for a trailing-underscore attribute.
        self._is_fitted: bool = False
    
    @property
    def name(self) -> str:
        return "lmnn"
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray
    ) -> 'LMNNDistance':
        """
        Fit the LMNN distance metric on labeled training data.
        
        Args:
            X: Training data of shape (n_samples, n_features)
            y: Training labels of shape (n_samples,)
            
        Returns:
            self: The fitted LMNNDistance instance
        """
        # Validate input
        validate_iteration_budget(self.max_iter, "LMNN")
        X, y = training_data(self, X, y)
        self.n_iter_ = 0
        
        _, n_features = X.shape
        self.n_features_ = n_features
        self.classes_ = np.unique(y)

        # random_state is consumed by initialize_transformation, which builds
        # its own Generator from it. Nothing in this fit path reads the global
        # NumPy stream, so it is deliberately not seeded here: doing so had no
        # effect on the fit and silently reset the caller's random state.

        # Find target neighbors (fixed throughout optimization)
        self.target_neighbors_ = find_target_neighbors(X, y, self.k)
        
        # Initialize transformation matrix
        n_components = self.n_components if self.n_components else n_features
        L = initialize_transformation(X, n_components, self.init, self.random_state)
        
        # Optimization using gradient descent
        self.loss_history_ = []
        prev_loss = float('inf')
        
        for iteration in range(self.max_iter):
            # Recorded here rather than after the loop: the value is the
            # same, including when the convergence check breaks out, and a
            # reader outside the loop is only bound if the loop ran.
            self.n_iter_ = iteration + 1
            # Compute current loss and find active triplets
            triplet_loss, active_triplets = compute_triplet_loss(
                X, L, self.target_neighbors_, y, self.margin
            )
            
            # Compute pull loss (distance to target neighbors)
            pull_loss = self._compute_pull_loss(X, L)
            
            # Total objective: (1-mu) * pull + mu * push
            total_loss = (1 - self.mu) * pull_loss + self.mu * triplet_loss
            
            # Add regularization
            if self.regularization > 0:
                total_loss += self.regularization * np.sum(L * L)
            
            self.loss_history_.append(total_loss)
            
            if self.verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: loss = {total_loss:.6f}, "
                      f"active triplets = {len(active_triplets)}")
            
            # Check convergence
            if abs(prev_loss - total_loss) < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration}")
                break
            
            prev_loss = total_loss
            
            # Compute gradients
            pull_gradient = compute_pull_gradient(X, L, self.target_neighbors_)
            push_gradient = compute_push_gradient(X, L, active_triplets)
            
            # Total gradient
            gradient = (1 - self.mu) * pull_gradient + self.mu * push_gradient
            
            # Add regularization gradient
            if self.regularization > 0:
                gradient += 2 * self.regularization * L
            
            # Gradient descent step
            L = L - self.learning_rate * gradient
        
        self.L_ = L
        self.M_ = L.T @ L
        self._is_fitted = True
        
        if self.verbose:
            print(f"Optimization completed in {self.n_iter_} iterations")
        
        return self
    
    def _compute_pull_loss(self, X: np.ndarray, L: np.ndarray) -> float:
        """Compute the pull loss (sum of squared distances to target neighbors)."""
        distances_sq = compute_squared_distances(X, L)
        total = 0.0
        n_samples = X.shape[0]
        
        for i in range(n_samples):
            for j in self.target_neighbors_[i]:
                if j != i:
                    total += distances_sq[i, j]
        
        return total
    
def lmnn_distance(
    x: np.ndarray | list | int | float,
    y: np.ndarray | list | int | float | None = None,
    axis: int = 0,
    fitted_lmnn: LMNNDistance | None = None
) -> float | np.ndarray:
    """
    Convenience function for LMNN distance computation.

    Requires a pre-fitted LMNNDistance instance. LMNN is supervised, so there is
    no useful metric to compute without one; fit the model yourself and pass it
    in.

    Args:
        x: First input (array-like)
        y: Second input or None for pairwise mode
        axis: Axis for computation
        fitted_lmnn: Pre-fitted LMNNDistance instance

    Returns:
        Distance(s) as float or array
        
    Example:
        >>> lmnn = LMNNDistance(k=3).fit(X_train, y_train)
        >>> dist = lmnn_distance(x1, x2, fitted_lmnn=lmnn)
    """
    if fitted_lmnn is None:
        raise ValueError(
            "LMNN distance requires a fitted model. "
            "Create and fit an LMNNDistance instance first, then pass it as fitted_lmnn."
        )
    
    return fitted_lmnn.compute(x, y, axis)