# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Relevant Component Analysis (RCA) distance metric implementation."""

import numpy as np
import warnings
from ._estimator import training_data
from ._linear_base import (
    LinearMetricBase,
    absent_as_minus_one,
    as_array,
    as_float,
    as_int,
    minus_one_as_absent,
)


class RCADistance(LinearMetricBase):
    """
    Formula: d(x, y) = sqrt((x - y)^T M (x - y)),  M = C^-1 from the within-chunklet covariance C
    Relevant Component Analysis (RCA) learned distance metric.
    
    RCA learns a Mahalanobis distance by removing directions of variation 
    that are irrelevant to class identity. It uses weak supervision in the 
    form of "chunklets" (sets of points known to belong to the same class).
    
    The algorithm:
    1. Computes within-class covariance: C = (1/N) Σ (x_i - x_j)(x_i - x_j)^T
       for all pairs (i,j) from the same class
    2. Sets M = C^(-1) (the Mahalanobis matrix)
    
    This shrinks directions with high within-class variance, making the
    learned metric focus on discriminative features.
    
    Parameters:
        n_components: Dimensionality of the learned space (default: None = n_features)
        regularization: Regularization parameter added to covariance diagonal (default: 1e-5)
        pca_variance_ratio: If set, use PCA to reduce dims to explain this ratio (default: None)
    
    Attributes:
        L_: Learned transformation matrix (n_components, n_features)
        M_: Learned Mahalanobis matrix M = L^T L (n_features, n_features)
        C_: Within-class covariance matrix
        n_features_: Number of features in training data
        classes_: Unique class labels from training
    
    Example:
        >>> from distmeasures.learned import RCADistance
        >>> from sklearn.datasets import load_iris
        >>> X, y = load_iris(return_X_y=True)
        >>> rca = RCADistance()
        >>> rca.fit(X, y)
        >>> dist = rca.compute(X[0], X[1])
    
    Note:
        RCA has a closed-form solution (no iterative optimization),
        making it very fast to fit compared to methods like LMNN.
    """
    
    display_name = "RCA"

    #: Written by fit().
    C_: np.ndarray
    classes_: np.ndarray
    mean_: np.ndarray

    state_fields = {
        "L_": as_array,
        "M_": as_array,
        "C_": as_array,
        "n_features_": as_int,
        "classes_": as_array,
        "mean_": as_array,
    }

    init_fields = {
        "n_components": (absent_as_minus_one, minus_one_as_absent),
        "regularization": (as_float, as_float),
    }

    def __init__(
        self,
        n_components: int | None = None,
        regularization: float = 1e-5,
        pca_variance_ratio: float | None = None
    ):
        super().__init__()
        self.n_components = n_components
        self.regularization = regularization
        self.pca_variance_ratio = pca_variance_ratio
        
        # Learned parameters. The arrays fit() produces are declared at
        # class level rather than pre-set to None here: setting them None
        # made their type Optional everywhere, so every later read - each
        # one already behind _check_is_fitted - had to be re-narrowed.
        # They now simply do not exist until fitted, which is also
        # scikit-learn's convention for a trailing-underscore attribute.
        # n_iter_ and loss_history_ keep their initial values: they are
        # accumulated during fit rather than assigned at the end of it.
        self._is_fitted: bool = False
    
    @property
    def name(self) -> str:
        return "rca"
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        chunklets: list[list[int]] | None = None
    ) -> 'RCADistance':
        """
        Fit the RCA distance metric on labeled training data.
        
        Args:
            X: Training data of shape (n_samples, n_features)
            y: Training labels of shape (n_samples,)
               OR can be ignored if chunklets are provided
            chunklets: Optional list of lists, where each inner list contains
                      indices of points known to belong to the same class.
                      If provided, y is ignored.
            
        Returns:
            self: The fitted RCADistance instance
        """
        # Validate input
        X, y = training_data(self, X, y)
        
        _, n_features = X.shape
        self.n_features_ = n_features
        self.classes_ = np.unique(y)
        self.mean_ = X.mean(axis=0)
        
        # Compute within-class covariance
        if chunklets is not None:
            self.C_ = self._compute_covariance_from_chunklets(X, chunklets)
        else:
            self.C_ = self._compute_within_class_covariance(X, y)
        
        # Add regularization
        self.C_ = self.C_ + self.regularization * np.eye(n_features)
        
        # Compute M = C^(-1)
        # Use eigendecomposition for numerical stability and optional dimensionality reduction
        eigenvalues, eigenvectors = np.linalg.eigh(self.C_)
        
        # Handle near-zero eigenvalues
        min_eig = max(eigenvalues.max() * 1e-10, 1e-10)
        eigenvalues = np.maximum(eigenvalues, min_eig)
        
        # Determine number of components
        n_components = self.n_components
        if n_components is None:
            if self.pca_variance_ratio is not None:
                # Select components based on variance ratio
                total_var = eigenvalues.sum()
                cumsum = np.cumsum(eigenvalues[::-1])[::-1]  # Reverse cumsum
                n_components = np.searchsorted(cumsum / total_var, 1 - self.pca_variance_ratio) + 1
                n_components = max(1, min(n_components, n_features))
            else:
                n_components = n_features
        
        # Compute transformation matrix L such that M = L^T @ L
        # For M = C^(-1), we have L = diag(1/sqrt(λ)) @ V^T
        # where V are eigenvectors and λ are eigenvalues
        sqrt_inv_eigenvalues = 1.0 / np.sqrt(eigenvalues)
        
        # Take top n_components (corresponding to smallest eigenvalues of C,
        # which are largest of C^(-1))
        if n_components < n_features:
            # Sort by eigenvalue (ascending for C, so smallest variance directions)
            idx = np.argsort(eigenvalues)[:n_components]
            self.L_ = np.diag(sqrt_inv_eigenvalues[idx]) @ eigenvectors[:, idx].T
        else:
            self.L_ = np.diag(sqrt_inv_eigenvalues) @ eigenvectors.T
        
        # Compute full Mahalanobis matrix
        self.M_ = self.L_.T @ self.L_
        
        self._is_fitted = True
        
        return self
    
    def _compute_within_class_covariance(
        self, 
        X: np.ndarray, 
        y: np.ndarray
    ) -> np.ndarray:
        """
        Compute within-class covariance matrix from class labels.
        
        C = (1/N) Σ_class Σ_{i,j in class} (x_i - x_j)(x_i - x_j)^T
        
        This is equivalent to 2 * Σ_class n_class * Cov(X_class)
        """
        n_features = X.shape[1]
        C = np.zeros((n_features, n_features))
        total_pairs = 0
        
        for cls in np.unique(y):
            X_cls = X[y == cls]
            n_cls = X_cls.shape[0]
            
            if n_cls < 2:
                continue
            
            # Center the class data
            mean_cls = X_cls.mean(axis=0)
            X_centered = X_cls - mean_cls
            
            # Within-class covariance for this class
            # Σ (x_i - μ)(x_i - μ)^T = X_centered^T @ X_centered
            C += X_centered.T @ X_centered
            total_pairs += n_cls
        
        if total_pairs > 0:
            C /= total_pairs
        else:
            # Fallback to identity if no valid pairs
            C = np.eye(n_features)
            warnings.warn(
                "No valid class pairs found. Using identity covariance.",
                UserWarning
            )
        
        return C
    
    def _compute_covariance_from_chunklets(
        self, 
        X: np.ndarray, 
        chunklets: list[list[int]]
    ) -> np.ndarray:
        """
        Compute within-class covariance from chunklets.
        
        Chunklets are sets of points known to belong to the same class.
        """
        n_features = X.shape[1]
        C = np.zeros((n_features, n_features))
        total_pairs = 0
        
        for chunklet in chunklets:
            if len(chunklet) < 2:
                continue
            
            X_chunk = X[chunklet]
            n_chunk = X_chunk.shape[0]
            
            # Center the chunklet
            mean_chunk = X_chunk.mean(axis=0)
            X_centered = X_chunk - mean_chunk
            
            # Add to covariance
            C += X_centered.T @ X_centered
            total_pairs += n_chunk
        
        if total_pairs > 0:
            C /= total_pairs
        else:
            C = np.eye(n_features)
            warnings.warn(
                "No valid chunklets found. Using identity covariance.",
                UserWarning
            )
        
        return C
    
    def get_within_class_covariance(self) -> np.ndarray:
        """
        Get the computed within-class covariance matrix.
        
        Returns:
            Covariance matrix of shape (n_features, n_features)
        """
        self._check_is_fitted()
        return self.C_.copy()
    
def rca_distance(
    x: np.ndarray | list | int | float,
    y: np.ndarray | list | int | float | None = None,
    axis: int = 0,
    fitted_rca: RCADistance | None = None
) -> float | np.ndarray:
    """
    Convenience function for RCA distance computation.
    
    This function requires a pre-fitted RCADistance instance.
    
    Args:
        x: First input (array-like)
        y: Second input or None for pairwise mode
        axis: Axis for computation
        fitted_rca: Pre-fitted RCADistance instance
        
    Returns:
        Distance(s) as float or array
        
    Example:
        >>> rca = RCADistance().fit(X_train, y_train)
        >>> dist = rca_distance(x1, x2, fitted_rca=rca)
    """
    if fitted_rca is None:
        raise ValueError(
            "RCA distance requires a fitted model. "
            "Create and fit an RCADistance instance first, then pass it as fitted_rca."
        )
    
    return fitted_rca.compute(x, y, axis)
