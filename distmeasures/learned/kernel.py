# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Kernel Mahalanobis (and Kernel Kernel Metric Learning) implementation."""

from typing import Any
import numpy as np
import warnings
from ..base import BaseDistance
from ..utils.learned_utils import (
    as_float_array,
    pairwise_euclidean_in_learned_space,
    pairwise_kernels,
    validate_axis_for_learned_metric,
)
from ._estimator import MetricEstimator, MetricNotFittedError, checked_rows, training_data
from ._persistence import load_arrays, save_arrays


class KernelMahalanobisDistance(MetricEstimator, BaseDistance):
    """
    Formula: d(x, y) = ||phi(x) - phi(y)|| in the whitened kernel space
    Kernel Mahalanobis Distance (Kernel LMNN / Kernel NCA).
    
    This class implements metric learning in a kernel-induced feature space (RKHS)
    using Kernel PCA (KPCA) for whitening.
    
    This implements a global kernel metric. Locally adaptive kernel metrics require 
    region-specific metrics and are not covered here.
    
    It works by:
    1. Mapping input data X to a kernel feature space using Kernel PCA.
    2. Whitening the representation (variance=1 in all directions).
       Resulting features Z satisfy Z.T @ Z = Identity.
    3. (Optional) Fitting a linear metric learner (LMNN, NCA, RCA) on the 
       whitened features Z.
    
    If base_metric='identity' (default), this implements the standard 
    Kernel Mahalanobis Distance (equivalent to Euclidean distance in the 
    whitened KPCA space).
    
    If base_metric='lmnn', this implements Kernelized LMNN, where the linear 
    transformation L lies in the span of the data in the RKHS.
    
    Parameters:
        kernel: Kernel type ('linear', 'polynomial', 'rbf', 'sigmoid', 'cosine')
        base_metric: Metric to learn in feature space ('identity', 'lmnn', 'nca', 'rca')
        n_components: Dimensionality of the kernel feature space (default: None = all valid)
        gamma: Kernel parameter for rbf/poly/sigmoid
        degree: Kernel parameter for poly
        coef0: Kernel parameter for poly/sigmoid
        base_metric_params: Dictionary of parameters for the base metric learner
        random_state: Seed for reproducibility
        
    Attributes:
        X_fit_: Training data (stored to compute kernels during inference)
        K_fit_rows_sum_: Sum of kernel rows (for centering)
        K_fit_all_sum_: Sum of all kernel elements (for centering)
        eigenvalues_: Eigenvalues of the centered kernel matrix
        eigenvectors_: Eigenvectors of the centered kernel matrix
        base_metric_model_: The fitted base metric instance
    """
    
    #: Written by fit().
    X_fit_: np.ndarray
    K_fit_all_sum_: float
    #: The fitted base metric; None for the identity base metric.
    base_metric_model_: Any
    K_fit_rows_sum_: np.ndarray
    eigenvalues_: np.ndarray
    eigenvectors_: np.ndarray

    def __init__(
        self,
        kernel: str = 'rbf',
        base_metric: str = 'identity',
        n_components: int | None = None,
        gamma: float | None = None,
        degree: int = 3,
        coef0: float = 1.0,
        base_metric_params: dict | None = None,
        random_state: int | None = None
    ):
        super().__init__()
        self.kernel = kernel
        self.base_metric = base_metric
        self.n_components = n_components
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        # Stored as given, as scikit-learn's clone() requires; None is read
        # as no parameters when fitting.
        self.base_metric_params = base_metric_params
        self.random_state = random_state
        # What fit() learns is declared at class level and exists only once
        # fitted, scikit-learn's convention for a trailing-underscore attribute.
        self._is_fitted: bool = False
        
    @property
    def name(self) -> str:
        return f"kernel_{self.base_metric}"
    
    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise MetricNotFittedError("KernelMahalanobisDistance is not fitted.")
            
    def _get_kernel_params(self) -> dict:
        """Get parameters relevant to the current kernel."""
        params = {}
        if self.kernel in ['rbf', 'poly', 'polynomial', 'sigmoid']:
            params['gamma'] = self.gamma
        if self.kernel in ['poly', 'polynomial']:
            params['degree'] = self.degree
        if self.kernel in ['poly', 'polynomial', 'sigmoid']:
            params['coef0'] = self.coef0
        return params

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'KernelMahalanobisDistance':
        """
        Fit the kernel metric.
        
        Args:
            X: Training data
            y: Training labels
        """
        X, y = training_data(self, X, y)
        self.X_fit_ = X
        n_samples = X.shape[0]
        
        # 1. Compute Kernel Matrix
        kernel_params = self._get_kernel_params()
        K = pairwise_kernels(X, X, metric=self.kernel, **kernel_params)
        
        # 2. Kernel Centering Statistics
        self.K_fit_rows_sum_ = np.sum(K, axis=1)  # (n_samples,)
        self.K_fit_all_sum_ = np.sum(self.K_fit_rows_sum_)
        
        # Center K for eigendecomposition
        # K_centered = H K H
        H = np.eye(n_samples) - np.ones((n_samples, n_samples)) / n_samples
        K_centered = H @ K @ H
        
        # 3. Eigendecomposition (Kernel PCA)
        eigenvalues, eigenvectors = np.linalg.eigh(K_centered)
        
        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Filter and Clip eigenvalues for numerical stability
        eps = 1e-10
        valid_idx = eigenvalues > eps
        eigenvalues = eigenvalues[valid_idx]
        eigenvectors = eigenvectors[:, valid_idx]
        
        # Truncate to n_components
        n_components = self.n_components
        if n_components is not None:
             n_components = min(n_components, len(eigenvalues))
             eigenvalues = eigenvalues[:n_components]
             eigenvectors = eigenvectors[:, :n_components]
        
        self.eigenvalues_ = eigenvalues
        self.eigenvectors_ = eigenvectors
        
        # 4. Compute Whitened Features Z
        # Canonical representation: Z_white = eigenvectors
        # This corresponds to projecting training data onto the whitened basis.
        Z_whitened = self.eigenvectors_
        
        # 5. Fit Base Metric on Whitened Features
        if self.base_metric == 'identity':
            self.base_metric_model_ = None
        else:
            from ..registry import DISTANCE_REGISTRY
            
            if self.base_metric in DISTANCE_REGISTRY:
                module_path, class_name = DISTANCE_REGISTRY[self.base_metric]
                import importlib
                module = importlib.import_module(module_path)
                cls = getattr(module, class_name)
                self.base_metric_model_ = cls(**(self.base_metric_params or {}))
            elif hasattr(self.base_metric, 'fit'):
                # Pre-instantiated object
                self.base_metric_model_ = self.base_metric
            else:
                raise ValueError(f"Unknown base metric: {self.base_metric}")
            
            self.base_metric_model_.fit(Z_whitened, y)
            
        self._is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data to the learned whitened feature space.
        
        Args:
            X: Data to transform
            
        Returns:
            Transformed data Z in the whitened space.
        """
        self._check_is_fitted()
        return self._transform(checked_rows(self, X))

    def _transform(self, X: Any) -> np.ndarray:
        """transform() of 2-D rows without scikit-learn's checks: non-finite rows give NaN, for compute()."""
        X = as_float_array(X)

        # 1. Compute Kernel against Training Data
        kernel_params = self._get_kernel_params()
        K_new = pairwise_kernels(X, self.X_fit_, metric=self.kernel, **kernel_params)
        
        # 2. Center Kernel Matrix
        n_train = self.X_fit_.shape[0]
        K_new_row_sum = np.sum(K_new, axis=1) # (n_new,)
        
        mean_k_train = self.K_fit_rows_sum_ / n_train
        mean_k_new = K_new_row_sum / n_train
        mean_total = self.K_fit_all_sum_ / (n_train ** 2)
        
        K_centered = (K_new 
                      - mean_k_train[np.newaxis, :] 
                      - mean_k_new[:, np.newaxis] 
                      + mean_total)
                      
        # 3. Project to Whitened Feature Space
        # Z = K_centered @ eigenvectors @ diag(1/sqrt(eigenvalues))
        scale = 1.0 / np.sqrt(self.eigenvalues_)
        Z_whitened = (K_centered @ self.eigenvectors_) * scale[np.newaxis, :]
        
        # 4. Apply Base Metric Transform (if applicable)
        base = self.base_metric_model_
        if base is not None and hasattr(base, '_transform'):
            return base._transform(Z_whitened)
        if base is not None and hasattr(base, 'transform'):
            return base.transform(Z_whitened)
        
        return Z_whitened

    def compute(
        self, 
        x: np.ndarray | list | int | float,
        y: np.ndarray | list | int | float | None = None,
        axis: int = 0
    ) -> float | np.ndarray:
        """Compute distance in the kernel feature space."""
        validate_axis_for_learned_metric(axis, "Kernel Mahalanobis distance")
        self._check_is_fitted()
        
        x = as_float_array(x)
        
        # Canonical Transform: Inputs -> Whitened Space (or Base Metric Space)
        if x.ndim == 1:
            x_trans = self._transform(x[np.newaxis, :])[0]
        else:
            x_trans = self._transform(x)
            
        # _transform has mapped the points into the base metric's learned space
        # when the base metric has a transform, so the distance is Euclidean
        # there; applying the base metric's compute() to those points would
        # transform them a second time. Only a base metric without a
        # transform is handed the whitened points to measure.
        base = self.base_metric_model_
        delegate = base if (base is not None and not hasattr(base, 'transform')
                            and hasattr(base, 'compute')) else None
        if y is None:
            if delegate is not None:
                return delegate.compute(x_trans)
            return self._compute_euclidean_pairwise(x_trans)

        y = as_float_array(y)
        if y.ndim == 1:
            y_trans = self._transform(y[np.newaxis, :])[0]
        else:
            y_trans = self._transform(y)

        if delegate is not None:
            return delegate.compute(x_trans, y_trans, axis=axis)
        # Euclidean distance in the whitened (or learned) space
        return self._compute_euclidean_dist(x_trans, y_trans)

    def _compute_euclidean_dist(self, x, y):
        # Shapes are already oriented by the time this runs: compute()
        # rejects axis=1 for a fitted metric, so there is no axis to honour.
        if x.ndim == 1 and y.ndim == 1:
            return float(np.linalg.norm(x - y))
        elif x.ndim == 2 and y.ndim == 2:
            return np.linalg.norm(x - y, axis=1)
        elif x.ndim == 1 and y.ndim == 2:
            return np.linalg.norm(x - y, axis=1) # Broadcasting
        elif x.ndim == 2 and y.ndim == 1:
             return np.linalg.norm(x - y, axis=1)
        return float(np.linalg.norm(x - y))

    def _compute_euclidean_pairwise(self, X):
        # Pairwise euclidean. A 1-D input is a single transformed point, and
        # transform() drops the row axis for that case; restoring it yields the
        # 1x1 matrix the other learned metrics return instead of an axis error.
        # Each pair is differenced, as in the point-to-point mode, so a
        # self-distance is exactly 0 rather than an expansion's residue.
        return pairwise_euclidean_in_learned_space(X)

    def _to_arrays(self) -> dict[str, Any]:
        """The arrays save() writes: numbers and strings only, no pickle."""
        self._check_is_fitted()
        return {
            "X_fit": self.X_fit_,
            "eigenvalues": self.eigenvalues_,
            "eigenvectors": self.eigenvectors_,
            "K_fit_rows_sum": self.K_fit_rows_sum_,
            "K_fit_all_sum": self.K_fit_all_sum_,
            "kernel": np.array(self.kernel),
            "base_metric": np.array(self.base_metric),
            # NaN stands for gamma=None, the kernel's own default.
            "gamma": np.array(np.nan if self.gamma is None else self.gamma, dtype=float),
            "degree": np.array(self.degree),
            "coef0": np.array(self.coef0, dtype=float),
        }

    @classmethod
    def _from_arrays(cls, data: dict[str, np.ndarray]) -> 'KernelMahalanobisDistance':
        """A fitted instance rebuilt from the arrays _to_arrays wrote."""
        gamma = float(data["gamma"])
        params = {
            "kernel": str(data["kernel"]),
            "base_metric": str(data["base_metric"]),
            "gamma": None if np.isnan(gamma) else gamma,
            "degree": int(data["degree"]),
            "coef0": float(data["coef0"]),
        }
        instance = cls(**params)
        instance.X_fit_ = data['X_fit']
        instance.eigenvalues_ = data['eigenvalues']
        instance.eigenvectors_ = data['eigenvectors']
        instance.K_fit_rows_sum_ = data['K_fit_rows_sum']
        instance.K_fit_all_sum_ = float(data['K_fit_all_sum'])
        instance.n_features_in_ = instance.X_fit_.shape[1]
        instance.base_metric_model_ = None
        instance._is_fitted = True

        # Note: recovering base_metric_model_ fully is harder without full pickle
        if instance.base_metric != 'identity':
             warnings.warn("Loaded KernelMahalanobisDistance does not restore the specific fitted base_metric_model "
                           "from simple .npz save. Re-fitting may be required for non-identity base metrics.")
        return instance

    def save(self, path: str) -> None:
        """Save the fitted model to a pickle-free .npz archive."""
        save_arrays(path, self._to_arrays())

    @classmethod
    def load(cls, path: str) -> 'KernelMahalanobisDistance':
        """Load a model written by save().

        Args:
            path: The path given to save(): .npz is added when the name
                does not end in it, as save() does
        """
        return cls._from_arrays(load_arrays(path))


def kernel_mahalanobis_distance(x, y=None, fitted_model=None):
    if fitted_model is None:
        raise ValueError("Requires fitted_model")
    return fitted_model.compute(x, y)
