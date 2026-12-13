# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Optimized Mahalanobis distance implementation"""

import numpy as np
import warnings
from typing import Any, Literal, overload

from ..base import BaseDistance, stacked_rows
from ..utils import (normalize_input, get_computation_mode, validate_vectors, 
                     prepare_axis_computation,
                     validate_point_to_array_dimensions, validate_array_shapes,
                     prepare_pairwise_computation, cholesky_solve_distances, 
                     compute_pairwise_cholesky, validate_covariance_matrix,
                     check_positive_semidefinite, check_empty_inputs)
from ..utils.memory_utils import memory_efficient_pairwise

class MahalanobisDistance(BaseDistance):
    """Optimized Mahalanobis distance metric implementation with smart memory management

    Formula: d(x, y) = sqrt((x - y)^T S^-1 (x - y))
    """
    
    def __init__(self, random_state: int | None = None):
        """
        Args:
            random_state: Seed for the 'robust' covariance estimator, whose
                subsampling is otherwise non-deterministic. None leaves it
                unseeded; the 'empirical' and 'shrunk' estimators are
                deterministic and ignore this.
        """
        super().__init__()
        self.random_state = random_state
    
    @property
    def name(self) -> str:
        return "mahalanobis"

    def dataset_statistics(self, x: Any, y: Any = None, cov_estimator: str = 'empirical',
                           **kwargs: Any) -> dict[str, Any]:
        """cov estimated once from all rows of x and y, before any regularization.

        compute() adds regularization to a covariance it is given, so it is
        left out here rather than applied twice.
        """
        return {"cov": self._estimate_covariance(stacked_rows(x, y).astype(np.float64),
                                                 cov_estimator, None)}
    
    # Declared twice for the type system, once for each answer this method can
    # give. return_cov is the only reason a distance metric here ever hands back
    # a tuple, and stating that as one wide union made compute() look like it
    # might return a tuple at any time - which contradicts what every other
    # metric promises, and left a caller writing d = compute(x, y) holding a
    # value the checker could not treat as a number.
    #
    # The overloads are type-only and change nothing at run time. They say what
    # was already true: the tuple arrives when return_cov is asked for, and not
    # otherwise.
    @overload
    def compute(self, x: np.ndarray | list | int | float,
                y: np.ndarray | list | int | float | None = ...,
                axis: int = ...,
                cov: np.ndarray | None = ...,
                cov_estimator: str = ...,
                regularization: float | None = ...,
                return_cov: Literal[False] = ...,
                random_state: int | None = ...) -> float | np.ndarray: ...

    @overload
    def compute(self, x: np.ndarray | list | int | float,
                y: np.ndarray | list | int | float | None = ...,
                axis: int = ...,
                cov: np.ndarray | None = ...,
                cov_estimator: str = ...,
                regularization: float | None = ...,
                *, return_cov: Literal[True],
                random_state: int | None = ...) -> tuple[float | np.ndarray, np.ndarray]: ...

    def compute(self, x: np.ndarray | list | int | float,
                y: np.ndarray | list | int | float | None = None,
                axis: int = 0,
                cov: np.ndarray | None = None,
                cov_estimator: str = 'empirical',
                regularization: float | None = None,
                return_cov: bool = False,
                random_state: int | None = None) -> float | np.ndarray | tuple[float | np.ndarray, np.ndarray]:
        """
        Compute Mahalanobis distance with automatic memory management.
        
        Args:
            x: First input (array-like or scalar)
            y: Second input (array-like or scalar, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
            cov: Covariance matrix (if None, estimated from data)
            cov_estimator: Method for covariance estimation ('empirical', 'shrunk', 'robust')
            random_state: Seed for the 'robust' estimator's subsampling. Overrides the
                value given to the constructor; supplying it here is the only way to
                seed the estimator through get_distance(), which builds metrics with
                no constructor arguments.
            regularization: Regularization parameter (lambda for λI addition)
            return_cov: If True, return (distance, covariance_matrix)
        
        Returns:
            Distance as float/array, or tuple with covariance if return_cov=True
        """
        # Each input is normalised once: an iterator can be read only once.
        x_norm = normalize_input(x)
        y_norm = None if y is None else normalize_input(y)
        if check_empty_inputs(x_norm, y_norm):
            return (np.nan, np.empty((0, 0))) if return_cov else np.nan
        mode = get_computation_mode(x_norm, y_norm, axis)
        
        if random_state is not None:
            self.random_state = random_state

        if y_norm is None:
            # The same decision as mode == "pairwise": that is the first thing
            # get_computation_mode tests, and the only case it returns it for.
            # Written against y_norm directly so it is visible from here on - to
            # a reader and to a checker - that y is a real input.
            return self._compute_pairwise(x_norm, axis, cov, cov_estimator, regularization, return_cov)

        x_norm, y_norm = validate_vectors(x_norm, y_norm, axis)
        x_prep, y_prep = prepare_axis_computation(x_norm, y_norm, axis)
        
        # Get covariance matrix
        cov_matrix = self._get_covariance_matrix(x_prep, y_prep, mode, cov,
                                                 cov_estimator, regularization)
        
        # Compute distances based on mode
        if mode in {"point_to_point", "vector_to_vector"}:
            distance = self._compute_point_to_point(x_prep, y_prep, cov_matrix)
        elif mode == "point_to_array":
            distance = self._compute_point_to_array(x_prep, y_prep, cov_matrix)
        elif mode == "array_to_point":
            distance = self._compute_point_to_array(y_prep, x_prep, cov_matrix)
        elif mode in {"array_to_array", "column_to_column"}:
            distance = self._compute_array_to_array(x_prep, y_prep, cov_matrix)
        else:
            raise ValueError(f"Unknown computation mode: {mode}")
        
        return (distance, cov_matrix) if return_cov else distance
    
    def _get_covariance_matrix(self, x: np.ndarray, y: np.ndarray | None, mode: str,
                               cov: np.ndarray | None, cov_estimator: str,
                               regularization: float | None) -> np.ndarray:
        """Get or compute the covariance matrix.

        Takes no axis: the inputs arrive already transposed, so only the
        computation mode affects which data the estimate is drawn from.
        """
        
        if cov is not None:
            # Validate user-provided covariance matrix
            cov = np.asarray(cov)
            validate_covariance_matrix(cov, x)
            if regularization is not None:
                cov = cov + regularization * np.eye(cov.shape[0])
            # Checked after regularization, which can legitimately turn an
            # indefinite estimate into a valid covariance.
            check_positive_semidefinite(cov)
            return cov
        
        # Handle point-to-point case with warning
        if mode in {"point_to_point", "vector_to_vector"}:
            n_features = x.shape[0] if x.ndim == 1 else x.shape[-1]
            warnings.warn(
                "Point-to-point Mahalanobis distance without covariance matrix. "
                "Using identity matrix (equivalent to Euclidean distance).",
                UserWarning
            )
            return np.eye(n_features)
        
        # Prepare data for covariance estimation
        data_for_cov = self._prepare_data_for_covariance(x, y, mode)
        
        # Compute covariance matrix
        cov_matrix = self._estimate_covariance(data_for_cov, cov_estimator, regularization)
        
        return cov_matrix
    
    def _prepare_data_for_covariance(self, x: np.ndarray, y: np.ndarray | None,
                                     mode: str) -> np.ndarray:
        """Prepare data for covariance estimation.

        The inputs arrive already transposed for axis=1, so the choice depends
        only on the computation mode.
        """
        if mode == "pairwise":
            return x
        elif mode in {"point_to_array", "array_to_point"}:
            # Use the array (not the point) for covariance estimation. One of the
            # two is 2-D in these modes, so the fallback to x is never the answer
            # - it is there so the return is always an array rather than None.
            if x.ndim == 2:
                return x
            return y if y is not None else x
        elif mode in {"array_to_array", "column_to_column"}:
            # Combine both arrays for covariance estimation
            if y is not None:
                return np.vstack([x, y])
            return x
        else:
            return x
    
    def _estimate_covariance(self, data: np.ndarray, cov_estimator: str, 
                           regularization: float | None) -> np.ndarray:
        """Estimate covariance matrix using specified method"""
        if data.ndim == 1:
            raise ValueError("Cannot estimate covariance from 1D data")
        
        n_samples, n_features = data.shape
        
        # Validate sample size
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to estimate covariance matrix")
        
        if n_samples <= n_features:
            warnings.warn(
                f"Number of samples ({n_samples}) is less than or equal to "
                f"number of features ({n_features}). Covariance estimation may be unstable.",
                UserWarning
            )
        
        # Estimate covariance based on method
        if cov_estimator == 'empirical':
            cov_matrix = np.cov(data, rowvar=False)
        elif cov_estimator == 'shrunk':
            cov_matrix = self._shrunk_covariance(data)
        elif cov_estimator == 'robust':
            cov_matrix = self._robust_covariance(data)
        else:
            raise ValueError(f"Unknown covariance estimator: {cov_estimator}")
        
        # Apply regularization
        if regularization is not None:
            cov_matrix = cov_matrix + regularization * np.eye(cov_matrix.shape[0])
        
        return cov_matrix
    
    def _shrunk_covariance(self, data: np.ndarray) -> np.ndarray:
        """Shrinkage covariance estimator"""
        try:
            from sklearn.covariance import ShrunkCovariance
            estimator = ShrunkCovariance()
            return estimator.fit(data).covariance_
        except ImportError:
            warnings.warn(
                "sklearn not available for shrunk covariance. Falling back to empirical.",
                UserWarning
            )
            return np.cov(data, rowvar=False)
    
    def _robust_covariance(self, data: np.ndarray) -> np.ndarray:
        """Robust covariance estimator"""
        try:
            from sklearn.covariance import MinCovDet
            estimator = MinCovDet(random_state=self.random_state)
            return estimator.fit(data).covariance_
        except ImportError:
            warnings.warn(
                "sklearn not available for robust covariance. Falling back to empirical.",
                UserWarning
            )
            return np.cov(data, rowvar=False)
    
    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> float:
        """Compute Mahalanobis distance between two points"""
        diff = x - y
        distance_squared = cholesky_solve_distances(cov, diff)
        return float(np.sqrt(distance_squared))
    
    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray, 
                              cov: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance from point to array of points"""
        validate_point_to_array_dimensions(point, array)
        
        diff = array - point[np.newaxis, :]
        distances_squared = cholesky_solve_distances(cov, diff)
        return np.sqrt(distances_squared)
    
    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray, 
                              cov: np.ndarray) -> float | np.ndarray:
        """Compute element-wise Mahalanobis distances between arrays"""
        validate_array_shapes(x, y)
        
        diff = x - y
        
        if x.ndim == 2:
            # Multiple vectors: compute distance for each row
            distances_squared = cholesky_solve_distances(cov, diff)
            return np.sqrt(distances_squared)
        # Single vector: one number rather than a row of them. Dispatch sends a
        # 1-D pair to point-to-point, so this arm is reached only directly.
        distance_squared = cholesky_solve_distances(cov, diff)
        return float(np.sqrt(distance_squared))
    
    def _compute_pairwise(self, x: np.ndarray, axis: int = 0,
                         cov: np.ndarray | None = None,
                         cov_estimator: str = 'empirical',
                         regularization: float | None = None,
                         return_cov: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Compute pairwise Mahalanobis distances with intelligent memory management"""
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            result = np.array([[0.0]])
            if return_cov:
                cov_matrix = np.array([[1.0]])  # Identity for 1D
                return result, cov_matrix
            return result
        
        # Get covariance matrix
        if cov is not None:
            cov = np.asarray(cov)
            validate_covariance_matrix(cov, x)
            cov_matrix = cov
            if regularization is not None:
                cov_matrix = cov_matrix + regularization * np.eye(cov_matrix.shape[0])
            check_positive_semidefinite(cov_matrix)
        else:
            # Compute covariance matrix
            data_for_cov = x
            cov_matrix = self._estimate_covariance(data_for_cov, cov_estimator, regularization)
        
        # Store covariance matrix for the helper function
        self._current_cov_matrix = cov_matrix
        
        # Use memory-efficient pairwise computation for large datasets
        n_samples = x.shape[0]
        
        # Threshold for using memory management (adjustable based on needs)
        memory_threshold = 1000  # For matrices larger than 1000x1000
        
        if n_samples > memory_threshold:
            distances = memory_efficient_pairwise(
                data=x,
                point_distance_func=self._point_to_array_mahalanobis_func,
                max_memory_gb=2.0,  # Use reasonable default
                use_symmetry=True   # Mahalanobis distance is symmetric
            )
        else:
            # Use optimized pairwise computation from math_utils for smaller datasets
            distances = compute_pairwise_cholesky(x, cov_matrix)
        
        # Clean up temporary covariance matrix reference
        if hasattr(self, '_current_cov_matrix'):
            delattr(self, '_current_cov_matrix')
        
        if return_cov:
            return distances, cov_matrix
        return distances
    
    def _point_to_array_mahalanobis_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes Mahalanobis distance from a single point to an array of points.
        
        Args:
            point: Single point of shape (1, n_features)
            array: Array of points of shape (n_points, n_features)
            
        Returns:
            Array of distances of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        # Use the stored covariance matrix
        cov_matrix = getattr(self, '_current_cov_matrix', None)
        if cov_matrix is None:
            raise RuntimeError("Covariance matrix not available for distance computation")
        
        diff = array - point
        distances_squared = cholesky_solve_distances(cov_matrix, diff)
        return np.sqrt(distances_squared)


def mahalanobis_distance(x: np.ndarray | list | int | float, 
                        y: np.ndarray | list | int | float | None = None, 
                        axis: int = 0,
                        cov: np.ndarray | None = None,
                        cov_estimator: str = 'empirical',
                        regularization: float | None = None,
                        return_cov: bool = False,
                        random_state: int | None = None) -> float | np.ndarray | tuple[float | np.ndarray, np.ndarray]:
    """
    Compute Mahalanobis distance with automatic memory management.
    
    The Mahalanobis distance accounts for correlations between variables and is
    scale-invariant. It generalizes the notion of Euclidean distance.
    
    d(x, y) = sqrt((x - y)^T @ Σ^(-1) @ (x - y))
    
    where Σ is the covariance matrix.
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Args:
        x: First input (array-like or scalar)
        y: Second input (optional)
        axis: Axis for computation (0=rows, 1=columns)
        cov: Covariance matrix (if None, estimated from data)
        cov_estimator: Method for covariance estimation ('empirical', 'shrunk', 'robust')
        regularization: Regularization parameter (lambda for λI addition)
        return_cov: If True, return (distance, covariance_matrix)
    
    Returns:
        Distance as float/array, or tuple with covariance if return_cov=True
    """
    distance_calculator = MahalanobisDistance(random_state=random_state)
    # Branching rather than forwarding the flag: compute() is overloaded on it,
    # so each arm resolves to one answer instead of the union. Both calls reach
    # the same implementation.
    if return_cov:
        return distance_calculator.compute(
            x, y, axis, cov, cov_estimator, regularization, return_cov=True
        )
    return distance_calculator.compute(
        x, y, axis, cov, cov_estimator, regularization, return_cov=False
    )