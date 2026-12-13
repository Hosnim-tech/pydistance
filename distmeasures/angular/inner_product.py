# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Inner product similarity implementation for vector similarity measurement"""

import numpy as np
from ..base import BaseDistance
from ..utils.angular_utils import inner_product_cross, inner_product_rowwise
from ..utils.sparse import SparseInputMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    memory_efficient_pairwise,
    get_optimal_memory_strategy,
    dot_product
)


class InnerProductSimilarity(SparseInputMixin, BaseDistance):
    """Memory-efficient inner product similarity metric implementation
    Formula: S(x, y) = x . y
    
    Inner product similarity is the dot product between two vectors.
    Unlike cosine similarity, it's not normalized by vector magnitudes,
    so it depends on both the angle and the magnitudes of the vectors.
    
    Properties:
    - Range: (-∞, +∞)
    - Symmetric: similarity(x, y) = similarity(y, x)
    - Zero similarity when vectors are orthogonal
    - Larger magnitudes produce larger similarities
    - Positive when vectors point in similar directions
    - Negative when vectors point in opposite directions
    
    Categorization:
    - Conceptually, this is a **numeric similarity metric** (magnitude-dependent).
    - It is grouped under the **angular metrics category** for organizational
      reasons, even though it does not normalize vectors.
    """

    @property
    def name(self) -> str:
        return "inner_product"

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute inner product similarity between vectors.
        
        Inner product similarity = x · y = Σ(x_i * y_i)
        
        Returns 0.0 for zero vectors.

        Args:
            x: First input (array-like)
            y: Second input (array-like, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (values in (-∞, +∞))
        """
        return self._dispatch(x, y, axis)

    def _compute_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The inner product of every row of x with every row of y: one matrix product."""
        return inner_product_cross(x, y)

    def _sparse_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return inner_product_cross(x, y)

    def _sparse_rowwise(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return inner_product_rowwise(x, y)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute inner product similarity between two vectors."""
        return float(dot_product(x, y))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute inner product similarity between a vector and an array of vectors."""
        validate_point_to_array_dimensions(point, array)
        return np.asarray(dot_product(point, array))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute inner product similarity between two arrays of vectors."""
        validate_array_shapes(x, y)
        return np.asarray(dot_product(x, y))

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise inner product similarities with intelligent memory management.
        
        Args:
            x: Input data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            # Single vector: inner product with itself is the squared norm
            return np.array([[np.sum(x.ravel() ** 2)]])

        n_samples, n_features = x.shape
        
        # Use default memory budget (1.0 GB) for strategy determination
        strategy, _ = get_optimal_memory_strategy(n_samples, n_features, 1.0)
        
        if strategy == "broadcasting":
            # Use fast broadcasting approach
            return self._compute_pairwise_broadcasting(x)
        else:
            # Use memory-efficient chunked approach with default settings
            return memory_efficient_pairwise(
                data=x,
                point_distance_func=self._point_to_array_similarity_func,
                max_memory_gb=2.0,  # reasonable default
                use_symmetry=True   # Inner product similarity is symmetric
            )

    def _compute_pairwise_broadcasting(self, x: np.ndarray) -> np.ndarray:
        """
        Fast pairwise computation using broadcasting (optimized for smaller datasets).
        
        Args:
            x: Input data of shape (n_samples, n_features)
            
        Returns:
            Pairwise inner product similarity matrix of shape (n_samples, n_samples)
        """
        # Use matrix multiplication for efficient computation
        # x @ x.T gives us all pairwise dot products
        return x @ x.T

    def _point_to_array_similarity_func(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """
        Helper function for memory-efficient pairwise computation.
        Computes inner product similarity from a single point to an array of points.
        
        Args:
            point: Single point of shape (1, n_features) or (n_features,)
            array: Array of points of shape (n_points, n_features)
            
        Returns:
            Array of similarities of shape (n_points,)
        """
        if point.ndim == 1:
            point = point[np.newaxis, :]
        
        return np.asarray(dot_product(point, array))


def inner_product_similarity(x: np.ndarray | list | int | float, 
                            y: np.ndarray | list | int | float | None = None, 
                            axis: int = 0) -> float | np.ndarray:
    """
    Compute inner product similarity with automatic memory management.
    
    Inner product similarity = x · y = Σ(x_i * y_i)
    
    This implementation:
    - Computes the dot product between vectors
    - Does not normalize by vector magnitudes (unlike cosine similarity)
    - Automatically chooses between fast broadcasting and memory-efficient chunking
    - Handles all input combinations: scalar, vector, matrix
    - Returns symmetric similarity matrices for pairwise computations
    
    The inner product similarity is useful when both the angle between vectors
    and their magnitudes matter. Larger vectors will have larger similarities.
    
    **Categorization:**  
    - By definition, this is a **numeric similarity metric** because it is
      magnitude-dependent and unnormalized.
    - It is included under the **angular metrics section** for
      organizational reasons.
    
    **See also:**  
    - `cosine_similarity` for the angular (normalized) version.
    
    Args:
        x: First input (array-like)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Similarity as float or array (values in (-∞, +∞))
    """
    similarity_calculator = InnerProductSimilarity()
    return similarity_calculator.compute(x, y, axis)
