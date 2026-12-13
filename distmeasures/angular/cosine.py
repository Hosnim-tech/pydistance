# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Cosine similarity implementation for angular data"""

import numpy as np
from ..base import BaseDistance
from ..utils.angular_utils import cosine_cross, cosine_rowwise
from ..utils.sparse import SparseInputMixin
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    safe_cosine_similarity,
    compute_pairwise_cosine_broadcasting,
)


class CosineSimilarity(SparseInputMixin, BaseDistance):
    """Cosine similarity metric implementation

    Formula: S(x, y) = (x . y) / (||x|| * ||y||)
    """

    @property
    def name(self) -> str:
        return "cosine"

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute cosine similarity between vectors.
        
        Cosine similarity = (x · y) / (||x|| * ||y||)
        
        A zero vector has no direction, so its cosine with any vector is
        undefined and the result is NaN, as in scipy.

        Args:
            x: First input (array-like)
            y: Second input (array-like, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (values in [-1, 1])
        """
        return self._dispatch(x, y, axis)

    def _compute_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Cosine similarity between every row of x and every row of y: one matrix product."""
        return cosine_cross(x, y)

    def _sparse_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return cosine_cross(x, y)

    def _sparse_rowwise(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return cosine_rowwise(x, y)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        # safe_cosine_similarity mirrors the shape it is given; two vectors
        # give one number, so converting here makes the signature true.
        return float(safe_cosine_similarity(x, y))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between a vector and an array of vectors."""
        validate_point_to_array_dimensions(point, array)
        return np.asarray(safe_cosine_similarity(point, array))

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between two arrays of vectors."""
        validate_array_shapes(x, y)
        # safe_cosine_similarity already handles both the single-vector and
        # stacked cases, so no branch on ndim is needed here.
        return np.asarray(safe_cosine_similarity(x, y))

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise cosine similarities.

        One product of the row-normalised data. Its only n x n allocation is
        the result, so unlike metrics that need every difference vector it has
        no memory reason to work row by row, and is the path at every size.
        
        Args:
            x: Input data
            axis: Computation axis
            
        Returns:
            Pairwise similarity matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            x = x[np.newaxis, :]
        return compute_pairwise_cosine_broadcasting(x)


def cosine_similarity(x: np.ndarray | list | int | float, 
                     y: np.ndarray | list | int | float | None = None, 
                     axis: int = 0) -> float | np.ndarray:
    """
    Compute cosine similarity between vectors.
    
    Cosine similarity = (x · y) / (||x|| * ||y||)
    
    This implementation:
    - Returns NaN for zero vectors, whose cosine is undefined
    - Clips results to [-1, 1] for numerical stability
    - Handles all input combinations: scalar, vector, matrix
    
    Args:
        x: First input (array-like)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Similarity as float or array (values in [-1, 1])
    """
    similarity_calculator = CosineSimilarity()
    return similarity_calculator.compute(x, y, axis)