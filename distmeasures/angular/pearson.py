# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Pearson correlation coefficient implementation for statistical similarity measurement"""

import numpy as np
from ..base import BaseDistance
from ..utils import (
    validate_point_to_array_dimensions,
    validate_array_shapes,
    prepare_pairwise_computation,
    pearson_paired,
    pearson_pairwise_matrix,
)


class PearsonSimilarity(BaseDistance):
    """Pearson correlation coefficient similarity metric implementation
    
    Pearson correlation coefficient measures linear correlation between two variables.
    It is computed as the covariance of the variables divided by the product of 
    their standard deviations.
    
    Formula: r = Σ((x_i - x̄)(y_i - ȳ)) / sqrt(Σ(x_i - x̄)² * Σ(y_i - ȳ)²)
    
    Properties:
    - Range: [-1, 1]
    - Symmetric: correlation(x, y) = correlation(y, x)
    - +1 indicates perfect positive linear relationship
    - -1 indicates perfect negative linear relationship
    - 0 indicates no linear relationship
    - Invariant to linear transformations (scaling and translation)
    
    Undefined cases return NaN, as scipy.stats.pearsonr does:
    - Constant vectors (zero variance)
    - Single-element vectors
    - Vectors holding NaN or infinity
    Numerical precision issues are handled by clipping results to [-1, 1].
    """

    @property
    def name(self) -> str:
        return "pearson"

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Pearson correlation coefficient between vectors.
        
        Pearson correlation = covariance(x, y) / (std(x) * std(y))
        
        The correlation of a constant vector is undefined (its standard
        deviation is zero), and the result is NaN.

        Args:
            x: First input (array-like)
            y: Second input (array-like, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Correlation as float or array (values in [-1, 1], or NaN)
        """
        return self._dispatch(x, y, axis)

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray) -> float:
        """Compute Pearson correlation between two vectors."""
        return float(pearson_paired(x, y)[0])

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray) -> np.ndarray:
        """Compute Pearson correlation between a vector and an array of vectors."""
        validate_point_to_array_dimensions(point, array)
        return pearson_paired(point, array)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute Pearson correlation between two arrays of vectors, row by row."""
        validate_array_shapes(x, y)
        return pearson_paired(x, y)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0) -> np.ndarray:
        """
        Compute pairwise Pearson correlations.

        One product of the standardised rows: the only n x n allocation is
        the result, so this is the path at every size.
        
        Args:
            x: Input data
            axis: Computation axis
            
        Returns:
            Pairwise correlation matrix
        """
        x, is_trivial = prepare_pairwise_computation(x, axis)
        if is_trivial:
            x = x[np.newaxis, :]
        return pearson_pairwise_matrix(x)


def pearson_similarity(x: np.ndarray | list | int | float, 
                      y: np.ndarray | list | int | float | None = None, 
                      axis: int = 0) -> float | np.ndarray:
    """
    Compute Pearson correlation coefficient between vectors.
    
    Pearson correlation coefficient = covariance(x, y) / (std(x) * std(y))
    
    This implementation:
    - Returns NaN for constant and single-element vectors (undefined correlation)
    - Clips results to [-1, 1] for numerical stability
    - Handles all input combinations: scalar, vector, matrix
    - Uses population standard deviation (ddof=0) for consistency
    
    The Pearson correlation measures linear relationships between variables:
    - +1: Perfect positive linear relationship
    - -1: Perfect negative linear relationship
    - 0: No linear relationship
    - Values in between indicate the strength and direction of linear correlation
    
    Key properties:
    - Invariant to linear transformations (scaling and translation)
    - Symmetric: correlation(x, y) = correlation(y, x)
    - Only captures linear relationships (may miss non-linear dependencies)
    
    Args:
        x: First input (array-like)
        y: Second input (optional, None for pairwise computation)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Correlation as float or array (values in [-1, 1])
    """
    similarity_calculator = PearsonSimilarity()
    return similarity_calculator.compute(x, y, axis)