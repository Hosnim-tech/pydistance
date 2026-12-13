# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Yule's W similarity implementation for binary data"""

import numpy as np

from ._yule_base import YuleCoefficientBase


class YuleWSimilarity(YuleCoefficientBase):
    """Memory-efficient Yule's W similarity metric implementation for binary data

    Formula: Yule's W = (sqrt(ad) - sqrt(bc)) / (sqrt(ad) + sqrt(bc))

    Identical non-constant vectors give +1 and exact opposites -1. Where a
    vector is constant (all 0s or all 1s) the formula is 0/0 and the result is
    NaN: a constant variable has no association with anything.

    Same interpretation as Yule's Q but with tempered extremes due to the
    square roots in numerator and denominator.
    """

    display_name = "Yule's W"

    @property
    def name(self) -> str:
        return "yule_w"

    @staticmethod
    def _association_terms(ad: np.ndarray, bc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Yule's W takes square roots, which tempers the extremes relative to Q."""
        # Negative products cannot occur for real counts, but clamping keeps
        # the square root defined if a caller passes derived values.
        return np.sqrt(np.maximum(ad, 0.0)), np.sqrt(np.maximum(bc, 0.0))

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Yule's W similarity for binary data.
        
        Yule's W = (sqrt(ad) - sqrt(bc)) / (sqrt(ad) + sqrt(bc))
        
        Where a, b, c, d are from the 2x2 contingency table:
        - a: both vectors have 1
        - b: x has 1, y has 0
        - c: x has 0, y has 1
        - d: both vectors have 0

        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array (range: [-1, 1])
        """
        return self._dispatch(x, y, axis)


def yule_w_similarity(x: np.ndarray | list | int | float, 
                     y: np.ndarray | list | int | float | None = None, 
                     axis: int = 0) -> float | np.ndarray:
    """
    Compute Yule's W similarity for binary data using optimized vectorized operations with automatic memory management.
    
    Yule's W = (sqrt(ad) - sqrt(bc)) / (sqrt(ad) + sqrt(bc))
    
    Where a, b, c, d are from the 2x2 contingency table:
    - a: both x and y are 1 (1,1)
    - b: x is 1, y is 0 (1,0)  
    - c: x is 0, y is 1 (0,1)
    - d: both x and y are 0 (0,0)
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    A vector that is constant (all 0s or all 1s) makes the formula 0/0, and
    the result is NaN: a constant variable has no association with anything.
    Identical non-constant vectors give W = +1 and exact opposites W = -1.

    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Similarity as float or array (range: [-1, 1])
        
    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).
        Empty inputs return NaN.
        
        For Yule's W similarity:
        - Identical vectors have W = 1 if non-constant; a constant vector gives NaN
        - W = +1: Perfect positive association
        - W = 0: No association
        - W = -1: Perfect negative association
        - Same conceptual interpretation as Yule's Q but with tempered extremes
          due to square roots in numerator/denominator
    """
    similarity_calculator = YuleWSimilarity()
    return similarity_calculator.compute(x, y, axis)
