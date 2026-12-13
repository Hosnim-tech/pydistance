# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Ochiai I similarity implementation for binary data"""

import numpy as np

from ._contingency_base import BinaryContingencyBase


class OchiaiISimilarity(BinaryContingencyBase):
    """Memory-efficient Ochiai I similarity metric implementation for binary data

    Formula: S = a / sqrt((a + b) * (a + c))
    """

    @property
    def name(self) -> str:
        return "ochiai_i"

    def _compute_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute Ochiai I coefficient safely handling edge cases.
        
        Ochiai = a / sqrt((a+b)(a+c))
        
        Edge case handling:
        1. Normal case - If (a+b) > 0 and (a+c) > 0: Ochiai = a / sqrt((a+b)(a+c))
        2. One vector is all zeros:
           * If a+b = 0 (x is all zeros): Ochiai = 0 (no similarity when one vector has no 1s)
           * If a+c = 0 (y is all zeros): Ochiai = 0 (no similarity when one vector has no 1s)
        3. Both vectors are all zeros (a+b = 0 and a+c = 0): Ochiai = 1 (identical vectors)
        4. No intersection (a = 0) but denominators > 0: Ochiai = 0
        
        Args:
            a, b, c, d: Contingency table values
            
        Returns:
            Ochiai I coefficient(s) with proper handling of edge cases
        """
        # Ensure all inputs are float arrays to prevent overflow
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)

        # Compute sums for denominators
        sum_x = a + b  # Number of 1s in vector x
        sum_y = a + c  # Number of 1s in vector y

        # Initialize result array
        result = np.zeros_like(a, dtype=np.float64)

        # Rule 3: Both vectors are all zeros (a+b = 0 and a+c = 0)
        # This means both vectors are identical (all zeros) -> similarity = 1
        both_zero_mask = (np.abs(sum_x) <= np.finfo(np.float64).eps) & (np.abs(sum_y) <= np.finfo(np.float64).eps)
        if np.any(both_zero_mask):
            result[both_zero_mask] = 1.0

        # Rule 2: One vector is all zeros
        # If a+b = 0 (x is all zeros) or a+c = 0 (y is all zeros) -> similarity = 0
        one_zero_mask = ((np.abs(sum_x) <= np.finfo(np.float64).eps) | (np.abs(sum_y) <= np.finfo(np.float64).eps)) & ~both_zero_mask
        if np.any(one_zero_mask):
            result[one_zero_mask] = 0.0

        # Rule 1: Normal case - both denominators > 0
        normal_mask = (sum_x > np.finfo(np.float64).eps) & (sum_y > np.finfo(np.float64).eps)
        if np.any(normal_mask):
            # Compute denominator: sqrt((a+b)(a+c))
            denominator = np.sqrt(sum_x[normal_mask] * sum_y[normal_mask])
            result[normal_mask] = a[normal_mask] / denominator

        # Final safety: clamp all results to valid range [0, 1]
        result = np.clip(result, 0.0, 1.0)
        
        return result

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Ochiai I similarity for binary data.
        
        Ochiai = a / sqrt((a+b)(a+c))
        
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
            Similarity as float or array (range: [0, 1])
        """
        return self._dispatch(x, y, axis)

def ochiai_i_similarity(x: np.ndarray | list | int | float, 
                     y: np.ndarray | list | int | float | None = None, 
                     axis: int = 0) -> float | np.ndarray:
    """
    Compute Ochiai I similarity for binary data using optimized vectorized operations with automatic memory management.
    
    Ochiai = a / sqrt((a+b)(a+c))
    
    Where a, b, c, d are from the 2x2 contingency table:
    - a: both x and y are 1 (1,1)
    - b: x is 1, y is 0 (1,0)  
    - c: x is 0, y is 1 (0,1)
    - d: both x and y are 0 (0,0)
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Edge case handling:
    1. Normal case - If (a+b) > 0 and (a+c) > 0: Ochiai = a / sqrt((a+b)(a+c))
    2. One vector is all zeros:
       * If a+b = 0 (x is all zeros): Ochiai = 0 (no similarity when one vector has no 1s)
       * If a+c = 0 (y is all zeros): Ochiai = 0 (no similarity when one vector has no 1s)
    3. Both vectors are all zeros (a+b = 0 and a+c = 0): Ochiai = 1 (identical vectors)
    4. No intersection (a = 0) but denominators > 0: Ochiai = 0
    
    The Ochiai coefficient is the geometric mean of the conditional probabilities of 
    finding a 1 in one vector given that the other has a 1. It's particularly useful
    for measuring similarity when the focus is on positive associations and you want
    to normalize by the geometric mean of the marginal frequencies.
    
    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Similarity as float or array (range: [0, 1])
        
    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).
        Empty inputs return NaN.
        
        For Ochiai I similarity:
        - Identical non-zero vectors have Ochiai = 1
        - Identical all-zero vectors have Ochiai = 1  
        - Ochiai = 0 when vectors have no common 1s or when one vector is all zeros
        - Values range from 0 to 1 (always non-negative)
    """
    similarity_calculator = OchiaiISimilarity()
    return similarity_calculator.compute(x, y, axis)
