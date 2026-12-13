# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Ochiai II similarity implementation for binary data"""

import numpy as np

from ._contingency_base import BinaryContingencyBase


class OchiaiIISimilarity(BinaryContingencyBase):
    """Memory-efficient Ochiai II similarity metric implementation for binary data

    Formula: S = a*d / sqrt((a + b)(a + c)(d + b)(d + c))
    """

    @property
    def name(self) -> str:
        return "ochiai_ii"

    def _compute_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute Ochiai II coefficient safely handling edge cases.
        
        Ochiai II = ad / sqrt((a+b)(a+c)(d+b)(d+c))
        
        Edge case handling:
        1. Normal case - If all denominators > 0: Ochiai II = ad / sqrt((a+b)(a+c)(d+b)(d+c))
        2. Any denominator term is 0:
           * If a+b = 0 (x is all zeros): Check if d+c > 0, if yes then Ochiai II = 0
           * If a+c = 0 (y is all zeros): Check if d+b > 0, if yes then Ochiai II = 0  
           * If d+b = 0 (x is all ones): Check if a+c > 0, if yes then Ochiai II = 0
           * If d+c = 0 (y is all ones): Check if a+b > 0, if yes then Ochiai II = 0
        3. Special case - Both vectors identical (either all zeros or all ones): Ochiai II = 1
        4. Degenerate cases where multiple denominators are 0: Ochiai II = 0
        
        Args:
            a, b, c, d: Contingency table values
            
        Returns:
            Ochiai II coefficient(s) with proper handling of edge cases
        """
        # Ensure all inputs are float arrays to prevent overflow
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)

        # Compute denominators
        sum_x_ones = a + b    # Number of 1s in vector x
        sum_y_ones = a + c    # Number of 1s in vector y
        sum_x_zeros = d + c   # Number of 0s in vector x (equivalently: total - (a+b))
        sum_y_zeros = d + b   # Number of 0s in vector y (equivalently: total - (a+c))

        # Initialize result array
        result = np.zeros_like(a, dtype=np.float64)

        # Check for identical vectors (special cases)
        eps = np.finfo(np.float64).eps
        
        # Both vectors are all zeros: a=0, b=0, c=0, d>0
        # In this case: sum_x_ones=0, sum_y_ones=0, sum_x_zeros=d, sum_y_zeros=d
        both_all_zeros = ((np.abs(sum_x_ones) <= eps) & 
                         (np.abs(sum_y_ones) <= eps) & 
                         (sum_x_zeros > eps) & 
                         (sum_y_zeros > eps))
        if np.any(both_all_zeros):
            result[both_all_zeros] = 1.0

        # Both vectors are all ones: a>0, b=0, c=0, d=0  
        # In this case: sum_x_ones=a, sum_y_ones=a, sum_x_zeros=0, sum_y_zeros=0
        both_all_ones = ((sum_x_ones > eps) & 
                        (sum_y_ones > eps) &
                        (np.abs(sum_x_zeros) <= eps) & 
                        (np.abs(sum_y_zeros) <= eps) &
                        (np.abs(b) <= eps) & 
                        (np.abs(c) <= eps))
        if np.any(both_all_ones):
            result[both_all_ones] = 1.0

        # Check for zero denominators (excluding the identical vector cases)
        zero_denom_mask = ((np.abs(sum_x_ones) <= eps) | 
                          (np.abs(sum_y_ones) <= eps) | 
                          (np.abs(sum_x_zeros) <= eps) | 
                          (np.abs(sum_y_zeros) <= eps))
        
        # For zero denominator cases (excluding identical vectors), result is 0
        zero_result_mask = zero_denom_mask & ~both_all_zeros & ~both_all_ones
        if np.any(zero_result_mask):
            result[zero_result_mask] = 0.0

        # Normal case: all denominators > 0
        normal_mask = ((sum_x_ones > eps) & 
                      (sum_y_ones > eps) & 
                      (sum_x_zeros > eps) & 
                      (sum_y_zeros > eps))
        
        if np.any(normal_mask):
            # Compute numerator: ad
            numerator = a[normal_mask] * d[normal_mask]
            
            # Compute denominator: sqrt((a+b)(a+c)(d+b)(d+c))
            denominator = np.sqrt(sum_x_ones[normal_mask] * 
                                sum_y_ones[normal_mask] * 
                                sum_y_zeros[normal_mask] * 
                                sum_x_zeros[normal_mask])
            
            result[normal_mask] = numerator / denominator

        # Final safety: clamp all results to valid range [0, 1]
        result = np.clip(result, 0.0, 1.0)
        
        return result

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Ochiai II similarity for binary data.
        
        Ochiai II = ad / sqrt((a+b)(a+c)(d+b)(d+c))
        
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

def ochiai_ii_similarity(x: np.ndarray | list | int | float, 
                        y: np.ndarray | list | int | float | None = None, 
                        axis: int = 0) -> float | np.ndarray:
    """
    Compute Ochiai II similarity for binary data using optimized vectorized operations with automatic memory management.
    
    Ochiai II = ad / sqrt((a+b)(a+c)(d+b)(d+c))
    
    Where a, b, c, d are from the 2x2 contingency table:
    - a: both x and y are 1 (1,1)
    - b: x is 1, y is 0 (1,0)  
    - c: x is 0, y is 1 (0,1)
    - d: both x and y are 0 (0,0)
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Edge case handling:
    1. Normal case - If all denominators > 0: Ochiai II = ad / sqrt((a+b)(a+c)(d+b)(d+c))
    2. Any denominator term is 0:
       * If a+b = 0 (x is all zeros): Ochiai II = 0 (unless both vectors identical)
       * If a+c = 0 (y is all zeros): Ochiai II = 0 (unless both vectors identical)
       * If d+b = 0 (x is all ones): Ochiai II = 0 (unless both vectors identical)  
       * If d+c = 0 (y is all ones): Ochiai II = 0 (unless both vectors identical)
    3. Special cases - Identical vectors: Ochiai II = 1 (both all zeros or both all ones)
    4. Multiple zero denominators: Ochiai II = 0
    
    The Ochiai II coefficient considers both positive and negative co-occurrences (a and d terms)
    in the numerator, making it sensitive to both matches of 1s and matches of 0s. It's 
    particularly useful when both positive and negative associations are meaningful.
    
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
        
        For Ochiai II similarity:
        - Identical vectors have Ochiai II = 1 (regardless of being all 0s or all 1s)
        - Ochiai II = 0 when vectors have different marginal distributions
        - Values range from 0 to 1 (always non-negative)
        - Unlike Ochiai I, this considers both positive (a) and negative (d) matches
    """
    similarity_calculator = OchiaiIISimilarity()
    return similarity_calculator.compute(x, y, axis)
