# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Goodman and Kruskal similarity implementation for binary data"""

import numpy as np

from ._contingency_base import BinaryContingencyBase


class GoodmanKruskalSimilarity(BinaryContingencyBase):
    """Memory-efficient Goodman and Kruskal similarity metric implementation for binary data

    Formula: S = (Σ row maxima + Σ column maxima - max row margin - max column margin) / (2n - max row margin - max column margin)
    """

    @property
    def name(self) -> str:
        return "goodman_kruskal"

    def _compute_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute Goodman and Kruskal similarity safely handling edge cases.
        
        S_GK = (σ - σ') / (2n - σ')
        
        Where:
        σ = max(a, b) + max(c, d) + max(a, c) + max(b, d)
        σ' = max(a+c, b+d) + max(a+b, c+d)
        n = a + b + c + d
        
        Edge case handling:
        1. Normal case - If 2n - σ' > 0: S_GK = (σ - σ') / (2n - σ')
        2. Both vectors constant (all 1s or all 0s): 2n - σ' = 0, the formula
           is 0/0 and S_GK is NaN
        3. When σ = σ': S_GK = 0 (no improvement over baseline), which
           includes one constant vector against a varying one
        
        Args:
            a, b, c, d: Contingency table values
            
        Returns:
            Goodman and Kruskal similarity coefficient(s) with proper handling of edge cases
        """
        # Ensure all inputs are float arrays to prevent overflow
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)

        # Compute n (total number of attributes)
        n = a + b + c + d

        # Compute σ (sigma)
        sigma = (np.maximum(a, b) + np.maximum(c, d) + 
                np.maximum(a, c) + np.maximum(b, d))

        # Compute σ' (sigma prime)
        sum_rows = a + c  # marginal sum for first vector
        sum_cols = b + d  # marginal sum for complement of first vector
        sum_x = a + b     # marginal sum for second vector  
        sum_y = c + d     # marginal sum for complement of second vector
        
        sigma_prime = np.maximum(sum_rows, sum_cols) + np.maximum(sum_x, sum_y)

        # Initialize result array
        result = np.full_like(a, np.nan, dtype=np.float64)

        # Compute denominator: 2n - σ'
        denominator = 2 * n - sigma_prime

        # 2n - sigma' = 0 exactly when both vectors are constant (all 0s or
        # all 1s). The formula is 0/0 there and the result stays NaN: with no
        # variation in either vector there is no error to reduce. When only
        # one vector is constant the formula is defined, and gives 0.
        normal_mask = denominator > np.finfo(np.float64).eps
        if np.any(normal_mask):
            numerator = sigma[normal_mask] - sigma_prime[normal_mask]
            result[normal_mask] = numerator / denominator[normal_mask]

        # Clamp results to reasonable range [-1, 1] for numerical stability
        result = np.clip(result, -1.0, 1.0)
        
        return result

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Goodman and Kruskal similarity for binary data.
        
        S_GK = (σ - σ') / (2n - σ')
        
        Where:
        σ = max(a, b) + max(c, d) + max(a, c) + max(b, d)
        σ' = max(a+c, b+d) + max(a+b, c+d)
        
        And a, b, c, d are from the 2x2 contingency table:
        - a: both vectors have 1
        - b: x has 1, y has 0
        - c: x has 0, y has 1
        - d: both vectors have 0
        - n: total number of attributes

        Args:
            x: First input (array-like, binary values 0 and 1)
            y: Second input (array-like, binary values 0 and 1, or None for pairwise mode)
            axis: Axis along which to compute (0=rows, 1=columns)
        
        Returns:
            Similarity as float or array
        """
        return self._dispatch(x, y, axis)

def goodman_kruskal_similarity(x: np.ndarray | list | int | float, 
                              y: np.ndarray | list | int | float | None = None, 
                              axis: int = 0) -> float | np.ndarray:
    """
    Compute Goodman and Kruskal similarity for binary data using optimized vectorized operations with automatic memory management.
    
    S_GK = (σ - σ') / (2n - σ')
    
    Where:
    σ = max(a, b) + max(c, d) + max(a, c) + max(b, d)
    σ' = max(a+c, b+d) + max(a+b, c+d)
    
    And a, b, c, d are from the 2x2 contingency table:
    - a: both x and y are 1 (1,1)
    - b: x is 1, y is 0 (1,0)  
    - c: x is 0, y is 1 (0,1)
    - d: both x and y are 0 (0,0)
    - n = a + b + c + d: total number of attributes
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Edge case handling:
    1. Normal case - If 2n - σ' > 0: S_GK = (σ - σ') / (2n - σ')
    2. Both vectors constant (all 1s or all 0s): 2n - σ' = 0, the formula is
       0/0 and S_GK is NaN
    3. When σ = σ': S_GK = 0 (no improvement over baseline), which includes
       one constant vector against a varying one
    
    The Goodman and Kruskal similarity measures the proportional reduction in error
    when predicting one variable from another compared to the marginal prediction.
    It's particularly useful for measuring association between categorical variables
    and handles asymmetric relationships well.
    
    Args:
        x: First input (array-like, binary values 0 and 1)
        y: Second input (array-like, binary values 0 and 1, or None for pairwise)
        axis: Axis for computation (0=rows, 1=columns)
    
    Returns:
        Similarity as float or array
        
    Note:
        Scalar inputs are converted to single-element arrays for processing.
        All inputs must contain only binary values (0 and 1).
        Empty inputs return NaN.
        
        For Goodman and Kruskal similarity:
        - Values typically range from 0 to 1, but can be negative in some cases
        - Higher values indicate stronger association
        - 0 indicates no improvement over marginal prediction
        - 1 indicates perfect predictability (both perfect matches and mismatches)
        - Identical non-constant vectors have S_GK = 1; two constant vectors give NaN
        - Perfectly opposite vectors (complete mismatch) also have S_GK = 1
        - The measure is asymmetric in general, but becomes symmetric for binary data
    """
    similarity_calculator = GoodmanKruskalSimilarity()
    return similarity_calculator.compute(x, y, axis)
