# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Baroni-Urbani II similarity implementation for binary data"""
import numpy as np

from ._contingency_base import BinaryContingencyBase


class BaroniUrbaniIISimilarity(BinaryContingencyBase):
    """Memory-efficient Baroni-Urbani II similarity metric implementation for binary data

    Formula: S = (sqrt(a*d) + a - (b + c)) / (sqrt(a*d) + a + (b + c))
    """

    @property
    def name(self) -> str:
        return "baroni_urbani_ii"

    def _compute_safe(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        Compute Baroni-Urbani II coefficient safely handling edge cases.
        
        Baroni-Urbani II = (sqrt(a * d) + a - (b + c)) / (sqrt(a * d) + a + (b + c))
        
        Edge case handling:
        1. Normal case: If denominator > 0: BU_II = (sqrt(a * d) + a - (b + c)) / (sqrt(a * d) + a + (b + c))
        2. Both vectors are all zeros (a = b = c = 0, d > 0): BU_II = 1 (identical vectors)
        3. Both vectors are all ones (d = b = c = 0, a > 0): BU_II = 1 (identical vectors)
        4. One vector is all zeros, other has some ones (b = 0 or c = 0, but not both):
           - If a = 0 and (b > 0 or c > 0): Uses normal formula
        5. Empty vectors (a = b = c = d = 0): BU_II = NaN (undefined for empty vectors)
        6. No intersection and no negative matches (a = d = 0): BU_II = -1 (maximum dissimilarity)
        7. Special case: When numerator and denominator are both zero: BU_II = 0
        
        Args:
            a, b, c, d: Contingency table values
            
        Returns:
            Baroni-Urbani II coefficient(s) with proper handling of edge cases
        """
        # Ensure all inputs are float arrays to prevent overflow
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)

        # Initialize result array
        result = np.zeros_like(a, dtype=np.float64)

        # Total number of attributes
        n_total = a + b + c + d
        
        # Rule 5: Empty vectors (all contingency values are 0) - should return NaN
        empty_mask = (n_total <= np.finfo(np.float64).eps)
        if np.any(empty_mask):
            result[empty_mask] = np.nan

        # Rule 2: Both vectors are all zeros (a = b = c = 0, d = n_total)
        both_zeros_mask = ((np.abs(a) <= np.finfo(np.float64).eps) & 
                          (np.abs(b) <= np.finfo(np.float64).eps) & 
                          (np.abs(c) <= np.finfo(np.float64).eps) & 
                          (d > np.finfo(np.float64).eps)) & ~empty_mask
        if np.any(both_zeros_mask):
            result[both_zeros_mask] = 1.0

        # Rule 3: Both vectors are all ones (b = c = d = 0, a = n_total)
        both_ones_mask = ((np.abs(b) <= np.finfo(np.float64).eps) & 
                         (np.abs(c) <= np.finfo(np.float64).eps) & 
                         (np.abs(d) <= np.finfo(np.float64).eps) & 
                         (a > np.finfo(np.float64).eps)) & ~empty_mask
        if np.any(both_ones_mask):
            result[both_ones_mask] = 1.0

        # Rule 6: No intersection and no negative matches (a = d = 0)
        no_agreement_mask = ((np.abs(a) <= np.finfo(np.float64).eps) & 
                            (np.abs(d) <= np.finfo(np.float64).eps)) & ~empty_mask & ~both_zeros_mask & ~both_ones_mask
        if np.any(no_agreement_mask):
            result[no_agreement_mask] = -1.0

        # Rule 1: Normal case - compute using the formula
        normal_mask = (~empty_mask & ~both_zeros_mask & ~both_ones_mask & ~no_agreement_mask)
        if np.any(normal_mask):
            a_norm = a[normal_mask]
            b_norm = b[normal_mask]
            c_norm = c[normal_mask]
            d_norm = d[normal_mask]
            
            # Compute sqrt(a * d) safely
            sqrt_ad = np.sqrt(np.maximum(a_norm * d_norm, 0.0))  # Ensure non-negative
            numerator = sqrt_ad + a_norm - (b_norm + c_norm)
            denominator = sqrt_ad + a_norm + (b_norm + c_norm)
            
            # Handle division by zero in denominator
            valid_denom = np.abs(denominator) > np.finfo(np.float64).eps
            
            # Rule 7: Special case when both numerator and denominator are near zero
            zero_num_denom = ((np.abs(numerator) <= np.finfo(np.float64).eps) & 
                             (np.abs(denominator) <= np.finfo(np.float64).eps))
            
            result[normal_mask] = np.where(zero_num_denom, 0.0,
                                         np.where(valid_denom, 
                                                numerator / denominator, 
                                                np.where(numerator > 0, 1.0, -1.0)))

        # Final safety: clamp all results to valid range [-1, 1], but preserve NaN values
        result = np.where(np.isnan(result), result, np.clip(result, -1.0, 1.0))
        
        return result

    def compute(self, x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0) -> float | np.ndarray:
        """
        Compute Baroni-Urbani II similarity for binary data.
        
        Baroni-Urbani II = (sqrt(a * d) + a - (b + c)) / (sqrt(a * d) + a + (b + c))
        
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


def baroni_urbani_ii_similarity(x: np.ndarray | list | int | float, 
                               y: np.ndarray | list | int | float | None = None, 
                               axis: int = 0) -> float | np.ndarray:
    """
    Compute Baroni-Urbani II similarity for binary data using optimized vectorized operations with automatic memory management.
    
    Baroni-Urbani II = (sqrt(a * d) + a - (b + c)) / (sqrt(a * d) + a + (b + c))
    
    Where a, b, c, d are from the 2x2 contingency table:
    - a: both x and y are 1 (1,1)
    - b: x is 1, y is 0 (1,0)  
    - c: x is 0, y is 1 (0,1)
    - d: both x and y are 0 (0,0)
    
    This implementation automatically chooses between fast broadcasting and 
    memory-efficient chunking based on the estimated memory requirements.
    
    Edge case handling:
    1. Normal case: If denominator > 0: BU_II = (sqrt(a * d) + a - (b + c)) / (sqrt(a * d) + a + (b + c))
    2. Both vectors are all zeros (a = b = c = 0, d > 0): BU_II = 1 (identical vectors)
    3. Both vectors are all ones (d = b = c = 0, a > 0): BU_II = 1 (identical vectors)  
    4. One vector is all zeros: Uses normal formula with a = 0
    5. Empty vectors (a = b = c = d = 0): BU_II = NaN (undefined for empty vectors)
    6. No intersection and no negative matches (a = d = 0): BU_II = -1 (maximum dissimilarity)
    7. Special case when numerator and denominator are both zero: BU_II = 0
    
    The Baroni-Urbani II coefficient extends Baroni-Urbani I by allowing negative values,
    providing a more nuanced measure of similarity that can distinguish between similarity
    and dissimilarity. Unlike BU I, BU II can range from -1 to 1, where:
    - Values close to 1 indicate high similarity
    - Values close to 0 indicate independence  
    - Values close to -1 indicate high dissimilarity
    
    The formula accounts for both positive matches (a) and negative matches (d) through
    the geometric mean sqrt(a * d), while explicitly penalizing disagreements (b + c).
    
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
        
        For Baroni-Urbani II similarity:
        - Identical vectors have BU_II = 1
        - Completely different vectors have BU_II = -1
        - Values range from -1 to 1 (can be negative)
        - Considers both positive and negative matches, penalizing disagreements
    """
    similarity_calculator = BaroniUrbaniIISimilarity()
    return similarity_calculator.compute(x, y, axis)
