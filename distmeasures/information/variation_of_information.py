# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Variation of Information (VI) distance implementation for discrete variables."""

import numpy as np
from ..utils.information_utils import compute_variation_of_information
from ._variable_base import DiscreteVariableMeasure


class VariationOfInformationDistance(DiscreteVariableMeasure):
    """
    Variation of Information (VI) distance for discrete variables.
    
    VI measures the information not shared between two random variables:
    
    Formula: VI(X, Y) = H(X|Y) + H(Y|X) = H(X,Y) - I(X;Y)
    
    This is a TRUE METRIC (unlike mutual information):
    
    Properties:
    - **Symmetric**: VI(X,Y) = VI(Y,X)
    - **Non-negative**: VI(X,Y) >= 0
    - **Identity of indiscernibles**: VI(X,Y) = 0 ⟺ each of X and Y
      determines the other, i.e. they are equal up to a renaming of values
      (VI is a metric on partitions, not on the raw labels)
    - **Triangle inequality**: VI(X,Z) <= VI(X,Y) + VI(Y,Z)
    
    Bounds:
    - 0 <= VI(X,Y) <= H(X) + H(Y)
    - Normalized VI is bounded [0, 1]
    
    Interpretation:
    - Small VI → X and Y share most information → similar
    - Large VI → X and Y share little information → different
    
    Edge Cases:
    - Identical variables: VI = 0
    - Independent variables: VI = H(X) + H(Y) (maximum distance)
    - Deterministic function Y = f(X): VI = H(X) - H(Y)
    
    Example:
        >>> x = np.array([0, 0, 1, 1, 2, 2])
        >>> y = np.array([0, 0, 1, 1, 2, 2])  # identical
        >>> vi = VariationOfInformationDistance()
        >>> result = vi.compute(x, y)  # Returns 0.0
    """
    
    @property
    def name(self) -> str:
        return "variation_of_information"
    
    def compute(self, 
                x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                base: str = 'e',
                normalize: bool = False,
                ) -> float | np.ndarray:
        """
        Compute Variation of Information distance between discrete variables.
        
        Args:
            x: One variable (1-D array of discrete samples), or several (2-D)
            y: One variable (1-D), several (2-D), or None for pairwise mode
            axis: 0 = each row is a variable (default), 1 = each column is.
                  A data matrix with samples in rows and variables in columns
                  is therefore compared with axis=1.
            base: Logarithm base - 'e' (nats), '2' (bits), or '10' (default: 'e')
            normalize: If True, divide by H(X) + H(Y), which bounds the result
                       in [0, 1]. A bool, not one of the scheme names mutual
                       information takes: VI has only one normaliser that stays
                       inside those bounds. Dividing instead by the arithmetic
                       or geometric mean of the marginals, or by their min or
                       max, overshoots 1 - measured at up to 2.0, 2.4 and 5.5
                       respectively - so those are not offered rather than
                       offered and clipped.
        
        Returns:
            float for two variables; (n,) array for point-to-array and
            array-to-array; (n, n) matrix for pairwise
            
        Raises:
            ValueError: If inputs are invalid or have mismatched lengths
            
        Examples:
            Point-to-point:
            >>> vi = VariationOfInformationDistance()
            >>> x = np.array([0, 1, 0, 1])
            >>> y = np.array([0, 1, 0, 1])  # Identical to x
            >>> vi.compute(x, y)  # Returns 0.0
            
            >>> y = np.array([1, 0, 1, 0])  # x with its values renamed
            >>> vi.compute(x, y)  # Also 0.0: each determines the other
            
            >>> y = np.array([0, 0, 1, 1])  # Independent of x
            >>> vi.compute(x, y, base='2')  # Returns 2.0 bits
            
            Pairwise between the columns of a samples-by-variables matrix:
            >>> data = np.column_stack([x1, x2, x3])  # 3 variables
            >>> vi.compute(data, axis=1)  # Returns 3x3 distance matrix
        """
        # A string here is almost always the caller reaching for mutual
        # information's normalize='arithmetic' and friends. Left alone, any
        # non-empty string is truthy and quietly means True, so the wrong call
        # returns a plausible number instead of an error.
        if not isinstance(normalize, bool):
            raise TypeError(
                f"normalize must be True or False, got {normalize!r}. "
                "Variation of information takes a bool: it has one normaliser, "
                "VI / (H(X) + H(Y)). The named schemes - 'arithmetic', "
                "'geometric', 'min', 'max' - belong to mutual_information."
            )

        return self._dispatch(x, y, axis, base=base, normalize=normalize)

    def _pair(self, x: np.ndarray, y: np.ndarray, base: str = 'e',
              normalize: bool = False) -> float:
        """VI between two 1-D sample arrays."""
        return compute_variation_of_information(x, y, base=base, normalize=normalize)


def variation_of_information_distance(x: np.ndarray | list | int | float, 
                                      y: np.ndarray | list | int | float | None = None, 
                                      axis: int = 0,
                                      base: str = 'e',
                                      normalize: bool = False) -> float | np.ndarray:
    """
    Compute Variation of Information (VI) distance between discrete variables.
    
    Convenience function that creates a VariationOfInformationDistance instance
    and calls its compute method.
    
    Formula:
        VI(X, Y) = H(X|Y) + H(Y|X) = H(X,Y) - I(X;Y)
    
    VI is a TRUE METRIC that measures the information not shared between X and Y.
    
    Properties:
    - Symmetric: VI(X,Y) = VI(Y,X)
    - Triangle inequality holds
    - VI = 0 ⟺ X and Y are equal up to a renaming of values
    
    Args:
        x: One variable (1-D array of discrete samples), or several (2-D)
        y: One variable, several, or None for pairwise computation
        axis: 0 = each row is a variable (default), 1 = each column is
        base: Logarithm base - 'e' (nats), '2' (bits), or '10'
        normalize: If True, return normalized VI bounded [0, 1]
        
    Returns:
        Variation of Information as float or np.ndarray
        
    Examples:
        >>> x = np.array([0, 0, 1, 1])
        >>> y = np.array([0, 0, 1, 1])  # Identical
        >>> variation_of_information_distance(x, y)  # Returns 0.0
        
        >>> y = np.array([0, 1, 0, 1])  # Different
        >>> variation_of_information_distance(x, y, base='2')  # Returns positive VI
    """
    calculator = VariationOfInformationDistance()
    return calculator.compute(x, y, axis, base, normalize)
