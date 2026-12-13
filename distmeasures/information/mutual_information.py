# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Mutual Information similarity implementation for discrete variables."""

import numpy as np
from ..utils.information_utils import compute_mutual_information
from ._variable_base import DiscreteVariableMeasure


class MutualInformationSimilarity(DiscreteVariableMeasure):
    """
    Mutual Information (MI) similarity measure for discrete variables.
    
    Mutual Information measures the amount of information that one random variable
    contains about another. It is defined as:
    
    Formula: I(X; Y) = H(X) + H(Y) - H(X, Y)
    
    where H(X) is the Shannon entropy of X and H(X, Y) is the joint entropy.
    
    Properties:
    - **Non-negative**: I(X; Y) >= 0
    - **Symmetric**: I(X; Y) = I(Y; X)
    - **Zero for independence**: I(X; Y) = 0 ⟺ X ⊥ Y
    - **Self-information**: I(X; X) = H(X)
    
    This is a SIMILARITY measure (not a distance):
    - Higher MI → stronger statistical dependence → "more similar"
    - Lower MI → weaker dependence → "less similar"
    
    Input Format:
    Unlike distribution metrics (KL, JS) that work on probability vectors,
    this implementation works on raw discrete samples (paired observations).
    
    Example:
        >>> x = np.array([0, 0, 1, 1, 2, 2])  # First variable
        >>> y = np.array([0, 0, 1, 1, 2, 2])  # Second variable (identical)
        >>> mi = MutualInformationSimilarity()
        >>> result = mi.compute(x, y)  # Returns I(X;Y) = H(X)
    
    Note on Bias:
    Empirical MI computed from finite samples has an upward bias
    (even independent variables may show non-zero MI). For small samples,
    consider using bias correction methods or permutation testing.
    """
    
    @property
    def name(self) -> str:
        return "mutual_information"
    
    def compute(self, 
                x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                base: str = 'e',
                normalize: str | None = None,
                ) -> float | np.ndarray:
        """
        Compute Mutual Information between discrete variables.
        
        A variable is a 1-D array of samples, paired by position with the
        samples of the other variable. A 2-D array holds one variable per row
        (axis=0, the default) or per column (axis=1), and the four computation
        modes work as for every other metric.
        
        Args:
            x: One variable (1-D), or several (2-D)
            y: One variable (1-D), several (2-D), or None for pairwise mode
            axis: 0 = each row is a variable, 1 = each column is a variable
            base: Logarithm base - 'e' (nats), '2' (bits), or '10' (default: 'e')
            normalize: Normalization method:
                - None: Return raw MI (default)
                - 'arithmetic': NMI = 2*I(X;Y) / (H(X) + H(Y))
                - 'geometric': NMI = I(X;Y) / sqrt(H(X) * H(Y))
                - 'min': NMI = I(X;Y) / min(H(X), H(Y))
                - 'max': NMI = I(X;Y) / max(H(X), H(Y))
        
        Returns:
            float for two variables; (n,) array for point-to-array and
            array-to-array; (n, n) matrix for pairwise
            
        Raises:
            ValueError: If inputs are invalid or have mismatched lengths
            
        Examples:
            Point-to-point:
            >>> mi = MutualInformationSimilarity()
            >>> x = np.array([0, 1, 0, 1])
            >>> y = np.array([0, 1, 0, 1])  # Identical to x
            >>> mi.compute(x, y, base='2')  # Returns 1.0 (1 bit)
            
            Pairwise between the columns of a samples-by-variables matrix:
            >>> data = np.column_stack([x1, x2, x3])  # 3 variables
            >>> mi.compute(data, axis=1)  # Returns 3x3 MI matrix
        """
        return self._dispatch(x, y, axis, base=base, normalize=normalize)

    def _pair(self, x: np.ndarray, y: np.ndarray, base: str = 'e',
              normalize: str | None = None) -> float:
        """MI between two 1-D sample arrays."""
        return compute_mutual_information(x, y, base=base, normalize=normalize)


def mutual_information_similarity(x: np.ndarray | list | int | float, 
                                  y: np.ndarray | list | int | float | None = None, 
                                  axis: int = 0,
                                  base: str = 'e',
                                  normalize: str | None = None) -> float | np.ndarray:
    """
    Compute Mutual Information between discrete variables.
    
    Convenience function that creates a MutualInformationSimilarity instance
    and calls its compute method.
    
    Formula:
        I(X; Y) = H(X) + H(Y) - H(X, Y)
    
    where H(X) is Shannon entropy and H(X, Y) is joint entropy.
    
    Args:
        x: One variable (1-D array of discrete samples), or several (2-D)
        y: One variable, several, or None for pairwise computation
        axis: 0 = each row is a variable (default), 1 = each column is
        base: Logarithm base - 'e' (nats), '2' (bits), or '10'
        normalize: Normalization method (None, 'arithmetic', 'geometric', 'min', 'max')
        
    Returns:
        Mutual Information as float or np.ndarray
        
    Examples:
        >>> x = np.array([0, 0, 1, 1])
        >>> y = np.array([0, 1, 0, 1])  # Independent of x
        >>> mutual_information_similarity(x, y)  # ≈ 0
        
        >>> y = x.copy()  # Identical to x
        >>> mutual_information_similarity(x, y, base='2')  # = H(X) = 1 bit
    """
    calculator = MutualInformationSimilarity()
    return calculator.compute(x, y, axis, base, normalize)
