# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Joint Entropy distance implementation for discrete variables."""

import numpy as np
from ..utils.information_utils import compute_joint_entropy_from_samples
from ._variable_base import DiscreteVariableMeasure


class JointEntropyDistance(DiscreteVariableMeasure):
    """
    Formula: H(X, Y) = -ΣΣ p(x, y) log p(x, y)
    Joint Entropy (H(X,Y)) as a dissimilarity measure for discrete variables.
    
    H(X, Y) measures the total uncertainty in the joint system of X and Y.
    
    Formula:
    H(X, Y) = -Σ Σ p(x, y) * log(p(x, y))
    
    Usage as Distance:
    While not a mathematical metric (since H(X,X) = H(X) ≠ 0 usually), it is
    often used as a measure of dissimilarity or total information content.
    Lower H(X, Y) implies stronger dependence (overlap) given fixed marginals,
    or simply lower overall complexity.
    
    Properties:
    - **Symmetric**: H(X, Y) = H(Y, X)
    - **Non-negative**: H(X, Y) >= 0
    - **Subadditivity**: H(X, Y) <= H(X) + H(Y) (equality iff independent)
    - **Lower Bound**: H(X, Y) >= max(H(X), H(Y))
    
    Input Format:
    Takes raw discrete samples (paired observations).
    
    Example:
        >>> x = np.array([0, 0, 1, 1])
        >>> y = np.array([0, 1, 0, 1])
        >>> je = JointEntropyDistance()
        >>> result = je.compute(x, y, base='2')  # 2.0 bits (independent)
    """
    
    @property
    def name(self) -> str:
        return "joint_entropy"
    
    def compute(self, 
                x: np.ndarray | list | int | float, 
                y: np.ndarray | list | int | float | None = None, 
                axis: int = 0,
                base: str = 'e',
                ) -> float | np.ndarray:
        """
        Compute Joint Entropy H(X,Y) between discrete variables.
        
        A variable is a 1-D array of samples, paired by position with the
        samples of the other variable. A 2-D array holds one variable per row
        (axis=0, the default) or per column (axis=1), and the four computation
        modes work as for every other metric.
        
        Args:
            x: One variable (1-D), or several (2-D)
            y: One variable (1-D), several (2-D), or None for pairwise mode
            axis: 0 = each row is a variable, 1 = each column is a variable
            base: Logarithm base - 'e' (nats), '2' (bits), or '10'
            
        Returns:
            float for two variables; (n,) array for point-to-array and
            array-to-array; (n, n) matrix for pairwise
        """
        return self._dispatch(x, y, axis, base=base)

    def _pair(self, x: np.ndarray, y: np.ndarray, base: str = 'e') -> float:
        """H(X,Y) between two 1-D sample arrays."""
        return compute_joint_entropy_from_samples(x, y, base=base)


def joint_entropy_distance(x: np.ndarray | list | int | float, 
                           y: np.ndarray | list | int | float | None = None, 
                           axis: int = 0,
                           base: str = 'e') -> float | np.ndarray:
    """
    Compute Joint Entropy H(X,Y) between discrete variables.
    
    Convenience function for JointEntropyDistance.
    
    Args:
        x: First variable
        y: Second variable or None
        axis: 0 = each row is a variable (default), 1 = each column is
        base: Logarithm base ('e', '2', '10')
        
    Returns:
        Joint entropy value(s)
    """
    calculator = JointEntropyDistance()
    return calculator.compute(x, y, axis, base)
