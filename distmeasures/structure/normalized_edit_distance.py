# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Normalized Edit Distance implementations.

Provides two normalization strategies for edit distance:
1. Sum normalization: d(x, y) / (len(x) + len(y))
2. Max normalization: d(x, y) / max(len(x), len(y))

Both produce values in the range [0, 1] under unit operation costs:
- 0 = identical sequences
- 1 = maximally different (no shared structure)

Properties:
- Non-negative: d_norm(x, y) >= 0
- Identity: d_norm(x, x) = 0
- Bounded: 0 <= d_norm(x, y) <= 1 (for unit costs)
- Symmetric under equal insert/delete costs
"""

from typing import Any
from collections.abc import Sequence
import numpy as np
from ..base import BaseDistance
from .edit_distance import EditDistance
from ..utils.structure_utils import (
    validate_sequence_pair,
    check_empty_sequences,
    pairwise_structure_distances,
)


class NormalizedEditDistanceSum(BaseDistance):
    """
    Normalized edit distance using sum of lengths.
    
    Formula: d(x, y) / (len(x) + len(y))
    
    This normalization is preferred when you want to account for the total
    "size" of both sequences. It tends to produce smaller normalized values
    for comparisons where one sequence is much longer than the other.
    
    Properties:
    - Range: [0, 1] for unit operation costs
    - 0 when sequences are identical
    - 1 when sequences have no overlap (one is the complete transformation of the other)
    
    Examples:
        >>> from distmeasures.structure import NormalizedEditDistanceSum
        >>> ned = NormalizedEditDistanceSum()
        >>> ned.compute("kitten", "sitting")  # edit_dist=3, sum=13
        0.23076923076923078
        >>> ned.compute("abc", "abc")  # Identical
        0.0
        >>> ned.compute("a", "b")  # 1 sub / (1+1) = 0.5
        0.5
    """
    
    def __init__(self):
        """Initialize with internal EditDistance calculator."""
        self._edit_distance = EditDistance()
    
    @property
    def name(self) -> str:
        return "normalized_edit_sum"
    
    def compute(
        self, 
        x: str | Sequence[Any] | list[Sequence[Any]], 
        y: str | Sequence[Any] | None = None,
        axis: int = 0,
        insert_cost: float = 1.0,
        delete_cost: float = 1.0,
        substitute_cost: float = 1.0
    ) -> float | np.ndarray:
        """
        Compute normalized edit distance (sum variant) between sequences.
        
        Args:
            x: First sequence (str or list), or list of sequences for pairwise mode
            y: Second sequence, or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)
            insert_cost: Cost of inserting an element (default: 1.0)
            delete_cost: Cost of deleting an element (default: 1.0)
            substitute_cost: Cost of substituting one element for another (default: 1.0)
        
        Returns:
            - float: Normalized edit distance in [0, 1] (point-to-point mode)
            - np.ndarray: Pairwise normalized distance matrix (when y is None)
        
        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If pairwise mode is called with empty collection
        
        Notes:
            When both sequences are empty, returns 0.0 (identical sequences).
            The normalized distance may exceed 1.0 if non-unit costs are used.
        
        Examples:
            >>> ned = NormalizedEditDistanceSum()
            >>> ned.compute("hello", "hallo")  # 1 / (5+5) = 0.1
            0.1
            >>> ned.compute("abc", "")  # 3 / (3+0) = 1.0
            1.0
        """
        if y is None:
            return self._compute_pairwise(
                x, insert_cost, delete_cost, substitute_cost
            )
        return self._compute_point_to_point(
            x, y, insert_cost, delete_cost, substitute_cost
        )
    
    def _compute_point_to_point(
        self,
        x: str | Sequence[Any],
        y: str | Sequence[Any],
        insert_cost: float,
        delete_cost: float,
        substitute_cost: float
    ) -> float:
        """Compute normalized edit distance (sum) between two sequences."""
        # Validate inputs (consistent with EditDistance)
        validate_sequence_pair(x, y)
        
        # Handle empty edge cases
        is_edge_case, edge_distance = check_empty_sequences(
            x, y, insert_cost=insert_cost, delete_cost=delete_cost
        )
        if is_edge_case:
            total_length = len(x) + len(y)
            if total_length == 0:
                return 0.0
            return edge_distance / total_length
        
        # Compute raw edit distance via the public API
        edit_dist = self._edit_distance.compute(
            x, y, insert_cost=insert_cost,
            delete_cost=delete_cost, substitute_cost=substitute_cost
        )
        
        # Normalize by sum of lengths
        total_length = len(x) + len(y)
        return float(edit_dist) / total_length
    
    def _compute_pairwise(
        self,
        # Same union compute() accepts: this method is handed the caller's
        # input unchanged and validate_sequences_for_pairwise is what turns
        # it into a list of sequences, rejecting anything else.
        sequences: str | Sequence[Any] | list[Sequence[Any]],
        insert_cost: float,
        delete_cost: float,
        substitute_cost: float
    ) -> np.ndarray:
        """Compute pairwise normalized edit distances (sum)."""
        return pairwise_structure_distances(
            sequences,
            self._compute_point_to_point,
            insert_cost,
            delete_cost,
            substitute_cost
        )


class NormalizedEditDistanceMax(BaseDistance):
    """
    Normalized edit distance using maximum of lengths.
    
    Formula: d(x, y) / max(len(x), len(y))
    
    This normalization is preferred when you want to normalize relative to
    the longer sequence. It tends to produce larger normalized values for
    comparisons where one sequence is much shorter than the other.
    
    Properties:
    - Range: [0, 1] for unit operation costs
    - 0 when sequences are identical
    - 1 when sequences are completely different
    
    Note: This variant is sometimes called "normalized Levenshtein distance"
    in the literature. It's useful for applications like fuzzy matching where
    you want the distance to reflect the proportion of the longer string that
    needs to change.
    
    Examples:
        >>> from distmeasures.structure import NormalizedEditDistanceMax
        >>> ned = NormalizedEditDistanceMax()
        >>> ned.compute("kitten", "sitting")  # edit_dist=3, max=7
        0.42857142857142855
        >>> ned.compute("abc", "abc")  # Identical
        0.0
        >>> ned.compute("a", "b")  # 1 sub / max(1,1) = 1.0
        1.0
    """
    
    def __init__(self):
        """Initialize with internal EditDistance calculator."""
        self._edit_distance = EditDistance()
    
    @property
    def name(self) -> str:
        return "normalized_edit_max"
    
    def compute(
        self, 
        x: str | Sequence[Any] | list[Sequence[Any]], 
        y: str | Sequence[Any] | None = None,
        axis: int = 0,
        insert_cost: float = 1.0,
        delete_cost: float = 1.0,
        substitute_cost: float = 1.0
    ) -> float | np.ndarray:
        """
        Compute normalized edit distance (max variant) between sequences.
        
        Args:
            x: First sequence (str or list), or list of sequences for pairwise mode
            y: Second sequence, or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)
            insert_cost: Cost of inserting an element (default: 1.0)
            delete_cost: Cost of deleting an element (default: 1.0)
            substitute_cost: Cost of substituting one element for another (default: 1.0)
        
        Returns:
            - float: Normalized edit distance in [0, 1] (point-to-point mode)
            - np.ndarray: Pairwise normalized distance matrix (when y is None)
        
        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If pairwise mode is called with empty collection
        
        Notes:
            When both sequences are empty, returns 0.0 (identical sequences).
            The normalized distance may exceed 1.0 if non-unit costs are used.
        
        Examples:
            >>> ned = NormalizedEditDistanceMax()
            >>> ned.compute("hello", "hallo")  # 1 / max(5,5) = 0.2
            0.2
            >>> ned.compute("abc", "")  # 3 / max(3,0) = 1.0
            1.0
        """
        if y is None:
            return self._compute_pairwise(
                x, insert_cost, delete_cost, substitute_cost
            )
        return self._compute_point_to_point(
            x, y, insert_cost, delete_cost, substitute_cost
        )
    
    def _compute_point_to_point(
        self,
        x: str | Sequence[Any],
        y: str | Sequence[Any],
        insert_cost: float,
        delete_cost: float,
        substitute_cost: float
    ) -> float:
        """Compute normalized edit distance (max) between two sequences."""
        # Validate inputs (consistent with EditDistance)
        validate_sequence_pair(x, y)
        
        # Handle empty edge cases
        is_edge_case, edge_distance = check_empty_sequences(
            x, y, insert_cost=insert_cost, delete_cost=delete_cost
        )
        if is_edge_case:
            max_length = max(len(x), len(y))
            if max_length == 0:
                return 0.0
            return edge_distance / max_length
        
        # Compute raw edit distance via the public API
        edit_dist = self._edit_distance.compute(
            x, y, insert_cost=insert_cost,
            delete_cost=delete_cost, substitute_cost=substitute_cost
        )
        
        # Normalize by max of lengths
        max_length = max(len(x), len(y))
        return float(edit_dist) / max_length
    
    def _compute_pairwise(
        self,
        # Same union compute() accepts: this method is handed the caller's
        # input unchanged and validate_sequences_for_pairwise is what turns
        # it into a list of sequences, rejecting anything else.
        sequences: str | Sequence[Any] | list[Sequence[Any]],
        insert_cost: float,
        delete_cost: float,
        substitute_cost: float
    ) -> np.ndarray:
        """Compute pairwise normalized edit distances (max)."""
        return pairwise_structure_distances(
            sequences,
            self._compute_point_to_point,
            insert_cost,
            delete_cost,
            substitute_cost
        )


# Convenience functions

def normalized_edit_distance_sum(
    x: str | Sequence[Any] | list[Sequence[Any]], 
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0
) -> float | np.ndarray:
    """
    Compute normalized edit distance using sum of lengths.
    
    The edit distance is normalized by dividing by the sum of sequence lengths:
    d_norm(x, y) = d(x, y) / (len(x) + len(y))
    
    This produces values in [0, 1] for unit operation costs, where:
    - 0 means identical sequences
    - 1 means maximally different (complete transformation)
    
    Args:
        x: First sequence (str or list), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)
        insert_cost: Cost of inserting an element (default: 1.0)
        delete_cost: Cost of deleting an element (default: 1.0)
        substitute_cost: Cost of substituting (default: 1.0)
    
    Returns:
        - float: Normalized edit distance when comparing two sequences
        - np.ndarray: Pairwise normalized distance matrix when y is None
    
    Examples:
        >>> from distmeasures.structure import normalized_edit_distance_sum
        
        >>> # Basic comparison
        >>> normalized_edit_distance_sum("kitten", "sitting")
        0.23076923076923078
        
        >>> # Identical strings
        >>> normalized_edit_distance_sum("hello", "hello")
        0.0
        
        >>> # Complete transformation
        >>> normalized_edit_distance_sum("abc", "xyz")  # 3 subs / 6
        0.5
    
    See Also:
        - edit_distance: Raw (non-normalized) edit distance
        - normalized_edit_distance_max: Alternative normalization using max length
    """
    calculator = NormalizedEditDistanceSum()
    return calculator.compute(x, y, axis, insert_cost, delete_cost, substitute_cost)


def normalized_edit_distance_max(
    x: str | Sequence[Any] | list[Sequence[Any]], 
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0
) -> float | np.ndarray:
    """
    Compute normalized edit distance using max of lengths.
    
    The edit distance is normalized by dividing by the max sequence length:
    d_norm(x, y) = d(x, y) / max(len(x), len(y))
    
    This produces values in [0, 1] for unit operation costs, where:
    - 0 means identical sequences
    - 1 means completely different (all characters differ)
    
    This normalization is useful when you want the distance to reflect
    what proportion of the longer string would need to change.
    
    Args:
        x: First sequence (str or list), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)
        insert_cost: Cost of inserting an element (default: 1.0)
        delete_cost: Cost of deleting an element (default: 1.0)
        substitute_cost: Cost of substituting (default: 1.0)
    
    Returns:
        - float: Normalized edit distance when comparing two sequences
        - np.ndarray: Pairwise normalized distance matrix when y is None
    
    Examples:
        >>> from distmeasures.structure import normalized_edit_distance_max
        
        >>> # Basic comparison
        >>> normalized_edit_distance_max("kitten", "sitting")
        0.42857142857142855
        
        >>> # Identical strings
        >>> normalized_edit_distance_max("hello", "hello")
        0.0
        
        >>> # Complete transformation
        >>> normalized_edit_distance_max("abc", "xyz")  # 3 subs / 3
        1.0
    
    See Also:
        - edit_distance: Raw (non-normalized) edit distance
        - normalized_edit_distance_sum: Alternative normalization using sum of lengths
    """
    calculator = NormalizedEditDistanceMax()
    return calculator.compute(x, y, axis, insert_cost, delete_cost, substitute_cost)
