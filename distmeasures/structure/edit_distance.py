# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Edit Distance (Levenshtein) implementation for sequence comparison.

The edit distance between two sequences is the minimum total cost of a sequence
of edit operations that transforms one sequence into the other.

Allowed operations:
- Insertion of a symbol (cost: insert_cost)
- Deletion of a symbol (cost: delete_cost)
- Substitution of one symbol for another (cost: substitute_cost if different, 0 if same)

Standard unit-cost model uses cost=1 for all operations.

Properties:
- Symmetric under unit costs: d(x, y) = d(y, x)
- Satisfies triangle inequality: d(x, z) <= d(x, y) + d(y, z)
- Non-negative: d(x, y) >= 0
- Identity: d(x, x) = 0
"""

from typing import Any
from collections.abc import Sequence
import numpy as np
from ..base import BaseDistance
from ..utils.structure_utils import (
    validate_sequence_pair,
    normalize_sequence,
    check_empty_sequences,
    compute_edit_distance_optimized,
    pairwise_structure_distances,
)


class EditDistance(BaseDistance):
    """
    Formula: D(i,j) = min(D(i-1,j) + del, D(i,j-1) + ins, D(i-1,j-1) + sub[x_i != y_j])
    Edit distance (Levenshtein) metric for sequences.
    
    Computes the minimum number of single-element edits (insertions, deletions,
    or substitutions) required to transform one sequence into another.
    
    This implementation:
    - Accepts strings and lists of comparable elements
    - Uses space-optimized dynamic programming: O(min(n, m)) space
    - Supports custom costs for each operation type
    - Provides pairwise computation for sequence collections
    
    Examples:
        >>> from distmeasures.structure import EditDistance
        >>> ed = EditDistance()
        >>> ed.compute("kitten", "sitting")
        3.0
        >>> ed.compute([1, 2, 3], [1, 3])
        1.0
        >>> ed.compute(["cat", "sat", "pat"], None)  # Pairwise
        array([[0., 1., 1.],
               [1., 0., 1.],
               [1., 1., 0.]])
    """
    
    @property
    def name(self) -> str:
        return "edit_distance"
    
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
        Compute edit distance between sequences.
        
        Args:
            x: First sequence (str or list of elements), or list of sequences for pairwise mode
            y: Second sequence (str or list of elements), or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)
            insert_cost: Cost of inserting an element (default: 1.0)
            delete_cost: Cost of deleting an element (default: 1.0)
            substitute_cost: Cost of substituting one element for another (default: 1.0)
        
        Returns:
            - float: Edit distance between x and y (point-to-point mode)
            - np.ndarray: Pairwise distance matrix (when y is None and x is a list of sequences)
        
        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If pairwise mode is called with empty collection
        
        Notes:
            The axis parameter is ignored for structure distances as they operate
            on whole sequences rather than array dimensions.
            
            When y is None and x is a list of sequences, computes pairwise distances
            between all sequences in x.
        
        Examples:
            >>> ed = EditDistance()
            >>> # Point-to-point: string comparison
            >>> ed.compute("hello", "hallo")
            1.0
            
            >>> # Point-to-point: list comparison
            >>> ed.compute([1, 2, 3], [1, 3, 3])
            1.0
            
            >>> # Custom costs (e.g., deletions are cheaper)
            >>> ed.compute("abc", "ac", delete_cost=0.5)
            0.5
            
            >>> # Pairwise mode
            >>> ed.compute(["cat", "bat", "rat"])
            array([[0., 1., 1.],
                   [1., 0., 1.],
                   [1., 1., 0.]])
        """
        # Check if pairwise mode
        if y is None:
            return self._compute_pairwise(
                x, insert_cost, delete_cost, substitute_cost
            )
        
        # Point-to-point mode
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
        """
        Compute edit distance between two sequences.
        
        Args:
            x: First sequence
            y: Second sequence
            insert_cost: Cost of insertion
            delete_cost: Cost of deletion
            substitute_cost: Cost of substitution
            
        Returns:
            Edit distance as float
        """
        # Validate inputs
        validate_sequence_pair(x, y)
        
        # Check for empty sequence edge cases (cost-aware)
        is_edge_case, edge_distance = check_empty_sequences(
            x, y, insert_cost=insert_cost, delete_cost=delete_cost
        )
        if is_edge_case:
            return edge_distance
        
        # Normalize to list format for consistent handling
        x_list = normalize_sequence(x)
        y_list = normalize_sequence(y)
        
        # Use space-optimized DP algorithm
        return compute_edit_distance_optimized(
            x_list, y_list, insert_cost, delete_cost, substitute_cost
        )
    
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
        """
        Compute pairwise edit distances between all sequences in a collection.
        
        This uses a simple symmetric loop approach rather than the complex
        memory-efficient chunking machinery used for numeric distances.
        
        Rationale: Sequences have variable lengths, making memory estimation
        unpredictable. Each pairwise comparison uses O(min(n_i, m_j)) space
        which is released after computation, so memory is not typically a
        bottleneck for reasonable sequence collections.
        
        Args:
            sequences: List of sequences to compare
            insert_cost: Cost of insertion
            delete_cost: Cost of deletion
            substitute_cost: Cost of substitution
            
        Returns:
            2D numpy array of pairwise distances (symmetric, zeros on diagonal)
        """
        return pairwise_structure_distances(
            sequences,
            self._compute_point_to_point,
            insert_cost,
            delete_cost,
            substitute_cost
        )


def edit_distance(
    x: str | Sequence[Any] | list[Sequence[Any]], 
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0
) -> float | np.ndarray:
    """
    Compute edit distance (Levenshtein distance) between sequences.
    
    The edit distance is the minimum number of single-element edits (insertions,
    deletions, or substitutions) required to transform one sequence into another.
    
    This implementation uses space-optimized dynamic programming with O(min(n, m))
    space complexity and O(n * m) time complexity.
    
    Args:
        x: First sequence (str or list of elements), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)
        insert_cost: Cost of inserting an element (default: 1.0)
        delete_cost: Cost of deleting an element (default: 1.0)
        substitute_cost: Cost of substituting one element for another (default: 1.0)
    
    Returns:
        - float: Edit distance when comparing two sequences
        - np.ndarray: Pairwise distance matrix when y is None
    
    Examples:
        >>> from distmeasures.structure import edit_distance
        
        >>> # Classic example: kitten -> sitting
        >>> edit_distance("kitten", "sitting")
        3.0
        
        >>> # Explanation:
        >>> # kitten -> sitten (substitute k with s)
        >>> # sitten -> sittin (substitute e with i)
        >>> # sittin -> sitting (insert g at end)
        
        >>> # Empty strings
        >>> edit_distance("", "abc")
        3.0
        
        >>> # Identical strings
        >>> edit_distance("hello", "hello")
        0.0
        
        >>> # List of symbols (e.g., DNA sequences)
        >>> edit_distance(["A", "C", "G", "T"], ["A", "T", "G", "C"])
        2.0
        
        >>> # Pairwise distances
        >>> words = ["cat", "bat", "cart"]
        >>> edit_distance(words)
        array([[0., 1., 1.],
               [1., 0., 2.],
               [1., 2., 0.]])
        
        >>> # Custom costs (make substitution more expensive)
        >>> edit_distance("a", "b", substitute_cost=2.0)
        2.0
    
    Notes:
        - For strings, each character is treated as a single element
        - For lists, each list item is treated as a single element
        - Elements are compared using Python's equality operator (==)
        - The distance is symmetric when insert_cost == delete_cost
        - Satisfies triangle inequality for all cost configurations
    
    See Also:
        - normalized_edit_distance_sum: Edit distance normalized by sum of lengths
        - normalized_edit_distance_max: Edit distance normalized by max length
    """
    distance_calculator = EditDistance()
    return distance_calculator.compute(
        x, y, axis, insert_cost, delete_cost, substitute_cost
    )