# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Damerau–Levenshtein Distance implementation for sequence comparison.

The Damerau–Levenshtein distance between two sequences is the minimum cost of
transforming one sequence into the other using:
- Insertion of a symbol
- Deletion of a symbol
- Substitution of one symbol for another
- Transposition of two adjacent symbols

This implementation uses the Optimal String Alignment (OSA) variant, which
only allows non-overlapping transpositions and is the most commonly used
version in practice.

Properties:
- Non-negative: d(x, y) >= 0
- Identity: d(x, x) = 0
- Symmetric when insert_cost == delete_cost: d(x, y) = d(y, x)
- Triangle inequality: NOT guaranteed (OSA variant, not a true metric)

Note:
    The True Damerau–Levenshtein distance (which satisfies triangle inequality)
    requires extra bookkeeping via a last-occurrence table and is not implemented
    here. For a true metric, use EditDistance instead.
"""

from typing import Any
from collections.abc import Sequence
import numpy as np
from ..base import BaseDistance
from ..utils.structure_utils import (
    validate_sequence_pair,
    normalize_sequence,
    check_empty_sequences,
    pairwise_structure_distances,
    compute_damerau_levenshtein_optimized,
)


class DamerauLevenshteinDistance(BaseDistance):
    """
    Formula: as edit distance, plus D(i-2,j-2) + transpose when x_i = y_{j-1} and x_{i-1} = y_j
    Damerau–Levenshtein distance (OSA variant) for sequences.

    Computes the minimum number of single-element edits (insertions, deletions,
    substitutions, or adjacent transpositions) required to transform one sequence
    into another.

    This implementation:
    - Accepts strings and lists of comparable elements
    - Uses the Optimal String Alignment (OSA) variant
    - Supports custom costs for each operation type
    - Provides pairwise computation for sequence collections

    Examples:
        >>> from distmeasures.structure import DamerauLevenshteinDistance
        >>> dl = DamerauLevenshteinDistance()
        >>> dl.compute("ca", "abc")  # OSA: 3, true Damerau-Levenshtein would be 2
        3.0
        >>> dl.compute("kitten", "sitting")
        3.0
        >>> dl.compute(["ab", "bc", "ca"], None)  # Pairwise
        array([[0., 2., 2.],
               [2., 0., 2.],
               [2., 2., 0.]])
    """

    @property
    def name(self) -> str:
        return "damerau_levenshtein"

    def compute(
        self,
        x: str | Sequence[Any] | list[Sequence[Any]],
        y: str | Sequence[Any] | None = None,
        axis: int = 0,
        insert_cost: float = 1.0,
        delete_cost: float = 1.0,
        substitute_cost: float = 1.0,
        transpose_cost: float = 1.0,
    ) -> float | np.ndarray:
        """
        Compute Damerau–Levenshtein distance between sequences.

        Args:
            x: First sequence (str or list of elements), or list of sequences for pairwise mode
            y: Second sequence (str or list of elements), or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)
            insert_cost: Cost of inserting an element (default: 1.0)
            delete_cost: Cost of deleting an element (default: 1.0)
            substitute_cost: Cost of substituting one element for another (default: 1.0)
            transpose_cost: Cost of transposing two adjacent elements (default: 1.0)

        Returns:
            - float: Distance between x and y (point-to-point mode)
            - np.ndarray: Pairwise distance matrix (when y is None and x is a list of sequences)

        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If pairwise mode is called with empty collection

        Notes:
            The axis parameter is ignored for structure distances as they operate
            on whole sequences rather than array dimensions.

            Transpositions are only applied between adjacent symbols and cannot
            overlap with other transpositions (OSA constraint).

        Examples:
            >>> dl = DamerauLevenshteinDistance()
            >>> # Adjacent transposition
            >>> dl.compute("ab", "ba")
            1.0

            >>> # No transposition possible for non-adjacent
            >>> dl.compute("abc", "cba")
            2.0

            >>> # Custom transpose cost
            >>> dl.compute("ab", "ba", transpose_cost=2.0)
            2.0

            >>> # Pairwise mode
            >>> dl.compute(["ca", "abc", "bca"])
            array([[0., 2., 2.],
                   [2., 0., 2.],
                   [2., 2., 0.]])
        """
        if y is None:
            return self._compute_pairwise(
                x, insert_cost, delete_cost, substitute_cost, transpose_cost
            )

        return self._compute_point_to_point(
            x, y, insert_cost, delete_cost, substitute_cost, transpose_cost
        )

    def _compute_point_to_point(
        self,
        x: str | Sequence[Any],
        y: str | Sequence[Any],
        insert_cost: float,
        delete_cost: float,
        substitute_cost: float,
        transpose_cost: float,
    ) -> float:
        """
        Compute Damerau–Levenshtein distance between two sequences.

        Args:
            x: First sequence
            y: Second sequence
            insert_cost: Cost of insertion
            delete_cost: Cost of deletion
            substitute_cost: Cost of substitution
            transpose_cost: Cost of adjacent transposition

        Returns:
            Damerau–Levenshtein distance as float
        """
        validate_sequence_pair(x, y)

        is_edge_case, edge_distance = check_empty_sequences(
            x, y, insert_cost=insert_cost, delete_cost=delete_cost
        )
        if is_edge_case:
            return edge_distance

        x_list = normalize_sequence(x)
        y_list = normalize_sequence(y)

        return compute_damerau_levenshtein_optimized(
            x_list, y_list, insert_cost, delete_cost, substitute_cost, transpose_cost
        )

    def _compute_pairwise(
        self,
        # Same union compute() accepts: this method is handed the caller's
        # input unchanged and validate_sequences_for_pairwise is what turns
        # it into a list of sequences, rejecting anything else.
        sequences: str | Sequence[Any] | list[Sequence[Any]],
        insert_cost: float,
        delete_cost: float,
        substitute_cost: float,
        transpose_cost: float,
    ) -> np.ndarray:
        """
        Compute pairwise Damerau–Levenshtein distances between all sequences.

        Args:
            sequences: List of sequences to compare
            insert_cost: Cost of insertion
            delete_cost: Cost of deletion
            substitute_cost: Cost of substitution
            transpose_cost: Cost of adjacent transposition

        Returns:
            2D numpy array of pairwise distances (symmetric, zeros on diagonal)
        """
        # Wrap _compute_point_to_point with transpose_cost baked in
        def _distance_fn(a, b, ins, dlt, sub):
            return self._compute_point_to_point(a, b, ins, dlt, sub, transpose_cost)

        return pairwise_structure_distances(
            sequences,
            _distance_fn,
            insert_cost,
            delete_cost,
            substitute_cost,
        )


def damerau_levenshtein_distance(
    x: str | Sequence[Any] | list[Sequence[Any]],
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
    insert_cost: float = 1.0,
    delete_cost: float = 1.0,
    substitute_cost: float = 1.0,
    transpose_cost: float = 1.0,
) -> float | np.ndarray:
    """
    Compute Damerau–Levenshtein distance (OSA variant) between sequences.

    Extends the standard edit distance by also allowing transposition of two
    adjacent elements as a single operation. Uses the Optimal String Alignment
    (OSA) variant, which restricts transpositions to non-overlapping pairs.

    This implementation uses dynamic programming with O(n * m) time and
    O(n * m) space (full DP table required for transposition tracking).

    Args:
        x: First sequence (str or list of elements), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)
        insert_cost: Cost of inserting an element (default: 1.0)
        delete_cost: Cost of deleting an element (default: 1.0)
        substitute_cost: Cost of substituting one element for another (default: 1.0)
        transpose_cost: Cost of transposing two adjacent elements (default: 1.0)

    Returns:
        - float: Distance when comparing two sequences
        - np.ndarray: Pairwise distance matrix when y is None

    Examples:
        >>> from distmeasures.structure import damerau_levenshtein_distance

        >>> # Transposition brings "ca" to "ac" in one step
        >>> damerau_levenshtein_distance("ca", "ac")
        1.0

        >>> # Classic example (no transpositions involved)
        >>> damerau_levenshtein_distance("kitten", "sitting")
        5.0

        >>> # Empty strings
        >>> damerau_levenshtein_distance("", "abc")
        3.0

        >>> # Identical sequences
        >>> damerau_levenshtein_distance("hello", "hello")
        0.0

        >>> # List of tokens
        >>> damerau_levenshtein_distance(["A", "B", "C"], ["B", "A", "C"])
        1.0

        >>> # Pairwise distances
        >>> words = ["abc", "bac", "bca"]
        >>> damerau_levenshtein_distance(words)
        array([[0., 1., 2.],
               [1., 0., 1.],
               [2., 1., 0.]])

        >>> # Custom costs (make transpositions free)
        >>> damerau_levenshtein_distance("ab", "ba", transpose_cost=0.0)
        0.0

    Notes:
        - The OSA variant is NOT a true metric: it can violate the triangle inequality.
          Example: d("CA", "ABC") < d("CA", "AC") + d("AC", "ABC") may fail.
        - For a guaranteed metric, use edit_distance (which omits transpositions).
        - Elements are compared using Python's equality operator (==).
        - The distance is symmetric when insert_cost == delete_cost.

    See Also:
        - edit_distance: Levenshtein distance without transpositions (true metric)
        - jaro_similarity: Character-based similarity without transposition cost
    """
    calculator = DamerauLevenshteinDistance()
    return calculator.compute(
        x, y, axis, insert_cost, delete_cost, substitute_cost, transpose_cost
    )