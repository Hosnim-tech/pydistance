# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""LCS (Longest Common Subsequence) Distance implementation for sequence comparison.

The LCS distance between two sequences is derived from the length of their longest
common subsequence. The LCS itself is the longest sequence that is a subsequence
of both input sequences (elements need not be contiguous).

The derived distance is:
    d_LCS(x, y) = |x| + |y| - 2 * LCS(x, y)

This counts the minimum number of insertions and deletions (no substitutions)
needed to transform one sequence into the other.

Allowed operations (implicit):
- Insertion of a symbol
- Deletion of a symbol

Properties:
- Non-negative: d(x, y) >= 0
- Identity: d(x, x) = 0
- Symmetric: d(x, y) = d(y, x)
- Satisfies triangle inequality (true metric)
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
    compute_lcs_distance,
)


class LCSDistance(BaseDistance):
    """
    Formula: L(i,j) = L(i-1,j-1) + 1 if x_i = y_j else max(L(i-1,j), L(i,j-1))
    LCS-derived distance metric for sequences.

    Computes the minimum number of insertions and deletions required to transform
    one sequence into the other, derived from the Longest Common Subsequence length.

    Unlike EditDistance, substitutions are not available: transforming one element
    into another requires one deletion and one insertion (cost 2 by default).

    This implementation:
    - Accepts strings and lists of comparable elements
    - Uses space-optimized dynamic programming: O(min(n, m)) space
    - Provides both the LCS length (similarity) and derived distance
    - Provides pairwise computation for sequence collections

    Examples:
        >>> from distmeasures.structure import LCSDistance
        >>> lcs = LCSDistance()
        >>> lcs.compute("ABCBDAB", "BDCAB")
        4.0
        >>> lcs.compute([1, 2, 3, 4], [2, 4])
        2.0
        >>> lcs.compute(["abc", "bcd", "cde"], None)  # Pairwise
        array([[0., 2., 4.],
               [2., 0., 2.],
               [4., 2., 0.]])
    """

    @property
    def name(self) -> str:
        return "lcs"

    def compute(
        self,
        x: str | Sequence[Any] | list[Sequence[Any]],
        y: str | Sequence[Any] | None = None,
        axis: int = 0,
    ) -> float | np.ndarray:
        """
        Compute LCS-derived distance between sequences.

        Args:
            x: First sequence (str or list of elements), or list of sequences for pairwise mode
            y: Second sequence (str or list of elements), or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)

        Returns:
            - float: LCS distance between x and y (point-to-point mode)
            - np.ndarray: Pairwise distance matrix (when y is None and x is a list of sequences)

        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If pairwise mode is called with empty collection

        Notes:
            The axis parameter is ignored for structure distances as they operate
            on whole sequences rather than array dimensions.

            The LCS distance counts edit steps (each insertion or deletion costs 1).
            To retrieve the raw LCS length (similarity), use compute_lcs_length directly.

        Examples:
            >>> lcs = LCSDistance()
            >>> # Derived distance: |x| + |y| - 2 * LCS
            >>> lcs.compute("ABCD", "ACBD")
            2.0

            >>> # Identical sequences
            >>> lcs.compute("hello", "hello")
            0.0

            >>> # Completely disjoint sequences
            >>> lcs.compute("abc", "xyz")
            6.0

            >>> # Pairwise mode
            >>> lcs.compute(["cat", "cart", "art"])
            array([[0., 1., 2.],
                   [1., 0., 1.],
                   [2., 1., 0.]])
        """
        if y is None:
            return self._compute_pairwise(x)

        return self._compute_point_to_point(x, y)

    def _compute_point_to_point(
        self,
        x: str | Sequence[Any],
        y: str | Sequence[Any],
    ) -> float:
        """
        Compute LCS distance between two sequences.

        Args:
            x: First sequence
            y: Second sequence

        Returns:
            LCS-derived distance as float
        """
        validate_sequence_pair(x, y)

        # Edge case: both empty → LCS = 0, distance = 0
        # Edge case: one empty → LCS = 0, distance = len(other)
        is_edge_case, _ = check_empty_sequences(x, y)
        if is_edge_case:
            return float(len(x) + len(y))  # = |x| + |y| - 2*0

        x_list = normalize_sequence(x)
        y_list = normalize_sequence(y)

        return compute_lcs_distance(x_list, y_list)

    def _compute_pairwise(
        self,
        # Same union compute() accepts: this method is handed the caller's
        # input unchanged and validate_sequences_for_pairwise is what turns
        # it into a list of sequences, rejecting anything else.
        sequences: str | Sequence[Any] | list[Sequence[Any]],
    ) -> np.ndarray:
        """
        Compute pairwise LCS distances between all sequences.

        Args:
            sequences: List of sequences to compare

        Returns:
            2D numpy array of pairwise distances (symmetric, zeros on diagonal)
        """
        # Adapt signature for pairwise_structure_distances which passes 3 cost args
        def _distance_fn(a, b, _ins, _dlt, _sub):
            return self._compute_point_to_point(a, b)

        return pairwise_structure_distances(
            sequences,
            _distance_fn,
            1.0,
            1.0,
            1.0,
        )

    def lcs_length(
        self,
        x: str | Sequence[Any],
        y: str | Sequence[Any],
    ) -> int:
        """
        Compute the length of the Longest Common Subsequence of x and y.

        This returns the raw similarity value (not the derived distance).
        Use compute() to get the distance d_LCS = |x| + |y| - 2 * LCS(x, y).

        Args:
            x: First sequence
            y: Second sequence

        Returns:
            LCS length as int

        Examples:
            >>> lcs = LCSDistance()
            >>> lcs.lcs_length("ABCBDAB", "BDCAB")
            4
            >>> lcs.lcs_length("hello", "hello")
            5
            >>> lcs.lcs_length("abc", "xyz")
            0
        """
        validate_sequence_pair(x, y)

        is_edge_case, _ = check_empty_sequences(x, y)
        if is_edge_case:
            return 0

        x_list = normalize_sequence(x)
        y_list = normalize_sequence(y)

        from ..utils.structure_utils import compute_lcs_length
        return compute_lcs_length(x_list, y_list)


def lcs_distance(
    x: str | Sequence[Any] | list[Sequence[Any]],
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
) -> float | np.ndarray:
    """
    Compute LCS-derived distance between sequences.

    The LCS distance is defined as:
        d_LCS(x, y) = |x| + |y| - 2 * LCS(x, y)

    where LCS(x, y) is the length of the Longest Common Subsequence. This equals
    the minimum number of insertions and deletions (without substitutions) needed
    to transform one sequence into the other.

    This implementation uses space-optimized dynamic programming with O(min(n, m))
    space complexity and O(n * m) time complexity.

    Args:
        x: First sequence (str or list of elements), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)

    Returns:
        - float: LCS distance when comparing two sequences
        - np.ndarray: Pairwise distance matrix when y is None

    Examples:
        >>> from distmeasures.structure import lcs_distance

        >>> # Standard example
        >>> lcs_distance("ABCBDAB", "BDCAB")
        4.0

        >>> # Explanation:
        >>> # LCS = "BCAB" or "BDAB" (length 4)
        >>> # d = 7 + 5 - 2*4 = 4

        >>> # Empty strings
        >>> lcs_distance("", "abc")
        3.0

        >>> # Identical strings
        >>> lcs_distance("hello", "hello")
        0.0

        >>> # Completely disjoint sequences
        >>> lcs_distance("abc", "xyz")
        6.0

        >>> # List of tokens (e.g., sentence words)
        >>> lcs_distance(["the", "cat", "sat"], ["the", "dog", "sat"])
        2.0

        >>> # Pairwise distances
        >>> words = ["cat", "bat", "cart"]
        >>> lcs_distance(words)
        array([[0., 2., 1.],
               [2., 0., 3.],
               [1., 3., 0.]])

    Notes:
        - For strings, each character is treated as a single element
        - For lists, each list item is treated as a single element
        - Elements are compared using Python's equality operator (==)
        - This is always symmetric: d(x, y) == d(y, x)
        - Satisfies triangle inequality (true metric)
        - Multiple equivalent LCS sequences may exist; only the length matters

    See Also:
        - LCSDistance.lcs_length: Returns the raw LCS length (similarity value)
        - edit_distance: Levenshtein distance (also allows substitutions)
    """
    calculator = LCSDistance()
    return calculator.compute(x, y, axis)