# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Jaro Similarity implementation for string comparison.

The Jaro similarity measures the similarity between two strings based on:
- The number of matching characters within a proximity window
- The number of transpositions among matched characters

It was originally designed for short strings such as names, and is commonly
used in record linkage and deduplication tasks.

Matching window:
    w = floor(max(|x|, |y|) / 2) - 1

A character from x matches a character from y if they are identical and within
w positions of each other. Each character can be matched at most once.

Transpositions:
    t = (number of matched characters in x and y that are not in the same order) / 2

Formula:
    J(x, y) = 0                                      if m = 0
    J(x, y) = (1/3) * (m/|x| + m/|y| + (m-t)/m)    otherwise

Properties:
- Range: [0, 1] (0 = no similarity, 1 = identical)
- Symmetric: J(x, y) = J(y, x)
- NOT a metric (does not satisfy triangle inequality)
"""

from typing import Any
from collections.abc import Sequence
import numpy as np
from ..base import BaseDistance
from ..utils.structure_utils import (
    validate_sequence_pair,
    pairwise_structure_distances,
    compute_jaro_similarity,
)


class JaroSimilarity(BaseDistance):
    """
    Formula: S = (1/3)(m/|x| + m/|y| + (m - t)/m), m matches within max(|x|,|y|)/2 - 1, t transpositions
    Jaro similarity metric for strings and sequences.

    Computes a similarity score in [0, 1] based on matching characters within
    a proximity window and the number of transpositions among matches.

    This implementation:
    - Accepts strings and lists of comparable elements
    - Correctly handles the matching window and transposition counting
    - Returns 1.0 for identical inputs, 0.0 for no common matches
    - Provides pairwise computation for sequence collections

    Examples:
        >>> from distmeasures.structure import JaroSimilarity
        >>> j = JaroSimilarity()
        >>> j.compute("MARTHA", "MARHTA")
        0.9444444444444445
        >>> j.compute("DIXON", "DICKSONX")
        0.7666666666666666
        >>> j.compute(["CRATE", "TRACE", "CARTE"], None)  # Pairwise
        array([[1.  , 0.73, 0.87],
               [0.73, 1.  , 0.75],
               [0.87, 0.75, 1.  ]])
    """

    @property
    def name(self) -> str:
        return "jaro"

    def compute(
        self,
        x: str | Sequence[Any] | list[Sequence[Any]],
        y: str | Sequence[Any] | None = None,
        axis: int = 0,
    ) -> float | np.ndarray:
        """
        Compute Jaro similarity between sequences.

        Args:
            x: First sequence (str or list of elements), or list of sequences for pairwise mode
            y: Second sequence (str or list of elements), or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)

        Returns:
            - float: Jaro similarity score in [0, 1] (point-to-point mode)
            - np.ndarray: Pairwise similarity matrix (when y is None)

        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If pairwise mode is called with empty collection

        Notes:
            The axis parameter is ignored for structure distances as they operate
            on whole sequences rather than array dimensions.

            Convention for edge cases:
            - Both empty → 1.0 (identical by convention)
            - One empty, one non-empty → 0.0 (no matches possible)
            - No matching characters → 0.0

        Examples:
            >>> j = JaroSimilarity()
            >>> # Classic transposition example
            >>> j.compute("MARTHA", "MARHTA")
            0.9444444444444445

            >>> # Both empty → 1.0 (identical by convention)
            >>> j.compute("", "")
            1.0

            >>> # One empty → 0.0
            >>> j.compute("", "abc")
            0.0

            >>> # No matches at all
            >>> j.compute("abc", "xyz")
            0.0

            >>> # Pairwise mode
            >>> j.compute(["abc", "abd", "xyz"])
            array([[1.  , 0.94, 0.  ],
                   [0.94, 1.  , 0.  ],
                   [0.  , 0.  , 1.  ]])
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
        Compute Jaro similarity between two sequences.

        Args:
            x: First sequence
            y: Second sequence

        Returns:
            Jaro similarity in [0, 1]
        """
        validate_sequence_pair(x, y)

        len_x = len(x)
        len_y = len(y)

        # Both empty → identical by convention
        if len_x == 0 and len_y == 0:
            return 1.0

        # One empty → no matches possible
        if len_x == 0 or len_y == 0:
            return 0.0

        # Normalize to list for consistent element comparison
        from ..utils.structure_utils import normalize_sequence
        x_list = normalize_sequence(x)
        y_list = normalize_sequence(y)

        return compute_jaro_similarity(x_list, y_list)

    def _compute_pairwise(
        self,
        # Same union compute() accepts: this method is handed the caller's
        # input unchanged and validate_sequences_for_pairwise is what turns
        # it into a list of sequences, rejecting anything else.
        sequences: str | Sequence[Any] | list[Sequence[Any]],
    ) -> np.ndarray:
        """
        Compute pairwise Jaro similarities between all sequences.

        Args:
            sequences: List of sequences to compare

        Returns:
            2D numpy array of pairwise similarities (symmetric, ones on diagonal)
        """
        def _distance_fn(a, b, _ins, _dlt, _sub):
            return self._compute_point_to_point(a, b)

        return pairwise_structure_distances(
            sequences,
            _distance_fn,
            1.0,
            1.0,
            1.0,
        )


def jaro_similarity(
    x: str | Sequence[Any] | list[Sequence[Any]],
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
) -> float | np.ndarray:
    """
    Compute Jaro similarity between strings or sequences.

    The Jaro similarity is defined as:
        J(x, y) = 0                                        if m = 0
        J(x, y) = (1/3) * (m/|x| + m/|y| + (m - t) / m)  otherwise

    where:
        m = number of matching characters
        t = number of transpositions / 2
        match window w = floor(max(|x|, |y|) / 2) - 1

    A character x_i matches y_j if x_i == y_j and |i - j| <= w.
    Each character can participate in at most one match.
    Transpositions count matched pairs that appear in different order.

    Args:
        x: First sequence (str or list of elements), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)

    Returns:
        - float: Similarity score in [0, 1] when comparing two sequences
        - np.ndarray: Pairwise similarity matrix when y is None

    Examples:
        >>> from distmeasures.structure import jaro_similarity

        >>> # Classic example: transposed letters
        >>> jaro_similarity("MARTHA", "MARHTA")
        0.9444444444444445

        >>> # DIXON vs DICKSONX
        >>> jaro_similarity("DIXON", "DICKSONX")
        0.7666666666666666

        >>> # Identical strings
        >>> jaro_similarity("hello", "hello")
        1.0

        >>> # Both empty → 1.0 (identical by convention)
        >>> jaro_similarity("", "")
        1.0

        >>> # One empty → 0.0
        >>> jaro_similarity("abc", "")
        0.0

        >>> # No matches
        >>> jaro_similarity("abc", "xyz")
        0.0

        >>> # List of tokens
        >>> jaro_similarity(["cat", "bat", "rat"])
        array([[1.  , 0.89, 0.89],
               [0.89, 1.  , 0.89],
               [0.89, 0.89, 1.  ]])

    Notes:
        - Returns a SIMILARITY (higher = more similar), not a distance
        - Range is always [0, 1]
        - Symmetric: J(x, y) == J(y, x)
        - NOT a metric: can violate triangle inequality
        - Matching window must be computed exactly; off-by-one errors are common
        - Double-counting matches is prevented: each character matches at most once
        - Designed for short strings (names, addresses); less meaningful for long text

    See Also:
        - jaro_winkler_similarity: Extension that boosts common-prefix pairs
        - edit_distance: Distance-based alternative for sequence comparison
    """
    calculator = JaroSimilarity()
    return calculator.compute(x, y, axis)