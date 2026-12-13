# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Jaro–Winkler Similarity implementation for string comparison.

The Jaro–Winkler similarity extends the Jaro similarity by applying a prefix
bonus: strings that share a common prefix are considered more similar. This
reflects the empirical observation that typographical errors are less likely
to occur near the beginning of a string.

Formula:
    JW(x, y) = J(x, y) + ℓ * p * (1 - J(x, y))

where:
    J(x, y) = Jaro similarity
    ℓ       = length of common prefix (capped at 4)
    p       = scaling factor (standard value: 0.1, must satisfy ℓ * p ≤ 0.25)

Properties:
- Range: [0, 1] (0 = no similarity, 1 = identical)
- Symmetric: JW(x, y) = JW(y, x)
- JW(x, y) >= J(x, y) always (prefix bonus is non-negative)
- If J(x, y) = 0, then JW(x, y) = 0 (no prefix bonus without any Jaro similarity)
- NOT a metric (does not satisfy triangle inequality)
"""

from typing import Any
from collections.abc import Sequence
import numpy as np
from ..base import BaseDistance
from ..utils.structure_utils import (
    validate_sequence_pair,
    normalize_sequence,
    pairwise_structure_distances,
    compute_jaro_winkler_similarity,
)


class JaroWinklerSimilarity(BaseDistance):
    """
    Formula: S = J + l * p * (1 - J), J the Jaro score, l the common prefix up to 4, p the scaling factor
    Jaro–Winkler similarity metric for strings and sequences.

    Extends Jaro similarity by applying a scaling boost for strings that share
    a common prefix (up to 4 characters). Commonly used for name matching,
    deduplication, and other short-string comparison tasks.

    This implementation:
    - Accepts strings and lists of comparable elements
    - Caps the common prefix length at 4 (per standard definition)
    - Enforces the constraint p ≤ 0.25 to keep results in [0, 1]
    - Provides pairwise computation for sequence collections

    Examples:
        >>> from distmeasures.structure import JaroWinklerSimilarity
        >>> jw = JaroWinklerSimilarity()
        >>> jw.compute("MARTHA", "MARHTA")
        0.9611111111111111
        >>> jw.compute("DIXON", "DICKSONX")
        0.8133333333333332
        >>> jw.compute(["MARTHA", "MARHTA", "CRATE"], None)  # Pairwise
        array([[1.  , 0.96, 0.  ],
               [0.96, 1.  , 0.  ],
               [0.  , 0.  , 1.  ]])
    """

    @property
    def name(self) -> str:
        return "jaro_winkler"

    def compute(
        self,
        x: str | Sequence[Any] | list[Sequence[Any]],
        y: str | Sequence[Any] | None = None,
        axis: int = 0,
        p: float = 0.1,
    ) -> float | np.ndarray:
        """
        Compute Jaro–Winkler similarity between sequences.

        Args:
            x: First sequence (str or list of elements), or list of sequences for pairwise mode
            y: Second sequence (str or list of elements), or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)
            p: Prefix scaling factor. Standard value is 0.1. Must satisfy p <= 0.25
               to guarantee results remain in [0, 1]. Default: 0.1.

        Returns:
            - float: Jaro–Winkler similarity in [0, 1] (point-to-point mode)
            - np.ndarray: Pairwise similarity matrix (when y is None)

        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If p > 0.25 (would break [0, 1] range guarantee)
            ValueError: If pairwise mode is called with empty collection

        Notes:
            The axis parameter is ignored for structure distances as they operate
            on whole sequences rather than array dimensions.

            The prefix length ℓ is always capped at 4 regardless of actual common
            prefix length. This is part of the standard definition.

            Edge cases follow Jaro conventions:
            - Both empty → 1.0 (identical by convention)
            - One empty → 0.0
            - No Jaro matches → 0.0 (prefix bonus has no effect when J = 0)

        Examples:
            >>> jw = JaroWinklerSimilarity()
            >>> # Prefix "MAR" shared → bonus applied
            >>> jw.compute("MARTHA", "MARHTA")
            0.9611111111111111

            >>> # No common prefix → equals Jaro
            >>> jw.compute("abc", "xyz")
            0.0

            >>> # Custom scaling factor
            >>> jw.compute("MARTHA", "MARHTA", p=0.05)
            0.9527777777777778

            >>> # Pairwise mode
            >>> jw.compute(["abc", "abd", "xyz"])
            array([[1.  , 0.97, 0.  ],
                   [0.97, 1.  , 0.  ],
                   [0.  , 0.  , 1.  ]])
        """
        if p > 0.25:
            raise ValueError(
                f"Scaling factor p must be <= 0.25 to keep results in [0, 1], got {p}. "
                f"With the prefix length capped at 4: max bonus = 4 * 0.25 = 1.0, "
                f"which saturates at 1."
            )

        if y is None:
            return self._compute_pairwise(x, p)

        return self._compute_point_to_point(x, y, p)

    def _compute_point_to_point(
        self,
        x: str | Sequence[Any],
        y: str | Sequence[Any],
        p: float,
    ) -> float:
        """
        Compute Jaro–Winkler similarity between two sequences.

        Args:
            x: First sequence
            y: Second sequence
            p: Prefix scaling factor

        Returns:
            Jaro–Winkler similarity in [0, 1]
        """
        validate_sequence_pair(x, y)

        len_x = len(x)
        len_y = len(y)

        # Both empty → identical by convention
        if len_x == 0 and len_y == 0:
            return 1.0

        # One empty → 0.0 (no matches, no prefix bonus)
        if len_x == 0 or len_y == 0:
            return 0.0

        x_list = normalize_sequence(x)
        y_list = normalize_sequence(y)

        return compute_jaro_winkler_similarity(x_list, y_list, p)

    def _compute_pairwise(
        self,
        # Same union compute() accepts: this method is handed the caller's
        # input unchanged and validate_sequences_for_pairwise is what turns
        # it into a list of sequences, rejecting anything else.
        sequences: str | Sequence[Any] | list[Sequence[Any]],
        p: float,
    ) -> np.ndarray:
        """
        Compute pairwise Jaro–Winkler similarities between all sequences.

        Args:
            sequences: List of sequences to compare
            p: Prefix scaling factor

        Returns:
            2D numpy array of pairwise similarities (symmetric, ones on diagonal)
        """
        def _distance_fn(a, b, _ins, _dlt, _sub):
            return self._compute_point_to_point(a, b, p)

        return pairwise_structure_distances(
            sequences,
            _distance_fn,
            1.0,
            1.0,
            1.0,
        )


def jaro_winkler_similarity(
    x: str | Sequence[Any] | list[Sequence[Any]],
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
    p: float = 0.1,
) -> float | np.ndarray:
    """
    Compute Jaro–Winkler similarity between strings or sequences.

    Extends the Jaro similarity by rewarding strings that share a common prefix.
    The formula is:

        JW(x, y) = J(x, y) + ℓ · p · (1 − J(x, y))

    where:
        J(x, y) = Jaro similarity (see jaro_similarity)
        ℓ       = length of longest common prefix, capped at 4
        p       = scaling factor (default 0.1, must be <= 0.25)

    Args:
        x: First sequence (str or list of elements), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)
        p: Prefix scaling factor (default 0.1). Standard range is (0, 0.25].

    Returns:
        - float: Similarity score in [0, 1] when comparing two sequences
        - np.ndarray: Pairwise similarity matrix when y is None

    Examples:
        >>> from distmeasures.structure import jaro_winkler_similarity

        >>> # Classic example
        >>> jaro_winkler_similarity("MARTHA", "MARHTA")
        0.9611111111111111

        >>> # Common 3-char prefix "DI" in DIXON/DICKSONX
        >>> jaro_winkler_similarity("DIXON", "DICKSONX")
        0.8133333333333332

        >>> # Identical strings
        >>> jaro_winkler_similarity("hello", "hello")
        1.0

        >>> # Both empty → 1.0 (identical by convention)
        >>> jaro_winkler_similarity("", "")
        1.0

        >>> # One empty → 0.0
        >>> jaro_winkler_similarity("abc", "")
        0.0

        >>> # No Jaro similarity → prefix bonus has no effect
        >>> jaro_winkler_similarity("abc", "xyz")
        0.0

        >>> # Pairwise similarities
        >>> names = ["MARTHA", "MARHTA", "DIXON"]
        >>> jaro_winkler_similarity(names)
        array([[1.  , 0.96, 0.  ],
               [0.96, 1.  , 0.  ],
               [0.  , 0.  , 1.  ]])

        >>> # Custom scaling (p=0.05, half the default boost)
        >>> jaro_winkler_similarity("MARTHA", "MARHTA", p=0.05)
        0.9527777777777778

    Notes:
        - Returns a SIMILARITY (higher = more similar), not a distance
        - Range is always [0, 1] when p <= 0.25
        - JW(x, y) >= J(x, y): prefix bonus never decreases similarity
        - JW equals Jaro when no common prefix exists or when J = 0
        - Symmetric: JW(x, y) == JW(y, x)
        - NOT a metric: can violate triangle inequality
        - Prefix comparison uses element equality (==), so case-sensitive for strings

    See Also:
        - jaro_similarity: Base similarity without prefix scaling
        - edit_distance: Distance-based alternative for sequence comparison
    """
    calculator = JaroWinklerSimilarity()
    return calculator.compute(x, y, axis, p)