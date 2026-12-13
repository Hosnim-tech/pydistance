# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Smith–Waterman Local Alignment Similarity implementation for sequence comparison.

The Smith–Waterman algorithm finds the maximum scoring local alignment between
two sequences. Unlike global alignment methods (e.g., Levenshtein), it can align
any contiguous subsequences of x and y, restarting the alignment whenever the
running score would go negative.

Output is a similarity score (higher = more similar), not a distance.

Key properties:
- Alignment can start and end anywhere in either sequence
- Negative scores are truncated to 0 (enabling restarts)
- score(x, y) = max over all i, j of H(i, j)

Properties:
- Non-negative: score(x, y) >= 0
- score(x, x) = |x| * max_match_score (for uniform scoring)
- NOT a metric: not symmetric if scoring function is asymmetric
- Highly dependent on the choice of scoring scheme
"""

from typing import Any
from collections.abc import Sequence, Callable
import numpy as np
from ..base import BaseDistance
from ..utils.structure_utils import (
    validate_sequence_pair,
    normalize_sequence,
    check_empty_sequences,
    pairwise_structure_distances,
    compute_smith_waterman,
)


def default_match_score(a: Any, b: Any) -> float:
    """
    Default scoring function: +1 for match, -1 for mismatch.

    Args:
        a: First element
        b: Second element

    Returns:
        1.0 if a == b else -1.0
    """
    return 1.0 if a == b else -1.0


class SmithWatermanSimilarity(BaseDistance):
    """
    Formula: H(i,j) = max(0, H(i-1,j-1) + s(x_i,y_j), H(i-1,j) - gap, H(i,j-1) - gap)
    Smith–Waterman local alignment similarity for sequences.

    Computes the maximum scoring local alignment between any pair of
    subsequences drawn from x and y. A score of 0 means no local
    similarity was found under the given scoring scheme.

    This implementation:
    - Accepts strings and lists of comparable elements
    - Uses a full DP table (O(n * m) space); backtracking is not performed
    - Supports custom match/mismatch scoring functions and gap penalties
    - Provides pairwise computation for sequence collections

    Examples:
        >>> from distmeasures.structure import SmithWatermanSimilarity
        >>> sw = SmithWatermanSimilarity()
        >>> sw.compute("ACACACTA", "AGCACACA")
        6.0
        >>> sw.compute("hello", "world")
        2.0
        >>> sw.compute(["ACGT", "CGTA", "GTAC"], None)  # Pairwise
        array([[4., 3., 2.],
               [3., 4., 3.],
               [2., 3., 4.]])
    """

    @property
    def name(self) -> str:
        return "smith_waterman"

    def compute(
        self,
        x: str | Sequence[Any] | list[Sequence[Any]],
        y: str | Sequence[Any] | None = None,
        axis: int = 0,
        scoring_fn: Callable[[Any, Any], float] = default_match_score,
        gap_penalty: float = 1.0,
    ) -> float | np.ndarray:
        """
        Compute Smith–Waterman local alignment similarity between sequences.

        Args:
            x: First sequence (str or list of elements), or list of sequences for pairwise mode
            y: Second sequence (str or list of elements), or None for pairwise mode
            axis: Ignored for structure distances (exists for API consistency)
            scoring_fn: Callable(a, b) -> float scoring match/mismatch of two elements.
                        Default: +1 for match, -1 for mismatch.
            gap_penalty: Non-negative cost deducted for each gap (insertion/deletion).
                         Default: 1.0.

        Returns:
            - float: Local alignment score between x and y (point-to-point mode)
            - np.ndarray: Pairwise score matrix (when y is None and x is a list of sequences)

        Raises:
            TypeError: If inputs are not valid sequence types
            ValueError: If pairwise mode is called with empty collection
            ValueError: If gap_penalty is negative

        Notes:
            The axis parameter is ignored for structure distances as they operate
            on whole sequences rather than array dimensions.

            The returned value is a SIMILARITY (higher = more similar), not a distance.
            A result of 0.0 means no local alignment scored positively under the
            given scoring scheme.

            Unlike Levenshtein, the score depends heavily on the scoring_fn and
            gap_penalty parameters. Changing them will change results significantly.

        Examples:
            >>> sw = SmithWatermanSimilarity()
            >>> # Basic local alignment
            >>> sw.compute("ACGT", "ACGT")
            4.0

            >>> # No overlap → score = 0
            >>> sw.compute("AAAA", "TTTT")
            0.0

            >>> # Custom scoring (penalize mismatches more)
            >>> sw.compute("ACGT", "AGGT", scoring_fn=lambda a, b: 2.0 if a == b else -3.0)
            4.0

            >>> # Pairwise mode
            >>> sw.compute(["ACGT", "ACTT", "GCGT"])
            array([[4., 3., 3.],
                   [3., 4., 2.],
                   [3., 2., 4.]])
        """
        if gap_penalty < 0:
            raise ValueError(
                f"gap_penalty must be non-negative, got {gap_penalty}"
            )

        if y is None:
            return self._compute_pairwise(x, scoring_fn, gap_penalty)

        return self._compute_point_to_point(x, y, scoring_fn, gap_penalty)

    def _compute_point_to_point(
        self,
        x: str | Sequence[Any],
        y: str | Sequence[Any],
        scoring_fn: Callable[[Any, Any], float],
        gap_penalty: float,
    ) -> float:
        """
        Compute Smith–Waterman similarity between two sequences.

        Args:
            x: First sequence
            y: Second sequence
            scoring_fn: Element scoring function
            gap_penalty: Gap penalty

        Returns:
            Maximum local alignment score as float
        """
        validate_sequence_pair(x, y)

        is_edge_case, _ = check_empty_sequences(x, y)
        if is_edge_case:
            return 0.0

        x_list = normalize_sequence(x)
        y_list = normalize_sequence(y)

        return compute_smith_waterman(x_list, y_list, scoring_fn, gap_penalty)

    def _compute_pairwise(
        self,
        # Same union compute() accepts: this method is handed the caller's
        # input unchanged and validate_sequences_for_pairwise is what turns
        # it into a list of sequences, rejecting anything else.
        sequences: str | Sequence[Any] | list[Sequence[Any]],
        scoring_fn: Callable[[Any, Any], float],
        gap_penalty: float,
    ) -> np.ndarray:
        """
        Compute pairwise Smith–Waterman scores between all sequences.

        Args:
            sequences: List of sequences to compare
            scoring_fn: Element scoring function
            gap_penalty: Gap penalty

        Returns:
            2D numpy array of pairwise scores
        """
        def _distance_fn(a, b, _ins, _dlt, _sub):
            return self._compute_point_to_point(a, b, scoring_fn, gap_penalty)

        return pairwise_structure_distances(
            sequences,
            _distance_fn,
            1.0,
            1.0,
            1.0,
        )


def smith_waterman_similarity(
    x: str | Sequence[Any] | list[Sequence[Any]],
    y: str | Sequence[Any] | None = None,
    axis: int = 0,
    scoring_fn: Callable[[Any, Any], float] = default_match_score,
    gap_penalty: float = 1.0,
) -> float | np.ndarray:
    """
    Compute Smith–Waterman local alignment similarity between sequences.

    The Smith–Waterman algorithm finds the highest-scoring local alignment between
    any pair of contiguous subsequences of x and y. The score can restart at 0
    whenever the alignment would go negative, enabling discovery of local regions
    of similarity even within otherwise unrelated sequences.

    The recurrence is:
        H(i, j) = max(0,
                      H(i-1, j-1) + s(x_i, y_j),   # match/mismatch
                      H(i-1, j)   - gap_penalty,     # gap in y
                      H(i,   j-1) - gap_penalty)     # gap in x

    score(x, y) = max over all (i, j) of H(i, j)

    Args:
        x: First sequence (str or list of elements), or list of sequences for pairwise
        y: Second sequence, or None for pairwise computation
        axis: Ignored for structure distances (exists for API consistency)
        scoring_fn: Callable(a, b) -> float. Default: +1 for match, -1 for mismatch.
        gap_penalty: Non-negative cost deducted per gap step (default: 1.0)

    Returns:
        - float: Similarity score when comparing two sequences
        - np.ndarray: Pairwise score matrix when y is None

    Examples:
        >>> from distmeasures.structure import smith_waterman_similarity

        >>> # Identical sequences
        >>> smith_waterman_similarity("ACGT", "ACGT")
        4.0

        >>> # Local alignment with gaps
        >>> smith_waterman_similarity("ACACACTA", "AGCACACA")
        6.0

        >>> # No overlap → zero score
        >>> smith_waterman_similarity("AAAA", "TTTT")
        0.0

        >>> # Empty sequences
        >>> smith_waterman_similarity("", "ABC")
        0.0

        >>> # List of tokens
        >>> smith_waterman_similarity(["A", "C", "G", "T"], ["A", "T", "G", "C"])
        3.0

        >>> # Custom scoring
        >>> def bio_score(a, b): return 2.0 if a == b else -1.0
        >>> smith_waterman_similarity("ACGT", "ACGT", scoring_fn=bio_score)
        8.0

        >>> # Pairwise scores
        >>> seqs = ["ACGT", "ACTT", "TTTT"]
        >>> smith_waterman_similarity(seqs)
        array([[4., 3., 0.],
               [3., 4., 1.],
               [0., 1., 4.]])

    Notes:
        - Returns a SIMILARITY score, not a distance (higher = more similar)
        - A score of 0.0 means no positive-scoring local alignment exists
        - Result is NOT symmetric if scoring_fn is asymmetric
        - Scoring matrix design critically affects results: use domain-appropriate
          scoring functions (e.g., BLOSUM62 for protein sequences)
        - The global maximum H cell is tracked; no backtrace is performed

    See Also:
        - edit_distance: Global alignment distance (Levenshtein)
        - lcs_distance: Distance based on longest common subsequence
    """
    calculator = SmithWatermanSimilarity()
    return calculator.compute(x, y, axis, scoring_fn, gap_penalty)