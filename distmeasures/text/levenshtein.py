# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Normalised Levenshtein similarity.

The edit distance counts the single-character insertions, deletions and
substitutions that turn one string into the other. Dividing it by the length
of the longer string puts it in [0, 1] whatever the lengths, and one minus
that is a similarity: 1 for identical strings, 0 when no character can be
kept. This is rapidfuzz.distance.Levenshtein.normalized_similarity, and 1
minus normalized_edit_distance_max here. It is not the "ratio" of
python-Levenshtein and rapidfuzz.fuzz, which counts insertions and deletions
only and divides by the sum of the lengths.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..utils.structure_utils import compute_edit_distance_optimized, normalize_sequence
from ._text import TextMeasure


class LevenshteinSimilarity(TextMeasure):
    """Normalised Levenshtein similarity between strings or token sequences.

    Formula: S(x, y) = 1 - lev(x, y) / max(|x|, |y|)

    Examples:
        >>> LevenshteinSimilarity().compute("kitten", "sitting")
        0.5714285714285714
    """

    @property
    def name(self) -> str:
        return "levenshtein_similarity"

    def compute(self, x: Any, y: Any = None, axis: int = 0) -> float | np.ndarray:
        """Normalised Levenshtein similarity.

        Args:
            x: A string or token sequence, or a collection of them for the
                pairwise matrix.
            y: A second string, or None for pairwise mode.
            axis: Retained for interface consistency.

        Returns:
            A float in [0, 1] for two items, an (n, n) matrix for a collection.
        """
        return self._compute(x, y, {})

    def _pair(self, x: str | Sequence[Any], y: str | Sequence[Any]) -> float:
        longer = max(len(x), len(y))
        if longer == 0:
            return 1.0
        edits = compute_edit_distance_optimized(normalize_sequence(x), normalize_sequence(y))
        return 1.0 - edits / longer


def levenshtein_similarity(x: Any, y: Any = None, axis: int = 0) -> float | np.ndarray:
    """Normalised Levenshtein similarity: 1 - lev(x, y) / max(|x|, |y|).

    Args:
        x: A string or token sequence, or a collection of them for the
            pairwise matrix.
        y: A second string, or None for pairwise mode.
        axis: Retained for interface consistency.

    Returns:
        A float in [0, 1] for two items, an (n, n) matrix for a collection.
        Two empty strings are identical: 1.0.

    Examples:
        >>> levenshtein_similarity("kitten", "sitting")
        0.5714285714285714
        >>> levenshtein_similarity(["new", "york", "city"], ["new", "york"])
        0.6666666666666667
    """
    return LevenshteinSimilarity().compute(x, y, axis)
