# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Hamming distance between strings (Hamming 1950).

The number of positions at which two strings of the same length differ:
the substitutions needed to turn one into the other when nothing may be
inserted or deleted. Codes, identifiers and aligned sequences are compared
this way. For strings of different lengths it is undefined, and an error;
the edit distance is the measure that allows insertions and deletions.

The binary measure hamming, on 0/1 vectors, gives the proportion of
differing positions; normalize=True gives the same here.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from ..utils.structure_utils import normalize_sequence
from ._text import TextMeasure


class StringHammingDistance(TextMeasure):
    """Hamming distance between strings or token sequences of the same length.

    Formula: d(x, y) = #{i : x_i != y_i}

    Examples:
        >>> StringHammingDistance().compute("karolin", "kathrin")
        3.0
    """

    @property
    def name(self) -> str:
        return "string_hamming"

    def compute(self, x: Any, y: Any = None, axis: int = 0,
                normalize: bool = False) -> float | np.ndarray:
        """Hamming distance between strings.

        Args:
            x: A string or token sequence, or a collection of them for the
                pairwise matrix.
            y: A second item of the same length, or None for pairwise mode.
            axis: Retained for interface consistency.
            normalize: Divide by the length, giving the proportion of
                differing positions.

        Returns:
            A float for two items, an (n, n) matrix for a collection.

        Raises:
            ValueError: For items of different lengths.
        """
        if not isinstance(normalize, (bool, np.bool_)):
            raise TypeError(f"normalize must be True or False, got {normalize!r}")
        return self._compute(x, y, {"normalize": bool(normalize)})

    def _pair(self, x: str | Sequence[Any], y: str | Sequence[Any],
              normalize: bool = False) -> float:
        xs, ys = normalize_sequence(x), normalize_sequence(y)
        if len(xs) != len(ys):
            raise ValueError(f"The Hamming distance compares items of the same length: "
                             f"{len(xs)} != {len(ys)}. The edit distance allows "
                             "insertions and deletions.")
        differing = sum(bool(a != b) for a, b in zip(xs, ys))
        if normalize:
            return differing / len(xs) if xs else 0.0
        return float(differing)


def string_hamming_distance(x: Any, y: Any = None, axis: int = 0,
                            normalize: bool = False) -> float | np.ndarray:
    """Hamming distance: the number of positions at which two strings differ.

    Args:
        x: A string or token sequence, or a collection of them for the
            pairwise matrix.
        y: A second item of the same length, or None for pairwise mode.
        axis: Retained for interface consistency.
        normalize: Divide by the length, giving the proportion of differing
            positions (as the binary hamming measure does).

    Returns:
        A float for two items, an (n, n) matrix for a collection.

    Examples:
        >>> string_hamming_distance("karolin", "kathrin")
        3.0
        >>> string_hamming_distance("1011101", "1001001", normalize=True)
        0.2857142857142857
    """
    return StringHammingDistance().compute(x, y, axis, normalize=normalize)
