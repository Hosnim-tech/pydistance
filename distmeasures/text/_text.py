# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""What the text measures accept, and how they are called.

An item is a string, compared character by character, or a list or tuple of
tokens (words, for instance), compared token by token. Like the edit
distances, these compare two items, or every pair of a collection:
compute(x, y) gives one number, compute(collection) the pairwise matrix, and
cross_distance() compares two collections.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..base import BaseDistance
from ..utils.structure_utils import validate_sequence_pair, validate_sequences_for_pairwise


class TextMeasure(BaseDistance):
    """A measure between two strings or token sequences, computed by _pair.

    Subclasses define name and _pair(x, y, **params); compute() validates the
    items and builds the pairwise matrix, from every ordered pair when the
    measure is not symmetric.
    """

    #: Whether _pair(x, y) == _pair(y, x), so that half the matrix is enough.
    symmetric = True

    #: The measure between two items, with the measure's parameters as keywords.
    _pair: Callable[..., float]

    def _compute(self, x: Any, y: Any, params: dict[str, Any]) -> float | np.ndarray:
        if y is None:
            return self._pairwise(validate_sequences_for_pairwise(x), params)
        validate_sequence_pair(x, y)
        return float(self._pair(x, y, **params)) + 0.0

    def _pairwise(self, items: list, params: dict[str, Any]) -> np.ndarray:
        n = len(items)
        result = np.empty((n, n))
        for i in range(n):
            for j in range(i if self.symmetric else 0, n):
                result[i, j] = self._pair(items[i], items[j], **params)
                if self.symmetric:
                    result[j, i] = result[i, j]
        return result + 0.0
