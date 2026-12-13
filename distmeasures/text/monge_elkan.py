# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Monge-Elkan similarity between multi-word strings (Monge and Elkan 1996).

For texts made of several tokens, such as names and addresses, whose words
can be reordered, abbreviated or misspelt: each token of x is matched with
its most similar token of y under an inner similarity on strings, and the
best scores are averaged over the tokens of x,

    ME(x, y) = (1/|x|) sum_{a in x} max_{b in y} sim(a, b).

"Smith, John" and "John Smith" are alike although neither string is a
small edit of the other. The measure is not symmetric: every token of x
must find a match in y, not the other way round, so a short x inside a long
y scores high.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ._text import TextMeasure

#: Similarities in [0, 1] between strings that can serve as the inner measure.
INNER = ("jaro_winkler", "jaro", "levenshtein_similarity", "ngram_jaccard", "ngram_cosine")


def _inner_function(inner: Any) -> Callable[[Any, Any], float]:
    if callable(inner):
        function: Callable[[Any, Any], Any] = inner
        return lambda a, b: float(function(a, b))
    if isinstance(inner, str) and inner in INNER:
        from ..registry import _load_distance_class
        measure = _load_distance_class(inner)()
        return lambda a, b: float(measure.compute(a, b))
    raise ValueError(f"inner must be a function of two tokens, or one of {', '.join(INNER)}; "
                     f"got {inner!r}")


def _tokens(item: Any) -> list:
    """A string split on whitespace; a list or tuple used as its tokens."""
    if isinstance(item, str):
        return item.split()
    return list(item)


class MongeElkanSimilarity(TextMeasure):
    """Monge-Elkan similarity between multi-token strings.

    Formula: ME(x, y) = (1/|x|) sum_{a in x} max_{b in y} sim(a, b)

    Examples:
        >>> round(MongeElkanSimilarity().compute("john smith", "smith john"), 6)
        1.0
    """

    symmetric = False

    @property
    def name(self) -> str:
        return "monge_elkan"

    def compute(self, x: Any, y: Any = None, axis: int = 0,
                inner: str | Callable[[Any, Any], float] = "jaro_winkler") -> float | np.ndarray:
        """Monge-Elkan similarity.

        Args:
            x: A string (split on whitespace) or a list of tokens, or a
                collection of them for the pairwise matrix.
            y: A second item, or None for pairwise mode.
            axis: Retained for interface consistency.
            inner: The similarity between two tokens: the name of a
                similarity in [0, 1] on strings, or a function of two tokens.

        Returns:
            A float in [0, 1] for two items, an (n, n) matrix (row i
            against column j) for a collection.
        """
        return self._compute(x, y, {"inner": _inner_function(inner)})

    def _pair(self, x: Any, y: Any, inner: Callable[[Any, Any], float] | None = None) -> float:
        inner = inner if inner is not None else _inner_function("jaro_winkler")
        tx, ty = _tokens(x), _tokens(y)
        if not tx or not ty:
            return 1.0 if not tx and not ty else 0.0
        return sum(max(inner(a, b) for b in ty) for a in tx) / len(tx)


def monge_elkan_similarity(x: Any, y: Any = None, axis: int = 0,
                           inner: str | Callable[[Any, Any], float] = "jaro_winkler"
                           ) -> float | np.ndarray:
    """Monge-Elkan similarity: each token of x scored by its best match in y, averaged.

    Args:
        x: A string (split on whitespace) or a list of tokens, or a collection
            of them for the pairwise matrix.
        y: A second item, or None for pairwise mode.
        axis: Retained for interface consistency.
        inner: The similarity between two tokens: "jaro_winkler" (default),
            "jaro", "levenshtein_similarity", "ngram_jaccard", "ngram_cosine",
            or a function of two tokens returning a value in [0, 1].

    Returns:
        A float in [0, 1] for two items, an (n, n) matrix for a collection.

    Examples:
        >>> monge_elkan_similarity("john smith", "smith john")
        1.0
        >>> monge_elkan_similarity("jon smith", "john a smith", inner="levenshtein_similarity")
        0.875
    """
    return MongeElkanSimilarity().compute(x, y, axis, inner=inner)
