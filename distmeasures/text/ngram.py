# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Similarities between strings from their n-grams (q-grams; Ukkonen 1992).

The n-grams of a string are its substrings of n consecutive characters
("night" has the bigrams ni, ig, gh, ht); of a token sequence, its runs of n
consecutive tokens. Two strings that share many n-grams are alike, wherever
in the strings they occur, which suits names, addresses and short texts
whose parts can be reordered.

- ngram_jaccard: shared n-grams over all n-grams of either string, as sets.
- ngram_cosine: the cosine of the vectors of n-gram counts.

An item shorter than n has itself as its only n-gram; an empty item has
none. Two empty items are identical (similarity 1), and an empty item has
nothing in common with a non-empty one (0).

Every comparison, of two items or of whole collections, goes through the
same sparse matrices of n-gram counts over a sorted vocabulary, so a cell of
a pairwise or cross matrix is the same float as the single comparison.
"""

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..utils.angular_utils import cosine_cross
from ..utils.sparse import dense
from ..utils.structure_utils import normalize_sequence
from ._text import TextMeasure


def check_n(n: Any) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive whole number, got {n!r}")
    return int(n)


def ngrams(item: str | Sequence[Any], n: int) -> list:
    """The n-grams of a string (substrings) or of a token sequence (tuples)."""
    sequence = item if isinstance(item, str) else tuple(normalize_sequence(item))
    if len(sequence) == 0:
        return []
    if len(sequence) < n:
        return [sequence]
    return [sequence[i:i + n] for i in range(len(sequence) - n + 1)]


def _order(gram: Any) -> tuple[str, str]:
    """A total order on n-grams of any kind, for a deterministic vocabulary."""
    return type(gram).__name__, repr(gram)


def count_matrices(n: int, *collections: list) -> list:
    """For each collection, a CSR matrix of n-gram counts over one shared sorted vocabulary."""
    from scipy import sparse
    counters = [[Counter(ngrams(item, n)) for item in collection] for collection in collections]
    vocabulary = sorted({g for counts in counters for c in counts for g in c}, key=_order)
    index = {gram: k for k, gram in enumerate(vocabulary)}
    matrices = []
    for counts in counters:
        indptr, indices, data = [0], [], []
        for c in counts:
            row = sorted((index[g], value) for g, value in c.items())
            indices.extend(k for k, _ in row)
            data.extend(float(v) for _, v in row)
            indptr.append(len(indices))
        matrices.append(sparse.csr_array((np.asarray(data, dtype=np.float64),
                                          np.asarray(indices, dtype=np.int64),
                                          np.asarray(indptr, dtype=np.int64)),
                                         shape=(len(counts), len(vocabulary))))
    return matrices


class _NGramMeasure(TextMeasure):
    """Shared by the two n-gram similarities: everything goes through _cross."""

    def compute(self, x: Any, y: Any = None, axis: int = 0, n: int = 2) -> float | np.ndarray:
        """Similarity from the n-grams of two items.

        Args:
            x: A string or token sequence, or a collection of them for the
                pairwise matrix.
            y: A second item, or None for pairwise mode.
            axis: Retained for interface consistency.
            n: The length of the n-grams (2 for bigrams).

        Returns:
            A float in [0, 1] for two items, an (n, n) matrix for a collection.
        """
        return self._compute(x, y, {"n": check_n(n)})

    def _pair(self, x: Any, y: Any, n: int = 2) -> float:
        return float(self._cross([x], [y], n)[0, 0])

    def _pairwise(self, items: list, params: dict[str, Any]) -> np.ndarray:
        return self._cross(items, items, params["n"])

    def _compute_cross_items(self, X: list, Y: list, n: int = 2) -> np.ndarray:
        """The cross matrix between two collections, used by cross_distance."""
        return self._cross(X, Y, check_n(n))

    def _cross(self, X: list, Y: list, n: int) -> np.ndarray:
        raise NotImplementedError  # pragma: no cover - both subclasses define it


class NGramJaccardSimilarity(_NGramMeasure):
    """Jaccard similarity of the sets of n-grams of two strings.

    Formula: S(x, y) = |G(x) ∩ G(y)| / |G(x) ∪ G(y)|

    Examples:
        >>> NGramJaccardSimilarity().compute("night", "nacht")
        0.14285714285714285
    """

    @property
    def name(self) -> str:
        return "ngram_jaccard"

    def _cross(self, X: list, Y: list, n: int) -> np.ndarray:
        cx, cy = count_matrices(n, X, Y)
        cx.data[:] = 1.0
        cy.data[:] = 1.0
        shared = dense(cx @ cy.T)
        union = np.asarray(cx.sum(axis=1)).reshape(-1, 1) + np.asarray(cy.sum(axis=1)).reshape(1, -1)
        union = union - shared
        return np.divide(shared, union, out=np.ones_like(shared), where=union > 0)


class NGramCosineSimilarity(_NGramMeasure):
    """Cosine similarity of the n-gram count vectors of two strings.

    Formula: S(x, y) = sum_g c_x(g) c_y(g) / (||c_x|| ||c_y||)

    Examples:
        >>> NGramCosineSimilarity().compute("night", "nacht")
        0.25
    """

    @property
    def name(self) -> str:
        return "ngram_cosine"

    def _cross(self, X: list, Y: list, n: int) -> np.ndarray:
        cx, cy = count_matrices(n, X, Y)
        values = cosine_cross(cx, cy)
        x_empty = np.diff(cx.indptr) == 0
        y_empty = np.diff(cy.indptr) == 0
        values[x_empty, :] = 0.0
        values[:, y_empty] = 0.0
        values[np.ix_(x_empty, y_empty)] = 1.0
        return values


def ngram_jaccard_similarity(x: Any, y: Any = None, axis: int = 0,
                             n: int = 2) -> float | np.ndarray:
    """Jaccard similarity of the sets of n-grams of two strings or token sequences.

    Args:
        x: A string or token sequence, or a collection of them for the
            pairwise matrix.
        y: A second item, or None for pairwise mode.
        axis: Retained for interface consistency.
        n: The length of the n-grams (default 2, bigrams).

    Returns:
        A float in [0, 1] for two items, an (n, n) matrix for a collection.

    Examples:
        >>> ngram_jaccard_similarity("night", "nacht")
        0.14285714285714285
        >>> ngram_jaccard_similarity("abc", "abd", n=1)
        0.5
    """
    return NGramJaccardSimilarity().compute(x, y, axis, n=n)


def ngram_cosine_similarity(x: Any, y: Any = None, axis: int = 0,
                            n: int = 2) -> float | np.ndarray:
    """Cosine similarity of the n-gram count vectors of two strings or token sequences.

    Args:
        x: A string or token sequence, or a collection of them for the
            pairwise matrix.
        y: A second item, or None for pairwise mode.
        axis: Retained for interface consistency.
        n: The length of the n-grams (default 2, bigrams).

    Returns:
        A float in [0, 1] for two items, an (n, n) matrix for a collection.

    Examples:
        >>> ngram_cosine_similarity("night", "nacht")
        0.25
        >>> ngram_cosine_similarity(["a", "rose", "is", "a", "rose"], ["a", "rose"], n=1)
        0.9428090415820632
    """
    return NGramCosineSimilarity().compute(x, y, axis, n=n)
