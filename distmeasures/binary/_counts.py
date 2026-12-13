# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The four contingency counts for whole sets of binary vectors, dense or sparse.

Every binary measure is a function of a (both 1), b (first 1, second 0), c
(first 0, second 1) and d (both 0). For two sets of vectors the counts of
every pair come from one matrix product: a = X Y^T, b = |x| - a, c = |y| - a,
d = n - a - b - c. That gives the cross matrix in one step, and it is how a
scipy sparse matrix is compared without ever being made dense: high-
dimensional binary data (documents as sets of words, fingerprints) is mostly
zeros.

The counts are whole numbers held exactly in float64, so a measure evaluated
on them gives the same floats as its row-by-row code.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..utils.preprocessing import _is_scipy_sparse
from ..utils.sparse import SparseInputMixin, dense, paired_sums

Counts = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _as_binary(x: Any) -> Any:
    """x as float64 with values checked to be 0 or 1: a sparse matrix in CSR, else an array."""
    if _is_scipy_sparse(x):
        from scipy import sparse
        matrix = sparse.csr_array(x, dtype=np.float64)
        values = matrix.data
    else:
        matrix = np.asarray(x, dtype=np.float64)
        values = matrix
    if not np.all((values == 0) | (values == 1)):
        raise ValueError("Binary data must contain only 0 and 1 values")
    return matrix


def contingency_counts(x: Any, y: Any) -> Counts:
    """a, b, c, d for every pair of a row of x and a row of y, each of shape (n, m).

    Args:
        x: (n, n_features) 0/1 data, dense or scipy sparse.
        y: (m, n_features) 0/1 data, dense or scipy sparse.
    """
    x, y = _as_binary(x), _as_binary(y)
    n_features = x.shape[1]
    a = dense(x @ y.T)
    ones_x = np.asarray(x.sum(axis=1)).reshape(-1, 1)
    ones_y = np.asarray(y.sum(axis=1)).reshape(1, -1)
    b = ones_x - a
    c = ones_y - a
    d = n_features - a - b - c
    return a, b, c, d


def rowwise_counts(x: Any, y: Any) -> Counts:
    """a, b, c, d for each pair of rows x[i], y[i], each of shape (n,)."""
    x, y = _as_binary(x), _as_binary(y)
    n_features = x.shape[1]
    a = paired_sums(x, y)
    ones_x = np.asarray(x.sum(axis=1)).ravel()
    ones_y = np.asarray(y.sum(axis=1)).ravel()
    b, c = ones_x - a, ones_y - a
    return a, b, c, n_features - a - b - c


def evaluate(from_counts: Callable[..., np.ndarray], counts: Counts) -> np.ndarray:
    """A measure's formula on counts of any shape: applied to them flattened, then reshaped.

    Some formulas index their arguments as 1-D arrays; flattening lets them
    serve a whole matrix of pairs unchanged.
    """
    shape = counts[0].shape
    values = from_counts(*(np.ravel(count) for count in counts))
    return np.asarray(values, dtype=np.float64).reshape(shape)


class BinaryCountsMixin(SparseInputMixin):
    """Cross kernel and sparse input for a binary measure with a _from_counts formula.

    A measure using it defines _from_counts(a, b, c, d), elementwise on arrays
    of counts, giving the same values as its row-by-row code.
    """

    _from_counts: Callable[..., np.ndarray]

    def _sparse_cross(self, x: Any, y: Any) -> np.ndarray:
        """Cross matrix between the rows of x and y from their contingency counts."""
        return evaluate(self._from_counts, contingency_counts(x, y))

    def _sparse_rowwise(self, x: Any, y: Any) -> np.ndarray:
        return evaluate(self._from_counts, rowwise_counts(x, y))

    def _compute_cross(self, x: Any, y: Any) -> np.ndarray:
        return self._sparse_cross(x, y)
