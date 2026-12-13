# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""scipy sparse input, for the measures that can use it without densifying.

High-dimensional data that is mostly zeros (documents as bags of words or
TF-IDF vectors, molecular fingerprints, one-hot features) is held as a scipy
sparse matrix. A measure that is a function of inner products and row sums
(cosine, the inner product, every binary measure through its contingency
counts) can compare such rows with one sparse matrix product and never make
them dense. A measure opts in with SparseInputMixin and two methods: the
cross matrix of two sets of rows, and the values of paired rows.

Every other measure still rejects sparse input with the message of
normalize_input, which names toarray() as the way out.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from .preprocessing import _is_scipy_sparse


def as_rows(x: Any) -> Any:
    """x as float64 rows: a 2-D CSR array for sparse input, else a numpy array."""
    if _is_scipy_sparse(x):
        from scipy import sparse
        matrix = sparse.csr_array(x, dtype=np.float64)
        return matrix.reshape(1, -1) if matrix.ndim == 1 else matrix
    return np.asarray(x, dtype=np.float64)


def row_of_entries(matrix: Any) -> np.ndarray:
    """For a CSR array, the row of each stored entry, aligned with matrix.data."""
    return np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))


def row_max_abs(x: Any) -> np.ndarray:
    """The largest absolute value in each row, dense or sparse (0 for rows of no features)."""
    if x.shape[1] == 0:
        return np.zeros(x.shape[0])
    if _is_scipy_sparse(x):
        largest = abs(x).max(axis=1)
        largest = largest.toarray() if hasattr(largest, "toarray") else largest
        return np.asarray(largest, dtype=np.float64).ravel()
    return np.max(np.abs(x), axis=1)


def rows_all_finite(x: Any) -> np.ndarray:
    """Whether each row holds only finite values, dense or sparse."""
    if _is_scipy_sparse(x):
        finite = np.ones(x.shape[0], dtype=bool)
        finite[row_of_entries(x)[~np.isfinite(x.data)]] = False
        return finite
    return np.all(np.isfinite(x), axis=1)


def dense(values: Any) -> np.ndarray:
    """A result that may be sparse (a sparse matrix product) as a float64 numpy array."""
    return values.toarray() if _is_scipy_sparse(values) else np.asarray(values, dtype=np.float64)


def paired_sums(x: Any, y: Any) -> np.ndarray:
    """The sum of x[i] * y[i] over features for each row i, either side dense or sparse."""
    if _is_scipy_sparse(x):
        products = x.multiply(y)
    elif _is_scipy_sparse(y):
        products = y.multiply(x)
    else:
        products = x * y
    return np.asarray(products.sum(axis=1), dtype=np.float64).ravel()


def sparse_modes(x: Any, y: Any, axis: int,
                 cross: Callable[[Any, Any], np.ndarray],
                 rowwise: Callable[[Any, Any], np.ndarray]) -> Any:
    """A measure on input of which at least one side is sparse, in the mode its shapes ask for.

    The modes follow the dense rules: a 1-D input is one vector, a 2-D input a
    set of rows (columns with axis=1); two sets are compared row by row and
    must have the same shape; y=None asks for the pairwise matrix. Empty input
    gives NaN with the usual warning.

    Args:
        x, y: The inputs; either may be dense.
        axis: 0 compares rows, 1 compares columns.
        cross: The (n, m) matrix between two 2-D sets of rows.
        rowwise: The (n,) values of n pairs of rows.
    """
    from . import check_empty_inputs, get_computation_mode, validate_axis
    validate_axis(axis)

    def stub(v: Any) -> Any:
        """A dense stand-in of v's shape, for the shared mode and emptiness rules."""
        return None if v is None else np.broadcast_to(np.float64(0), np.shape(v))

    def oriented(v: Any) -> Any:
        """v as 2-D rows: a vector as one row, a set transposed for axis=1."""
        rows = as_rows(v)
        if rows.ndim == 1:
            return rows[np.newaxis, :]
        return as_rows(rows.T) if axis == 1 and np.ndim(v) == 2 else rows

    if check_empty_inputs(stub(x), stub(y)):
        return np.nan
    mode = get_computation_mode(stub(x), stub(y), axis)
    xs = oriented(x)
    if y is None:
        return cross(xs, xs)
    ys = oriented(y)
    if xs.shape[1] != ys.shape[1]:
        raise ValueError(f"Inputs must have the same number of features: "
                         f"{xs.shape[1]} != {ys.shape[1]}")
    if mode in {"point_to_point", "vector_to_vector"}:
        return float(cross(xs, ys)[0, 0])
    if mode == "point_to_array":
        return cross(xs, ys)[0]
    if mode == "array_to_point":
        return cross(xs, ys)[:, 0]
    if xs.shape != ys.shape:
        raise ValueError(f"Arrays must have the same shape: {xs.shape} != {ys.shape}")
    return rowwise(xs, ys)


class SparseInputMixin:
    """Lets a measure take scipy sparse input, through two methods it defines.

    _sparse_cross(x, y) gives the (n, m) matrix between two sets of rows and
    _sparse_rowwise(x, y) the (n,) values of paired rows; both receive float64
    rows, either of which may be a CSR array. Dense input is untouched: it
    goes through the measure's own code.
    """

    #: cross_distance and nearest keep sparse input sparse for this measure.
    accepts_sparse = True

    def _sparse_cross(self, x: Any, y: Any) -> np.ndarray:
        raise NotImplementedError  # pragma: no cover - every user defines it

    def _sparse_rowwise(self, x: Any, y: Any) -> np.ndarray:
        raise NotImplementedError  # pragma: no cover - every user defines it

    def _route(self, x: Any, y: Any = None, axis: int = 0, *args: Any, **kwargs: Any) -> Any:
        if _is_scipy_sparse(x) or _is_scipy_sparse(y):
            return sparse_modes(x, y, axis, self._sparse_cross, self._sparse_rowwise)
        return super()._route(x, y, axis, *args, **kwargs)  # type: ignore[misc]
