# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Comparing one set of items with another: cross matrices and nearest neighbours.

get_distance() compares a point with a point, a point with a set, two sets row
by row, or a set with itself. Comparing a set of queries with a reference set
(a test set with a training set, new records with a database) needs every
query against every reference item: the n x m matrix scipy calls cdist. Here
it is for every measure in the package, structured ones included, and
nearest() ranks the reference items for each query without holding the
matrix.

Measures that weigh comparisons by dataset statistics (Mahalanobis, the
standardised Euclidean distance, eight categorical measures, Gower, HEOM) estimate
them once, from all rows of both sets, so that every cell of the matrix uses
the same ones; pass them explicitly, or compute them from a training set with
dataset_statistics(), to choose the sample yourself.
"""

from typing import Any

import numpy as np

from .base import BaseDistance
from .utils.parallel import map_chunks

#: Items of these kinds are compared one pair at a time: a collection of them
#: is a list, not an array of rows.
SEQUENCE_INPUTS = {"sequences", "strings", "trees", "graphs", "objects", "time series",
                   "samples"}


def _instance(metric: str | BaseDistance) -> BaseDistance:
    """An instance of the measure: a name is looked up, an instance is used as it is."""
    if isinstance(metric, BaseDistance):
        return metric
    if isinstance(metric, str):
        from .registry import _load_distance_class
        return _load_distance_class(metric)()
    raise TypeError(f"metric must be a registered name or a distance object, "
                    f"not {type(metric).__name__}")


def _info(instance: BaseDistance) -> Any:
    """The metadata of an instance's class, or None for one registered at run time."""
    from .metadata import get_metric_info
    from .registry import DISTANCE_REGISTRY
    where = (type(instance).__module__, type(instance).__name__)
    for name, location in DISTANCE_REGISTRY.items():
        if location == where:
            try:
                return get_metric_info(name)
            except ValueError:
                return None
    return None


def _is_sequence_measure(instance: BaseDistance) -> bool:
    info = _info(instance)
    return info is not None and info.input in SEQUENCE_INPUTS


def _collection(items: Any, label: str) -> list:
    """A collection of structured items as a list, rejecting a single string."""
    if isinstance(items, (str, bytes)):
        raise TypeError(f"{label} must be a collection of items, not a single "
                        f"{type(items).__name__}; wrap one item in a list.")
    return list(items)


def _rows(items: Any, axis: int, sparse_ok: bool = False) -> Any:
    """A collection of vectors as a 2-D array with one item per row.

    A scipy sparse matrix stays sparse (as CSR) for a measure that accepts it.
    """
    from .utils import normalize_input, validate_axis
    from .utils.preprocessing import _is_scipy_sparse
    validate_axis(axis)
    if sparse_ok and _is_scipy_sparse(items):
        from scipy import sparse
        matrix = sparse.csr_array(items)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return sparse.csr_array(matrix.T) if axis == 1 else matrix
    array = normalize_input(items)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D array of items, got {array.ndim} dimensions")
    return array.T if axis == 1 else array


def _with_statistics(instance: BaseDistance, X: Any, Y: Any, kwargs: dict) -> dict:
    """kwargs plus the measure's dataset statistics, estimated from X and Y if not given."""
    info = _info(instance)
    if info is None or not info.statistics or any(kwargs.get(s) is not None for s in info.statistics):
        return kwargs
    import inspect
    accepted = inspect.signature(instance.dataset_statistics).parameters
    options = {k: v for k, v in kwargs.items() if k in accepted}
    return {**kwargs, **instance.dataset_statistics(X, Y, **options)}


def _result_dtype(dtype: Any, *arrays: Any) -> np.dtype:
    """float64, or float32 when asked for or when every input is float32."""
    if dtype is not None:
        resolved = np.dtype(dtype)
        if resolved not in (np.float32, np.float64):
            raise ValueError(f"dtype must be float32 or float64, not {resolved}")
        return resolved
    if arrays and all(getattr(a, "dtype", None) == np.float32 for a in arrays):
        return np.dtype(np.float32)
    return np.dtype(np.float64)


class _Rows:
    """The cross matrix of instance between X and Y, computed a block of rows at a time."""

    def __init__(self, instance: BaseDistance, X: Any, Y: Any, kwargs: dict):
        self.instance, self.X, self.Y, self.kwargs = instance, X, Y, kwargs
        self.sequences = _is_sequence_measure(instance)
        self.n, self.m = (len(X), len(Y)) if self.sequences else (X.shape[0], Y.shape[0])
        # A measure with a compiled cross kernel computes a whole block at once.
        # Items with no features go the ordinary way, which reports them (NaN
        # with a warning) where a kernel would return a number.
        self.kernel = None
        if not self.sequences and X.shape[-1] > 0:
            self.kernel = getattr(instance, "_compute_cross", None)
        elif self.sequences:
            # A measure on items may compare whole collections at once (the
            # n-gram similarities, as one sparse matrix product).
            self.kernel = getattr(instance, "_compute_cross_items", None)

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        if self.kernel is not None:
            block = [self.X[i] for i in rows] if self.sequences else self.X[rows]
            return np.asarray(self.kernel(block, self.Y, **self.kwargs), dtype=np.float64)
        compute, kwargs = self.instance.compute, self.kwargs
        if self.sequences:
            return np.array([[compute(self.X[i], y, **kwargs) for y in self.Y] for i in rows],
                            dtype=np.float64).reshape(len(rows), self.m)
        # Broadcast: an item with no features gives one NaN for the whole row.
        return np.array([np.broadcast_to(np.asarray(compute(self.X[i], self.Y, **kwargs),
                                                    dtype=np.float64), (self.m,))
                         for i in rows]).reshape(len(rows), self.m)


def _tables(instance: BaseDistance, X: Any, Y: Any, axis: int,
            kwargs: dict) -> tuple[tuple[Any, Any, dict] | None, Any, Any]:
    """X and Y encoded together, for a measure that reads tables of records.

    The mixed-data measures always do; the categorical ones when their
    categories are text or a DataFrame. Returns (tables or None, X, Y), with
    an iterator among X and Y read into a list, to use when tables is None.
    """
    prepare = getattr(instance, "_prepare_tables", None)
    if prepare is None:
        return None, X, Y
    from .utils.tables import materialized
    same = Y is X
    X = materialized(X)
    Y = X if same else materialized(Y)
    tables = prepare(X, None if same else Y, axis, kwargs)
    if tables is None:
        return None, X, Y
    Xt, Yt, kwargs = tables
    return (Xt, Yt, _with_statistics(instance, Xt, None if same else Yt, kwargs)), X, Y


def _prepared(instance: BaseDistance, X: Any, Y: Any, axis: int,
              kwargs: dict) -> tuple[Any, Any, dict]:
    """X and Y as the measure compares them, with its dataset statistics fixed."""
    tables, X, Y = _tables(instance, X, Y, axis, kwargs)
    if tables is not None:
        return tables
    if _is_sequence_measure(instance):
        return _collection(X, "X"), _collection(Y, "Y"), kwargs
    sparse_ok = getattr(instance, "accepts_sparse", False)
    Xr = _rows(X, axis, sparse_ok)
    if Y is X:
        # A set compared with itself: the statistics come from it once, as the
        # pairwise mode estimates them, not from two copies of it.
        return Xr, Xr, _with_statistics(instance, Xr, None, kwargs)
    Yr = _rows(Y, axis, sparse_ok)
    if Xr.shape[1] != Yr.shape[1]:
        raise ValueError(f"X and Y must have the same number of features: "
                         f"{Xr.shape[1]} vs {Yr.shape[1]}")
    return Xr, Yr, _with_statistics(instance, Xr, Yr, kwargs)


def _fill(source: _Rows, dtype: np.dtype, n_jobs: int | None) -> np.ndarray:
    result = np.empty((source.n, source.m), dtype=dtype)
    prefer = "processes" if source.sequences else "threads"
    for rows, values in map_chunks(source, source.n, n_jobs, prefer):
        result[rows] = values
    return result


def cross_distance(metric: str | BaseDistance, X: Any, Y: Any = None, *, axis: int = 0,
                   n_jobs: int | None = None, dtype: Any = None, **kwargs: Any) -> np.ndarray:
    """The matrix of a measure between every item of X and every item of Y.

    Args:
        metric: A registered name, or a distance object (a fitted learned
            metric, for instance).
        X: n items: an array with one item per row (per column with axis=1),
            or for measures on sequences, strings, trees, graphs or samples, a
            list of them.
        Y: m items of the same kind. None, or X itself, gives the pairwise
            matrix of X, exactly as get_distance(metric, X) does.
        axis: 0 compares rows, 1 compares columns.
        n_jobs: Number of parallel workers (joblib); None or 1 runs serially,
            -1 uses every core.
        dtype: float64 or float32 for the result. By default float32 when every
            input is float32, else float64. Each row is computed in float64.
        **kwargs: The measure's own parameters (p for minkowski, m_k for
            eskin, and so on).

    Returns:
        An (n, m) array whose cell (i, j) is the measure between X[i] and
        Y[j], as get_distance(metric, X[i], Y[j]) gives it when the dataset
        statistics are the same.

    Raises:
        ValueError: For X and Y with different numbers of features.
        TypeError: For a metric that is neither a name nor a distance object,
            or a single string where a collection is expected.

    Examples:
        >>> cross_distance("euclidean", [[0, 0], [1, 1]], [[0, 0], [3, 4], [1, 0]])
        array([[0.        , 5.        , 1.        ],
               [1.41421356, 3.60555128, 1.        ]])
    """
    instance = _instance(metric)
    if Y is None or Y is X:
        return pairwise_distance(instance, X, axis=axis, n_jobs=n_jobs, dtype=dtype, **kwargs)
    result_dtype = _result_dtype(dtype, X, Y)
    X, Y, kwargs = _prepared(instance, X, Y, axis, kwargs)
    return _fill(_Rows(instance, X, Y, kwargs), result_dtype, n_jobs)


def pairwise_distance(metric: str | BaseDistance, X: Any, *, axis: int = 0,
                      n_jobs: int | None = None, dtype: Any = None, **kwargs: Any) -> np.ndarray:
    """The pairwise matrix of a measure, optionally in parallel.

    With n_jobs None or 1 this is get_distance(metric, X, axis=axis, ...),
    through each measure's own pairwise code. With more workers the rows are
    computed in parallel as point-to-array calls with the dataset statistics
    estimated once from X, so cells can differ from the serial matrix in the
    last bit.

    Args:
        metric: A registered name, or a distance object.
        X: The items, as for cross_distance.
        axis: 0 compares rows, 1 compares columns.
        n_jobs: Number of parallel workers; None or 1 runs serially.
        dtype: float64 or float32 for the result, as for cross_distance.
        **kwargs: The measure's own parameters.

    Returns:
        The (n, n) matrix.
    """
    instance = _instance(metric)
    if n_jobs is None or n_jobs == 1:
        result = np.asarray(instance.compute(X, axis=axis, **kwargs))
        return result.astype(_result_dtype(dtype, X), copy=False)
    result_dtype = _result_dtype(dtype, X)
    X, Y, kwargs = _prepared(instance, X, X, axis, kwargs)
    return _fill(_Rows(instance, X, Y, kwargs), result_dtype, n_jobs)


def dataset_statistics(metric: str | BaseDistance, X: Any, Y: Any = None,
                       **options: Any) -> dict[str, Any]:
    """The dataset statistics a measure would estimate from X (and Y), to pass on.

    Use it to fix the statistics to a training set, so that test items are
    compared under the training set's frequencies, variances or covariance:
    ``stats = dataset_statistics("eskin", X_train)``, then
    ``cross_distance("eskin", X_test, X_train, **stats)``.

    Args:
        metric: A registered name or a distance object.
        X: Rows to estimate from.
        Y: More rows from the same population (optional).
        **options: Options of the measure that change the estimate, such as
            ddof for seuclidean or cov_estimator for mahalanobis.

    Returns:
        A dict of keyword arguments for the measure; empty for a measure that
        uses no dataset statistics.
    """
    return _instance(metric).dataset_statistics(X, Y, **options)


def nearest(metric: str | BaseDistance, query: Any, data: Any, k: int = 1, *,
            batch: bool = False, axis: int = 0, n_jobs: int | None = None,
            **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
    """The k items of data most alike to a query, under any measure.

    "Most alike" follows the measure: the smallest values of a distance, the
    largest of a similarity (from its metadata). Ties keep the order of data;
    NaN values come last. The cross matrix is computed a block of queries at
    a time and only the k best of each row are kept.

    Args:
        metric: A registered name, or a distance object.
        query: One item; with batch=True, a collection of queries.
        data: The items to search, as for cross_distance.
        k: How many to return, from 1 to len(data).
        batch: Whether query is a collection of queries.
        axis: 0 when items are rows, 1 when they are columns.
        n_jobs: Number of parallel workers.
        **kwargs: The measure's own parameters.

    Returns:
        (indices, values): integer positions in data and the measure's values
        for them, best first; shape (k,) for one query, (n_queries, k) with
        batch=True.

    Raises:
        ValueError: For k outside 1..len(data), or a measure registered at run
            time, whose direction is unknown.

    Examples:
        >>> idx, values = nearest("jaro_winkler", "martha", ["marhta", "maria", "mark"], k=2)
        >>> idx
        array([0, 1])
    """
    instance = _instance(metric)
    info = _info(instance)
    if info is None:
        raise ValueError("nearest() needs to know whether larger means closer, and "
                         f"{type(instance).__name__} has no metadata.")
    tables, query, data = _tables(instance, query, data, axis, kwargs)
    if tables is not None:
        queries, data, kwargs = tables
        queries = queries if batch else queries[:1]
    elif _is_sequence_measure(instance):
        queries = _collection(query, "query") if batch else [query]
        queries, data, kwargs = _prepared(instance, queries, data, axis, kwargs)
    else:
        # A single query is one vector whatever the axis; axis orients the
        # collections (data, and the queries of a batch).
        sparse_ok = getattr(instance, "accepts_sparse", False)
        queries = _rows(query, axis, sparse_ok) if batch else _rows(query, 0, sparse_ok)[:1]
        data = _rows(data, axis, sparse_ok)
        queries, data, kwargs = _prepared(instance, queries, data, 0, kwargs)
    source = _Rows(instance, queries, data, kwargs)
    if not 1 <= k <= source.m:
        raise ValueError(f"k must be between 1 and the number of items ({source.m}), got {k}")
    indices = np.empty((source.n, k), dtype=np.intp)
    values = np.empty((source.n, k), dtype=np.float64)
    prefer = "processes" if source.sequences else "threads"
    for rows, block in map_chunks(source, source.n, n_jobs, prefer):
        key = -block if info.higher_is_closer else block
        key = np.where(np.isnan(key), np.inf, key)
        order = np.argsort(key, axis=1, kind="stable")[:, :k]
        indices[rows] = order
        values[rows] = np.take_along_axis(block, order, axis=1)
    if batch:
        return indices, values
    return indices[0], values[0]
