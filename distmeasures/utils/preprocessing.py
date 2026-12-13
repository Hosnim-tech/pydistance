# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Preprocessing and normalization utilities for distance calculations."""

import sys
from collections.abc import Iterable, Mapping, Set
from typing import Any
import numpy as np

# Canonical definition lives in validation.py; re-exported here because the
# functions below use it and several modules import it from this namespace.
from .validation import validate_axis


# The type of an iterator over a set or frozenset: its order is arbitrary.
_SET_ITERATOR = type(iter(set()))


def _is_scipy_sparse(x: Any) -> bool:
    """Whether x is a scipy sparse matrix or array, without importing scipy.sparse.

    An object of one of its classes can only exist once scipy.sparse has been
    imported, so a module that is not loaded means x is not sparse.
    """
    sparse = sys.modules.get("scipy.sparse")
    return sparse is not None and bool(sparse.issparse(x))


def readable_input(x: Any) -> Any:
    """Check that x can be read as numbers in order, and make np.asarray able to.

    Arrays, lists, tuples, scalars, memoryviews and objects with an __array__
    protocol (a pandas Series, an array from another library) are returned
    unchanged: numpy reads them directly. Any other iterable - a range, a
    deque, a generator, a map object, dict.values() - is read into a list:
    np.asarray would wrap it in a 0-d object array. An iterator can be read only once, so callers read each
    input once and keep the result.

    Raises:
        TypeError: For scipy sparse matrices and arrays, which are not
            supported yet; for strings and bytes, which are text; for sets,
            mappings, their key and item views and iterators over a set,
            which have no order to pair their elements with another
            vector's; and for anything that is not iterable at all.
    """
    # Checked first: a sparse matrix is iterable, row by row, and reading
    # it into a list fails later with a message about something else.
    if _is_scipy_sparse(x):
        raise TypeError(
            f"Unsupported input type: {type(x).__name__}. Sparse matrices are "
            "not supported yet; convert one with its toarray() method first."
        )
    if isinstance(x, (np.ndarray, list, tuple, int, float, np.number, np.bool_, memoryview)) \
            or hasattr(x, "__array__"):
        return x
    if isinstance(x, (str, bytes, Set, Mapping)) or type(x) is _SET_ITERATOR \
            or not isinstance(x, Iterable):
        raise TypeError(
            f"Unsupported input type: {type(x).__name__}. Use a numpy array, "
            "a list, tuple or range, an iterator of numbers, a scalar, or any "
            "object numpy can convert."
        )
    return list(x)


def normalize_input(x: Any) -> np.ndarray:
    """Normalize input to numpy array (no file support).

    Boolean arrays are widened to float here. They are a reasonable way to hand
    over binary data, but numpy refuses to subtract them - "numpy boolean
    subtract, the `-` operator, is not supported" - so every metric that takes a
    difference failed on them with a message about operators rather than about
    the input. The values are unchanged, and the binary metrics convert back to
    bool immediately afterwards.

    Any ordered iterable of numbers is accepted (see readable_input).
    """
    if isinstance(x, (int, float, np.number, np.bool_)):
        # Falls through to the conversion below, which a bool scalar needs.
        x = np.array([x])
    elif isinstance(x, (list, tuple)):
        x = np.array(x)
    elif not isinstance(x, np.ndarray):
        x = np.asarray(readable_input(x))

    return x.astype(np.float64) if x.dtype == np.bool_ else x


def get_computation_mode(x: np.ndarray, y: np.ndarray | None = None, axis: int = 0) -> str:
    """Determine computation mode based on inputs and axis."""
    validate_axis(axis)
    
    if y is None:
        # Pairwise mode
        return "pairwise"
    
    if axis == 0:
        # Traditional row-based computation
        if x.ndim == 1 and y.ndim == 1:
            return "point_to_point"
        elif x.ndim == 1 and y.ndim == 2:
            return "point_to_array"
        elif x.ndim == 2 and y.ndim == 1:
            return "array_to_point"
        elif x.ndim == 2 and y.ndim == 2:
            return "array_to_array"
    else:  # axis == 1
        # Column-based computation
        if x.ndim == 1 and y.ndim == 1:
            return "vector_to_vector"  # Single sample comparison
        elif x.ndim == 2 and y.ndim == 2:
            return "column_to_column"  # Feature-wise distances
        else:
            raise ValueError(f"Unsupported input dimensions for axis=1: {x.shape} vs {y.shape}")
    
    raise ValueError("Unsupported input dimensions")


def prepare_axis_computation(x: np.ndarray, y: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Prepare arrays for axis-specific computation."""
    validate_axis(axis)
    
    if axis == 1:
        # For axis=1, we want to compute distances between columns
        # Transpose both arrays so we can use row-based logic
        if x.ndim == 2:
            x = x.T
        if y.ndim == 2:
            y = y.T
    
    return x, y


def prepare_pairwise_computation(x: np.ndarray, axis: int) -> tuple[np.ndarray, bool]:
    """
    Prepare data for pairwise distance computation.
    
    Args:
        x: Input array
        axis: Axis along which to compute (0=rows, 1=columns)
        
    Returns:
        Tuple of (prepared_array, is_trivial)
        - prepared_array: Transposed if needed
        - is_trivial: True if result should be [[0.0]] (1D input case)
    """
    validate_axis(axis)
    
    if axis == 1 and x.ndim == 2:
        x = x.T
    if x.ndim == 1:
        return x, True  # Trivial case - return [[0.0]]
    return x, False