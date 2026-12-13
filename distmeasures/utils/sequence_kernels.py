# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Compiled kernels for the edit distances on sequences.

The edit distance, the Damerau-Levenshtein (optimal string alignment)
distance and the longest common subsequence fill a table cell by cell, which
is slow in Python for long sequences. With numba installed, each pair of
sequences is encoded as two integer arrays (equal elements get equal codes)
and the same recurrence runs compiled. The arithmetic is the same as in the
Python loops of structure_utils, so the results are the same floats.

Sequences whose elements cannot be encoded (unhashable ones, or a value not
equal to itself, such as NaN, which a code would make equal to itself) keep
the Python loop.
"""

from typing import Any

import numpy as np

from . import compiled
from .compiled import jit


def encode_pair(x: list, y: list) -> tuple[np.ndarray, np.ndarray] | None:
    """x and y as integer codes, equal codes for equal elements; None when numba is off
    or the elements cannot be encoded faithfully."""
    if not compiled.HAVE_NUMBA:
        return None
    codes: dict[Any, int] = {}
    try:
        xs = np.fromiter((codes.setdefault(e, len(codes)) for e in x), dtype=np.int64, count=len(x))
        ys = np.fromiter((codes.setdefault(e, len(codes)) for e in y), dtype=np.int64, count=len(y))
    except TypeError:
        return None
    if any(bool(key != key) for key in codes):
        return None
    return xs, ys


def _edit_loop(x: np.ndarray, y: np.ndarray, insert_cost: float, delete_cost: float,
               substitute_cost: float) -> float:
    n, m = x.shape[0], y.shape[0]
    previous = np.zeros(m + 1)
    current = np.zeros(m + 1)
    for j in range(m + 1):
        previous[j] = j * insert_cost
    for i in range(1, n + 1):
        current[0] = i * delete_cost
        for j in range(1, m + 1):
            if x[i - 1] == y[j - 1]:
                current[j] = previous[j - 1]
            else:
                best = previous[j] + delete_cost
                insertion = current[j - 1] + insert_cost
                if insertion < best:
                    best = insertion
                substitution = previous[j - 1] + substitute_cost
                if substitution < best:
                    best = substitution
                current[j] = best
        previous, current = current, previous
    return float(previous[m])


def _osa_loop(x: np.ndarray, y: np.ndarray, insert_cost: float, delete_cost: float,
              substitute_cost: float, transpose_cost: float) -> float:
    n, m = x.shape[0], y.shape[0]
    table = np.zeros((n + 1, m + 1))
    for i in range(n + 1):
        table[i, 0] = i * delete_cost
    for j in range(m + 1):
        table[0, j] = j * insert_cost
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0.0 if x[i - 1] == y[j - 1] else substitute_cost
            best = table[i - 1, j] + delete_cost
            insertion = table[i, j - 1] + insert_cost
            if insertion < best:
                best = insertion
            substitution = table[i - 1, j - 1] + cost
            if substitution < best:
                best = substitution
            if i > 1 and j > 1 and x[i - 1] == y[j - 2] and x[i - 2] == y[j - 1]:
                transposition = table[i - 2, j - 2] + transpose_cost
                if transposition < best:
                    best = transposition
            table[i, j] = best
    return float(table[n, m])


def _lcs_loop(x: np.ndarray, y: np.ndarray) -> int:
    n, m = x.shape[0], y.shape[0]
    previous = np.zeros(m + 1, dtype=np.int64)
    current = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        current[0] = 0
        for j in range(1, m + 1):
            if x[i - 1] == y[j - 1]:
                current[j] = previous[j - 1] + 1
            elif previous[j] > current[j - 1]:
                current[j] = previous[j]
            else:
                current[j] = current[j - 1]
        previous, current = current, previous
    return int(previous[m])


edit_compiled = jit(_edit_loop)
osa_compiled = jit(_osa_loop)
lcs_compiled = jit(_lcs_loop)
