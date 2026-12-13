# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The dynamic programs of the time-series measures, written two ways.

Each measure fills an (n + 1) x (m + 1) table in which a cell depends on its
left, upper and upper-left neighbours. The loop version goes row by row,
keeping two rows; numba compiles it when installed. The numpy version goes
one anti-diagonal at a time, since the cells of an anti-diagonal depend only
on the two before it, and is used without numba.

Both do the same arithmetic in the same order (the minimum of three
neighbours is an exact selection, sums are taken over the variables in
order, and running sums left to right), so they give the same floats, not
merely close ones. The tests compare them.

Series arrive as C-contiguous float64 arrays of shape (n, d): n observations
of d variables, every value finite.
"""

import math
from collections.abc import Iterator

import numpy as np

from ..utils import compiled
from ..utils.compiled import jit

#: band value meaning "no window": every cell of the table is allowed.
NO_BAND = -1


# --- Local costs -------------------------------------------------------------

def _cost_loop(x: np.ndarray, i: int, y: np.ndarray, j: int, squared: bool) -> float:
    """Euclidean distance between x[i] and y[j], or its square."""
    if not squared and x.shape[1] == 1:
        return abs(x[i, 0] - y[j, 0])
    acc = 0.0
    for k in range(x.shape[1]):
        t = x[i, k] - y[j, k]
        acc += t * t
    return acc if squared else math.sqrt(acc)


_cost = jit(_cost_loop)


def _costs(x: np.ndarray, i: np.ndarray, y: np.ndarray, j: np.ndarray,
           squared: bool) -> np.ndarray:
    """_cost for arrays of index pairs, with the same operations."""
    if not squared and x.shape[1] == 1:
        return np.abs(x[i, 0] - y[j, 0])
    acc = np.zeros(len(i))
    for k in range(x.shape[1]):
        t = x[i, k] - y[j, k]
        acc += t * t
    return acc if squared else np.sqrt(acc)


def gap_costs(series: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """The Euclidean distance of each observation from the gap value g, for ERP."""
    g = np.broadcast_to(gap, (1, series.shape[1]))
    index = np.arange(len(series))
    return _costs(series, index, np.ascontiguousarray(g), np.zeros_like(index), False)


def _diagonals(n: int, m: int, band: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The cells (i, j), 1-based, of each anti-diagonal of the table in order."""
    for k in range(2, n + m + 1):
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        if band >= 0:
            keep = np.abs(i - j) <= band
            i, j = i[keep], j[keep]
        yield i, j


def _bounds(i: int, m: int, band: int) -> tuple[int, int]:
    if band < 0:
        return 1, m
    return max(1, i - band), min(m, i + band)


_bounds_compiled = jit(_bounds)


# --- Dynamic time warping ------------------------------------------------------

def _dtw_loop(x: np.ndarray, y: np.ndarray, band: int) -> float:
    n, m = x.shape[0], y.shape[0]
    previous = np.full(m + 1, np.inf)
    previous[0] = 0.0
    current = np.empty(m + 1)
    for i in range(1, n + 1):
        current[:] = np.inf
        lo, hi = _bounds_compiled(i, m, band)
        for j in range(lo, hi + 1):
            best = previous[j - 1]
            if previous[j] < best:
                best = previous[j]
            if current[j - 1] < best:
                best = current[j - 1]
            current[j] = _cost(x, i - 1, y, j - 1, True) + best
        previous, current = current, previous
    return math.sqrt(previous[m])


def _dtw_numpy(x: np.ndarray, y: np.ndarray, band: int) -> float:
    n, m = len(x), len(y)
    table = np.full((n + 1, m + 1), np.inf)
    table[0, 0] = 0.0
    for i, j in _diagonals(n, m, band):
        best = np.minimum(np.minimum(table[i - 1, j - 1], table[i - 1, j]), table[i, j - 1])
        table[i, j] = _costs(x, i - 1, y, j - 1, True) + best
    return math.sqrt(table[n, m])


_dtw_compiled = jit(_dtw_loop)


def dtw(x: np.ndarray, y: np.ndarray, band: int) -> float:
    """sqrt of the least sum of squared costs along a warping path within the band."""
    if compiled.HAVE_NUMBA:
        return float(_dtw_compiled(x, y, band))
    return _dtw_numpy(x, y, band)


# --- Discrete Frechet distance -------------------------------------------------

def _frechet_loop(x: np.ndarray, y: np.ndarray) -> float:
    n, m = x.shape[0], y.shape[0]
    previous = np.full(m + 1, np.inf)
    previous[0] = 0.0
    current = np.empty(m + 1)
    for i in range(1, n + 1):
        current[0] = np.inf
        for j in range(1, m + 1):
            best = previous[j - 1]
            if previous[j] < best:
                best = previous[j]
            if current[j - 1] < best:
                best = current[j - 1]
            cost = _cost(x, i - 1, y, j - 1, False)
            current[j] = cost if cost > best else best
        previous, current = current, previous
    return float(previous[m])


def _frechet_numpy(x: np.ndarray, y: np.ndarray) -> float:
    n, m = len(x), len(y)
    table = np.full((n + 1, m + 1), np.inf)
    table[0, 0] = 0.0
    for i, j in _diagonals(n, m, NO_BAND):
        best = np.minimum(np.minimum(table[i - 1, j - 1], table[i - 1, j]), table[i, j - 1])
        table[i, j] = np.maximum(_costs(x, i - 1, y, j - 1, False), best)
    return float(table[n, m])


_frechet_compiled = jit(_frechet_loop)


def discrete_frechet(x: np.ndarray, y: np.ndarray) -> float:
    """The least, over couplings, of the largest cost between coupled observations."""
    if compiled.HAVE_NUMBA:
        return float(_frechet_compiled(x, y))
    return _frechet_numpy(x, y)


# --- Edit distance with real penalty -------------------------------------------

def _erp_loop(x: np.ndarray, y: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> float:
    n, m = x.shape[0], y.shape[0]
    previous = np.empty(m + 1)
    previous[0] = 0.0
    for j in range(1, m + 1):
        previous[j] = previous[j - 1] + gy[j - 1]
    current = np.empty(m + 1)
    for i in range(1, n + 1):
        current[0] = previous[0] + gx[i - 1]
        for j in range(1, m + 1):
            best = previous[j - 1] + _cost(x, i - 1, y, j - 1, False)
            deletion = previous[j] + gx[i - 1]
            if deletion < best:
                best = deletion
            insertion = current[j - 1] + gy[j - 1]
            if insertion < best:
                best = insertion
            current[j] = best
        previous, current = current, previous
    return float(previous[m])


def _erp_numpy(x: np.ndarray, y: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> float:
    n, m = len(x), len(y)
    table = np.empty((n + 1, m + 1))
    table[0, 0] = 0.0
    table[0, 1:] = np.cumsum(gy)
    table[1:, 0] = np.cumsum(gx)
    for i, j in _diagonals(n, m, NO_BAND):
        match = table[i - 1, j - 1] + _costs(x, i - 1, y, j - 1, False)
        deletion = table[i - 1, j] + gx[i - 1]
        insertion = table[i, j - 1] + gy[j - 1]
        table[i, j] = np.minimum(np.minimum(match, deletion), insertion)
    return float(table[n, m])


_erp_compiled = jit(_erp_loop)


def erp(x: np.ndarray, y: np.ndarray, gap: np.ndarray) -> float:
    """The least cost of aligning x and y, a gap costing its distance from the gap value."""
    gx, gy = gap_costs(x, gap), gap_costs(y, gap)
    if compiled.HAVE_NUMBA:
        return float(_erp_compiled(x, y, gx, gy))
    return _erp_numpy(x, y, gx, gy)


# --- Longest common subsequence of real-valued series ---------------------------

def _lcss_loop(x: np.ndarray, y: np.ndarray, epsilon: float, band: int) -> float:
    n, m = x.shape[0], y.shape[0]
    previous = np.zeros(m + 1)
    current = np.zeros(m + 1)
    for i in range(1, n + 1):
        current[0] = 0.0
        for j in range(1, m + 1):
            if (band < 0 or abs(i - j) <= band) and _cost(x, i - 1, y, j - 1, False) <= epsilon:
                current[j] = previous[j - 1] + 1.0
            elif previous[j] > current[j - 1]:
                current[j] = previous[j]
            else:
                current[j] = current[j - 1]
        previous, current = current, previous
    return float(previous[m])


def _lcss_numpy(x: np.ndarray, y: np.ndarray, epsilon: float, band: int) -> float:
    n, m = len(x), len(y)
    table = np.zeros((n + 1, m + 1))
    for i, j in _diagonals(n, m, NO_BAND):
        match = _costs(x, i - 1, y, j - 1, False) <= epsilon
        if band >= 0:
            match &= np.abs(i - j) <= band
        table[i, j] = np.where(match, table[i - 1, j - 1] + 1.0,
                               np.maximum(table[i - 1, j], table[i, j - 1]))
    return float(table[n, m])


_lcss_compiled = jit(_lcss_loop)


def lcss(x: np.ndarray, y: np.ndarray, epsilon: float, band: int) -> float:
    """The length of the longest common subsequence, observations matching within epsilon."""
    if compiled.HAVE_NUMBA:
        return float(_lcss_compiled(x, y, epsilon, band))
    return _lcss_numpy(x, y, epsilon, band)
