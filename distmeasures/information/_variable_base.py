# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Shared computation modes for measures between two discrete variables."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from ..base import BaseDistance
from ..utils import (
    validate_array_shapes,
    validate_point_to_array_dimensions,
    prepare_pairwise_computation,
)


class DiscreteVariableMeasure(BaseDistance):
    """Base for mutual information, joint entropy and variation of information.

    Each of these compares two discrete variables, and a variable is a 1-D
    array of paired samples: x[k] and y[k] are observed together. The four
    computation modes then follow the same convention as every other metric:

    - point-to-point: two 1-D arrays of samples -> float
    - point-to-array: one variable against each row of a 2-D array -> (n,)
    - array-to-array: row i of x against row i of y -> (n,)
    - pairwise: every pair of rows of x -> (n, n)

    axis=1 reads each column as a variable instead, which is the layout of a
    data matrix with samples in rows and variables in columns.
    """

    if TYPE_CHECKING:
        # The measure between two 1-D arrays of samples, defined by each
        # subclass with its own keyword arguments (base, normalize). Declared
        # as Callable[..., float] so each signature is checked where it is
        # written, as BaseDistance does for its _compute_* methods.
        _pair: Callable[..., float]

    def _prepare(self, x, y, axis, mode):
        for arr in (x, y):
            if arr is not None and arr.ndim > 2:
                raise ValueError(
                    f"{self.name} takes 1-D or 2-D arrays, got shape {arr.shape}"
                )
        return x, y

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> float:
        return self._pair(x, y, **kwargs)

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                                **kwargs: Any) -> np.ndarray:
        validate_point_to_array_dimensions(point, array)
        return np.array([self._pair(point, row, **kwargs) for row in array], dtype=np.float64)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> np.ndarray:
        validate_array_shapes(x, y)
        return np.array([self._pair(a, b, **kwargs) for a, b in zip(x, y)], dtype=np.float64)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0, **kwargs: Any) -> np.ndarray:
        x, single = prepare_pairwise_computation(x, axis)
        if single:
            x = x[np.newaxis, :]
        n = x.shape[0]
        result = np.empty((n, n), dtype=np.float64)
        # The diagonal goes through _pair like every other entry: I(X; X) is
        # H(X), not 0, and the matrix must agree with point-to-point calls.
        for i in range(n):
            for j in range(i, n):
                result[i, j] = result[j, i] = self._pair(x[i], x[j], **kwargs)
        return result
