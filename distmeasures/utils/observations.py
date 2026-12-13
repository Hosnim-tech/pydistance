# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Items made of observations: time series and samples.

A time series and a sample are both n observations of d variables: a 1-D
array-like of n numbers, or a 2-D array-like with one row per observation.
Two items may have different numbers of observations but must have the same
number of variables. The time-series measures read the rows in order; the
sample measures treat them as draws from a distribution.

Like the measures on strings, these compare two items, or every pair of a
collection: compute(x, y) gives one number, compute(collection) the pairwise
matrix. A collection is a list of items (of any sizes), a 2-D array whose
rows are univariate items of one size, or a 3-D array of multivariate ones.
cross_distance() compares two collections.
"""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np

from ..base import BaseDistance


class ObservationsDistance(BaseDistance):
    """A measure between two items of observations, computed by _pair on (n, d) arrays.

    Subclasses name what they compare (noun, plural, row) and define name and
    _pair(x, y, **params); compute() handles the input rules above, empty and
    non-finite items, and the pairwise matrix.
    """

    #: What one item is called, what several are called, and what a row is.
    noun = "item"
    plural = "items"
    row = "observation"

    #: The measure between two (n, d) arrays, with its parameters as keywords.
    _pair: Callable[..., float]

    def as_item(self, values: Any, label: str = "x") -> np.ndarray:
        """One item as a C-contiguous float64 array of shape (n, d).

        Raises:
            TypeError: For a string.
            ValueError: For anything that is not 1-D or 2-D numbers.
        """
        if isinstance(values, (str, bytes)):
            raise TypeError(f"{label} must be a numeric {self.noun}, not "
                            f"{type(values).__name__}; the text measures compare strings.")
        try:
            item = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{label} must be a {self.noun} of numbers: a 1-D sequence, or "
                             f"2-D with one row per {self.row} ({error})") from None
        if item.ndim == 1:
            item = item[:, np.newaxis]
        if item.ndim != 2:
            raise ValueError(f"{label} must be a {self.noun}: 1-D (n observations) or 2-D "
                             f"(n observations of d variables), got {item.ndim} dimensions. "
                             f"For a collection of {self.plural}, pass it alone for the "
                             "pairwise matrix, or use cross_distance().")
        return np.ascontiguousarray(item)

    def as_collection(self, values: Any) -> list[np.ndarray]:
        """A collection of items as a list of (n_i, d) arrays."""
        each = f"each of the {self.plural}"
        if isinstance(values, np.ndarray):
            if values.ndim in (2, 3):
                return [self.as_item(item, each) for item in values]
            raise ValueError(f"A collection of {self.plural} as an array must be 2-D (one "
                             f"univariate {self.noun} per row) or 3-D, got {values.ndim} "
                             "dimensions.")
        if isinstance(values, (str, bytes)):
            raise TypeError(f"Pairwise mode takes a collection of {self.plural}, not a string.")
        items = list(values)
        if items and all(np.ndim(item) == 0 for item in items):
            raise ValueError(f"Pairwise mode takes a collection of {self.plural}, and this is "
                             f"a single {self.noun} of numbers; pass y to compare two.")
        return [self.as_item(item, each) for item in items]

    def _compute(self, x: Any, y: Any, params: dict[str, Any]) -> float | np.ndarray:
        if y is None:
            return self._pairwise(self.as_collection(x), params)
        return self._value(self.as_item(x, "x"), self.as_item(y, "y"), params)

    def _value(self, x: np.ndarray, y: np.ndarray, params: dict[str, Any]) -> float:
        if x.shape[1] != y.shape[1]:
            raise ValueError(f"The {self.plural} must have the same number of variables: "
                             f"{x.shape[1]} != {y.shape[1]}")
        if x.size == 0 or y.size == 0:
            warnings.warn(f"An empty {self.noun} has no {self.name}. Returning NaN.",
                          UserWarning, stacklevel=4)
            return np.nan
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return np.nan
        return float(self._pair(x, y, **params)) + 0.0

    def _pairwise(self, items: list[np.ndarray], params: dict[str, Any]) -> np.ndarray:
        n = len(items)
        result = np.empty((n, n))
        for i in range(n):
            for j in range(i, n):
                result[i, j] = result[j, i] = self._value(items[i], items[j], params)
        return result


def checked_number(value: Any, label: str, positive: bool = False) -> float:
    """A finite, non-negative (or positive) real parameter."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number, got {value!r}") from None
    if not np.isfinite(number) or number < 0 or (positive and number == 0):
        kind = "positive" if positive else "non-negative"
        raise ValueError(f"{label} must be a finite {kind} number, got {value!r}")
    return number
