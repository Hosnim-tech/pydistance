# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""What the sample measures accept, and the shape of two of them.

A sample is n observations of d variables, drawn from a distribution: a 1-D
array-like of n numbers, or 2-D with one row per observation. The measures
here compare the distributions two samples come from, so the order of the
rows does not matter and the samples may differ in size. The input rules are
those of utils.observations, which the time-series measures share.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ..utils.observations import ObservationsDistance


class SampleDistance(ObservationsDistance):
    """A measure between two samples, computed by _pair on (n, d) arrays."""

    noun = "sample"
    plural = "samples"
    row = "observation"


class SelfTermDistance(SampleDistance):
    """A sample measure built from a term of each sample alone and one of the pair.

    Energy distance and MMD average a function over all pairs of observations
    within x, within y, and across. In a pairwise or cross matrix each
    sample's own term is computed once, not once per pair; the single
    comparison computes the same terms the same way, so the values agree to
    the last bit.
    """

    #: The average over pairs of observations within one sample, and across two,
    #: with the measure's parameters as keywords.
    _self_term: Callable[..., float]
    _cross_term: Callable[..., float]

    def _combine(self, xx: float, yy: float, xy: float) -> float:
        raise NotImplementedError  # pragma: no cover - every subclass defines it

    def _params(self, **options: Any) -> dict[str, Any]:
        """The measure's options, checked, as _pair receives them."""
        raise NotImplementedError  # pragma: no cover - every subclass defines it

    def _pair(self, x: np.ndarray, y: np.ndarray, **params: Any) -> float:
        return self._combine(self._self_term(x, **params), self._self_term(y, **params),
                             self._cross_term(x, y, **params))

    def _matrix(self, X: list[np.ndarray], Y: list[np.ndarray] | None,
                params: dict[str, Any]) -> np.ndarray:
        """Every item of X against every item of Y (X itself when Y is None)."""
        def usable(item: np.ndarray) -> bool:
            return item.size > 0 and bool(np.isfinite(item).all())

        own_x = [self._self_term(a, **params) if usable(a) else None for a in X]
        own_y = own_x if Y is None else [self._self_term(b, **params) if usable(b) else None
                                         for b in Y]
        Y = X if Y is None else Y
        result = np.empty((len(X), len(Y)))
        for i, a in enumerate(X):
            for j, b in enumerate(Y):
                xx, yy = own_x[i], own_y[j]
                if xx is None or yy is None or a.shape[1] != b.shape[1]:
                    result[i, j] = self._value(a, b, params)
                else:
                    result[i, j] = self._combine(xx, yy, self._cross_term(a, b, **params)) + 0.0
        return result

    def _pairwise(self, items: list[np.ndarray], params: dict[str, Any]) -> np.ndarray:
        return self._matrix(items, None, params)

    def _compute_cross_items(self, X: list, Y: list, **options: Any) -> np.ndarray:
        """The cross matrix between two collections, used by cross_distance."""
        params = self._params(**options)
        return self._matrix([self.as_item(a, "each of the samples") for a in X],
                            [self.as_item(b, "each of the samples") for b in Y], params)
