# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Longest common subsequence distance for real-valued time series (Vlachos et al. 2002).

Two observations match when they are within epsilon of each other (in
Euclidean distance, for multivariate series) and, with a window, when their
time steps differ by at most window. LCSS is the length of the longest
sequence of matches in time order; unmatched observations are skipped
rather than paid for, which makes the measure robust to outliers and noise.
The distance is

    d(x, y) = 1 - LCSS(x, y) / min(|x|, |y|),

0 when the shorter series matches entirely, 1 when nothing matches. Not a
metric.
"""

from typing import Any

import numpy as np

from . import _kernels
from ._series import TimeSeriesDistance, check_window, checked_number


class LCSSDistance(TimeSeriesDistance):
    """LCSS distance between time series.

    Formula: d(x, y) = 1 - LCSS_epsilon,window(x, y) / min(|x|, |y|)

    Examples:
        >>> LCSSDistance().compute([0, 1, 2], [0, 5, 2], epsilon=0.5)
        0.33333333333333337
    """

    @property
    def name(self) -> str:
        return "lcss"

    def compute(self, x: Any, y: Any = None, axis: int = 0, epsilon: float = 1.0,
                window: int | None = None) -> float | np.ndarray:
        """LCSS distance.

        Args:
            x: A time series, or a collection of series for the pairwise matrix.
            y: A second time series, or None for pairwise mode.
            axis: Retained for interface consistency.
            epsilon: Largest difference at which two observations match.
            window: Largest difference in time steps at which two
                observations may match, or None for any.

        Returns:
            A float in [0, 1] for two series, an (n, n) matrix for a collection.
        """
        params = {"epsilon": checked_number(epsilon, "epsilon"), "window": check_window(window)}
        return self._compute(x, y, params)

    def _pair(self, x: np.ndarray, y: np.ndarray, epsilon: float = 1.0,
              window: int = _kernels.NO_BAND) -> float:
        common = _kernels.lcss(x, y, epsilon, window)
        return 1.0 - common / min(len(x), len(y))


def lcss_distance(x: Any, y: Any = None, axis: int = 0, epsilon: float = 1.0,
                  window: int | None = None) -> float | np.ndarray:
    """LCSS distance between time series: 1 - LCSS / min(|x|, |y|).

    Args:
        x: A time series, or a collection of series for the pairwise matrix.
        y: A second time series, or None for pairwise mode.
        axis: Retained for interface consistency.
        epsilon: Largest difference at which two observations match; choose
            it on the scale of the data (a fraction of its standard deviation).
        window: Largest difference in time steps at which two observations
            may match, or None for any.

    Returns:
        A float in [0, 1] for two series, an (n, n) matrix for a collection.

    Examples:
        >>> lcss_distance([0, 1, 2], [0, 5, 2], epsilon=0.5)
        0.33333333333333337
        >>> lcss_distance([1, 2, 3], [1.1, 2.1, 3.1, 9], epsilon=0.2)
        0.0
    """
    return LCSSDistance().compute(x, y, axis, epsilon=epsilon, window=window)
