# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Dynamic time warping (Sakoe and Chiba 1978).

Two series that follow the same course at different speeds, or shifted in
time, are far apart point by point. Dynamic time warping aligns them first:
it matches each observation of one series with one or more of the other, in
time order, so that the sum of squared differences along the matching (the
warping path) is as small as possible, and reports the square root of that
sum. This is the definition used by tslearn and dtaidistance; with
window=0, two series of the same length are matched step by step and the
result is their Euclidean distance.

The Sakoe-Chiba window limits how far the alignment may stray from the
diagonal: observation i may be matched with observation j only when
|i - j| <= window. For series of different lengths the window is widened to
their difference in length, the least that still allows an alignment.

Not a metric: the triangle inequality can fail, and a repeated observation
costs nothing, so different series can be at distance 0.
"""

from typing import Any

import numpy as np

from . import _kernels
from ._series import TimeSeriesDistance, check_window


class DTWDistance(TimeSeriesDistance):
    """Dynamic time warping distance between time series.

    Formula: DTW(x, y) = sqrt(min over warping paths P of sum_{(i,j) in P} ||x_i - y_j||^2)

    Examples:
        >>> DTWDistance().compute([0, 1, 2, 3], [0, 0, 1, 2, 3])
        0.0
    """

    @property
    def name(self) -> str:
        return "dtw"

    def compute(self, x: Any, y: Any = None, axis: int = 0,
                window: int | None = None) -> float | np.ndarray:
        """Dynamic time warping distance.

        Args:
            x: A time series (1-D, or 2-D with one row per time step), or a
                collection of series for the pairwise matrix.
            y: A second time series, or None for pairwise mode.
            axis: Retained for interface consistency; series run along rows.
            window: Sakoe-Chiba window in time steps, or None for none.

        Returns:
            A float for two series, an (n, n) matrix for a collection.
        """
        return self._compute(x, y, {"window": check_window(window)})

    def _pair(self, x: np.ndarray, y: np.ndarray, window: int = _kernels.NO_BAND) -> float:
        band = window if window == _kernels.NO_BAND else max(window, abs(len(x) - len(y)))
        return _kernels.dtw(x, y, band)


def dtw_distance(x: Any, y: Any = None, axis: int = 0,
                 window: int | None = None) -> float | np.ndarray:
    """Dynamic time warping distance between time series.

    The square root of the least sum of squared differences over all
    alignments of the two series in time order. The series may differ in
    length; multivariate series are 2-D with one row per time step.

    Args:
        x: A time series, or a collection of series for the pairwise matrix.
        y: A second time series, or None for pairwise mode.
        axis: Retained for interface consistency.
        window: Sakoe-Chiba window: observations i and j may be matched only
            when |i - j| <= window (widened to the difference in length).
            None allows every alignment.

    Returns:
        A float for two series, an (n, n) matrix for a collection.

    Examples:
        >>> dtw_distance([0, 1, 2, 3], [0, 0, 1, 2, 3])
        0.0
        >>> dtw_distance([0, 1, 2], [1, 2, 3], window=0)
        1.7320508075688772
    """
    return DTWDistance().compute(x, y, axis, window=window)
