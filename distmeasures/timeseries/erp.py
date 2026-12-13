# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Edit distance with real penalty (Chen and Ng 2004).

An edit distance for real-valued series: matching observation x_i with y_j
costs the distance between them, and leaving an observation unmatched (a
gap) costs its distance from a fixed gap value g, 0 by default. ERP is the
least total cost of turning one series into the other. Unlike dynamic time
warping it is a metric, because the gap cost is measured from one fixed
point.
"""

from typing import Any

import numpy as np

from . import _kernels
from ._series import TimeSeriesDistance


def _gap_vector(gap: Any) -> np.ndarray:
    try:
        vector = np.atleast_1d(np.asarray(gap, dtype=np.float64))
    except (TypeError, ValueError):
        raise ValueError(f"gap must be a number or a vector of numbers, got {gap!r}") from None
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"gap must be a finite number, or a finite vector with one value "
                         f"per variable, got {gap!r}")
    return vector


class ERPDistance(TimeSeriesDistance):
    """Edit distance with real penalty between time series.

    Formula: ERP(i, j) = min(ERP(i-1, j-1) + ||x_i - y_j||, ERP(i-1, j) + ||x_i - g||,
                             ERP(i, j-1) + ||y_j - g||)

    Examples:
        >>> ERPDistance().compute([1, 2, 3], [1, 3])
        2.0
    """

    @property
    def name(self) -> str:
        return "erp"

    def compute(self, x: Any, y: Any = None, axis: int = 0,
                gap: float | Any = 0.0) -> float | np.ndarray:
        """Edit distance with real penalty.

        Args:
            x: A time series, or a collection of series for the pairwise matrix.
            y: A second time series, or None for pairwise mode.
            axis: Retained for interface consistency.
            gap: The gap value g: a number, or one value per variable.

        Returns:
            A float for two series, an (n, n) matrix for a collection.
        """
        return self._compute(x, y, {"gap": _gap_vector(gap)})

    def _pair(self, x: np.ndarray, y: np.ndarray, gap: np.ndarray | None = None) -> float:
        gap = np.zeros(1) if gap is None else gap
        if gap.size not in (1, x.shape[1]):
            raise ValueError(f"gap has {gap.size} values for series of {x.shape[1]} variables")
        return _kernels.erp(x, y, gap)


def erp_distance(x: Any, y: Any = None, axis: int = 0,
                 gap: float | Any = 0.0) -> float | np.ndarray:
    """Edit distance with real penalty between time series.

    Args:
        x: A time series, or a collection of series for the pairwise matrix.
        y: A second time series, or None for pairwise mode.
        axis: Retained for interface consistency.
        gap: The gap value g (default 0): an unmatched observation costs its
            distance from g. A number, or one value per variable.

    Returns:
        A float for two series, an (n, n) matrix for a collection.

    Examples:
        >>> erp_distance([1, 2, 3], [1, 3])
        2.0
        >>> erp_distance([1, 2, 3], [1, 3], gap=2)
        0.0
    """
    return ERPDistance().compute(x, y, axis, gap=gap)
