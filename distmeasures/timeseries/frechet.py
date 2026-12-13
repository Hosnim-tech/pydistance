# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Discrete Frechet distance (Eiter and Mannila 1994).

Two walkers traverse the two series (curves) from start to end, each moving
forward or pausing, never back. The discrete Frechet distance is the
shortest leash that lets them do so: the least, over all such couplings, of
the largest distance between coupled observations. Where dynamic time
warping adds up the costs along an alignment, the Frechet distance keeps
only the worst one, so it measures the largest deviation between the shapes
of two trajectories.

It satisfies the triangle inequality, but a repeated observation is free, so
different series can be at distance 0: a pseudometric.
"""

from typing import Any

import numpy as np

from . import _kernels
from ._series import TimeSeriesDistance


class DiscreteFrechetDistance(TimeSeriesDistance):
    """Discrete Frechet distance between time series or curves.

    Formula: F(i, j) = max(||x_i - y_j||, min(F(i-1, j), F(i-1, j-1), F(i, j-1)))

    Examples:
        >>> DiscreteFrechetDistance().compute([[0, 0], [1, 0], [2, 0]], [[0, 1], [2, 1]])
        1.4142135623730951
    """

    @property
    def name(self) -> str:
        return "discrete_frechet"

    def compute(self, x: Any, y: Any = None, axis: int = 0) -> float | np.ndarray:
        """Discrete Frechet distance.

        Args:
            x: A series or curve (2-D, one row per point), or a collection of
                them for the pairwise matrix.
            y: A second series, or None for pairwise mode.
            axis: Retained for interface consistency.

        Returns:
            A float for two series, an (n, n) matrix for a collection.
        """
        return self._compute(x, y, {})

    def _pair(self, x: np.ndarray, y: np.ndarray) -> float:
        return _kernels.discrete_frechet(x, y)


def discrete_frechet_distance(x: Any, y: Any = None, axis: int = 0) -> float | np.ndarray:
    """Discrete Frechet distance between time series or curves.

    Args:
        x: A series or curve (2-D, one row per point), or a collection of them
            for the pairwise matrix.
        y: A second series, or None for pairwise mode.
        axis: Retained for interface consistency.

    Returns:
        A float for two series, an (n, n) matrix for a collection.

    Examples:
        >>> discrete_frechet_distance([[0, 0], [1, 0], [2, 0]], [[0, 1], [2, 1]])
        1.4142135623730951
        >>> discrete_frechet_distance([0, 0, 1], [0, 1])
        0.0
    """
    return DiscreteFrechetDistance().compute(x, y, axis)
