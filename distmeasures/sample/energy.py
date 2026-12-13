# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The energy distance between two samples (Szekely and Rizzo 2013).

If X and X' are drawn from one distribution and Y and Y' from another,

    D^2 = 2 E||X - Y|| - E||X - X'|| - E||Y - Y'||

is zero exactly when the two distributions are the same: observations of
different samples are no further apart, on average, than observations of
the same one. The expectations are taken over the two samples (all pairs,
each observation with itself included), and the distance is D, the square
root. For one variable this is scipy.stats.energy_distance; here the
variables may be several.
"""

from typing import Any

import numpy as np

from ._samples import SelfTermDistance


class EnergyDistance(SelfTermDistance):
    """Energy distance between two samples.

    Formula: D(x, y) = sqrt(2 E||X - Y|| - E||X - X'|| - E||Y - Y'||)

    Examples:
        >>> EnergyDistance().compute([0, 1], [0, 1])
        0.0
    """

    @property
    def name(self) -> str:
        return "energy"

    def compute(self, x: Any, y: Any = None, axis: int = 0) -> float | np.ndarray:
        """Energy distance.

        Args:
            x: A sample (1-D, or 2-D with one row per observation), or a
                collection of samples for the pairwise matrix.
            y: A second sample, or None for pairwise mode.
            axis: Retained for interface consistency.

        Returns:
            A float for two samples, an (n, n) matrix for a collection.
        """
        return self._compute(x, y, self._params())

    def _params(self, **options: Any) -> dict[str, Any]:
        return {}

    def _self_term(self, x: np.ndarray) -> float:
        from scipy.spatial.distance import cdist
        return float(np.mean(cdist(x, x)))

    def _cross_term(self, x: np.ndarray, y: np.ndarray) -> float:
        from scipy.spatial.distance import cdist
        return float(np.mean(cdist(x, y)))

    def _combine(self, xx: float, yy: float, xy: float) -> float:
        return float(np.sqrt(max(2.0 * xy - xx - yy, 0.0)))


def energy_distance(x: Any, y: Any = None, axis: int = 0) -> float | np.ndarray:
    """Energy distance between two samples.

    Args:
        x: A sample (1-D, or 2-D with one row per observation), or a
            collection of samples for the pairwise matrix.
        y: A second sample (of any size), or None for pairwise mode.
        axis: Retained for interface consistency.

    Returns:
        A float for two samples, an (n, n) matrix for a collection.

    Examples:
        >>> energy_distance([0, 1], [0, 1])
        0.0
        >>> energy_distance([0], [2])
        2.0
    """
    return EnergyDistance().compute(x, y, axis)
