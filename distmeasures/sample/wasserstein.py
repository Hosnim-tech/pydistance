# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The Wasserstein distance between two samples (earth mover's distance; Villani 2009).

Think of each sample as a pile of earth, every observation carrying an equal
share of the mass. The Wasserstein distance of order p is the least cost of
moving one pile onto the other, where moving mass over a distance t costs
t^p per unit, raised to the power 1/p. It compares distributions by how far
their mass lies apart, so it stays informative when the two samples do not
overlap at all, where divergences such as Kullback-Leibler are infinite.

For one variable it has a closed form, the L^p distance between the two
quantile functions, computed exactly. For several, it is the optimal
transport problem between the two sets of observations, solved exactly: as
an assignment when the samples have the same size, otherwise as a linear
program (scipy's HiGHS), accurate to the solver's tolerance.

A metric between distributions: two samples with the same empirical
distribution (one a reordering of the other, say) are at distance 0.
"""

from typing import Any

import numpy as np

from ..utils.observations import checked_number
from ._samples import SampleDistance


def _one_variable(x: np.ndarray, y: np.ndarray, p: float) -> float:
    """(integral over (0, 1] of |F^-1(u) - G^-1(u)|^p du)^(1/p), exactly."""
    xs, ys = np.sort(x), np.sort(y)
    n, m = len(xs), len(ys)
    steps = np.union1d(np.arange(1, n + 1) / n, np.arange(1, m + 1) / m)
    widths = np.diff(steps, prepend=0.0)
    middle = steps - widths / 2
    gaps = np.abs(xs[np.minimum((middle * n).astype(np.intp), n - 1)]
                  - ys[np.minimum((middle * m).astype(np.intp), m - 1)])
    return float(np.sum(widths * gaps ** p) ** (1.0 / p))


def _transport(x: np.ndarray, y: np.ndarray, p: float) -> float:
    """The least cost of moving x onto y, each observation of equal mass, then to the 1/p."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    cost = cdist(x, y) ** p
    n, m = cost.shape
    if n == m:
        rows, columns = linear_sum_assignment(cost)
        return float(np.mean(cost[rows, columns]) ** (1.0 / p))
    from scipy import sparse
    from scipy.optimize import linprog
    equalities = sparse.vstack([sparse.kron(sparse.eye(n), np.ones((1, m))),
                                sparse.kron(np.ones((1, n)), sparse.eye(m))]).tocsr()
    masses = np.concatenate([np.full(n, 1.0 / n), np.full(m, 1.0 / m)])
    solution = linprog(cost.ravel(), A_eq=equalities, b_eq=masses, bounds=(0, None),
                       method="highs")
    if not solution.success:  # pragma: no cover - a feasible bounded problem always solves
        raise RuntimeError(f"The transport problem was not solved: {solution.message}")
    return float(max(solution.fun, 0.0) ** (1.0 / p))


class WassersteinDistance(SampleDistance):
    """Wasserstein (earth mover's) distance of order p between two samples.

    Formula: W_p(x, y) = (min over couplings pi of sum_ij pi_ij ||x_i - y_j||^p)^(1/p)

    Examples:
        >>> WassersteinDistance().compute([0, 1, 3], [5, 6, 8])
        5.0
    """

    @property
    def name(self) -> str:
        return "wasserstein"

    def compute(self, x: Any, y: Any = None, axis: int = 0, p: float = 1.0) -> float | np.ndarray:
        """Wasserstein distance of order p.

        Args:
            x: A sample (1-D, or 2-D with one row per observation), or a
                collection of samples for the pairwise matrix.
            y: A second sample, or None for pairwise mode.
            axis: Retained for interface consistency.
            p: The order, at least 1 (1 is the earth mover's distance).

        Returns:
            A float for two samples, an (n, n) matrix for a collection.
        """
        order = checked_number(p, "p")
        if order < 1:
            raise ValueError(f"p must be at least 1 for a Wasserstein distance, got {p!r}")
        return self._compute(x, y, {"p": order})

    def _pair(self, x: np.ndarray, y: np.ndarray, p: float = 1.0) -> float:
        if x.shape[1] == 1:
            return _one_variable(x[:, 0], y[:, 0], p)
        return _transport(x, y, p)


def wasserstein_distance(x: Any, y: Any = None, axis: int = 0, p: float = 1.0) -> float | np.ndarray:
    """Wasserstein (earth mover's) distance of order p between two samples.

    Args:
        x: A sample (1-D, or 2-D with one row per observation), or a
            collection of samples for the pairwise matrix.
        y: A second sample (of any size), or None for pairwise mode.
        axis: Retained for interface consistency.
        p: The order, at least 1 (default 1, the earth mover's distance).

    Returns:
        A float for two samples, an (n, n) matrix for a collection.

    Examples:
        >>> wasserstein_distance([0, 1, 3], [5, 6, 8])
        5.0
        >>> wasserstein_distance([[0, 0], [1, 1]], [[1, 0], [0, 1]])
        1.0
    """
    return WassersteinDistance().compute(x, y, axis, p=p)
