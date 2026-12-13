# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Maximum mean discrepancy between two samples (Gretton et al. 2012).

A kernel k turns each distribution into a point of a function space, its
mean embedding. The maximum mean discrepancy is the distance between the two
embeddings,

    MMD^2 = E k(X, X') + E k(Y, Y') - 2 E k(X, Y),

the expectations taken over the two samples (all pairs, the biased
V-statistic, which is never negative), and the result is MMD. With a
characteristic kernel, such as the Gaussian (rbf) or Laplacian kernel, it is
zero only for identical distributions. It is the statistic of the kernel
two-sample test, and a common measure of distribution shift between a
training set and new data.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from ._samples import SelfTermDistance

#: The kernels of sklearn.metrics.pairwise offered by name, with the options each takes.
KERNELS = {"rbf": ("gamma",), "laplacian": ("gamma",), "linear": (),
           "polynomial": ("gamma", "degree", "coef0")}


def _kernel_matrix(x: np.ndarray, y: np.ndarray, kernel: str | Callable[..., Any],
                   options: dict[str, Any]) -> np.ndarray:
    if callable(kernel):
        return np.asarray(kernel(x, y), dtype=np.float64)
    from sklearn.metrics.pairwise import pairwise_kernels
    return np.asarray(pairwise_kernels(x, y, metric=kernel, **options), dtype=np.float64)


class MMDDistance(SelfTermDistance):
    """Maximum mean discrepancy between two samples.

    Formula: MMD(x, y) = sqrt(E k(X, X') + E k(Y, Y') - 2 E k(X, Y))

    Examples:
        >>> MMDDistance().compute([0, 1, 2], [0, 1, 2])
        0.0
    """

    @property
    def name(self) -> str:
        return "mmd"

    def compute(self, x: Any, y: Any = None, axis: int = 0, kernel: Any = "rbf",
                gamma: float | None = None, degree: int = 3,
                coef0: float = 1.0) -> float | np.ndarray:
        """Maximum mean discrepancy.

        Args:
            x: A sample (1-D, or 2-D with one row per observation), or a
                collection of samples for the pairwise matrix.
            y: A second sample, or None for pairwise mode.
            axis: Retained for interface consistency.
            kernel: "rbf" (Gaussian), "laplacian", "linear", "polynomial", or a
                function of two (n, d) and (m, d) arrays returning the (n, m)
                kernel matrix.
            gamma: Kernel coefficient of rbf, laplacian and polynomial; None
                for 1 / (number of variables), as in scikit-learn.
            degree: Degree of the polynomial kernel.
            coef0: Constant term of the polynomial kernel.

        Returns:
            A float for two samples, an (n, n) matrix for a collection.
        """
        return self._compute(x, y, self._params(kernel=kernel, gamma=gamma, degree=degree,
                                                coef0=coef0))

    def _params(self, kernel: Any = "rbf", gamma: float | None = None, degree: int = 3,
                coef0: float = 1.0, **ignored: Any) -> dict[str, Any]:
        if not callable(kernel) and kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {', '.join(KERNELS)}, or a function of "
                             f"two arrays; got {kernel!r}")
        if gamma is not None and (not np.isfinite(gamma) or gamma <= 0):
            raise ValueError(f"gamma must be a positive number or None, got {gamma!r}")
        given = {"gamma": gamma, "degree": degree, "coef0": coef0}
        names = () if callable(kernel) else KERNELS[kernel]
        return {"kernel": kernel, "options": {k: given[k] for k in names}}

    def _self_term(self, x: np.ndarray, kernel: Any = "rbf",
                   options: dict[str, Any] | None = None) -> float:
        return float(np.mean(_kernel_matrix(x, x, kernel, options or {})))

    def _cross_term(self, x: np.ndarray, y: np.ndarray, kernel: Any = "rbf",
                    options: dict[str, Any] | None = None) -> float:
        return float(np.mean(_kernel_matrix(x, y, kernel, options or {})))

    def _combine(self, xx: float, yy: float, xy: float) -> float:
        return float(np.sqrt(max(xx + yy - 2.0 * xy, 0.0)))


def mmd_distance(x: Any, y: Any = None, axis: int = 0, kernel: Any = "rbf",
                 gamma: float | None = None, degree: int = 3,
                 coef0: float = 1.0) -> float | np.ndarray:
    """Maximum mean discrepancy between two samples, with a choice of kernel.

    Args:
        x: A sample (1-D, or 2-D with one row per observation), or a
            collection of samples for the pairwise matrix.
        y: A second sample (of any size), or None for pairwise mode.
        axis: Retained for interface consistency.
        kernel: "rbf" (Gaussian, the default), "laplacian", "linear",
            "polynomial", or a function of two arrays returning their kernel
            matrix.
        gamma: Kernel coefficient; None for 1 / (number of variables).
        degree: Degree of the polynomial kernel.
        coef0: Constant term of the polynomial kernel.

    Returns:
        A float for two samples, an (n, n) matrix for a collection.

    Examples:
        >>> mmd_distance([0, 1, 2], [0, 1, 2])
        0.0
        >>> mmd_distance([0, 1, 2], [1, 2, 3], kernel="linear")
        1.0
    """
    return MMDDistance().compute(x, y, axis, kernel=kernel, gamma=gamma, degree=degree,
                                 coef0=coef0)
