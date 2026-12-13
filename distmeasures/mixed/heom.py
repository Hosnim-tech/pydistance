# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The heterogeneous Euclidean-overlap metric (Wilson and Martinez, 1997).

A Euclidean distance whose terms suit each kind of feature: a numeric or
ordinal difference divided by the feature's range, the overlap of two
categories (0 for the same, 1 for different ones), and 1, the largest
difference, when either value is missing. Binary features are compared as
categories.
"""

from typing import Any

import numpy as np

from ._mixed import KIND_CODES, NUMERIC, RangeScaledDistance, scaled_difference


class HEOMDistance(RangeScaledDistance):
    """Heterogeneous Euclidean-overlap metric for records of mixed kinds.

    Formula: d(x, y) = sqrt(sum_k d_k^2)

    d_k = |a - b| / R_k for a numeric or ordinal feature, 0 or 1 by overlap
    for a categorical or binary one, and 1 when either value is missing.

    Examples:
        >>> HEOMDistance().compute([30, "red"], [40, "blue"], feature_types=["numeric", "categorical"],
        ...                        ranges=[20, np.nan])
        1.118033988749895
    """

    @property
    def name(self) -> str:
        return "heom"

    def compute(self, x: Any, y: Any = None, axis: int = 0, feature_types: Any = None,
                ranges: Any = None) -> float | np.ndarray:
        """The HEOM distance between records.

        Args:
            x: A record (a list, a 1-D array or a pandas Series), or a table of
                records (a DataFrame, a 2-D object array, a list of records).
            y: A record or a table, or None for the pairwise matrix of x.
            axis: 0 when records are rows, 1 when they are columns.
            feature_types: The kind of each feature, as for gower_distance;
                read from the dtypes of a DataFrame when left out.
            ranges: The range of each numeric and ordinal feature, from
                dataset_statistics(); estimated from x and y together when
                left out. A difference wider than the range counts as 1.

        Returns:
            A float for two records, an array otherwise.
        """
        fx, fy, kinds, one_x, one_y = self._tables(x, y, axis, feature_types)
        params = self._parameters(fx, fy, kinds, ranges, one_x and one_y)
        return self._modes(fx, fy, one_x, one_y, params)

    def _feature(self, k: int, a: np.ndarray, b: np.ndarray, kinds: list[int],
                 ranges: np.ndarray) -> tuple[np.ndarray]:
        if kinds[k] == NUMERIC:
            term = np.minimum(scaled_difference(a, b, ranges[k]), 1.0)
        else:
            term = (a != b).astype(np.float64)
        return (np.where(np.isnan(a) | np.isnan(b), 1.0, term * term),)

    def _combine(self, totals: tuple[np.ndarray], **params: Any) -> np.ndarray:
        return np.sqrt(totals[0])

    def _compute_cross(self, x: np.ndarray, y: np.ndarray, feature_types: list[str],
                       ranges: np.ndarray) -> np.ndarray:
        """The cross matrix of two encoded tables, for cross_distance."""
        params = {"kinds": [KIND_CODES[kind] for kind in feature_types],
                  "ranges": np.asarray(ranges, dtype=np.float64)}
        return self._cross(x, y, params)


def heom_distance(x: Any, y: Any = None, axis: int = 0, feature_types: Any = None,
                  ranges: Any = None) -> float | np.ndarray:
    """The heterogeneous Euclidean-overlap metric between records of mixed kinds.

    Args:
        x: A record, or a table of records (a pandas DataFrame, a 2-D object
            array, a list of records).
        y: A record or a table, or None for the pairwise matrix of x.
        axis: 0 when records are rows, 1 when they are columns.
        feature_types: "numeric", "ordinal", "categorical" or "binary" for
            each feature; read from a DataFrame's dtypes when left out.
        ranges: The range of each numeric and ordinal feature, from
            dataset_statistics("heom", data); estimated from x and y when
            left out.

    Returns:
        A float for two records, an array otherwise.

    Examples:
        >>> heom_distance([1.0, "a", None], [3.0, "b", 2.0], feature_types=["numeric", "categorical", "numeric"],
        ...               ranges=[4.0, np.nan, 1.0])
        1.5
    """
    return HEOMDistance().compute(x, y, axis, feature_types=feature_types, ranges=ranges)
