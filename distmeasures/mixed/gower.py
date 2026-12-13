# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Gower's distance between records of mixed kinds (Gower, 1971).

Each feature is compared in the way its kind allows, the comparisons are
scored from 0 (alike) to 1 (as unlike as possible), and the distance is their
weighted mean over the features both records have:

- numeric and ordinal: |a - b| / R, R the feature's range in the data (an
  ordinal feature by its ranks);
- categorical: 0 for the same category, 1 for different ones;
- binary: Gower's asymmetric rule, 1 for a 0 against a 1, 0 for two 1s, and
  two 0s are left out, as a shared absence says nothing.

A feature missing from either record (None or NaN) is left out of the mean;
NaN when no feature can be compared. Gower's similarity is 1 minus this
distance. The categorical-only similarity of earlier releases is
gower_categorical.
"""

from typing import Any

import numpy as np

from ._mixed import BINARY, KIND_CODES, NUMERIC, RangeScaledDistance, scaled_difference


def checked_weights(weights: Any, n_features: int) -> np.ndarray:
    """weights as floats: one per feature, finite, >= 0, not all 0. None weighs all as 1."""
    if weights is None:
        return np.ones(n_features)
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (n_features,):
        raise ValueError(f"weights needs one value per feature ({n_features}), got "
                         f"shape {values.shape}")
    if np.any(~np.isfinite(values)) or np.any(values < 0) or not np.any(values > 0):
        raise ValueError("weights must be finite and >= 0, and not all 0")
    return values


class GowerDistance(RangeScaledDistance):
    """Gower's distance for records with numeric, ordinal, categorical and binary features.

    Formula: d(x, y) = sum_k w_k delta_k d_k / sum_k w_k delta_k

    d_k is the score of feature k, in [0, 1], and delta_k is 0 when feature k
    cannot be compared (missing, or two 0s of a binary feature), else 1.

    Examples:
        >>> x = [30, "red", 1]
        >>> y = [40, "blue", 0]
        >>> GowerDistance().compute(x, y, feature_types=["numeric", "categorical", "binary"],
        ...                         ranges=[20, np.nan, np.nan])
        0.8333333333333334
    """

    @property
    def name(self) -> str:
        return "gower"

    def compute(self, x: Any, y: Any = None, axis: int = 0, feature_types: Any = None,
                ranges: Any = None, weights: Any = None) -> float | np.ndarray:
        """Gower's distance between records, in [0, 1].

        Args:
            x: A record (a list, a 1-D array or a pandas Series), or a table of
                records (a DataFrame, a 2-D object array, a list of records).
            y: A record or a table, or None for the pairwise matrix of x.
            axis: 0 when records are rows, 1 when they are columns.
            feature_types: The kind of each feature: a list of "numeric",
                "ordinal", "categorical" or "binary", one per feature, or one
                kind for all. Read from the dtypes of a DataFrame when left
                out; a dict then overrides some columns.
            ranges: The range of each numeric and ordinal feature (any value
                for the others), from dataset_statistics(). Estimated from x
                and y together when left out. A difference wider than the
                range scores 1.
            weights: A weight >= 0 per feature; equal weights when left out.

        Returns:
            A float for two records, an array otherwise.
        """
        fx, fy, kinds, one_x, one_y = self._tables(x, y, axis, feature_types)
        params = self._parameters(fx, fy, kinds, ranges, one_x and one_y)
        params["weights"] = checked_weights(weights, len(kinds))
        return self._modes(fx, fy, one_x, one_y, params)

    def _feature(self, k: int, a: np.ndarray, b: np.ndarray, kinds: list[int],
                 ranges: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        kind = kinds[k]
        valid = ~(np.isnan(a) | np.isnan(b))
        if kind == NUMERIC:
            score = np.minimum(scaled_difference(a, b, ranges[k]), 1.0)
        else:
            score = (a != b).astype(np.float64)
            if kind == BINARY:
                valid = valid & ((a == 1) | (b == 1))
        return np.where(valid, weights[k] * score, 0.0), np.where(valid, weights[k], 0.0)

    def _combine(self, totals: tuple[np.ndarray, np.ndarray], **params: Any) -> np.ndarray:
        scored, weight = totals
        return np.where(weight > 0, scored / weight, np.nan)

    def _compute_cross(self, x: np.ndarray, y: np.ndarray, feature_types: list[str],
                       ranges: np.ndarray, weights: Any = None) -> np.ndarray:
        """The cross matrix of two encoded tables, for cross_distance."""
        params = {"kinds": [KIND_CODES[kind] for kind in feature_types],
                  "ranges": np.asarray(ranges, dtype=np.float64),
                  "weights": checked_weights(weights, len(feature_types))}
        return self._cross(x, y, params)


def gower_distance(x: Any, y: Any = None, axis: int = 0, feature_types: Any = None,
                   ranges: Any = None, weights: Any = None) -> float | np.ndarray:
    """Gower's distance between records of mixed kinds, in [0, 1].

    Args:
        x: A record, or a table of records (a pandas DataFrame, a 2-D object
            array, a list of records).
        y: A record or a table, or None for the pairwise matrix of x.
        axis: 0 when records are rows, 1 when they are columns.
        feature_types: "numeric", "ordinal", "categorical" or "binary" for
            each feature; read from a DataFrame's dtypes when left out.
        ranges: The range of each numeric and ordinal feature, from
            dataset_statistics("gower", data); estimated from x and y when
            left out.
        weights: A weight >= 0 per feature.

    Returns:
        A float for two records, an array otherwise.

    Examples:
        >>> people = [[25, "student", 0], [40, "engineer", 1], [33, "engineer", 1]]
        >>> gower_distance(people, feature_types=["numeric", "categorical", "binary"]).round(3)
        array([[0.   , 1.   , 0.844],
               [1.   , 0.   , 0.156],
               [0.844, 0.156, 0.   ]])
    """
    return GowerDistance().compute(x, y, axis, feature_types=feature_types, ranges=ranges,
                                   weights=weights)
