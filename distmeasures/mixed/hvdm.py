# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The heterogeneous value difference metric (Wilson and Martinez, 1997).

HEOM scores two different categories 1 whatever they are. HVDM learns from a
labelled training set how far apart the categories of each feature are: two
values are close when they occur in the same classes in the same proportions
(the value difference metric of Stanfill and Waltz, 1986). Numeric and
ordinal differences are divided by four standard deviations of the feature,
which puts them on a scale like that of the categorical ones; a missing value
counts 1. The measure must be fitted on records and their class labels
before it can be used, as the learned metrics are.
"""

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator

from ..utils.tables import records
from ._mixed import (
    KIND_CODES,
    NUMERIC,
    Encoder,
    MixedDistance,
    apply_encoders,
    encoders_for,
    resolve_types,
    scaled_difference,
)


class HVDMDistance(BaseEstimator, MixedDistance):
    """Heterogeneous value difference metric, fitted on labelled records.

    Formula: d(x, y) = sqrt(sum_k d_k^2)

    d_k = |a - b| / (4 sigma_k) for a numeric or ordinal feature; for a
    categorical or binary one, d_k^2 = sum_c (P(c | a) - P(c | b))^2 over the
    classes c, with the probabilities estimated from the training set. d_k = 1
    when either value is missing. A category the training set did not have
    has no class probabilities (all 0).

    Examples:
        >>> X = [["red", 1.0], ["red", 2.0], ["blue", 3.0], ["green", 4.0]]
        >>> hvdm = HVDMDistance().fit(X, ["a", "a", "b", "b"], feature_types=["categorical", "numeric"])
        >>> round(hvdm.compute(["blue", 1.0], ["green", 1.0]), 6)
        0.0
    """

    def __init__(self, feature_types: Any = None) -> None:
        # The kinds of the features, for fit() when it is not given them; a
        # constructor parameter, so that an unfitted instance can be handed to
        # DistanceKNNClassifier or GridSearchCV, which fit it themselves.
        self.feature_types = feature_types
        self._is_fitted = False

    @property
    def name(self) -> str:
        return "hvdm"

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("HVDMDistance is not fitted. Call fit(X, y) with training "
                               "records and their class labels first.")

    def fit(self, X: Any, y: Any, feature_types: Any = None, axis: int = 0) -> "HVDMDistance":
        """Learn the class probabilities of each category and the spread of each number.

        Args:
            X: Training records: a pandas DataFrame, a 2-D object array or a
                list of records (columns with axis=1).
            y: The class label of each record.
            feature_types: The kind of each feature, as for gower_distance;
                the constructor's when left out, and read from the dtypes of a
                DataFrame when both are.
            axis: 0 when records are rows, 1 when they are columns.

        Returns:
            self, fitted.
        """
        if feature_types is None:
            feature_types = self.feature_types
        table, one_record, names = records(X, axis)
        labels = np.asarray(y)
        if one_record or table.shape[0] == 0 or table.shape[1] == 0:
            raise ValueError("fit needs a table of records with at least one feature")
        if labels.shape != (table.shape[0],):
            raise ValueError(f"y needs one label per record ({table.shape[0]}), got "
                             f"shape {labels.shape}")
        kinds = resolve_types(feature_types, table.shape[1], [X], self.name)
        # Binary features are categories here: their two values get class
        # probabilities like any other category.
        encoding = ["categorical" if kind == "binary" else kind for kind in kinds]
        encoders = encoders_for(encoding, [table], [X], names, open_vocabulary=True)
        values = apply_encoders(encoders, table)
        classes, label_codes = np.unique(labels, return_inverse=True)

        scales = np.zeros(len(kinds))
        probabilities: dict[int, np.ndarray] = {}
        for k, kind in enumerate(encoding):
            column = values[:, k]
            known = ~np.isnan(column)
            if kind != "categorical":
                scales[k] = 4.0 * column[known].std() if np.any(known) else 0.0
                continue
            n_values = len(encoders[k].codes or {})
            counts = np.zeros((n_values + 1, len(classes)))
            np.add.at(counts, (column[known].astype(np.intp), label_codes[known]), 1.0)
            seen = counts[:n_values].sum(axis=1, keepdims=True)
            counts[:n_values] /= seen
            probabilities[k] = counts

        self.feature_types_ = kinds
        self.columns_ = names
        self.classes_ = classes
        self._fitted_encoders: list[Encoder] = encoders
        self._kinds = [KIND_CODES[kind] for kind in encoding]
        self._scales = scales
        self._probabilities = probabilities
        self._is_fitted = True
        return self

    def _encoders(self, feature_types: Any, tables: list[np.ndarray], frames: list,
                  names: list | None) -> tuple[list[str], list[Encoder]]:
        self._check_is_fitted()
        if tables[0].shape[1] != len(self.feature_types_):
            raise ValueError(f"HVDMDistance was fitted on {len(self.feature_types_)} features, "
                             f"got records with {tables[0].shape[1]}")
        return self.feature_types_, self._fitted_encoders

    def _reference_columns(self) -> list | None:
        return self.columns_ if self._is_fitted else None

    def compute(self, x: Any, y: Any = None, axis: int = 0) -> float | np.ndarray:
        """HVDM between records, under the fitted probabilities and spreads.

        Args:
            x: A record, or a table of records, with the training set's features.
            y: A record or a table, or None for the pairwise matrix of x.
            axis: 0 when records are rows, 1 when they are columns.

        Returns:
            A float for two records, an array otherwise.

        Raises:
            RuntimeError: If the measure is not fitted.
        """
        self._check_is_fitted()
        fx, fy, _, one_x, one_y = self._tables(x, y, axis, None)
        return self._modes(fx, fy, one_x, one_y, {})

    def _feature(self, k: int, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray]:
        missing = np.isnan(a) | np.isnan(b)
        if self._kinds[k] == NUMERIC:
            difference = scaled_difference(a, b, self._scales[k])
            term = difference * difference
        else:
            table = self._probabilities[k]
            ia = np.where(np.isnan(a), 0, a).astype(np.intp)
            ib = np.where(np.isnan(b), 0, b).astype(np.intp)
            term = np.zeros(np.broadcast_shapes(ia.shape, ib.shape))
            for c in range(table.shape[1]):
                column = table[:, c]
                gap = column[ia] - column[ib]
                term = term + gap * gap
        return (np.where(missing, 1.0, term),)

    def _combine(self, totals: tuple[np.ndarray]) -> np.ndarray:
        return np.sqrt(totals[0])

    def _compute_cross(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The cross matrix of two encoded tables, for cross_distance."""
        return self._cross(x, y, {})


def hvdm_distance(x: Any, y: Any = None, axis: int = 0,
                  fitted_hvdm: HVDMDistance | None = None) -> float | np.ndarray:
    """HVDM between records of mixed kinds, under a fitted HVDMDistance.

    HVDM learns how far apart categories are from labelled data, so there is
    no value without a fitted model: fit HVDMDistance on training records and
    their labels, then pass it in.

    Args:
        x: A record, or a table of records.
        y: A record or a table, or None for the pairwise matrix of x.
        axis: 0 when records are rows, 1 when they are columns.
        fitted_hvdm: A fitted HVDMDistance.

    Returns:
        A float for two records, an array otherwise.

    Examples:
        >>> X = [["red", 1.0], ["red", 2.0], ["blue", 3.0], ["green", 4.0]]
        >>> model = HVDMDistance().fit(X, [0, 0, 1, 1], feature_types=["categorical", "numeric"])
        >>> round(hvdm_distance(["red", 1.0], ["blue", 1.0], fitted_hvdm=model), 6)
        1.414214
    """
    if fitted_hvdm is None:
        raise ValueError("HVDM needs a fitted model: fit an HVDMDistance on training records "
                         "and their labels, then pass it as fitted_hvdm.")
    return fitted_hvdm.compute(x, y, axis)
