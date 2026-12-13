# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The scikit-learn estimator API of the learned metrics.

Each learned metric is a scikit-learn transformer: get_params and set_params
come from its constructor, so clone, Pipeline and GridSearchCV work with it,
and transform maps data into the learned space, where the Euclidean distance
is the learned one. It is also a distance object of this package, with
compute() and every mode of get_distance().
"""

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import NotFittedError

from ..utils.learned_utils import validate_training_data
from ..utils.preprocessing import readable_input


class MetricNotFittedError(RuntimeError, NotFittedError):
    """A learned metric was used before fit(): a RuntimeError, as in earlier
    releases, and scikit-learn's NotFittedError."""


def training_data(estimator: BaseEstimator, X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """X and y checked as scikit-learn checks them, then as metric learning needs.

    scikit-learn's checks refuse missing labels, NaN, infinities, complex
    numbers and empty data, and record n_features_in_; the labels must be
    classes, with at least two of them and two samples.
    """
    from sklearn.utils.multiclass import check_classification_targets
    from sklearn.utils.validation import validate_data
    X = readable_input(X)
    y = None if y is None else readable_input(y)
    X, y = validate_data(estimator, X, y, dtype=np.float64)
    check_classification_targets(y)
    return validate_training_data(X, y)


def checked_rows(estimator: BaseEstimator, X: Any) -> np.ndarray:
    """Rows to transform, checked against the training data; one point is one row."""
    from sklearn.utils.validation import validate_data
    X = np.asarray(readable_input(X))
    if X.ndim == 1:
        X = X[np.newaxis, :]
    return np.asarray(validate_data(estimator, X, reset=False, dtype=np.float64))


class MetricEstimator(TransformerMixin, BaseEstimator):
    """scikit-learn's transformer interface, shared by the learned metrics."""

    _is_fitted: bool
    #: The number of features seen by fit(), as scikit-learn records it.
    n_features_in_: int

    def __sklearn_is_fitted__(self) -> bool:
        return getattr(self, "_is_fitted", False)

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        # Supervised: fit needs class labels.
        tags.target_tags.required = True
        return tags
