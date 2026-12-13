# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Using the measures of this package in scikit-learn.

- as_sklearn_metric() turns any measure into the callable of two vectors that
  scikit-learn's metric= parameters take (KNeighborsClassifier, DBSCAN,
  pairwise_distances, ...), a similarity converted into a distance.
- DistanceKNNClassifier is a k-nearest-neighbours classifier for any measure,
  including those on items scikit-learn cannot hold in an array: strings,
  time series, samples, mixed records, text categories. It is a scikit-learn
  estimator, so cross_val_score, Pipeline and GridSearchCV work with it, over
  the measure too (param_grid={"metric": [...]}).

The learned metrics are scikit-learn transformers themselves (see
distmeasures.learned); passed to DistanceKNNClassifier unfitted, one is
fitted on the training data of each fit().
"""

import numbers
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from .base import BaseDistance
from .cross import SEQUENCE_INPUTS, _info, _instance, dataset_statistics, nearest
from .metadata import to_distance
from .utils.tables import needs_encoding


class SklearnMetric:
    """A measure as a function of two vectors returning a distance.

    Picklable, so that scikit-learn can hand it to parallel workers.
    """

    def __init__(self, metric: str | BaseDistance, as_distance: bool = True, **params: Any):
        self.distance = _instance(metric)
        self.params = params
        info = _info(self.distance)
        self.name = None
        if as_distance and info is not None and info.kind == "similarity":
            # Fails now, for a similarity with no distance, not in the middle of a fit.
            to_distance(info.name, 0.0)
            self.name = info.name

    def __call__(self, u: Any, v: Any) -> float:
        value = float(self.distance.compute(u, v, **self.params))
        return value if self.name is None else to_distance(self.name, value)

    def __repr__(self) -> str:
        return f"as_sklearn_metric({type(self.distance).__name__}())"


def as_sklearn_metric(metric: str | BaseDistance, *, as_distance: bool = True,
                      **params: Any) -> SklearnMetric:
    """A measure as the callable metric scikit-learn takes: f(u, v) -> float.

    scikit-learn ranks neighbours by smallest value, so a similarity is turned
    into a distance by its metadata's rule (1 - s for one whose maximum is 1).
    With metric= a callable, scikit-learn calls it once per pair in Python;
    for large data, cross_distance(..., metric="precomputed") style use or
    DistanceKNNClassifier is faster. A measure that is not a metric (see
    get_metric_info) needs algorithm="brute" in the neighbours estimators,
    whose trees rely on the triangle inequality.

    Args:
        metric: A registered name, or a distance object (a fitted learned metric).
        as_distance: Convert a similarity into a distance (default). False
            passes its values through.
        **params: The measure's own parameters (p for minkowski, ...).

    Returns:
        A picklable callable of two 1-D arrays.

    Raises:
        ValueError: For a similarity with no upper bound, which has no
            distance of this kind; pass as_distance=False to use it as it is.

    Examples:
        >>> from sklearn.neighbors import KNeighborsClassifier
        >>> knn = KNeighborsClassifier(n_neighbors=1, algorithm="brute",
        ...                            metric=as_sklearn_metric("canberra"))
        >>> knn.fit([[1.0, 2.0], [5.0, 1.0]], [0, 1]).predict([[1.2, 2.1]])
        array([0])
    """
    return SklearnMetric(metric, as_distance, **params)


def _fitted_metric(metric: Any, X: Any, y: Any) -> BaseDistance:
    """The measure to use: a name's instance, or a learned metric fitted on (X, y) if it is not yet."""
    distance: Any = _instance(metric)
    if hasattr(distance, "fit") and not getattr(distance, "_is_fitted", True):
        distance = clone(distance) if isinstance(distance, BaseEstimator) else distance
        distance.fit(X, y)
    return distance


class DistanceKNNClassifier(ClassifierMixin, BaseEstimator):
    """k-nearest-neighbours classification under any measure of this package.

    A test item takes the majority class of its n_neighbors nearest training
    items, "nearest" in the sense of the measure: smallest distance, largest
    similarity. The measure's dataset statistics (frequencies, variances,
    ranges) are those of the training set, so a test item never changes how
    others are compared.

    Args:
        metric: A registered name, or a distance object. A learned metric that
            is not fitted (LMNNDistance(), HVDMDistance(...)) is fitted on the
            training data by fit().
        n_neighbors: The number of neighbours that vote.
        weights: "uniform" (each neighbour one vote), "distance" (a vote of
            1/d, d the measure as a distance; neighbours at distance 0 alone
            vote when there are any), or a callable from an array of distances
            to an array of weights.
        metric_params: The measure's own parameters (p for minkowski,
            feature_types for gower, ...).
        n_jobs: Parallel workers for the neighbour search.

    Attributes:
        classes_: The class labels.
        metric_: The measure used, fitted if it learns.
        statistics_: The dataset statistics of the training set.
        n_features_in_: The number of features, for array input.

    Examples:
        >>> names = ["anna", "anne", "ann", "bob", "rob", "bobby"]
        >>> knn = DistanceKNNClassifier("levenshtein_similarity", n_neighbors=3)
        >>> knn.fit(names, ["a", "a", "a", "b", "b", "b"]).predict(["annie", "robby"])
        array(['a', 'b'], dtype='<U1')
    """

    def __init__(self, metric: str | BaseDistance = "euclidean", n_neighbors: int = 5,
                 weights: str | Callable[[np.ndarray], np.ndarray] = "uniform",
                 metric_params: dict | None = None, n_jobs: int | None = None):
        self.metric = metric
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric_params = metric_params
        self.n_jobs = n_jobs

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        # Sparse input is taken by the measures that accept it (binary, angular).
        tags.input_tags.sparse = bool(self._sparse(_instance(self.metric)))
        return tags

    @staticmethod
    def _items(distance: BaseDistance, X: Any) -> bool:
        """Whether X is a collection of items scikit-learn cannot check as an array of numbers.

        Sequences, strings, series, samples and mixed records are; so are
        categories written as text, for a categorical measure.
        """
        info = _info(distance)
        if info is None:
            return False
        return (info.input in SEQUENCE_INPUTS or info.input == "mixed rows"
                or (info.family == "categorical" and needs_encoding(X)))

    @staticmethod
    def _collection(X: Any) -> Any:
        return X if hasattr(X, "shape") else list(X)

    def fit(self, X: Any, y: Any) -> "DistanceKNNClassifier":
        """Store the training items, their classes and the measure's statistics."""
        if not (isinstance(self.n_neighbors, numbers.Integral) and self.n_neighbors >= 1):
            raise ValueError(f"n_neighbors must be an integer >= 1, got {self.n_neighbors!r}")
        if self.weights not in ("uniform", "distance") and not callable(self.weights):
            raise ValueError(f"weights must be 'uniform', 'distance' or a callable, "
                             f"got {self.weights!r}")
        distance = _instance(self.metric)
        if self._items(distance, X):
            X = self._collection(X)
            y = np.asarray(y)
            if y.ndim != 1 or len(y) != len(X):
                raise ValueError(f"y needs one label per item ({len(X)}), got shape {y.shape}")
        else:
            X, y = validate_data(self, X, y, accept_sparse=self._sparse(distance))
        check_classification_targets(y)
        self.classes_, self._y = np.unique(y, return_inverse=True)
        self.metric_ = _fitted_metric(distance, X, y)
        params = self.metric_params or {}
        self.statistics_ = {k: v for k, v in dataset_statistics(self.metric_, X, **params).items()
                            if params.get(k) is None}
        self.X_ = X
        return self

    @staticmethod
    def _sparse(distance: BaseDistance) -> str | bool:
        return "csr" if getattr(distance, "accepts_sparse", False) else False

    def _checked(self, X: Any) -> Any:
        check_is_fitted(self)
        if self._items(self.metric_, X):
            return self._collection(X)
        return validate_data(self, X, reset=False, accept_sparse=self._sparse(self.metric_))

    def kneighbors(self, X: Any, n_neighbors: int | None = None,
                   return_distance: bool = True) -> Any:
        """The nearest training items of each item of X.

        Returns:
            (values, indices), both (n, k), or indices alone with
            return_distance=False. values are the measure's own values: a
            similarity's, larger for closer, for a similarity.
        """
        X = self._checked(X)
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        if k > len(self._y):
            raise ValueError(f"Expected n_neighbors <= n_samples_fit, but n_neighbors = {k}, "
                             f"n_samples_fit = {len(self._y)}")
        indices, values = nearest(self.metric_, X, self.X_, k=k, batch=True, n_jobs=self.n_jobs,
                                  **(self.metric_params or {}), **self.statistics_)
        return (values, indices) if return_distance else indices

    def _as_distances(self, values: np.ndarray) -> np.ndarray:
        info = _info(self.metric_)
        if info is None or info.kind == "distance":
            return values
        return to_distance(info.name, values)

    def predict_proba(self, X: Any) -> np.ndarray:
        """The share of the neighbours' (weighted) votes for each class, in classes_ order."""
        values, indices = self.kneighbors(X)
        labels = self._y[indices]
        if self.weights == "uniform":
            weights = np.ones(labels.shape)
        else:
            distances = self._as_distances(values)
            if callable(self.weights):
                weights = np.asarray(self.weights(distances), dtype=np.float64)
            else:
                with np.errstate(divide="ignore"):
                    weights = 1.0 / distances
                exact = distances == 0
                weights = np.where(exact.any(axis=1, keepdims=True), exact.astype(np.float64),
                                   weights)
        weights = np.where(np.isnan(weights), 0.0, weights)
        proba = np.zeros((labels.shape[0], len(self.classes_)))
        for c in range(len(self.classes_)):
            proba[:, c] = np.sum(weights * (labels == c), axis=1)
        totals = proba.sum(axis=1, keepdims=True)
        # Neighbours that all weigh nothing (NaN distances) vote equally.
        uniform = np.stack([np.sum(labels == c, axis=1) for c in range(len(self.classes_))], axis=1)
        return np.where(totals > 0, proba / np.where(totals > 0, totals, 1.0),
                        uniform / labels.shape[1])

    def predict(self, X: Any) -> np.ndarray:
        """The class of each item of X: the one with most votes, the first in classes_ on a tie."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
