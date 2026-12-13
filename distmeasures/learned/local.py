# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

import json
from typing import Any
import numpy as np
from sklearn.cluster import KMeans
import warnings

from ..base import BaseDistance
from ..registry import DISTANCE_REGISTRY
from ..utils.learned_utils import as_float_array, validate_axis_for_learned_metric
from ..utils.preprocessing import readable_input
from ._estimator import MetricEstimator, MetricNotFittedError
from ._persistence import load_arrays, prefixed, save_arrays, unprefixed


class _NearestCentre:
    """Region assigner rebuilt from saved k-means centres.

    KMeans.predict assigns each sample to its nearest centre in Euclidean
    distance; that is all compute() needs from the fitted clusterer, and the
    centres are all an archive has to store for it.
    """

    def __init__(self, centres: np.ndarray):
        self.cluster_centers_ = centres

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(as_float_array(X))
        squared = np.sum((X[:, np.newaxis, :] - self.cluster_centers_[np.newaxis]) ** 2, axis=2)
        return np.argmin(squared, axis=1)

# Alias for Mahalanobis-like behavior using available implementations if needed
# We will dynamically load from registry

class LocalAdaptiveMetricDistance(MetricEstimator, BaseDistance):
    """
    Local Adaptive Metric Distance.
    
    This metric partitions the input space into regions (clusters) and learns
    a separate metric for each region.
    
    The distance d(x, y) is computed using the metric of the region 
    associated with x (hard assignment).
    
    Formula: d(x, y) = d_{M_{r(x)}}(x, y)
    
    where r(x) is the region index for sample x.
    
    Parameters:
        base_metric: String identifier for the metric to learn per region 
                     (e.g., 'lmnn', 'rca', 'nca', 'kernel', 'mahalanobis').
                     'mahalanobis' is interpreted as learning the inverse covariance 
                     of the region (implemented via RCADistance on single cluster).
        n_regions: Number of regions (clusters) to partition the data into.
        region_assigner: 'kmeans' (default) or a fitted sklearn clusterer.
        metric_params: Dictionary of parameters for the base metric.
        assigner_params: Dictionary of parameters for the region assigner (e.g. KMeans).
        min_samples_per_region: Minimum samples required to fit a local metric.
                                If a region has fewer, the global metric is used.
        random_state: Seed for reproducibility.
    """

    #: Written by fit() (and load(); region_labels_ by fit() only).
    assigner_model_: Any
    region_metrics_: list[Any]
    global_metric_: Any
    region_labels_: np.ndarray

    def __init__(
        self,
        base_metric: str = 'rca', 
        n_regions: int = 5,
        region_assigner: str = 'kmeans',
        metric_params: dict | None = None,
        assigner_params: dict | None = None,
        min_samples_per_region: int = 10,
        random_state: int | None = None
    ):
        super().__init__()
        self.base_metric = base_metric
        self.n_regions = n_regions
        self.region_assigner = region_assigner
        # Stored as given, as scikit-learn's clone() requires; None is read
        # as no parameters when fitting.
        self.metric_params = metric_params
        self.assigner_params = assigner_params
        self.min_samples_per_region = min_samples_per_region
        self.random_state = random_state
        
        self._is_fitted: bool = False
        
    @property
    def name(self) -> str:
        return f"local_{self.base_metric}"

    def _check_is_fitted(self) -> None:
        if not self._is_fitted:
            raise MetricNotFittedError("LocalAdaptiveMetricDistance is not fitted.")

    def _create_metric(self, metric_name: str, params: dict) -> Any:
        # Special handling for 'mahalanobis'
        # In the context of learned metrics, fitting a 'mahalanobis' metric
        # implies computing the inverse covariance matrix. RCADistance does exactly this.
        if metric_name == 'mahalanobis':
            from .rca import RCADistance
            return RCADistance(**params)
            
        if metric_name in DISTANCE_REGISTRY:
            module_path, class_name = DISTANCE_REGISTRY[metric_name]
            import importlib
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            return cls(**params)
        
        raise ValueError(f"Unknown base metric: {metric_name}")

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> 'LocalAdaptiveMetricDistance':
        """
        Fit the local adaptive metric.
        
        1. Fit global metric (fallback).
        2. Partition data into regions.
        3. Fit local metrics for each region.
        """
        from sklearn.utils.validation import validate_data
        # Checked as scikit-learn checks it (2-D, finite, not empty), which
        # also records n_features_in_; y stays optional for unsupervised bases.
        X = np.asarray(validate_data(self, readable_input(X), dtype=np.float64))
        if y is not None:
            y = np.asarray(readable_input(y))
            if len(X) != len(y):
                raise ValueError("X and y must have same length")
        
        # 1. Fit Global Metric (Fallback)
        self.global_metric_ = self._create_metric(self.base_metric, self.metric_params or {})
        self.global_metric_.fit(X, y)
        
        # 2. Assign Regions
        if self.region_assigner == 'kmeans':
            self.assigner_model_ = KMeans(
                n_clusters=self.n_regions, 
                random_state=self.random_state,
                **(self.assigner_params or {})
            )
            self.region_labels_ = self.assigner_model_.fit_predict(X)
        else:
            raise ValueError(f"Unsupported region assigner: {self.region_assigner}")
            
        # 3. Fit per-region metrics
        self.region_metrics_ = []
        
        labels = self.region_labels_  # Cluster assignments for X
        unique_regions = np.arange(self.n_regions)
        
        for k in unique_regions:
            mask = (labels == k)
            X_k = X[mask]
            
            # If y is provided, we filter it. 
            # If not provided, we pass None (appropriate for unsupervised metrics like RCA/PCA)
            y_k = y[mask] if y is not None else None
            
            if len(X_k) < self.min_samples_per_region:
                # Fallback to global metric
                self.region_metrics_.append(self.global_metric_)
            else:
                try:
                    metric = self._create_metric(self.base_metric, self.metric_params or {})
                    metric.fit(X_k, y_k)
                    self.region_metrics_.append(metric)
                except Exception as e:
                    warnings.warn(f"Failed to fit metric for region {k} (n={len(X_k)}): {e}. Using global metric.")
                    self.region_metrics_.append(self.global_metric_)
                    
        self._is_fitted = True
        return self

    def _get_region(self, x: np.ndarray) -> int:
        """Get region index for a single sample x (1D array)."""
        x = x.reshape(1, -1)
        return int(self.assigner_model_.predict(x)[0])

    def compute(
        self,
        x: np.ndarray | list | int | float,
        y: np.ndarray | list | int | float | None = None,
        axis: int = 0
    ) -> float | np.ndarray:
        """
        Compute distance between x and y.

        Uses the metric of region r(x).

        Args:
            x: First input (array-like)
            y: Second input, or None for the pairwise matrix of x. Each row
               i of that matrix is measured with the metric of x[i]'s region,
               so it need not be symmetric.
            axis: 0 compares rows. axis=1 is rejected, as it is for every other
                learned metric: a metric fitted on a feature space cannot treat
                that space's columns as points.

        This took **kwargs until it was noticed that nothing read them, so
        compute(x, y, axis=1) returned a row-wise answer while appearing to
        honour the request, and compute(x, y, nonsense=7) was accepted too. The
        other four learned metrics call validate_axis_for_learned_metric; this
        was the one that did not.
        """
        validate_axis_for_learned_metric(axis, "Local adaptive metric distance")
        self._check_is_fitted()
        x = as_float_array(x)
        
        if y is None:
            return self._compute_pairwise(x)

        y = as_float_array(y)
        
        # Single point pair
        if x.ndim == 1 and y.ndim == 1:
            k = self._get_region(x)
            return self.region_metrics_[k].compute(x, y)
            
        # x is 1D, y is 2D (one-to-many)
        if x.ndim == 1 and y.ndim == 2:
            k = self._get_region(x)
            return self.region_metrics_[k].compute(x, y)
            
        # x is 2D (many-to-many or many-to-one)
        # We need to compute row-by-row because each row of x might belong to a different region
        if x.ndim == 2:
            regions = self.assigner_model_.predict(x)
            dists = np.zeros(x.shape[0])
            
            # Optimization: Group by region to vectorize calls
            unique_regions = np.unique(regions)
            
            y_is_single = (y.ndim == 1)

            # One distance is produced per row of x, so a 2-D y must line up
            # row-for-row. Checked once here rather than inside the loop: the
            # region masks are all sized to len(x), so a mismatched y would
            # otherwise surface as an opaque IndexError from the first mask.
            if not y_is_single and len(y) != len(x):
                raise ValueError(
                    f"Shape mismatch: {x.shape} vs {y.shape}. When x and y are both "
                    "2-D they are compared row-wise, so they must have the same "
                    "number of rows."
                )

            for k in unique_regions:
                mask = (regions == k)
                X_k = x[mask]
                metric_k = self.region_metrics_[k]

                if y_is_single:
                    # One-to-many: this region's rows against the single point y
                    d_k = metric_k.compute(X_k, y)
                else:
                    # Row-wise paired: x[i] against y[i], so y takes the same mask
                    d_k = metric_k.compute(X_k, y[mask])

                dists[mask] = d_k

            return dists

        # Fallback
        k = self._get_region(x)
        return self.region_metrics_[k].compute(x, y)
        
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Global transform is ill-defined for local metrics because different regions 
        map to different spaces. 
        However, if all local metrics output same dimensionality, we could stack them.
        But generally, local metric distances are not simply Euclidean in valid global space.
        
        Returns X transformed by global metric as a fallback/baseline, or raises Error.
        """
        warnings.warn("LocalAdaptiveMetricDistance.transform() returns globally transformed features "
                      "using the fallback global metric. Local structural information may be lost.")
        self._check_is_fitted()
        return self.global_metric_.transform(X)

    def _compute_pairwise(self, X: np.ndarray) -> np.ndarray:
        """Matrix whose row i holds d(X[i], X[j]) in the metric of X[i]'s region.

        Exactly what compute(X[i], X) returns for each row, so the two modes
        agree. Where X[i] and X[j] lie in different regions the two
        directions use different metrics, and the matrix is not symmetric.
        The diagonal is exactly 0.
        """
        X = np.atleast_2d(X)
        regions = self.assigner_model_.predict(X)
        distances = np.empty((X.shape[0], X.shape[0]), dtype=np.float64)
        for i, k in enumerate(regions):
            distances[i] = self.region_metrics_[k].compute(X[i], X)
        np.fill_diagonal(distances, 0.0)
        return distances

    def save(self, path: str) -> None:
        """Save the fitted model to a pickle-free .npz archive.

        The archive holds the k-means centres that assign regions, the global
        fallback metric and each region's metric, all as plain arrays, so
        loading it never unpickles anything.

        Raises:
            ValueError: If metric_params, assigner_params or random_state
                hold values that JSON cannot represent
        """
        self._check_is_fitted()
        meta = {
            "base_metric": self.base_metric,
            "n_regions": self.n_regions,
            "region_assigner": self.region_assigner,
            "metric_params": self.metric_params,
            "assigner_params": self.assigner_params,
            "min_samples_per_region": self.min_samples_per_region,
            "random_state": self.random_state,
        }
        for key, value in meta.items():
            try:
                json.dumps(value)
            except TypeError as exc:
                raise ValueError(
                    f"Cannot save: {key} must hold plain numbers, strings, "
                    f"lists and dicts, as JSON stores them ({exc})."
                ) from exc
        meta_json = json.dumps(meta)

        arrays: dict[str, Any] = {
            "meta": np.array(meta_json),
            "centres": np.asarray(self.assigner_model_.cluster_centers_),
            "region_is_global": np.array([m is self.global_metric_ for m in self.region_metrics_]),
        }
        arrays.update(prefixed(self.global_metric_._to_arrays(), "global"))
        for k, metric in enumerate(self.region_metrics_):
            if metric is not self.global_metric_:
                arrays.update(prefixed(metric._to_arrays(), f"region{k}"))
        save_arrays(path, arrays)

    @classmethod
    def load(cls, path: str) -> 'LocalAdaptiveMetricDistance':
        """Load a model written by save().

        The archive is pickle-free.
        """
        data = load_arrays(path)
        meta = json.loads(str(data["meta"]))
        instance = cls(**meta)
        metric_cls = type(instance._create_metric(instance.base_metric, instance.metric_params or {}))
        instance.global_metric_ = metric_cls._from_arrays(unprefixed(data, "global"))
        instance.region_metrics_ = [
            instance.global_metric_ if is_global
            else metric_cls._from_arrays(unprefixed(data, f"region{k}"))
            for k, is_global in enumerate(data["region_is_global"])
        ]
        instance.assigner_model_ = _NearestCentre(data["centres"])
        instance.n_features_in_ = instance.assigner_model_.cluster_centers_.shape[1]
        instance._is_fitted = True
        return instance


def local_adaptive_metric_distance(x, y=None, fitted_model=None):
    if fitted_model is None:
        raise ValueError("Requires fitted_model")
    return fitted_model.compute(x, y)
