# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""distmeasures: 91 distance and similarity measures behind one interface."""

from typing import TYPE_CHECKING, Any

from .registry import get_distance, get_available_distances, register_distance
from .io import prepare_data, prepare_categorical_data, prepare_distribution_data
from .demo import demo, run_demo, available_demos
from .cross import cross_distance, dataset_statistics, nearest, pairwise_distance
from .metadata import MetricInfo, find_metrics, get_metric_info, to_distance
from .compare import compare_metrics

if TYPE_CHECKING:  # loaded on first use by __getattr__ below
    from .sklearn import DistanceKNNClassifier, as_sklearn_metric

__version__ = "0.1.0"
__all__ = [
    "get_distance",
    "get_available_distances",
    "prepare_data",
    "prepare_categorical_data",
    "prepare_distribution_data",
    "register_distance",
    "demo",
    "run_demo",
    "available_demos",
    "cross_distance",
    "pairwise_distance",
    "nearest",
    "dataset_statistics",
    "MetricInfo",
    "get_metric_info",
    "find_metrics",
    "to_distance",
    "compare_metrics",
    "DistanceKNNClassifier",
    "as_sklearn_metric",
]


def __getattr__(name: str) -> Any:
    """Load the scikit-learn integration on first use, so that importing the
    package does not import scikit-learn."""
    if name in ("DistanceKNNClassifier", "as_sklearn_metric"):
        from . import sklearn
        return getattr(sklearn, name)
    raise AttributeError(f"module 'distmeasures' has no attribute {name!r}")
