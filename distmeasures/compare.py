# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Which measure suits a dataset: k-nearest-neighbour accuracy, cross-validated.

compare_metrics() scores each candidate measure by the cross-validated
accuracy of a k-nearest-neighbour classifier that uses it, with the same
folds for every measure, and returns a report: best(), table(), to_frame()
and plot(). Left to choose, it tries every measure that suits the data and
needs no parameter of its own.
"""

import importlib
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import BaseDistance
from .metadata import find_metrics, get_metric_info

#: Colours of plot(): the accent for the best measure, a recessive gray for the
#: rest, and the inks of text, whiskers and the grid.
_ACCENT, _MUTED, _INK, _SECONDARY, _GRID = "#257de0", "#c2c2c2", "#191919", "#666666", "#e7e7e7"


@dataclass(frozen=True)
class MetricScore:
    """One measure's result.

    Attributes:
        metric: Its name.
        mean: The mean score over the folds; NaN if it failed.
        std: The standard deviation of the fold scores.
        scores: The score of each fold.
        seconds: Time to fit and score all folds.
        error: Why it failed, or None.
        warning: The first warning it raised, or None.
    """

    metric: str
    mean: float
    std: float
    scores: tuple[float, ...]
    seconds: float
    error: str | None = None
    warning: str | None = None


class MetricComparison:
    """The scores of several measures on one dataset, best first."""

    def __init__(self, results: list[MetricScore], scoring: str, n_neighbors: int, n_splits: int):
        key = [(np.isnan(r.mean), -np.nan_to_num(r.mean, nan=0.0), r.std) for r in results]
        self.results = [results[i] for i in sorted(range(len(results)), key=key.__getitem__)]
        self.scoring, self.n_neighbors, self.n_splits = scoring, n_neighbors, n_splits

    def best(self) -> str:
        """The name of the measure with the highest mean score (the smallest spread on a tie).

        Raises:
            ValueError: When every measure failed.
        """
        if not self.results or np.isnan(self.results[0].mean):
            raise ValueError("No measure could be scored; see table() for the errors.")
        return self.results[0].metric

    def table(self) -> list[dict[str, Any]]:
        """One dict per measure, best first: metric, mean, std, seconds, error, warning."""
        return [{"metric": r.metric, "mean": r.mean, "std": r.std, "seconds": r.seconds,
                 "error": r.error, "warning": r.warning} for r in self.results]

    def to_frame(self) -> Any:
        """table() as a pandas DataFrame indexed by metric."""
        # By name: pandas and matplotlib are optional, absent where types are checked.
        pd = importlib.import_module("pandas")
        return pd.DataFrame(self.table()).set_index("metric")

    def __repr__(self) -> str:
        lines = [f"{self.scoring} of {self.n_neighbors}-NN, {self.n_splits}-fold cross-validation",
                 f"{'metric':<26}{'mean':>8}{'std':>8}{'seconds':>9}"]
        for r in self.results:
            if r.error is not None:
                lines.append(f"{r.metric:<26}  failed: {r.error[:60]}")
            else:
                lines.append(f"{r.metric:<26}{r.mean:>8.4f}{r.std:>8.4f}{r.seconds:>9.2f}")
        return "\n".join(lines)

    def plot(self, ax: Any = None, top: int | None = None) -> Any:
        """A bar per measure, best on top, with the spread over the folds as whiskers.

        The best measure is drawn in the accent colour and labelled with its
        score; measures that failed are left out and counted in the caption.

        Args:
            ax: A matplotlib Axes to draw in; a new figure when None.
            top: Draw only this many of the best measures.

        Returns:
            The Axes.
        """
        plt = importlib.import_module("matplotlib.pyplot")
        scored = [r for r in self.results if r.error is None and not np.isnan(r.mean)]
        failed = len(self.results) - len(scored)
        scored = scored[:top] if top is not None else scored
        if ax is None:
            _, ax = plt.subplots(figsize=(6.4, 0.9 + 0.32 * max(len(scored), 1)))
        rows = np.arange(len(scored))[::-1]
        means = np.array([r.mean for r in scored])
        colours = [_ACCENT if i == 0 else _MUTED for i in range(len(scored))]
        ax.barh(rows, means, height=0.55, color=colours, zorder=2)
        ax.errorbar(means, rows, xerr=[r.std for r in scored], fmt="none", ecolor=_SECONDARY,
                    elinewidth=1, capsize=0, zorder=3)
        if scored:
            best = scored[0]
            ax.annotate(f"{best.mean:.3f}", (best.mean + best.std, rows[0]), xytext=(4, 0),
                        textcoords="offset points", va="center", color=_INK, fontsize=9)
        ax.set_yticks(rows, [r.metric for r in scored])
        low = min(0.0, float(np.min(means - 0.05))) if scored else 0.0
        high = max(1.0, float(np.max(means + 0.1))) if scored else 1.0
        ax.set_xlim(low, high)
        ax.set_xlabel(f"mean {self.scoring} ({self.n_splits}-fold, {self.n_neighbors}-NN)",
                      color=_SECONDARY)
        ax.tick_params(colors=_SECONDARY, length=0)
        ax.grid(axis="x", color=_GRID, linewidth=1, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(_GRID)
        if failed:
            ax.set_title(f"{failed} measure{'s' if failed > 1 else ''} could not be scored "
                         "(see table())", loc="left", fontsize=9, color=_SECONDARY)
        return ax


def candidate_metrics(X: Any) -> list[str]:
    """The measures that suit X and need no parameter of their own, in manual order.

    A list of strings: the string measures. A list of 1-D arrays of different
    lengths: the time-series measures. A DataFrame or an array of objects:
    Gower and HEOM. An array of numbers: the measures on vectors, plus the
    binary ones for 0/1 data and the distribution ones when every row is a
    probability vector.
    """
    from .utils.tables import pandas_kind
    if isinstance(X, (list, tuple)) and X and all(isinstance(x, str) for x in X):
        inputs = {"strings", "sequences"}
    elif isinstance(X, (list, tuple)) and len({np.shape(x) for x in X}) > 1:
        inputs = {"time series"}
    elif pandas_kind(X) == "frame" or _holds_text(X):
        inputs = {"mixed rows"}
    else:
        values = np.asarray(X, dtype=np.float64)
        inputs = {"vectors"}
        if np.isin(values, (0.0, 1.0)).all():
            inputs.add("binary vectors")
        if values.ndim == 2 and (values >= 0).all() and np.allclose(values.sum(axis=1), 1.0):
            inputs.add("probability vectors")
    names = [n for n in find_metrics() if get_metric_info(n).input in inputs]
    return [n for n in names if not get_metric_info(n).requires]


def _holds_text(X: Any) -> bool:
    try:
        np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError):
        return True
    return False


def _name(metric: str | BaseDistance) -> str:
    if isinstance(metric, str):
        return metric
    from .cross import _info
    info = _info(metric)
    return info.name if info is not None else type(metric).__name__


def compare_metrics(X: Any, y: Any, metrics: list[str | BaseDistance] | None = None, *,
                    cv: int | Any = 5, k: int = 5, weights: str = "uniform",
                    scoring: str | None = None, metric_params: dict[str, dict] | None = None,
                    n_jobs: int | None = None, random_state: int | None = 0) -> MetricComparison:
    """Score measures by the cross-validated accuracy of k-NN classification with each.

    Every measure is evaluated on the same folds, with its dataset statistics
    taken from each training fold. A measure that fails on the data is
    reported with its error rather than stopping the comparison; warnings
    are recorded, not shown.

    Args:
        X: The items: an array of rows, a DataFrame, or a list of strings,
            series or samples.
        y: Their class labels.
        metrics: Names or distance objects; an unfitted learned metric is
            fitted on each training fold. None tries candidate_metrics(X).
        cv: The number of folds (stratified and shuffled with random_state),
            or any scikit-learn splitter.
        k: The number of neighbours.
        weights: "uniform" or "distance", as for DistanceKNNClassifier.
        scoring: A scikit-learn scoring name; accuracy when None.
        metric_params: Parameters per measure name, e.g.
            {"minkowski": {"p": 3}, "gower": {"feature_types": [...]}}.
        n_jobs: Folds evaluated in parallel.
        random_state: Seed of the fold shuffle.

    Returns:
        A MetricComparison, best first.

    Examples:
        >>> from sklearn.datasets import load_iris
        >>> X, y = load_iris(return_X_y=True)
        >>> report = compare_metrics(X, y, ["euclidean", "manhattan", "cosine"], k=5)
        >>> report.best() in {"euclidean", "manhattan", "cosine"}
        True
    """
    from sklearn.model_selection import StratifiedKFold, cross_validate

    from .sklearn import DistanceKNNClassifier
    chosen: list[str | BaseDistance] = list(candidate_metrics(X) if metrics is None else metrics)
    if not chosen:
        raise ValueError("No measure to compare: pass metrics=[...]")
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state) \
        if isinstance(cv, int) else cv
    params = metric_params or {}
    results = []
    # error_score="raise", through a dict: scikit-learn's annotation says float.
    options: dict[str, Any] = {"error_score": "raise"}
    for metric in chosen:
        name = _name(metric)
        estimator = DistanceKNNClassifier(metric, n_neighbors=k, weights=weights,
                                          metric_params=params.get(name))
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                scores = cross_validate(estimator, X, y, cv=splitter, scoring=scoring,
                                        n_jobs=n_jobs, **options)["test_score"]
                error = None
            except Exception as exc:  # noqa: BLE001 - a failing measure is reported, not raised
                scores, error = np.array([np.nan]), f"{type(exc).__name__}: {exc}"
        warning = str(caught[0].message) if caught else None
        results.append(MetricScore(name, float(np.mean(scores)), float(np.std(scores)),
                                   tuple(float(s) for s in scores), time.perf_counter() - start,
                                   error, warning))
    return MetricComparison(results, scoring or "accuracy", k, _n_splits(splitter, X, y, results))


def _n_splits(splitter: Any, X: Any, y: Any, results: list[MetricScore]) -> int:
    """The number of folds: as a measure was scored, or as the splitter counts them.

    Leave-one-out counts its folds from the data; a splitter that needs
    groups, which compare_metrics does not pass, has failed every measure
    and counts 0.
    """
    for result in results:
        if result.error is None:
            return len(result.scores)
    try:
        return int(splitter.get_n_splits(X, y))
    except (TypeError, ValueError):
        return 0
