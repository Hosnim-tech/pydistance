# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""scikit-learn integration: the learned metrics as estimators, as_sklearn_metric,
DistanceKNNClassifier and compare_metrics.

scikit-learn's own estimator checks are run on every estimator here. The one
expected failure is deliberate: transform() reads a single 1-D point as one
row, as it has since 0.1, where scikit-learn would refuse it.
"""

import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    LeaveOneGroupOut,
    LeaveOneOut,
    cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import parametrize_with_checks

import distmeasures
from distmeasures import DistanceKNNClassifier, as_sklearn_metric, compare_metrics, get_distance
from distmeasures.compare import MetricComparison, MetricScore, _name, candidate_metrics
from distmeasures.learned import (
    KernelMahalanobisDistance,
    LMNNDistance,
    LocalAdaptiveMetricDistance,
    NCADistance,
    RCADistance,
)
from distmeasures.learned._estimator import MetricNotFittedError
from distmeasures.mixed import HVDMDistance

X_IRIS, Y_IRIS = load_iris(return_X_y=True)
LEARNED = [LMNNDistance(max_iter=20), NCADistance(max_iter=20), RCADistance(),
           KernelMahalanobisDistance()]


def _expected_failures(estimator):
    if isinstance(estimator, DistanceKNNClassifier):
        return {}
    return {"check_fit2d_predict1d": "transform() reads one 1-D point as one row"}


@parametrize_with_checks(LEARNED + [LocalAdaptiveMetricDistance(n_regions=2),
                                    DistanceKNNClassifier(),
                                    DistanceKNNClassifier("cosine", weights="distance"),
                                    DistanceKNNClassifier("seuclidean", n_neighbors=3)],
                         expected_failed_checks=_expected_failures)
def test_scikit_learn_estimator_checks(estimator, check):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check(estimator)


# --- The learned metrics as estimators ----------------------------------------

class TestLearnedEstimators:

    @pytest.mark.parametrize("model", LEARNED + [LocalAdaptiveMetricDistance(n_regions=2)],
                             ids=lambda m: type(m).__name__)
    def test_get_set_params_and_clone(self, model):
        params = model.get_params()
        twin = clone(model)
        assert twin.get_params() == params and twin is not model
        assert not twin._is_fitted

    def test_set_params_reaches_fit(self):
        model = LMNNDistance().set_params(k=2, max_iter=5)
        assert model.k == 2 and model.max_iter == 5

    def test_the_unfitted_error_is_both_kinds(self):
        with pytest.raises(RuntimeError, match="not fitted"):
            LMNNDistance().transform(X_IRIS)
        with pytest.raises(NotFittedError):
            KernelMahalanobisDistance().transform(X_IRIS)
        assert issubclass(MetricNotFittedError, ValueError)

    def test_in_a_pipeline_and_a_grid_search(self):
        pipe = make_pipeline(NCADistance(max_iter=10), KNeighborsClassifier(3))
        search = GridSearchCV(pipe, {"ncadistance__n_components": [2, 4]}, cv=3).fit(X_IRIS, Y_IRIS)
        assert search.best_params_["ncadistance__n_components"] in (2, 4)
        assert search.best_score_ > 0.8

    def test_transform_is_the_learned_space(self):
        model = RCADistance().fit(X_IRIS, Y_IRIS)
        Z = model.transform(X_IRIS[:5])
        np.testing.assert_allclose(np.linalg.norm(Z[0] - Z[1]), model.compute(X_IRIS[0], X_IRIS[1]))
        assert model.n_features_in_ == 4

    def test_loaded_models_know_their_features(self, tmp_path):
        model = RCADistance().fit(X_IRIS, Y_IRIS)
        model.save(str(tmp_path / "rca"))
        loaded = RCADistance.load(str(tmp_path / "rca.npz"))
        assert loaded.n_features_in_ == 4
        np.testing.assert_allclose(loaded.transform(X_IRIS[:3]), model.transform(X_IRIS[:3]))
        kernel = KernelMahalanobisDistance().fit(X_IRIS[::3], Y_IRIS[::3])
        kernel.save(str(tmp_path / "kernel"))
        assert KernelMahalanobisDistance.load(str(tmp_path / "kernel.npz")).n_features_in_ == 4

    def test_a_kernel_metric_over_a_learned_metric_is_one_transformation(self):
        """compute() must not apply the base metric's transformation a second time."""
        model = KernelMahalanobisDistance(base_metric="rca").fit(X_IRIS[::3], Y_IRIS[::3])
        Z = model.transform(X_IRIS[:3])
        assert model.compute(X_IRIS[0], X_IRIS[1]) == pytest.approx(np.linalg.norm(Z[0] - Z[1]))

    def test_a_kernel_metric_over_a_measure_without_a_transform(self):
        base = HVDMDistance(feature_types="numeric")
        model = KernelMahalanobisDistance(base_metric=base).fit(X_IRIS[::3], Y_IRIS[::3])
        pairwise = model.compute(X_IRIS[:4])
        assert pairwise.shape == (4, 4)
        assert model.compute(X_IRIS[0], X_IRIS[1]) == pytest.approx(pairwise[0, 1])

    def test_a_kernel_metric_over_a_scikit_learn_transformer(self):
        from sklearn.neighbors import NeighborhoodComponentsAnalysis
        model = KernelMahalanobisDistance(
            base_metric=NeighborhoodComponentsAnalysis(max_iter=5, random_state=0))
        model.fit(X_IRIS[::3], Y_IRIS[::3])
        assert model.transform(X_IRIS[:2]).shape[0] == 2
        assert model.compute(X_IRIS[0], X_IRIS[1]) > 0


# --- as_sklearn_metric --------------------------------------------------------

class TestAsSklearnMetric:

    def test_in_kneighbors(self):
        knn = KNeighborsClassifier(3, algorithm="brute", metric=as_sklearn_metric("manhattan"))
        reference = KNeighborsClassifier(3, algorithm="brute", metric="manhattan")
        np.testing.assert_array_equal(knn.fit(X_IRIS, Y_IRIS).predict(X_IRIS[::7]),
                                      reference.fit(X_IRIS, Y_IRIS).predict(X_IRIS[::7]))

    def test_a_similarity_becomes_a_distance(self):
        f = as_sklearn_metric("cosine")
        assert f([1.0, 0.0], [1.0, 0.0]) == 0.0
        # Cosine lies in [-1, 1]: d = (1 - s) / 2.
        assert f([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.5)
        raw = as_sklearn_metric("cosine", as_distance=False)
        assert raw([1.0, 0.0], [1.0, 0.0]) == 1.0

    def test_an_unbounded_similarity_is_refused_up_front(self):
        with pytest.raises(ValueError, match="no upper bound"):
            as_sklearn_metric("inner_product")
        assert as_sklearn_metric("inner_product", as_distance=False)([1, 2], [3, 4]) == 11.0

    def test_parameters_and_pickling(self):
        f = as_sklearn_metric("minkowski", p=3)
        assert f([0, 0], [3, 4]) == pytest.approx(get_distance("minkowski", [0, 0], [3, 4], p=3))
        assert pickle.loads(pickle.dumps(f))([0, 0], [3, 4]) == f([0, 0], [3, 4])
        assert "MinkowskiDistance" in repr(f)


# --- DistanceKNNClassifier ----------------------------------------------------

class TestDistanceKNNClassifier:

    @pytest.mark.parametrize("metric", ["euclidean", "manhattan", "chebyshev"])
    @pytest.mark.parametrize("weights", ["uniform", "distance"])
    def test_equals_scikit_learn(self, metric, weights):
        # Continuous data, so that no two neighbours tie: the two break ties
        # differently (this package keeps the training order).
        rng = np.random.default_rng(3)
        X = rng.normal(size=(120, 4)) + np.repeat(np.eye(3, 4) * 2, 40, axis=0)
        y = np.repeat([0, 1, 2], 40)
        ours = DistanceKNNClassifier(metric, 7, weights=weights).fit(X[::2], y[::2])
        theirs = KNeighborsClassifier(7, weights=weights, metric=metric,
                                      algorithm="brute").fit(X[::2], y[::2])
        np.testing.assert_allclose(ours.predict_proba(X[1::2]), theirs.predict_proba(X[1::2]),
                                   atol=1e-12)
        np.testing.assert_array_equal(ours.predict(X[1::2]), theirs.predict(X[1::2]))

    def test_strings(self):
        names = ["anna", "anne", "ann", "bob", "rob", "bobby"]
        knn = DistanceKNNClassifier("edit_distance", 3).fit(names, list("aaabbb"))
        assert knn.predict(["annie", "robby"]).tolist() == ["a", "b"]
        values, indices = knn.kneighbors(["anne"], n_neighbors=2)
        assert indices[0, 0] == 1 and values[0, 0] == 0.0
        assert knn.kneighbors(["anne"], 1, return_distance=False).shape == (1, 1)

    def test_a_similarity_ranks_and_weighs_by_closeness(self):
        names = ["anna", "anne", "ann", "bob", "rob", "bobby"]
        knn = DistanceKNNClassifier("jaro_winkler", 3, weights="distance").fit(names, list("aaabbb"))
        assert knn.predict(["anna"]).tolist() == ["a"]
        proba = knn.predict_proba(["anna"])
        assert proba[0, 0] == 1.0  # an exact match alone votes

    def test_time_series_and_mixed_records(self):
        series = [np.sin(np.linspace(0, 6, n)) for n in (20, 25, 30)] + \
                 [np.linspace(0, 1, n) for n in (20, 25, 30)]
        knn = DistanceKNNClassifier("dtw", 1).fit(series, [0, 0, 0, 1, 1, 1])
        assert knn.predict([np.sin(np.linspace(0, 6, 22)), np.linspace(0, 1, 27)]).tolist() == [0, 1]
        records = np.array([[25, "red"], [30, "red"], [60, "blue"], [65, "blue"]], dtype=object)
        knn = DistanceKNNClassifier("gower", 1, metric_params={
            "feature_types": ["numeric", "categorical"]}).fit(records, [0, 0, 1, 1])
        assert np.allclose(knn.statistics_["ranges"], [40.0, np.nan], equal_nan=True)
        assert knn.predict(np.array([[28, "red"], [61, "blue"]], dtype=object)).tolist() == [0, 1]

    def test_text_categories(self):
        X = np.array([["red", "S"], ["red", "M"], ["blue", "L"], ["blue", "XL"]], dtype=object)
        knn = DistanceKNNClassifier("goodall", 1).fit(X, [0, 0, 1, 1])
        assert set(knn.statistics_) == {"freq_dicts"}
        assert knn.predict(np.array([["red", "XL"], ["blue", "S"]], dtype=object)).shape == (2,)

    def test_an_unfitted_learned_metric_is_fitted_on_the_training_data(self):
        metric = LMNNDistance(max_iter=5)
        knn = DistanceKNNClassifier(metric, 3).fit(X_IRIS, Y_IRIS)
        assert knn.metric_._is_fitted and not metric._is_fitted
        fitted = RCADistance().fit(X_IRIS, Y_IRIS)
        assert DistanceKNNClassifier(fitted, 3).fit(X_IRIS[:50], Y_IRIS[:50]).metric_ is fitted
        records = np.array([[25, "red"], [30, "red"], [60, "blue"], [65, "blue"]], dtype=object)
        knn = DistanceKNNClassifier(HVDMDistance(feature_types=["numeric", "categorical"]), 1)
        assert knn.fit(records, [0, 0, 1, 1]).predict(records).tolist() == [0, 0, 1, 1]

    def test_a_grid_search_over_measures(self):
        search = GridSearchCV(DistanceKNNClassifier(),
                              {"metric": ["euclidean", "cosine"], "n_neighbors": [1, 5]}, cv=3)
        search.fit(X_IRIS, Y_IRIS)
        assert search.best_params_["metric"] in ("euclidean", "cosine")
        assert cross_val_score(DistanceKNNClassifier("canberra"), X_IRIS, Y_IRIS, cv=3).mean() > 0.9

    def test_callable_weights_and_nan_distances(self):
        knn = DistanceKNNClassifier("euclidean", 3, weights=lambda d: np.exp(-d))
        assert knn.fit(X_IRIS, Y_IRIS).predict_proba(X_IRIS[:1]).sum() == pytest.approx(1.0)
        # Every distance is NaN: the neighbours vote equally.
        knn = DistanceKNNClassifier("euclidean", 2, weights=lambda d: d * np.nan).fit(
            [[0.0], [1.0], [2.0]], [0, 1, 1])
        np.testing.assert_allclose(knn.predict_proba([[0.1]]), [[0.5, 0.5]])

    @pytest.mark.parametrize("kwargs, message", [
        ({"n_neighbors": 0}, "n_neighbors must be an integer"),
        ({"weights": "inverse"}, "weights must be"),
    ])
    def test_invalid_parameters(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            DistanceKNNClassifier(**kwargs).fit(X_IRIS, Y_IRIS)

    def test_more_neighbours_than_items(self):
        knn = DistanceKNNClassifier("euclidean", 10).fit(X_IRIS[:4], Y_IRIS[:4])
        with pytest.raises(ValueError, match="n_neighbors <= n_samples_fit"):
            knn.predict(X_IRIS[:1])

    def test_a_measure_without_metadata(self):
        from distmeasures.numeric.euclidean import EuclideanDistance

        class Unregistered(EuclideanDistance):
            pass
        knn = DistanceKNNClassifier(Unregistered(), 3, weights="distance").fit(X_IRIS, Y_IRIS)
        with pytest.raises(ValueError, match="no metadata"):
            knn.predict(X_IRIS[:2])

    def test_labels_must_match_the_items(self):
        with pytest.raises(ValueError, match="one label per item"):
            DistanceKNNClassifier("edit_distance").fit(["a", "b"], [0])


# --- compare_metrics ----------------------------------------------------------

class TestCompareMetrics:

    def test_the_best_measure_and_the_table(self):
        report = compare_metrics(X_IRIS, Y_IRIS, ["euclidean", "manhattan", "cosine"], k=5)
        scores = {row["metric"]: row["mean"] for row in report.table()}
        assert report.best() == max(scores, key=scores.get)
        expected = cross_val_score(DistanceKNNClassifier("manhattan", 5), X_IRIS, Y_IRIS,
                                   cv=report_splitter()).mean()
        assert scores["manhattan"] == pytest.approx(expected)
        frame = report.to_frame()
        assert list(frame.index) == [r["metric"] for r in report.table()]
        assert "5-fold" in repr(report)

    def test_a_failing_measure_is_reported_not_raised(self):
        names = ["kitten", "sitting", "mitten", "smitten", "fitting", "knitting"]
        report = compare_metrics(names, [0, 1, 0, 0, 1, 1], ["edit_distance", "string_hamming"],
                                 cv=2, k=1)
        failed = [r for r in report.results if r.error is not None]
        assert [r.metric for r in failed] == ["string_hamming"] and report.best() == "edit_distance"
        assert "failed: ValueError" in repr(report)

    def test_nothing_scored(self):
        report = MetricComparison([MetricScore("x", np.nan, np.nan, (), 0.0, "boom")],
                                  "accuracy", 5, 5)
        with pytest.raises(ValueError, match="No measure could be scored"):
            report.best()
        with pytest.raises(ValueError, match="No measure to compare"):
            compare_metrics(X_IRIS, Y_IRIS, [])

    def test_plot(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        report = MetricComparison([MetricScore("a", 0.9, 0.02, (0.9,), 0.1),
                                   MetricScore("b", 0.8, 0.05, (0.8,), 0.1),
                                   MetricScore("c", np.nan, np.nan, (), 0.0, "boom")],
                                  "accuracy", 5, 5)
        ax = report.plot()
        heights = {t.get_text(): t.get_position()[1] for t in ax.get_yticklabels()}
        assert set(heights) == {"a", "b"} and heights["a"] > heights["b"]  # best on top
        assert "1 measure could not be scored" in ax.get_title(loc="left")
        _, other = plt.subplots()
        assert report.plot(ax=other, top=1) is other
        assert MetricComparison([], "accuracy", 5, 5).plot().get_title(loc="left") == ""
        plt.close("all")

    def test_candidates_follow_the_data(self):
        assert "euclidean" in candidate_metrics(X_IRIS)
        assert "jaccard" in candidate_metrics(np.array([[0, 1], [1, 1]]))
        assert "jensen_shannon" in candidate_metrics(np.array([[0.2, 0.8], [0.5, 0.5]]))
        assert "edit_distance" in candidate_metrics(["ab", "abc"])
        assert candidate_metrics([np.zeros(3), np.zeros(5)])[0] == "dtw"
        assert candidate_metrics(np.array([[1, "a"]], dtype=object)) == ["gower", "heom"]
        assert "minkowski" not in candidate_metrics(np.array([[1.5, 2.0]])) or \
            not distmeasures.get_metric_info("minkowski").requires

    def test_default_candidates_and_a_custom_splitter(self):
        report = compare_metrics(X_IRIS[::3], Y_IRIS[::3], cv=KFold(3), k=3)
        assert len(report.results) == len(candidate_metrics(X_IRIS)) and report.n_splits == 3

    def test_the_folds_are_counted_for_any_splitter(self):
        # Leave-one-out needs the data to count its folds.
        report = compare_metrics(X_IRIS[::10], Y_IRIS[::10], ["euclidean"], cv=LeaveOneOut(), k=1)
        assert report.n_splits == len(Y_IRIS[::10]) == len(report.results[0].scores)
        # Every measure failed: the splitter counts them, or 0 when it needs groups.
        failed = compare_metrics(["ab", "abc", "b", "bc"], [0, 0, 1, 1], ["string_hamming"], cv=2)
        assert failed.results[0].error is not None and failed.n_splits == 2
        grouped = compare_metrics(X_IRIS, Y_IRIS, ["euclidean"], cv=LeaveOneGroupOut())
        assert grouped.results[0].error is not None and grouped.n_splits == 0

    def test_names_of_distance_objects(self):
        from distmeasures.numeric.euclidean import EuclideanDistance
        assert _name(EuclideanDistance()) == "euclidean"

        class Custom(EuclideanDistance):
            pass
        assert _name(Custom()) == "Custom"


def report_splitter():
    from sklearn.model_selection import StratifiedKFold
    return StratifiedKFold(5, shuffle=True, random_state=0)
