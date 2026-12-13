# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Checks for defects found in review: graph edit distance, malformed files,
undefined values, input forms, covariances, persistence and the information
measures.

Each class names the defect it guards. The mode-agreement and identity checks
for every registered metric are in test_mode_agreement.py.
"""

import itertools
import warnings

import numpy as np
import pytest

from distmeasures import get_distance, prepare_data
from distmeasures.base import BaseDistance
from distmeasures.io import load_categorical_data, load_data


# --- Graph edit distance: the value is an upper bound -----------------------

def _exact_ged(g1, g2):
    """Exact GED by trying every node mapping (unit costs): for small graphs only."""
    from distmeasures.utils import edit_path_cost
    best = np.inf
    n1, n2 = g1.node_count, g2.node_count
    for k in range(min(n1, n2) + 1):
        for sources in itertools.combinations(range(n1), k):
            for targets in itertools.permutations(range(n2), k):
                mapping = dict(zip(sources, targets))
                best = min(best, edit_path_cost(g1, g2, mapping, 1.0, 1.0, 1.0, 1.0))
    return best


def _random_graph(rng):
    n = int(rng.integers(1, 6))
    edges = [(a, b) for a, b in itertools.combinations(range(n), 2) if rng.random() < 0.45]
    labels = {v: "xyz"[int(rng.integers(3))] for v in range(n)}
    return {"nodes": list(range(n)), "edges": edges, "labels": labels}


def _label(graph, node):
    return graph["labels"][node]


class TestGraphEditDistanceIsAnUpperBound:
    """The cost of the node assignment alone is neither a bound nor a
    distance: it is 0 for some pairs of different graphs."""

    def test_never_below_the_exact_distance_and_symmetric(self):
        from distmeasures.utils import index_graph
        rng = np.random.default_rng(7)
        hits = 0
        for _ in range(150):
            a, b = _random_graph(rng), _random_graph(rng)
            value = get_distance("graph_edit", a, b, get_node_label=_label)
            exact = _exact_ged(index_graph(a, get_node_label=_label),
                               index_graph(b, get_node_label=_label))
            assert value >= exact - 1e-12
            assert value == get_distance("graph_edit", b, a, get_node_label=_label)
            hits += value == exact
        # Riesen-Bunke is usually exact on graphs this small.
        assert hits >= 100

    def test_the_value_is_the_cost_of_an_edit_path(self):
        """Different graphs are a positive distance apart."""
        one_edge = {"A": ["B"], "B": ["A"]}
        no_edge = {"A": [], "B": []}
        assert get_distance("graph_edit", one_edge, no_edge) == 1.0
        assert get_distance("graph_edit", one_edge, {"A": []}) == 2.0

    def test_edit_path_cost_counts_every_operation(self):
        from distmeasures.utils import edit_path_cost, index_graph
        g1 = index_graph({"A": ["B"], "B": ["A"]})
        g2 = index_graph({"A": ["C"], "C": ["A"]})
        # Keep A, relabel B to C: one substitution, the edge is kept.
        assert edit_path_cost(g1, g2, {0: 0, 1: 1}, 1.0, 1.0, 1.0, 1.0) == 1.0
        # Map nothing: delete 2 nodes and 1 edge, insert 2 nodes and 1 edge.
        assert edit_path_cost(g1, g2, {}, 1.0, 1.0, 1.0, 1.0) == 6.0


# --- Loaders reject malformed files -----------------------------------------

class TestMalformedFilesRaise:
    """Read naively, the ragged CSV "1,2 / 3" becomes array(3.), losing data silently."""

    @pytest.mark.parametrize("content", [
        "1,2\n3\n", "1;2\n3\n", "1\t2\n3\n", "1 2\n3\n", "a,b\n1,2\n3\n",
    ])
    def test_ragged_numeric_rows_raise(self, tmp_path, content):
        path = tmp_path / "ragged.csv"
        path.write_text(content)
        with pytest.raises(ValueError, match="different numbers of fields"):
            load_data(path)
        with pytest.raises(ValueError, match="different numbers of fields"):
            prepare_data(str(path))

    def test_ragged_categorical_rows_raise(self, tmp_path):
        path = tmp_path / "ragged.csv"
        path.write_text("colour,size\nred,small\nblue\n")
        with pytest.raises(ValueError, match="different numbers of fields"):
            load_categorical_data(path)

    @pytest.mark.parametrize("content,shape", [
        ("3\n", (1,)), ("1,2\n", (2,)), ("1,2\n3,4\n", (2, 2)), ("x,y\n1,2\n3,4\n", (2, 2)),
    ])
    def test_well_formed_files_keep_their_shape(self, tmp_path, content, shape):
        path = tmp_path / "data.csv"
        path.write_text(content)
        assert load_data(path).shape == shape

    def test_a_saved_scalar_loads_as_one_value(self, tmp_path):
        path = tmp_path / "scalar.npy"
        np.save(path, np.float64(3.0))
        assert load_data(path).shape == (1,)


# --- Undefined values are NaN -----------------------------------------------

class TestUndefinedValuesAreNaN:
    """0.0 for the cosine of a zero vector or the correlation of a constant
    one would read as a real answer."""

    @pytest.mark.parametrize("name", ["cosine", "angular_distance", "pearson", "correlation"])
    def test_degenerate_vectors(self, name):
        constant = np.array([2.0, 2.0, 2.0])
        zero = np.zeros(3)
        other = np.array([1.0, 2.0, 4.0])
        degenerate = zero if name in {"cosine", "angular_distance"} else constant
        assert np.isnan(get_distance(name, degenerate, other))
        matrix = get_distance(name, np.vstack([other, degenerate, other[::-1]]))
        assert np.all(np.isnan(matrix[1])) and np.all(np.isnan(matrix[:, 1]))
        assert not np.any(np.isnan(matrix[np.ix_([0, 2], [0, 2])]))

    def test_no_negative_zero(self):
        p = np.array([0.2, 0.3, 0.5])
        assert str(get_distance("bhattacharyya", p, p)) != "-0.0"
        matrix = get_distance("bhattacharyya", np.vstack([p, p]))
        assert not np.any(np.signbit(matrix))

    def test_a_read_only_result_is_copied_before_the_sign_fix(self):
        class ReadOnly(BaseDistance):
            def name(self):
                return "read_only"

            def compute(self, x, y=None, axis=0):
                return self._dispatch(x, y, axis)

            def _compute_pairwise(self, x, axis=0):
                result = np.full((len(x), len(x)), -0.0)
                result.flags.writeable = False
                return result

        result = ReadOnly().compute(np.ones((2, 2)))
        assert not np.any(np.signbit(result))


# --- Friendlier inputs ------------------------------------------------------

class TestInputForms:

    def test_metric_names_ignore_case_and_dashes(self):
        assert get_distance("Euclidean", (0, 0), (3, 4)) == 5.0
        assert get_distance("JARO-WINKLER", "abc", "abc") == get_distance("jaro_winkler", "abc", "abc")
        assert get_distance("Jaro Winkler", "abc", "abd") == get_distance("jaro_winkler", "abc", "abd")
        # A second lookup of a resolved name is served from the cache.
        assert get_distance("EUCLIDEAN", [0.0], [2.0]) == 2.0

    def test_unknown_names_suggest_close_ones(self):
        with pytest.raises(ValueError, match="Did you mean 'euclidean'"):
            get_distance("euclidian", [0.0], [1.0])
        with pytest.raises(ValueError) as caught:
            get_distance("zzzzzzzz", [0.0], [1.0])
        assert "Did you mean" not in str(caught.value)
        with pytest.raises(ValueError, match="get_available_distances"):
            get_distance(42, [0.0], [1.0])

    def test_tuples_and_array_likes_are_accepted(self):
        class ArrayLike:
            def __array__(self, dtype=None, copy=None):
                return np.array([3.0, 4.0])

        assert get_distance("euclidean", (0, 0), ArrayLike()) == 5.0
        assert get_distance("manhattan", ((0, 0), (1, 1)), (0, 0)).tolist() == [0.0, 2.0]

    @pytest.mark.parametrize("bad", ["abc", b"abc", {"a": 1}, {1.0, 2.0}])
    def test_text_mappings_and_sets_are_rejected(self, bad):
        with pytest.raises(TypeError, match="Unsupported input type"):
            get_distance("euclidean", bad, [1.0, 2.0])

    def test_prepare_distribution_data_is_exported(self):
        import distmeasures
        p, q = distmeasures.prepare_distribution_data([1.0, 3.0], normalize=True)
        np.testing.assert_allclose(p, [0.25, 0.75])
        assert q is None


# --- Covariance and variances -----------------------------------------------

class TestCovarianceChecks:

    NOT_PSD = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues 3 and -1

    def test_a_covariance_that_is_not_positive_semi_definite_is_rejected(self):
        x, y = np.array([0.0, 0.0]), np.array([1.0, 0.0])
        with pytest.raises(ValueError, match="not positive semi-definite"):
            get_distance("mahalanobis", x, y, cov=self.NOT_PSD)
        with pytest.raises(ValueError, match="not positive semi-definite"):
            get_distance("mahalanobis", np.vstack([x, y, x + 1]), cov=self.NOT_PSD)

    def test_a_positive_semi_definite_covariance_is_accepted(self):
        from distmeasures.utils import check_positive_semidefinite
        check_positive_semidefinite(np.array([[1.0, 1.0], [1.0, 1.0]]))  # singular
        check_positive_semidefinite(np.empty((0, 0)))

    def test_an_empty_covariance_skips_the_condition_test(self):
        from distmeasures.utils.math_utils import _cholesky_is_unreliable
        assert _cholesky_is_unreliable(np.empty((0, 0))) is False

    def test_seuclidean_point_to_point_without_variances_warns(self):
        with pytest.warns(UserWarning, match="unit variances"):
            value = get_distance("seuclidean", [0.0, 0.0], [3.0, 4.0])
        assert value == 5.0

    def test_mahalanobis_point_to_point_without_covariance_warns(self):
        with pytest.warns(UserWarning):
            get_distance("mahalanobis", [0.0, 0.0], [3.0, 4.0])


# --- Compiled pairwise matrices ---------------------------------------------

@pytest.mark.parametrize("name,kwargs", [
    ("euclidean", {}), ("squared_euclidean", {}), ("manhattan", {}),
    ("chebyshev", {}), ("minkowski", {"p": 3}),
])
def test_non_finite_rows_match_point_to_point(name, kwargs):
    """pdist skips NaN in some metrics and squareform writes a 0 diagonal; rows
    holding NaN or inf are recomputed so they match the point-to-point values."""
    X = np.array([[0.0, 1.0], [np.nan, 2.0], [np.inf, 0.0], [3.0, 4.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matrix = get_distance(name, X, **kwargs)
        loop = [[get_distance(name, a, b, **kwargs) for b in X] for a in X]
    np.testing.assert_array_equal(matrix, np.array(loop))


# --- Learned metrics --------------------------------------------------------

class TestVectorisedLMNNMatchesTheLoops:
    """Plain loops, kept here as the reference for the vectorised code."""

    @pytest.fixture
    def problem(self):
        rng = np.random.default_rng(5)
        X = rng.normal(size=(30, 4))
        y = rng.integers(0, 3, 30)
        L = rng.normal(size=(3, 4))
        from distmeasures.utils.learned_utils import find_target_neighbors
        return X, y, L, find_target_neighbors(X, y, k=3)

    def test_triplet_loss_and_its_order(self, problem):
        from distmeasures.utils.learned_utils import compute_triplet_loss
        X, y, L, targets = problem
        Z = X @ L.T
        d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
        loss, triplets = 0.0, []
        for i in range(len(X)):
            for j in targets[i]:
                if j == i:
                    continue
                for k in np.flatnonzero(y != y[i]):
                    margin = 1.0 + d2[i, j] - d2[i, k]
                    if margin > 0:
                        loss += margin
                        triplets.append((i, int(j), int(k)))
        got_loss, got_triplets = compute_triplet_loss(X, L, targets, y)
        assert got_loss == pytest.approx(loss, rel=1e-12)
        assert [tuple(map(int, t)) for t in got_triplets] == triplets

    def test_gradients(self, problem):
        from distmeasures.utils.learned_utils import (
            compute_pull_gradient, compute_push_gradient, compute_triplet_loss)
        X, y, L, targets = problem
        pull = np.zeros_like(L)
        for i in range(len(X)):
            for j in targets[i]:
                if j != i:
                    d = X[i] - X[j]
                    pull += 2 * np.outer(L @ d, d)
        np.testing.assert_allclose(compute_pull_gradient(X, L, targets), pull, rtol=1e-12)
        _, triplets = compute_triplet_loss(X, L, targets, y)
        push = np.zeros_like(L)
        for i, j, k in triplets:
            dij, dik = X[i] - X[j], X[i] - X[k]
            push += 2 * np.outer(L @ dij, dij) - 2 * np.outer(L @ dik, dik)
        np.testing.assert_allclose(compute_push_gradient(X, L, triplets), push, rtol=1e-12)

    def test_no_target_pairs_gives_a_zero_gradient(self, problem):
        from distmeasures.utils.learned_utils import compute_pull_gradient
        X, _, L, _ = problem
        empty = np.empty((len(X), 0), dtype=int)
        np.testing.assert_array_equal(compute_pull_gradient(X, L, empty), np.zeros_like(L))
        assert not np.any(compute_pull_gradient(X, L, np.arange(len(X))[:, None]))


@pytest.fixture(scope="module")
def labelled():
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    return X[::3], y[::3]


class TestPickleFreePersistence:
    """Saved models hold only numbers and strings, so loading one never runs
    code from the file."""

    def test_object_arrays_are_refused_on_save(self, tmp_path):
        from distmeasures.learned._persistence import save_arrays
        with pytest.raises(ValueError, match="pickle-free"):
            save_arrays(tmp_path / "x.npz", {"labels": np.array([1, "a", None], dtype=object)})

    def test_an_archive_holding_a_python_object_is_refused(self, labelled, tmp_path):
        """Loading never unpickles: a file with an object array is not one save() wrote."""
        from distmeasures.learned import KernelMahalanobisDistance
        X, y = labelled
        model = KernelMahalanobisDistance().fit(X, y)
        path = tmp_path / "foreign.npz"
        np.savez(path, X_fit=model.X_fit_,
                 params=np.array({"kernel": model.kernel}, dtype=object))
        with pytest.raises(ValueError, match="stores a Python object"):
            KernelMahalanobisDistance.load(path)

    def test_a_corrupt_archive_is_not_reported_as_a_pickle(self, tmp_path):
        from distmeasures.learned._persistence import load_arrays
        path = tmp_path / "bad.npz"
        path.write_bytes(b"not an archive")
        with pytest.raises(ValueError, match="not an .npz archive"):
            load_arrays(path)

    def test_other_read_errors_pass_through(self, tmp_path):
        """A damaged array inside a real archive keeps numpy's own message."""
        import zipfile
        from distmeasures.learned._persistence import load_arrays
        path = tmp_path / "damaged.npz"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("L.npy", b"\x93NUMPY\x09\x09")
        with pytest.raises(ValueError) as caught:
            load_arrays(path)
        assert "allow_pickle" not in str(caught.value)

    def test_local_metric_parameters_must_be_plain_values(self, labelled, tmp_path):
        from distmeasures.learned import LocalAdaptiveMetricDistance
        X, y = labelled
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LocalAdaptiveMetricDistance(
                n_regions=2, random_state=0, base_metric="rca",
                assigner_params={"n_init": np.int64(3)}).fit(X, y)
        with pytest.raises(ValueError, match="plain numbers"):
            model.save(str(tmp_path / "local.npz"))


# --- Information measures ---------------------------------------------------

class TestNormalizedCompressionDistance:
    """NCD(x, x) was 0.08 under gzip in point-to-point mode, 0 on the pairwise
    diagonal; and C(xy) and C(yx) can differ, so NCD was not symmetric."""

    def test_identity_and_symmetry_are_exact(self):
        from distmeasures.utils.information_utils import compute_ncd
        assert compute_ncd("kitten", "kitten") == 0.0
        rng = np.random.default_rng(1)
        for _ in range(50):
            a = bytes(rng.integers(97, 100, int(rng.integers(1, 60))).tolist())
            b = bytes(rng.integers(97, 100, int(rng.integers(1, 60))).tolist())
            assert compute_ncd(a, b) == compute_ncd(b, a)

    def test_a_compressor_that_outputs_nothing(self):
        from distmeasures.utils.information_utils import compute_ncd
        assert compute_ncd("a", "b", compressor=lambda data: b"") == 0.0


class TestInformationMeasuresFollowTheModeContract:
    """These three compare rows in every mode, including point-to-array."""

    A = np.array([[0, 1, 1, 0, 2], [1, 1, 0, 0, 2], [2, 2, 1, 1, 0]])

    @pytest.mark.parametrize("name", ["mutual_information", "joint_entropy",
                                      "variation_of_information"])
    def test_rows_are_variables(self, name):
        A = self.A
        assert get_distance(name, A[0], A).shape == (3,)
        assert get_distance(name, A, A[::-1]).shape == (3,)
        assert get_distance(name, A).shape == (3, 3)
        np.testing.assert_allclose(get_distance(name, A.T, axis=1), get_distance(name, A))

    def test_three_dimensional_input_is_rejected(self):
        with pytest.raises(ValueError, match="takes 1-D or 2-D arrays"):
            get_distance("mutual_information", np.zeros((2, 2, 2)))


# --- Found in review before release -----------------------------------------

class TestModelFileNames:
    """save() writes name.npz for a name without .npz, as np.savez does, and
    load() given the same name must find that file."""

    @pytest.mark.parametrize("name", ["model", "model.pkl", "model.npz"])
    def test_load_finds_what_save_wrote(self, labelled, tmp_path, name):
        from distmeasures.learned import RCADistance
        X, y = labelled
        model = RCADistance().fit(X, y)
        model.save(tmp_path / name)
        restored = RCADistance.load(tmp_path / name)
        assert restored.compute(X[0], X[1]) == model.compute(X[0], X[1])
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            name if name.endswith(".npz") else name + ".npz"]

    def test_the_local_metric_too(self, labelled, tmp_path):
        from distmeasures.learned import LocalAdaptiveMetricDistance
        X, y = labelled
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LocalAdaptiveMetricDistance(n_regions=2, random_state=0,
                                                base_metric="rca").fit(X, y)
            model.save(str(tmp_path / "local.pkl"))
            restored = LocalAdaptiveMetricDistance.load(str(tmp_path / "local.pkl"))
            assert restored.compute(X[0], X[1]) == model.compute(X[0], X[1])

    @pytest.mark.parametrize("name", ["missing", "missing.npz"])
    def test_a_missing_file_is_reported_as_missing(self, tmp_path, name):
        from distmeasures.learned import RCADistance
        with pytest.raises(FileNotFoundError, match="No saved model found"):
            RCADistance.load(tmp_path / name)

    def test_a_non_json_random_state_is_named(self, labelled, tmp_path):
        from distmeasures.learned import LocalAdaptiveMetricDistance
        X, y = labelled
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LocalAdaptiveMetricDistance(n_regions=2, random_state=np.random.RandomState(0),
                                                base_metric="rca").fit(X, y)
        with pytest.raises(ValueError, match="random_state must hold plain numbers"):
            model.save(str(tmp_path / "local.npz"))


@pytest.mark.parametrize("cls_name", ["RCADistance", "NCADistance", "LMNNDistance",
                                      "KernelMahalanobisDistance"])
def test_learned_pairwise_diagonal_is_nan_for_non_finite_rows(labelled, cls_name):
    """squareform writes 0 on the diagonal; point-to-point gives NaN there."""
    import distmeasures.learned as learned
    X, y = labelled
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(learned, cls_name)().fit(X, y)
        Q = np.vstack([X[:2], X[2] + np.nan, X[3] + np.inf])
        diagonal = np.diag(model.compute(Q))
        loop = [model.compute(q, q) for q in Q]
    np.testing.assert_array_equal(diagonal, loop)
    assert np.isnan(diagonal[2:]).all()


class TestCorrelationIdentity:
    def test_a_vector_with_itself_is_exact_in_every_mode(self):
        X = np.random.default_rng(7).normal(size=(300, 7))
        for x in X:
            assert get_distance("correlation", x, x) == 0.0
            assert get_distance("pearson", x, x) == 1.0
        assert (get_distance("correlation", X, X) == 0.0).all()
        assert (np.diag(get_distance("correlation", X)) == 0.0).all()

    def test_anti_correlated_vectors_reach_minus_one(self):
        x = np.random.default_rng(8).normal(size=9)
        assert get_distance("pearson", x, -x) == -1.0
        assert get_distance("correlation", x, 2 - 3 * x) == 2.0


@pytest.mark.parametrize("name", ["pearson", "correlation", "cosine"])
def test_infinity_gives_nan_without_warnings(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(get_distance(name, [1.0, 2.0, np.inf], [1.0, 2.0, 3.0]))
        assert np.isnan(get_distance(name, [np.inf, np.inf, 1.0], [1.0, 2.0, 3.0]))
        matrix = get_distance(name, np.array([[1.0, 2.0, np.inf], [1.0, 2.0, 3.0]]))
    assert np.isnan(matrix[0]).all() and np.isnan(matrix[:, 0]).all()
    assert np.isfinite(matrix[1, 1])


@pytest.mark.parametrize("a,b", [(np.bool_(True), np.bool_(False)), (True, False)])
def test_boolean_scalars_are_numbers(a, b):
    assert get_distance("euclidean", a, b) == 1.0
    assert get_distance("manhattan", a, a) == 0.0


def test_decimal_commas_are_not_reported_as_ragged_rows(tmp_path):
    """Every row has two fields under ';': the commas are decimal commas."""
    path = tmp_path / "decimal_commas.csv"
    path.write_text("id;val\n1;2,5\n3;4,0\n")
    with pytest.raises(ValueError) as caught:
        load_data(path)
    assert "different numbers of fields" not in str(caught.value)
