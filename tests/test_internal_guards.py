# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for defensive branches the public API cannot reach.

Several metrics guard against zero-attribute input inside each computation
method, but BinaryInputMixin._check_empty intercepts every zero-size array at
dispatch, so those guards never fire through get_distance(). They are kept as
defence-in-depth for direct or subclass use, which means the only way to show
they work - and the only way they can be covered - is to call the methods
directly. That is deliberate here, not a reach into private API for its own
sake.

The remaining suites cover validation and fallback paths that need arguments no
ordinary call would produce.
"""

import warnings

import numpy as np
import pytest

from distmeasures.numeric.seuclidean import StandardizedEuclideanDistance
from distmeasures.utils.learned_utils import (
    compute_psd_projection,
    factorize_psd_matrix,
    find_target_neighbors,
    initialize_transformation,
    validate_training_data,
)

BINARY_FAMILY = [
    "jaccard", "dice", "simple_matching", "russell_rao", "yule_q", "yule_w",
    "hamann", "ochiai_i", "ochiai_ii", "baroni_urbani_i", "baroni_urbani_ii",
    "sokal_sneath_i", "sokal_sneath_ii", "sokal_sneath_iii", "mountford",
    "cole", "roger_tanimoto", "goodman_kruskal", "hamming",
]

CATEGORICAL_FAMILY = [
    "eskin", "gambaryan", "goodall", "gower_categorical", "iof", "lin", "lin_normalized",
    "match_mismatch", "of", "overlap_coefficient", "smirnov",
]


class TestEmptyInputIsHandledAtDispatch:
    """Zero-width input is intercepted once, before any metric runs.

    The binary and categorical metrics used to repeat a zero-attribute guard
    inside each computation method - 47 of them in total. None could ever run:
    BinaryInputMixin._check_empty tests x.size == 0, and any array with zero
    attributes has size 0, so dispatch always returned NaN first. They have been
    removed, and these tests pin the behaviour that was doing the work all along.
    """

    @pytest.mark.parametrize("name", BINARY_FAMILY + CATEGORICAL_FAMILY)
    @pytest.mark.parametrize("shape", [(0,), (3, 0), (0, 4), (1, 0)])
    def test_zero_width_input_returns_nan(self, name, shape):
        from distmeasures import get_distance
        empty = np.empty(shape, dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(get_distance(name, empty, empty), dtype=float)
        assert result.size == 0 or np.isnan(result).all()

    @pytest.mark.parametrize("name", BINARY_FAMILY + CATEGORICAL_FAMILY)
    def test_zero_width_input_warns_once(self, name):
        from distmeasures import get_distance
        empty = np.empty(0, dtype=int)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_distance(name, empty, empty)
        messages = [str(w.message) for w in caught]
        assert any("is empty" in m for m in messages), (
            f"{name} handled empty input without the dispatch-level warning"
        )
        assert not any("zero attributes" in m for m in messages), (
            f"{name} still carries a per-method zero-attribute guard; dispatch "
            "already intercepts this case, so such a guard is unreachable"
        )


class TestSeuclideanVarianceHandling:

    @pytest.fixture
    def metric(self):
        return StandardizedEuclideanDistance()

    def test_v_must_be_one_dimensional(self, metric):
        with pytest.raises(ValueError, match="V must be a 1D array"):
            metric._validate_V(np.eye(3), 3)

    def test_v_must_match_feature_count(self, metric):
        with pytest.raises(ValueError, match="must match number of features"):
            metric._validate_V(np.ones(5), 3)

    def test_v_must_be_non_negative(self, metric):
        with pytest.raises(ValueError, match="non-negative"):
            metric._validate_V(np.array([1.0, -2.0, 3.0]), 3)

    def test_v_accepts_valid_vector(self, metric):
        np.testing.assert_array_equal(metric._validate_V(np.ones(3), 3), np.ones(3))

    def test_estimate_needs_two_dimensional_data(self, metric):
        with pytest.raises(ValueError, match="Need 2D data"):
            metric._estimate_V(np.array([1.0, 2.0, 3.0]), ddof=1)

    def test_estimate_needs_two_samples_for_ddof(self, metric):
        with pytest.raises(ValueError, match="at least 2 samples"):
            metric._estimate_V(np.array([[1.0, 2.0]]), ddof=1)

    def test_estimate_single_sample_allowed_with_ddof_zero(self, metric):
        result = metric._estimate_V(np.array([[1.0, 2.0]]), ddof=0)
        np.testing.assert_allclose(result, np.zeros(2))

    def test_estimate_matches_numpy(self, metric):
        data = np.array([[1.0, 5.0], [3.0, 9.0], [5.0, 1.0]])
        np.testing.assert_allclose(metric._estimate_V(data, ddof=1),
                                   np.var(data, axis=0, ddof=1))

    def test_zero_variance_feature_does_not_divide_by_zero(self):
        """A constant feature has zero variance; the result must stay finite."""
        from distmeasures import get_distance
        x = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(get_distance("seuclidean", x, x), dtype=float)
        assert not np.isinf(result).any()


class TestLearnedUtilsEdgeCases:

    def test_labels_must_be_one_dimensional(self):
        with pytest.raises(ValueError, match="y must be 1-dimensional"):
            validate_training_data(np.zeros((4, 2)), np.zeros((4, 1)))

    def test_features_must_be_two_dimensional(self):
        with pytest.raises(ValueError, match="X must be 2-dimensional"):
            validate_training_data(np.zeros(4), np.zeros(4))

    def test_sample_counts_must_agree(self):
        with pytest.raises(ValueError, match="doesn't match"):
            validate_training_data(np.zeros((4, 2)), np.zeros(3))

    def test_needs_two_samples(self):
        with pytest.raises(ValueError, match="at least 2 samples"):
            validate_training_data(np.zeros((1, 2)), np.zeros(1))

    def test_needs_two_classes(self):
        with pytest.raises(ValueError, match="at least 2 classes"):
            validate_training_data(np.zeros((4, 2)), np.zeros(4))

    def test_singleton_class_warns(self):
        X = np.random.default_rng(0).normal(size=(5, 2))
        y = np.array([0, 0, 0, 0, 1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validate_training_data(X, y)
        assert any("only 1 sample" in str(w.message) for w in caught)

    def test_target_neighbors_with_fewer_same_class_than_k(self):
        """Asking for more neighbours than a class has must repeat, not fail."""
        X = np.random.default_rng(0).normal(size=(6, 2))
        y = np.array([0, 0, 1, 1, 1, 1])
        neighbors = find_target_neighbors(X, y, k=4)
        assert neighbors.shape == (6, 4)

    def test_target_neighbors_with_isolated_point_uses_self(self):
        X = np.random.default_rng(0).normal(size=(4, 2))
        y = np.array([0, 1, 1, 1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            neighbors = find_target_neighbors(X, y, k=2)
        assert (neighbors[0] == 0).all()
        assert any("no other same-class" in str(w.message) for w in caught)

    def test_psd_projection_clips_negative_eigenvalues(self):
        indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])       # eigenvalues 3, -1
        projected = compute_psd_projection(indefinite)
        assert (np.linalg.eigvalsh(projected) >= -1e-12).all()

    def test_psd_projection_symmetrizes(self):
        skewed = np.array([[2.0, 1.0], [0.0, 2.0]])
        projected = compute_psd_projection(skewed)
        np.testing.assert_allclose(projected, projected.T, atol=1e-12)

    def test_factorize_uses_cholesky_for_definite_matrices(self):
        M = np.array([[4.0, 1.0], [1.0, 3.0]])
        L = factorize_psd_matrix(M)
        np.testing.assert_allclose(L.T @ L, M, atol=1e-10)

    def test_factorize_falls_back_for_singular_matrices(self):
        """A rank-deficient matrix has no Cholesky factor; the eigen fallback
        must still reproduce it."""
        singular = np.array([[1.0, 1.0], [1.0, 1.0]])
        L = factorize_psd_matrix(singular)
        np.testing.assert_allclose(L.T @ L, singular, atol=1e-10)

    @pytest.mark.parametrize("method", ["identity", "pca", "random"])
    def test_initialize_transformation_shapes(self, method):
        X = np.random.default_rng(0).normal(size=(10, 4))
        L = initialize_transformation(X, 3, method, random_state=0)
        assert L.shape == (3, 4)

    def test_initialize_identity_rejects_too_many_components(self):
        X = np.random.default_rng(0).normal(size=(10, 3))
        with pytest.raises(ValueError, match="cannot exceed n_features"):
            initialize_transformation(X, 5, "identity")

    def test_initialize_rejects_unknown_method(self):
        X = np.random.default_rng(0).normal(size=(10, 3))
        with pytest.raises(ValueError, match="Unknown initialization method"):
            initialize_transformation(X, 2, "nonsense")

    def test_initialize_defaults_to_full_dimensionality(self):
        X = np.random.default_rng(0).normal(size=(10, 4))
        assert initialize_transformation(X).shape == (4, 4)


class TestDirectCallContractOnEmptyInput:
    """A metric's private methods must still return NaN for zero-width input.

    Removing the per-method zero-attribute guards was safe through compute(),
    which rejects empty input at dispatch, but it silently changed what three
    metrics returned when their internals were called directly: mountford gave
    1.0 and sokal_sneath_iii gave inf, because with no attributes the formula
    reduces to its degenerate limit rather than to NaN. The guards those three
    need were restored; this pins the contract for the whole family so the same
    change cannot pass unnoticed again.
    """

    METRICS = [
        ("mountford", "MountfordSimilarity"),
        ("sokal_sneath_i", "SokalSneathISimilarity"),
        ("sokal_sneath_ii", "SokalSneathIISimilarity"),
        ("sokal_sneath_iii", "SokalSneathIIISimilarity"),
        ("hamann", "HamannSimilarity"),
        ("hamming", "HammingDistance"),
        ("russell_rao", "RussellRaoSimilarity"),
        ("roger_tanimoto", "RogerTanimotoSimilarity"),
    ]

    @staticmethod
    def _load(module_name, class_name):
        import importlib
        module = importlib.import_module(f"distmeasures.binary.{module_name}")
        return getattr(module, class_name)()

    @pytest.mark.parametrize("module_name,class_name", METRICS)
    def test_pairwise_on_zero_width_is_nan(self, module_name, class_name):
        metric = self._load(module_name, class_name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(metric._compute_pairwise(np.empty((3, 0), dtype=bool)),
                                dtype=float)
        assert result.shape == (3, 3)
        assert np.isnan(result).all(), (
            f"{module_name} pairwise returned {result.ravel()[0]} for zero-width "
            "input; a degenerate limit is not a distance"
        )

    @pytest.mark.parametrize("module_name,class_name", METRICS)
    def test_point_to_point_on_zero_width_is_nan(self, module_name, class_name):
        metric = self._load(module_name, class_name)
        empty = np.empty(0, dtype=bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(metric._compute_point_to_point(empty, empty),
                                dtype=float)
        assert np.isnan(result).all()

    @pytest.mark.parametrize("module_name,class_name", METRICS)
    def test_public_api_agrees_with_the_private_contract(self, module_name, class_name):
        """Whichever route is taken, zero-width input yields NaN."""
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(get_distance(module_name, np.empty(0, dtype=int),
                                             np.empty(0, dtype=int)), dtype=float)
        assert np.isnan(result).all()
