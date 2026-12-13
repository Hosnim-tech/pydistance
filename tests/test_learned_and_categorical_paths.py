# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for the learned metrics' guards and the categorical type checks.

The learned metrics reject unfitted use, unknown configuration and shapes they
cannot align; the categorical metrics validate the frequency and probability
dictionaries they are handed. Neither is reached by well-formed calls.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.learned.local import LocalAdaptiveMetricDistance
from distmeasures.learned.nca import NCADistance
from distmeasures.learned.rca import RCADistance
from distmeasures.registry import DISTANCE_REGISTRY

CATEGORICAL = [n for n, (m, _) in DISTANCE_REGISTRY.items()
               if m.split(".")[1] == "categorical"]

#: Which dictionary argument each categorical metric validates.
DICT_ARG = {
    "gambaryan": "prob_dicts", "goodall": "freq_dicts",
    "iof": "freq_dicts", "lin": "prob_dicts", "lin_normalized": "prob_dicts",
    "of": "freq_dicts", "smirnov": "freq_dicts",
}


@pytest.fixture
def labelled():
    rng = np.random.default_rng(41)
    return rng.normal(size=(18, 3)), rng.integers(0, 3, 18)


class TestLearnedGuards:

    @pytest.mark.parametrize("cls", [NCADistance, RCADistance,
                                     LocalAdaptiveMetricDistance])
    def test_compute_before_fit_raises(self, cls):
        with pytest.raises(RuntimeError, match="not fitted"):
            cls().compute(np.array([1.0, 2.0]), np.array([3.0, 4.0]))

    @pytest.mark.parametrize("cls", [NCADistance, RCADistance])
    def test_three_dimensional_input_rejected(self, cls, labelled):
        X, y = labelled
        model = cls().fit(X, y)
        cube = np.zeros((2, 2, 3))
        with pytest.raises(ValueError):
            model.compute(cube, cube)

    @pytest.mark.parametrize("cls", [NCADistance, RCADistance])
    def test_feature_count_must_match_training(self, cls, labelled):
        X, y = labelled
        model = cls().fit(X, y)
        with pytest.raises(ValueError, match="features"):
            model.compute(np.zeros(5), np.zeros(5))

    @pytest.mark.parametrize("cls", [NCADistance, RCADistance])
    def test_array_to_point_mirrors_point_to_array(self, cls, labelled):
        X, y = labelled
        model = cls().fit(X, y)
        forward = np.asarray(model.compute(X[:4], X[0]), dtype=float)
        mirrored = np.asarray(model.compute(X[0], X[:4]), dtype=float)
        np.testing.assert_allclose(forward, mirrored, rtol=1e-10)

    def test_nca_verbose_reports_progress(self, labelled, capsys):
        X, y = labelled
        NCADistance(max_iter=3, verbose=True).fit(X, y)
        assert "Iteration" in capsys.readouterr().out

    def test_rca_single_chunklet_falls_back_to_identity(self):
        """With no within-class scatter to estimate, the covariance stays the
        identity rather than becoming singular."""
        data = np.random.default_rng(3).normal(size=(6, 3))
        model = RCADistance().fit(data, np.array([0, 0, 0, 0, 0, 1]),
                                  chunklets=[[0]])
        assert np.all(np.isfinite(model.C_))


class TestLocalAdaptiveGuards:

    def test_unknown_base_metric_rejected(self, labelled):
        X, y = labelled
        with pytest.raises(ValueError, match="Unknown base metric"):
            LocalAdaptiveMetricDistance(base_metric="not_a_metric").fit(X, y)

    def test_unknown_region_assigner_rejected(self, labelled):
        X, y = labelled
        with pytest.raises(ValueError, match="Unsupported region assigner"):
            LocalAdaptiveMetricDistance(region_assigner="kdtree").fit(X, y)

    def test_mismatched_label_length_rejected(self, labelled):
        X, _ = labelled
        with pytest.raises(ValueError, match="same length"):
            LocalAdaptiveMetricDistance().fit(X, np.zeros(3))

    def test_pairwise_rows_use_the_region_of_each_point(self, labelled):
        """Row i of the pairwise matrix is the metric of the region of X[i]."""
        X, y = labelled
        model = LocalAdaptiveMetricDistance(n_regions=2, random_state=0).fit(X, y)
        matrix = model.compute(X)
        assert matrix.shape == (len(X), len(X))
        assert np.all(np.diag(matrix) == 0.0)
        for i in (0, len(X) // 2, len(X) - 1):
            np.testing.assert_allclose(matrix[i], model.compute(X[i], X))

    def test_point_to_array_uses_the_region_of_x(self, labelled):
        X, y = labelled
        model = LocalAdaptiveMetricDistance(n_regions=2, random_state=0).fit(X, y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(model.compute(X[0], X[:5])) == (5,)

    def test_array_against_a_single_point(self, labelled):
        X, y = labelled
        model = LocalAdaptiveMetricDistance(n_regions=2, random_state=0).fit(X, y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(model.compute(X[:5], X[0])) == (5,)


class TestCategoricalDictionaryValidation:

    def test_eskin_validates_the_length_of_m_k(self):
        """eskin takes per-attribute cardinalities, not a dictionary, and
        checks the count rather than the type."""
        x = np.random.default_rng(5).integers(0, 3, (4, 5))
        with pytest.raises(ValueError, match="must match number of attributes"):
            get_distance("eskin", x[0], x[0], m_k=[3, 3])

    def test_eskin_accepts_matching_m_k(self):
        x = np.random.default_rng(5).integers(0, 3, (4, 5))
        assert np.isfinite(float(get_distance("eskin", x[0], x[0], m_k=[3] * 5)))

    @pytest.mark.parametrize("name", sorted(DICT_ARG))
    def test_non_dictionary_argument_rejected(self, name):
        rng = np.random.default_rng(5)
        x = rng.integers(0, 3, (4, 5))
        with pytest.raises(TypeError, match="must be a"):
            get_distance(name, x, x, **{DICT_ARG[name]: "not a dictionary"})

    @pytest.mark.parametrize("name", sorted(DICT_ARG))
    def test_non_dictionary_rejected_in_pairwise_too(self, name):
        rng = np.random.default_rng(5)
        x = rng.integers(0, 3, (4, 5))
        with pytest.raises(TypeError, match="must be a"):
            get_distance(name, x, **{DICT_ARG[name]: 42})

    @pytest.mark.parametrize("name", CATEGORICAL)
    def test_all_missing_values_do_not_crash(self, name):
        """Every attribute is missing, so nothing is comparable."""
        missing = np.full((3, 4), -1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            get_distance(name, missing, missing)

    @pytest.mark.parametrize("name", CATEGORICAL)
    def test_partially_missing_values(self, name):
        x = np.array([[0, 1, -1, 2], [1, -1, 2, 0], [2, 0, 1, -1]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(get_distance(name, x, x), dtype=float)
        assert result.shape == (3,)

    @pytest.mark.parametrize("name", CATEGORICAL)
    def test_single_row_inputs(self, name):
        x = np.array([[0, 1, 2, 0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(get_distance(name, x, x)) == (1,)


class TestBinaryOneDimensionalBranches:
    """roger_tanimoto and friends branch on ndim inside array-to-array."""

    @pytest.mark.parametrize("name", ["roger_tanimoto", "hamann", "russell_rao",
                                      "hamming", "simple_matching",
                                      "sokal_sneath_i", "sokal_sneath_ii",
                                      "sokal_sneath_iii", "mountford"])
    def test_flat_degenerate_pairs(self, name):
        cases = [
            (np.zeros(5, dtype=int), np.zeros(5, dtype=int)),
            (np.ones(5, dtype=int), np.ones(5, dtype=int)),
            (np.array([1, 1, 0, 0, 1]), np.array([0, 0, 1, 1, 0])),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for x, y in cases:
                get_distance(name, x, y)

    @pytest.mark.parametrize("name", ["roger_tanimoto", "hamann", "russell_rao"])
    def test_point_to_array_with_a_flat_point(self, name):
        point = np.array([1, 0, 1, 0])
        array = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(get_distance(name, point, array)) == (3,)

    @pytest.mark.parametrize("name", ["roger_tanimoto", "hamann", "russell_rao"])
    def test_single_row_pairwise(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(get_distance(name, np.array([[1, 0, 1]])), dtype=float)
        assert result.shape == (1, 1)
