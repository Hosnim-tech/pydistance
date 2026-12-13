# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The time-series measures: DTW, LCSS, ERP and the discrete Frechet distance.

Each is checked against values worked by hand and against a direct
transcription of its recurrence from the paper, on random series of
different lengths and numbers of variables. The two implementations of each
dynamic program (the loop numba compiles, and the numpy anti-diagonal
version used without numba) must give identical floats.
"""

import itertools
import math
import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.cross import cross_distance, nearest
from distmeasures.timeseries import (
    DTWDistance,
    dtw_distance,
    discrete_frechet_distance,
    erp_distance,
    lcss_distance,
)
from distmeasures.timeseries import _kernels
from distmeasures.utils import compiled

INF = math.inf


# --- Direct transcriptions of the recurrences ---------------------------------

def _norm(a, b):
    return float(np.sqrt(np.sum((np.asarray(a) - np.asarray(b)) ** 2)))


def reference_dtw(x, y, window=None):
    n, m = len(x), len(y)
    band = None if window is None else max(window, abs(n - m))
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if band is not None and abs(i - j) > band:
                continue
            D[i][j] = _norm(x[i - 1], y[j - 1]) ** 2 + min(D[i - 1][j - 1], D[i - 1][j], D[i][j - 1])
    return math.sqrt(D[n][m])


def reference_lcss(x, y, epsilon, window=None):
    n, m = len(x), len(y)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            near = window is None or abs(i - j) <= window
            if near and _norm(x[i - 1], y[j - 1]) <= epsilon:
                L[i][j] = L[i - 1][j - 1] + 1
            else:
                L[i][j] = max(L[i - 1][j], L[i][j - 1])
    return 1 - L[n][m] / min(n, m)


def reference_erp(x, y, g=0.0):
    n, m = len(x), len(y)
    g = np.broadcast_to(g, np.shape(x[0]))
    D = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        D[i][0] = D[i - 1][0] + _norm(x[i - 1], g)
    for j in range(1, m + 1):
        D[0][j] = D[0][j - 1] + _norm(y[j - 1], g)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j - 1] + _norm(x[i - 1], y[j - 1]),
                          D[i - 1][j] + _norm(x[i - 1], g),
                          D[i][j - 1] + _norm(y[j - 1], g))
    return D[n][m]


def reference_frechet(x, y):
    """Eiter and Mannila's recursive definition, with memoisation."""
    n, m = len(x), len(y)
    ca = [[-1.0] * m for _ in range(n)]

    def c(i, j):
        if ca[i][j] >= 0:
            return ca[i][j]
        d = _norm(x[i], y[j])
        if i == 0 and j == 0:
            ca[i][j] = d
        elif i == 0:
            ca[i][j] = max(c(0, j - 1), d)
        elif j == 0:
            ca[i][j] = max(c(i - 1, 0), d)
        else:
            ca[i][j] = max(min(c(i - 1, j), c(i - 1, j - 1), c(i, j - 1)), d)
        return ca[i][j]

    return c(n - 1, m - 1)


_rng = np.random.default_rng(1978)
CASES = [(_rng.normal(size=(n, d)), _rng.normal(size=(m, d)))
         for n, m, d in [(1, 1, 1), (1, 6, 1), (5, 5, 1), (7, 4, 1), (9, 13, 1),
                         (6, 6, 2), (8, 3, 3), (12, 10, 5), (4, 9, 9)]]


def _series_ids():
    return [f"{len(x)}x{len(y)}x{x.shape[1]}" for x, y in CASES]


@pytest.mark.parametrize("x, y", CASES, ids=_series_ids())
class TestAgainstTheRecurrences:

    @pytest.mark.parametrize("window", [None, 0, 1, 3])
    def test_dtw(self, x, y, window):
        assert dtw_distance(x, y, window=window) == pytest.approx(reference_dtw(x, y, window),
                                                                  rel=1e-12)

    @pytest.mark.parametrize("epsilon, window", [(0.5, None), (1.0, None), (1.0, 1), (2.5, 0)])
    def test_lcss(self, x, y, epsilon, window):
        assert lcss_distance(x, y, epsilon=epsilon, window=window) == \
            pytest.approx(reference_lcss(x, y, epsilon, window), abs=1e-15)

    @pytest.mark.parametrize("gap", [0.0, 0.7])
    def test_erp(self, x, y, gap):
        assert erp_distance(x, y, gap=gap) == pytest.approx(reference_erp(x, y, gap), rel=1e-12)

    def test_discrete_frechet(self, x, y):
        assert discrete_frechet_distance(x, y) == pytest.approx(reference_frechet(x, y), rel=1e-12)


# --- The two implementations of each program ------------------------------------

def _prepared(x, y):
    return np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(y, dtype=float)


@pytest.mark.parametrize("x, y", CASES, ids=_series_ids())
class TestLoopAndNumpyAgreeExactly:
    """The loop is what numba compiles. Here it runs as plain Python, and where
    numba is installed the compiled version is compared as well."""

    @pytest.mark.parametrize("band", [_kernels.NO_BAND, 0, 2, 5])
    def test_dtw(self, x, y, band):
        x, y = _prepared(x, y)
        band = band if band == _kernels.NO_BAND else max(band, abs(len(x) - len(y)))
        expected = _kernels._dtw_numpy(x, y, band)
        assert _kernels._dtw_loop(x, y, band) == expected
        assert _kernels._dtw_compiled(x, y, band) == expected

    @pytest.mark.parametrize("epsilon, band", [(0.8, _kernels.NO_BAND), (1.5, 1)])
    def test_lcss(self, x, y, epsilon, band):
        x, y = _prepared(x, y)
        expected = _kernels._lcss_numpy(x, y, epsilon, band)
        assert _kernels._lcss_loop(x, y, epsilon, band) == expected
        assert _kernels._lcss_compiled(x, y, epsilon, band) == expected

    def test_erp(self, x, y):
        x, y = _prepared(x, y)
        gx, gy = _kernels.gap_costs(x, np.array([0.3])), _kernels.gap_costs(y, np.array([0.3]))
        expected = _kernels._erp_numpy(x, y, gx, gy)
        assert _kernels._erp_loop(x, y, gx, gy) == expected
        assert _kernels._erp_compiled(x, y, gx, gy) == expected

    def test_discrete_frechet(self, x, y):
        x, y = _prepared(x, y)
        expected = _kernels._frechet_numpy(x, y)
        assert _kernels._frechet_loop(x, y) == expected
        assert _kernels._frechet_compiled(x, y) == expected


def test_each_measure_uses_the_compiled_kernel_when_numba_is_there(monkeypatch):
    calls = []

    def recording(kernel):
        def run(*args):
            calls.append(kernel.__name__)
            return kernel(*args)
        return run

    monkeypatch.setattr(compiled, "HAVE_NUMBA", True)
    for name in ("dtw", "lcss", "erp", "frechet"):
        loop = getattr(_kernels, f"_{name}_loop")
        monkeypatch.setattr(_kernels, f"_{name}_compiled", recording(loop))
    x, y = CASES[3]
    assert dtw_distance(x, y) == pytest.approx(reference_dtw(x, y), rel=1e-12)
    assert lcss_distance(x, y) == pytest.approx(reference_lcss(x, y, 1.0), abs=1e-15)
    assert erp_distance(x, y) == pytest.approx(reference_erp(x, y), rel=1e-12)
    assert discrete_frechet_distance(x, y) == pytest.approx(reference_frechet(x, y), rel=1e-12)
    assert calls == ["_dtw_loop", "_lcss_loop", "_erp_loop", "_frechet_loop"]


# --- Values worked by hand --------------------------------------------------------

class TestByHand:

    def test_dtw_absorbs_a_repeated_observation(self):
        assert dtw_distance([0, 1, 2, 3], [0, 0, 1, 2, 3]) == 0.0

    def test_dtw_with_window_zero_is_the_euclidean_distance(self):
        x, y = np.array([0.0, 1, 2, 5]), np.array([1.0, 1, 0, 2])
        assert dtw_distance(x, y, window=0) == pytest.approx(np.linalg.norm(x - y), rel=1e-15)
        assert dtw_distance(x, y) < dtw_distance(x, y, window=0)

    def test_a_wider_window_never_increases_dtw(self):
        x, y = CASES[4]
        values = [dtw_distance(x, y, window=w) for w in range(0, 14)]
        assert all(a >= b for a, b in itertools.pairwise(values))
        assert values[-1] == dtw_distance(x, y)

    def test_the_window_widens_to_the_difference_in_length(self):
        assert np.isfinite(dtw_distance([0, 1, 2], [0, 1, 2, 3, 4], window=0))

    def test_dtw_is_not_a_metric(self):
        x, y, z = [0], [1, 2], [2, 2, 2]
        assert dtw_distance(x, z) > dtw_distance(x, y) + dtw_distance(y, z)

    def test_lcss(self):
        assert lcss_distance([0, 1, 2], [0, 5, 2], epsilon=0.5) == pytest.approx(1 / 3)
        assert lcss_distance([1, 2, 3], [1.1, 2.1, 3.1, 9], epsilon=0.2) == 0.0
        assert lcss_distance([1, 2, 3], [7, 8, 9]) == 1.0
        # A match needs the time steps to be within the window.
        assert lcss_distance([1, 2, 3], [9, 9, 1, 2, 3], epsilon=0.1) == 0.0
        assert lcss_distance([1, 2, 3], [9, 9, 1, 2, 3], epsilon=0.1, window=1) == 1.0

    def test_lcss_is_not_a_metric(self):
        x, y, z = [0], [0, 5], [5]
        assert lcss_distance(x, z) > lcss_distance(x, y) + lcss_distance(y, z)

    def test_erp(self):
        assert erp_distance([1, 2, 3], [1, 3]) == 2.0
        assert erp_distance([1, 2, 3], [1, 3], gap=2) == 0.0

    def test_erp_against_an_empty_alignment_is_the_distance_from_the_gap(self):
        assert erp_distance([3, -4], [0]) == 7.0

    def test_erp_gap_per_variable(self):
        x, y = [[1, 1], [2, 2]], [[1, 1]]
        assert erp_distance(x, y, gap=[2, 2]) == 0.0
        assert erp_distance(x, y) == pytest.approx(math.sqrt(8))

    def test_discrete_frechet(self):
        assert discrete_frechet_distance([[0, 0], [1, 0], [2, 0]], [[0, 1], [2, 1]]) == \
            pytest.approx(math.sqrt(2))
        assert discrete_frechet_distance([0, 0, 1], [0, 1]) == 0.0
        assert discrete_frechet_distance([0, 10, 0], [0, 0]) == 10.0


# --- Inputs ------------------------------------------------------------------------

class TestInputs:

    def test_through_get_distance(self):
        assert get_distance("dtw", [0, 1], [0, 1, 1]) == 0.0
        assert get_distance("lcss", [0, 1], [5, 6], epsilon=0.5) == 1.0

    def test_pairwise_on_a_list_of_series_of_different_lengths(self):
        series = [[0, 1, 2], [0, 1, 1, 2], [5, 5]]
        result = dtw_distance(series)
        assert result.shape == (3, 3)
        assert np.all(np.diag(result) == 0.0)
        np.testing.assert_array_equal(result, result.T)
        assert result[0, 2] == dtw_distance(series[0], series[2])

    def test_pairwise_on_arrays(self):
        rows = np.arange(12.0).reshape(3, 4)
        assert dtw_distance(rows)[0, 1] == dtw_distance(rows[0], rows[1])
        cube = np.arange(24.0).reshape(2, 4, 3)
        assert erp_distance(cube)[0, 1] == erp_distance(cube[0], cube[1])

    def test_cross_distance_and_nearest(self):
        A = [[0, 1, 2], [3, 3, 3, 3]]
        B = [[0, 1, 2, 2], [3, 3], [9]]
        result = cross_distance("dtw", A, B, window=1)
        assert result.shape == (2, 3)
        assert result[1, 1] == dtw_distance(A[1], B[1], window=1)
        idx, values = nearest("discrete_frechet", [3, 3, 3], B, k=2)
        assert idx.tolist() == [1, 0]

    def test_a_string_is_not_a_series(self):
        with pytest.raises(TypeError, match="text measures"):
            dtw_distance("abc", [1, 2])
        with pytest.raises(TypeError, match="not a string"):
            dtw_distance("abc")

    def test_shapes(self):
        with pytest.raises(ValueError, match="got 3 dimensions"):
            dtw_distance(np.ones((2, 2, 2)), [1, 2])
        with pytest.raises(ValueError, match="time series of numbers"):
            dtw_distance([[1, 2], [3]], [1, 2])
        with pytest.raises(ValueError, match="same number of variables: 2 != 1"):
            dtw_distance([[1, 2], [3, 4]], [1, 2])
        with pytest.raises(ValueError, match="single time series of numbers"):
            dtw_distance([1, 2, 3])
        with pytest.raises(ValueError, match="must be 2-D .* or 3-D"):
            dtw_distance(np.array([1.0, 2.0]))

    def test_an_empty_series_gives_nan_with_a_warning(self):
        with pytest.warns(UserWarning, match="empty time series has no dtw"):
            assert math.isnan(dtw_distance([], [1, 2]))

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_a_non_finite_value_gives_nan(self, bad):
        for function in (dtw_distance, lcss_distance, erp_distance, discrete_frechet_distance):
            assert math.isnan(function([0, bad, 1], [0, 1]))

    @pytest.mark.parametrize("window", [-1, 1.5, True, "2"])
    def test_the_window_is_a_whole_number_of_steps(self, window):
        with pytest.raises(ValueError, match="window must be None or a non-negative whole"):
            dtw_distance([1], [1], window=window)

    @pytest.mark.parametrize("epsilon", [-0.1, np.inf, "a", None])
    def test_epsilon(self, epsilon):
        with pytest.raises(ValueError, match="epsilon must be"):
            lcss_distance([1], [1], epsilon=epsilon)

    @pytest.mark.parametrize("gap", [np.nan, [], "a", [[1.0]]])
    def test_the_gap_value(self, gap):
        with pytest.raises(ValueError, match="gap must be"):
            erp_distance([1], [1], gap=gap)

    def test_a_gap_vector_matches_the_variables(self):
        with pytest.raises(ValueError, match="gap has 3 values for series of 2 variables"):
            erp_distance([[1, 1]], [[1, 1]], gap=[0, 0, 0])

    def test_numpy_integers_and_axis(self):
        assert DTWDistance().compute([0, 1], [0, 1], axis=1, window=np.int64(1)) == 0.0


def test_the_benchmark_reference_where_tslearn_is_installed():
    """tslearn computes the same DTW (sqrt of the sum of squares) and LCSS (as a
    similarity, 1 minus the distance here). With a window the two agree on
    series of equal length; for different lengths tslearn draws its band along
    the scaled diagonal, where here it is |i - j| <= max(window, |n - m|)."""
    tslearn_metrics = pytest.importorskip("tslearn.metrics")
    for x, y in CASES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert dtw_distance(x, y) == pytest.approx(tslearn_metrics.dtw(x, y), rel=1e-12)
            assert 1 - lcss_distance(x, y, epsilon=0.8) == pytest.approx(
                tslearn_metrics.lcss(x, y, eps=0.8), abs=1e-12)
            if len(x) == len(y):
                band = {"global_constraint": "sakoe_chiba", "sakoe_chiba_radius": 1}
                assert dtw_distance(x, y, window=1) == pytest.approx(
                    tslearn_metrics.dtw(x, y, **band), rel=1e-12)
                assert 1 - lcss_distance(x, y, epsilon=0.8, window=1) == pytest.approx(
                    tslearn_metrics.lcss(x, y, eps=0.8, **band), abs=1e-12)
