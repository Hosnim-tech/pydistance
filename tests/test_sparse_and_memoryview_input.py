# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Checks that sparse matrices and memoryviews are read correctly.

Reading any iterable into a list would be wrong here: a scipy sparse matrix is
iterable, row by row, so instead of the clear "Unsupported input type" it
would fail later with a message about something else, which depends on its
shape. A 2-D memoryview would fail the same way, although numpy reads it
directly.

The binary measures accept sparse input (tests/test_sparse.py); every other
array measure rejects it with the clear message.
"""

import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from distmeasures import __version__, get_distance
from distmeasures.registry import _load_distance_class
from distmeasures.utils.preprocessing import _is_scipy_sparse
from test_mode_agreement import ARRAY_METRICS, _d, _data

SPARSE = {
    "csr_matrix, one row": lambda X: sp.csr_matrix(X[:1]),
    "csr_matrix, two rows": lambda X: sp.csr_matrix(X[:2]),
    "csr_array, one row": lambda X: sp.csr_array(X[:1]),
    "coo_matrix, two rows": lambda X: sp.coo_matrix(X[:2]),
    "coo_array, 1-D": lambda X: sp.coo_array(X[0]),
    "dok_array, two rows": lambda X: sp.dok_array(X[:2]),
}
CLEAR = "Unsupported input type: .*Sparse matrices are not supported yet"
# Records holding text cannot be made sparse; test_mixed.py rejects sparse
# numeric records for those measures.
DENSE_ONLY = [name for name in ARRAY_METRICS
              if not getattr(_load_distance_class(name), "accepts_sparse", False)
              and _data(name).dtype != object]


class TestSparseInputs:
    @pytest.mark.parametrize("make", SPARSE.values(), ids=SPARSE.keys())
    def test_every_dense_only_metric_rejects_them_clearly(self, make):
        for name in DENSE_ONLY:
            X = np.asarray(_data(name), dtype=np.float64)
            sparse = make(X)
            for args in [(sparse, X[1]), (X[1], sparse), (sparse,)]:
                with pytest.raises(TypeError, match=CLEAR):
                    _d(name, *args)

    def test_the_one_dimensional_arrays_that_happened_to_work_are_rejected_too(self):
        """A 1-D sparse array iterates as numbers, so reading it as a list would
        give correct values by accident. Only the measures designed for sparse
        input accept it."""
        with pytest.raises(TypeError, match=CLEAR):
            get_distance("euclidean", sp.coo_array(np.array([3.0, 0.0, 4.0])), [0, 0, 0])

    def test_the_message_names_the_way_out(self):
        with pytest.raises(TypeError, match=r"toarray\(\)"):
            get_distance("euclidean", sp.csr_matrix([[1.0, 2.0]]), [1.0, 2.0])

    def test_metrics_that_normalise_their_own_inputs(self):
        X = np.random.default_rng(0).normal(size=(5, 3))
        for name, kw in [("seuclidean", {"V": X.var(axis=0)}),
                         ("mahalanobis", {"cov": np.cov(X, rowvar=False)})]:
            for args in [(sp.csr_matrix(X[:1]), X[1]), (X[0], sp.csr_matrix(X)),
                         (sp.csr_matrix(X),)]:
                with pytest.raises(TypeError, match=CLEAR):
                    get_distance(name, *args, **kw)

    def test_learned_metrics(self):
        from distmeasures.learned import RCADistance
        rng = np.random.default_rng(1)
        X, y = rng.normal(size=(30, 3)), np.repeat([0, 1, 2], 10)
        with pytest.raises(TypeError, match=CLEAR):
            RCADistance().fit(sp.csr_matrix(X), y)
        model = RCADistance().fit(X, y)
        with pytest.raises(TypeError, match=CLEAR):
            model.compute(sp.csr_matrix(X[:1]), X[1])
        with pytest.raises(TypeError, match=CLEAR):
            model.transform(sp.csr_matrix(X))

    def test_the_check_does_not_need_scipy_sparse_loaded(self, monkeypatch):
        """No sparse object can exist before scipy.sparse is imported, so the
        check looks it up instead of importing it with the package."""
        assert _is_scipy_sparse(sp.csr_matrix([[1.0]]))
        assert not _is_scipy_sparse(np.ones((1, 1)))
        monkeypatch.delitem(sys.modules, "scipy.sparse")
        assert not _is_scipy_sparse(np.ones((1, 1)))


class TestMemoryview:
    def test_numpy_reads_it_directly(self):
        X = np.random.default_rng(2).normal(size=(4, 3))
        np.testing.assert_allclose(get_distance("euclidean", memoryview(X)),
                                   get_distance("euclidean", X))
        assert get_distance("euclidean", memoryview(X[0].copy()), X[1]) \
            == get_distance("euclidean", X[0], X[1])


def test_version():
    """The package and pyproject.toml state the same version, the current one."""
    assert __version__ == "0.1.0"
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if pyproject.exists():  # absent when the tests run against an installed copy
        declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        assert declared == __version__
