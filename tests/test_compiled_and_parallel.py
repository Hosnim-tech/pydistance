# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The optional numba switch and the block-by-block row loop."""

import importlib
import sys
import types

import numpy as np
import pytest

import distmeasures.utils.compiled as compiled
from distmeasures.utils.parallel import BLOCK_ROWS, map_chunks


class TestNumbaSwitch:

    def test_turned_off_by_the_environment(self, monkeypatch):
        monkeypatch.setenv("DISTMEASURES_DISABLE_NUMBA", "1")
        assert compiled._load_numba() is None

    @pytest.mark.parametrize("value", ["", "0", " 0 "])
    def test_left_on_by_an_empty_or_zero_value(self, monkeypatch, value):
        monkeypatch.setenv("DISTMEASURES_DISABLE_NUMBA", value)
        fake = types.ModuleType("numba")
        monkeypatch.setitem(sys.modules, "numba", fake)
        assert compiled._load_numba() is fake

    def test_absent_numba_means_none(self, monkeypatch):
        monkeypatch.delenv("DISTMEASURES_DISABLE_NUMBA", raising=False)

        def missing(name):
            raise ImportError(name)

        monkeypatch.setattr(importlib, "import_module", missing)
        assert compiled._load_numba() is None

    def test_jit_without_numba_returns_the_function(self, monkeypatch):
        monkeypatch.setattr(compiled, "_numba", None)

        def kernel(x):
            return x + 1

        assert compiled.jit(kernel) is kernel

    def test_jit_with_numba_compiles_in_nopython_mode(self, monkeypatch):
        calls = []

        def njit(**options):
            calls.append(options)
            return lambda function: ("compiled", function)

        monkeypatch.setattr(compiled, "_numba", types.SimpleNamespace(njit=njit))

        def kernel(x):
            return x

        assert compiled.jit(kernel) == ("compiled", kernel)
        assert calls == [{"cache": True, "nogil": True}]

    def test_the_flag_matches_the_module(self):
        assert compiled.HAVE_NUMBA is (compiled._numba is not None)


class TestMapChunks:

    @staticmethod
    def _rows(rows):
        return np.outer(rows, np.ones(3))

    @pytest.mark.parametrize("n_jobs", [None, 1])
    def test_serial_blocks_in_order(self, n_jobs):
        n = 2 * BLOCK_ROWS + 5
        blocks = list(map_chunks(self._rows, n, n_jobs))
        assert [len(rows) for rows, _ in blocks] == [BLOCK_ROWS, BLOCK_ROWS, 5]
        np.testing.assert_array_equal(np.concatenate([rows for rows, _ in blocks]), np.arange(n))

    @pytest.mark.parametrize("prefer", ["threads", "processes"])
    def test_parallel_blocks_cover_every_row_once(self, prefer):
        n = 37
        result = np.full((n, 3), np.nan)
        for rows, values in map_chunks(self._rows, n, 2, prefer):
            assert np.isnan(result[rows]).all()
            result[rows] = values
        np.testing.assert_array_equal(result, self._rows(np.arange(n)))

    def test_more_workers_than_rows(self):
        blocks = list(map_chunks(self._rows, 2, 8))
        assert all(len(rows) for rows, _ in blocks)
        assert sum(len(rows) for rows, _ in blocks) == 2

    def test_no_rows(self):
        assert list(map_chunks(self._rows, 0, None)) == []
