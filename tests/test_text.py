# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The text measures and the compiled edit distances.

The n-gram similarities are checked against their definitions written with
Python sets and Counters, Monge-Elkan against its formula, and Levenshtein
and Hamming against rapidfuzz where it is installed. The compiled kernels
of the edit distances must give the same floats as the Python loops.
"""

import math
import random
from collections import Counter

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.cross import cross_distance, nearest, pairwise_distance
from distmeasures.structure import normalized_edit_distance_max
from distmeasures.text import (
    levenshtein_similarity,
    monge_elkan_similarity,
    ngram_cosine_similarity,
    ngram_jaccard_similarity,
    string_hamming_distance,
)
from distmeasures.text.ngram import ngrams
from distmeasures.utils import compiled, sequence_kernels
from distmeasures.utils import structure_utils as su

_random = random.Random(1966)
WORDS = ["".join(_random.choice("abcde") for _ in range(_random.randint(0, 12)))
         for _ in range(40)]
NAMES = ["john smith", "smith john", "jon smyth", "mary smith", "john a smith",
         "the john smith company", "", "j", "smith"]


def reference_jaccard(x, y, n):
    a, b = set(ngrams(x, n)), set(ngrams(y, n))
    return 1.0 if not a | b else len(a & b) / len(a | b)


def reference_cosine(x, y, n):
    a, b = Counter(ngrams(x, n)), Counter(ngrams(y, n))
    if not a or not b:
        return 1.0 if not a and not b else 0.0
    dot = sum(a[g] * b[g] for g in a)
    return dot / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()))


class TestNGrams:

    def test_the_grams(self):
        assert ngrams("night", 2) == ["ni", "ig", "gh", "ht"]
        assert ngrams("ab", 3) == ["ab"]
        assert ngrams("", 2) == []
        assert ngrams(["new", "york", "city"], 2) == [("new", "york"), ("york", "city")]

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_against_sets_and_counters(self, n):
        for x, y in zip(WORDS, WORDS[1:]):
            assert ngram_jaccard_similarity(x, y, n=n) == pytest.approx(reference_jaccard(x, y, n),
                                                                         abs=1e-15)
            assert ngram_cosine_similarity(x, y, n=n) == pytest.approx(reference_cosine(x, y, n),
                                                                        abs=1e-14)

    @pytest.mark.parametrize("name", ["ngram_jaccard", "ngram_cosine"])
    def test_one_pair_a_pairwise_cell_and_a_cross_cell_are_the_same_float(self, name):
        pairwise = get_distance(name, WORDS)
        cross = cross_distance(name, WORDS[:10], WORDS[5:25])
        for i in range(10):
            for j in range(5, 25):
                single = get_distance(name, WORDS[i], WORDS[j])
                assert pairwise[i, j] == single
                assert cross[i, j - 5] == single
        np.testing.assert_array_equal(pairwise, pairwise.T)

    @pytest.mark.parametrize("name", ["ngram_jaccard", "ngram_cosine"])
    def test_in_worker_processes(self, name):
        np.testing.assert_array_equal(pairwise_distance(name, WORDS[:12], n_jobs=2),
                                      get_distance(name, WORDS[:12]))
        np.testing.assert_array_equal(cross_distance(name, WORDS[:5], WORDS, n=3, n_jobs=2),
                                      cross_distance(name, WORDS[:5], WORDS, n=3))

    def test_empty_items(self):
        assert ngram_jaccard_similarity("", "") == 1.0
        assert ngram_cosine_similarity("", "") == 1.0
        assert ngram_jaccard_similarity("", "ab") == 0.0
        assert ngram_cosine_similarity("ab", "") == 0.0

    def test_tokens(self):
        assert ngram_cosine_similarity(["a", "rose", "is", "a", "rose"], ["a", "rose"], n=1) == \
            pytest.approx(4 / (3 * math.sqrt(2)))

    @pytest.mark.parametrize("n", [0, -1, 1.5, True, "2"])
    def test_n_is_a_positive_whole_number(self, n):
        with pytest.raises(ValueError, match="n must be a positive whole number"):
            ngram_jaccard_similarity("ab", "ab", n=n)
        with pytest.raises(ValueError, match="n must be a positive whole number"):
            cross_distance("ngram_cosine", ["ab"], ["ab"], n=n)

    def test_nearest(self):
        idx, values = nearest("ngram_jaccard", "jon smith", NAMES, k=2)
        assert NAMES[idx[0]] == "john smith"


class TestLevenshteinSimilarity:

    def test_by_hand(self):
        assert levenshtein_similarity("kitten", "sitting") == pytest.approx(4 / 7)
        assert levenshtein_similarity("", "") == 1.0
        assert levenshtein_similarity("", "abc") == 0.0
        assert levenshtein_similarity(["new", "york", "city"], ["new", "york"]) == \
            pytest.approx(2 / 3)

    def test_one_minus_the_normalised_edit_distance(self):
        for x, y in zip(WORDS, WORDS[1:]):
            if x or y:
                assert levenshtein_similarity(x, y) == 1.0 - normalized_edit_distance_max(x, y)

    def test_against_rapidfuzz(self):
        levenshtein = pytest.importorskip("rapidfuzz.distance.Levenshtein")
        for x, y in zip(WORDS, WORDS[1:]):
            assert levenshtein_similarity(x, y) == pytest.approx(
                levenshtein.normalized_similarity(x, y), abs=1e-15)


class TestStringHamming:

    def test_by_hand(self):
        assert string_hamming_distance("karolin", "kathrin") == 3.0
        assert string_hamming_distance("1011101", "1001001", normalize=True) == pytest.approx(2 / 7)
        assert string_hamming_distance("", "") == 0.0
        assert string_hamming_distance("", "", normalize=True) == 0.0
        assert string_hamming_distance(["a", "b"], ["a", "c"]) == 1.0

    def test_different_lengths_are_an_error(self):
        with pytest.raises(ValueError, match="same length: 3 != 4"):
            string_hamming_distance("abc", "abcd")

    def test_normalize_is_a_flag(self):
        with pytest.raises(TypeError, match="normalize must be True or False"):
            string_hamming_distance("ab", "ab", normalize="yes")

    def test_against_rapidfuzz(self):
        hamming = pytest.importorskip("rapidfuzz.distance.Hamming")
        words = [w for w in WORDS if len(w) == 6]
        for x, y in zip(words, words[1:]):
            assert string_hamming_distance(x, y) == hamming.distance(x, y)


class TestMongeElkan:

    def test_by_hand(self):
        assert monge_elkan_similarity("john smith", "smith john") == 1.0
        assert monge_elkan_similarity("jon smith", "john a smith",
                                      inner="levenshtein_similarity") == pytest.approx(0.875)

    def test_against_the_formula(self):
        def inner(a, b):
            return get_distance("jaro", a, b)

        for x, y in zip(NAMES, NAMES[1:]):
            tx, ty = x.split(), y.split()
            if tx and ty:
                expected = sum(max(inner(a, b) for b in ty) for a in tx) / len(tx)
                assert monge_elkan_similarity(x, y, inner="jaro") == pytest.approx(expected,
                                                                                   abs=1e-15)
                assert monge_elkan_similarity(x, y, inner=inner) == pytest.approx(expected,
                                                                                  abs=1e-15)

    def test_not_symmetric(self):
        assert monge_elkan_similarity("smith", "john smith") == 1.0
        assert monge_elkan_similarity("john smith", "smith") < 1.0
        result = monge_elkan_similarity(["smith", "john smith"])
        assert result[0, 1] == 1.0 and result[1, 0] < 1.0

    def test_empty_and_token_lists(self):
        assert monge_elkan_similarity("", "") == 1.0
        assert monge_elkan_similarity("", "a") == 0.0
        assert monge_elkan_similarity(["new", "york"], ["york", "new"]) == 1.0

    def test_the_inner_measure(self):
        with pytest.raises(ValueError, match="inner must be a function of two tokens"):
            monge_elkan_similarity("a", "b", inner="euclidean")
        with pytest.raises(ValueError, match="inner must be"):
            monge_elkan_similarity("a", "b", inner=3)

    def test_default_inner_when_called_directly(self):
        from distmeasures.text import MongeElkanSimilarity
        assert MongeElkanSimilarity()._pair("john", "john") == 1.0


class TestCompiledEditDistances:
    """The loops numba compiles, run as plain Python here (and compiled where numba
    is installed), against the Python code of structure_utils."""

    COSTS = [(1, 1, 1), (0.3, 0.7, 1.1), (2, 1, 0.5)]

    @staticmethod
    def _both(function, *args):
        saved = compiled.HAVE_NUMBA
        try:
            compiled.HAVE_NUMBA = False
            plain = function(*args)
            compiled.HAVE_NUMBA = True
            fast = function(*args)
        finally:
            compiled.HAVE_NUMBA = saved
        return plain, fast

    @pytest.fixture(autouse=True)
    def _loops(self, monkeypatch):
        """Where numba is absent, the 'compiled' kernels are the loops themselves."""
        if not compiled.HAVE_NUMBA:
            monkeypatch.setattr(sequence_kernels, "edit_compiled", sequence_kernels._edit_loop)
            monkeypatch.setattr(sequence_kernels, "osa_compiled", sequence_kernels._osa_loop)
            monkeypatch.setattr(sequence_kernels, "lcs_compiled", sequence_kernels._lcs_loop)

    @pytest.mark.parametrize("costs", COSTS)
    def test_same_floats(self, costs):
        for x, y in zip(WORDS, WORDS[1:]):
            xs, ys = list(x), list(y)
            plain, fast = self._both(su.compute_edit_distance_optimized, xs, ys, *costs)
            assert plain == fast
            plain, fast = self._both(su.compute_damerau_levenshtein_optimized, xs, ys, *costs, 0.9)
            assert plain == fast
            if xs and ys:
                plain, fast = self._both(su.compute_lcs_length, xs, ys)
                assert plain == fast

    def test_through_the_measures(self):
        for name in ("edit_distance", "damerau_levenshtein", "lcs", "normalized_edit_max",
                     "levenshtein_similarity"):
            plain, fast = self._both(get_distance, name, WORDS[:15])
            np.testing.assert_array_equal(plain, fast)

    def test_tokens_are_encoded_by_equality(self):
        x, y = ["new", 1, 1.0, True], ["new", True, "york"]
        plain, fast = self._both(su.compute_edit_distance_optimized, x, y)
        assert plain == fast

    def test_what_is_not_encoded(self):
        saved = compiled.HAVE_NUMBA
        try:
            compiled.HAVE_NUMBA = True
            assert sequence_kernels.encode_pair([[1], [2]], [[1]]) is None
            nan = float("nan")
            assert sequence_kernels.encode_pair([nan, 1.0], [nan]) is None
            xs, ys = sequence_kernels.encode_pair(list("abca"), list("cab"))
            assert xs.tolist() == [0, 1, 2, 0] and ys.tolist() == [2, 0, 1]
            compiled.HAVE_NUMBA = False
            assert sequence_kernels.encode_pair(list("ab"), list("ab")) is None
        finally:
            compiled.HAVE_NUMBA = saved
