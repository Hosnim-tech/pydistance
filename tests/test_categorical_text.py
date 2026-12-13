# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Categories written as text, objects or a DataFrame, for the categorical measures.

They are encoded into integer codes, one vocabulary per attribute for x and y
together, so every result must equal the one for the codes themselves. The
dataset statistics of text data are keyed by the category values, so those
of a training set apply to test data whose codes differ.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.cross import cross_distance, dataset_statistics, nearest, pairwise_distance
from distmeasures.registry import DISTANCE_REGISTRY
from distmeasures.utils import tables

pd = pytest.importorskip("pandas")

NAMES = sorted(n for n, (module, _) in DISTANCE_REGISTRY.items()
               if module.startswith("distmeasures.categorical."))
STATISTICAL = ["eskin", "gambaryan", "goodall", "iof", "lin", "lin_normalized", "of",
               "smirnov"]

TEXT = np.array([["red", "S", "yes", "cat"], ["blue", "M", "no", "dog"],
                 ["red", "L", None, "cat"], ["green", "S", "yes", "bird"],
                 ["blue", "S", "no", "dog"], ["red", "M", "yes", None]], dtype=object)
# The same records as codes, numbered in order of appearance, -1 where missing.
CODES = np.array([[0, 0, 0, 0], [1, 1, 1, 1], [0, 2, -1, 0], [2, 0, 0, 2],
                  [1, 0, 1, 1], [0, 1, 0, -1]])


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def _same(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-14, equal_nan=True)


def test_the_eleven_categorical_measures():
    assert len(NAMES) == 11 and set(STATISTICAL) < set(NAMES)


@pytest.mark.parametrize("name", NAMES)
class TestTextEqualsCodes:

    def test_every_mode(self, name):
        stats, text_stats = dataset_statistics(name, CODES), dataset_statistics(name, TEXT)
        d = lambda *args, **kw: _quiet(get_distance, name, *args, **kw)  # noqa: E731
        _same(d(TEXT), d(CODES))
        _same(d(TEXT[0], TEXT[1]), d(CODES[0], CODES[1]))
        _same(d(TEXT[0], TEXT, **text_stats), d(CODES[0], CODES, **stats))
        _same(d(TEXT, TEXT[::-1]), d(CODES, CODES[::-1]))
        _same(d(TEXT.T, TEXT[::-1].T, axis=1), d(CODES, CODES[::-1]))
        _same(d(TEXT.tolist()), d(CODES))

    def test_a_dataframe(self, name):
        frame = pd.DataFrame(TEXT, columns=["colour", "size", "flag", "pet"])
        _same(_quiet(get_distance, name, frame), _quiet(get_distance, name, CODES))

    def test_cross_distance_and_nearest(self, name):
        A, B = TEXT[:2], TEXT[2:]
        _same(_quiet(cross_distance, name, A, B), _quiet(cross_distance, name, CODES[:2], CODES[2:]))
        _same(_quiet(pairwise_distance, name, TEXT, n_jobs=2),
              _quiet(pairwise_distance, name, CODES, n_jobs=2))
        index, values = _quiet(nearest, name, TEXT[0], B, k=2)
        expected_index, expected_values = _quiet(nearest, name, CODES[0], CODES[2:], k=2)
        np.testing.assert_array_equal(index, expected_index)
        _same(values, expected_values)


@pytest.mark.parametrize("name", STATISTICAL)
class TestStatisticsOfText:

    def test_they_are_keyed_by_the_values(self, name):
        stats = dataset_statistics(name, TEXT)
        coded = dataset_statistics(name, CODES)
        (key, value), = stats.items()
        if key == "m_k":
            np.testing.assert_array_equal(value, coded["m_k"])
            return
        values = [{code: v for v, code in tables.vocabulary(TEXT[:, k]).items()}
                  for k in range(TEXT.shape[1])]
        assert value == {k: {values[k][c]: s for c, s in by_code.items()}
                         for k, by_code in coded[key].items()}

    def test_a_training_set_applies_to_data_coded_otherwise(self, name):
        """The test records lack 'green' and 'L', and code what they have
        differently from the training set; the statistics still apply."""
        train, test = TEXT, TEXT[[1, 4, 5]]
        stats = dataset_statistics(name, train)
        coded_stats = dataset_statistics(name, CODES)
        expected = _quiet(get_distance, name, CODES[[1, 4, 5]], **coded_stats)
        _same(_quiet(get_distance, name, test, **stats), expected)
        _same(_quiet(cross_distance, name, test, test[::-1], **stats),
              _quiet(cross_distance, name, CODES[[1, 4, 5]], CODES[[5, 4, 1]], **coded_stats))


class TestEncoding:

    def test_none_is_missing_like_minus_one(self):
        assert get_distance("match_mismatch", ["a", None, "c"], ["a", "b", None]) == \
            get_distance("match_mismatch", [0, -1, 2], [0, 1, -1])

    def test_integer_codes_from_an_iterator_keep_minus_one_as_missing(self):
        assert get_distance("match_mismatch", iter([0, -1, 2]), iter([0, 1, 2])) == \
            get_distance("match_mismatch", [0, -1, 2], [0, 1, 2])
        np.testing.assert_array_equal(
            cross_distance("eskin", iter(CODES[:2].tolist()), CODES[2:].tolist()),
            cross_distance("eskin", CODES[:2], CODES[2:]))

    def test_one_vocabulary_for_x_and_y(self):
        assert get_distance("match_mismatch", ["b"], ["b"]) == 1.0
        assert get_distance("match_mismatch", [["a"], ["b"]], [["b"], ["b"]]).tolist() == [0.0, 1.0]

    def test_a_measure_without_statistics_has_none_for_text(self):
        assert dataset_statistics("match_mismatch", TEXT) == {}

    def test_records_of_different_lengths(self):
        with pytest.raises(ValueError, match="different numbers of attributes"):
            get_distance("match_mismatch", ["a", "b"], [["a", "b", "c"]])

    def test_dataframe_columns_are_matched_by_name(self):
        frame = pd.DataFrame(TEXT, columns=["colour", "size", "flag", "pet"])
        shuffled = frame[["pet", "flag", "colour", "size"]]
        _same(get_distance("match_mismatch", frame, shuffled),
              get_distance("match_mismatch", frame, frame))

    def test_dates_are_still_refused(self):
        dates = np.array(["2024-01-01", "2024-01-02"], dtype="datetime64[D]")
        with pytest.raises(TypeError, match="must be numeric"):
            get_distance("match_mismatch", dates, dates)

    def test_numbers_and_booleans_are_codes_already(self):
        assert not tables.needs_encoding([0, 1, 2])
        assert not tables.needs_encoding(np.array([True, False]))
        assert not tables.needs_encoding(None)
        assert not tables.needs_encoding([[1, 2], [3]])  # ragged: refused later
        assert tables.needs_encoding(["a"]) and tables.needs_encoding("a")
        assert tables.needs_encoding(pd.Series([1, 2]))

    def test_statistics_for_more_attributes_than_the_data_are_passed_on(self):
        vocabularies = [{"a": 0}]
        assert tables.keyed_by_codes({0: {"a": 0.5, "z": 0.5}, 3: {"q": 1.0}}, vocabularies) == \
            {0: {0: 0.5, 1: 0.5}, 3: {"q": 1.0}}
