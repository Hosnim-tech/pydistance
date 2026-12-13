# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Comprehensive test suite for io.py file I/O utilities."""

import unittest
import pytest
import numpy as np
import tempfile
from pathlib import Path
import warnings
from distmeasures.io import *


class TestIOUtils(unittest.TestCase):
    """Test suite for file I/O utilities with sample data generation."""
    
    def setUp(self):
        """Create temporary directory and sample data files for testing."""
        self.temp_dir = tempfile.mkdtemp()
        self._create_sample_data()
    
    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def _create_sample_data(self):
        """Generate sample data files for testing."""
        # Numeric CSV with header
        self.numeric_csv = Path(self.temp_dir) / "numeric_with_header.csv"
        with open(self.numeric_csv, 'w', encoding='utf-8') as f:
            f.write("x,y,z\n1.0,2.0,3.0\n4.0,5.0,6.0\n7.0,8.0,9.0\n")
        
        # Numeric CSV without header
        self.numeric_csv_no_header = Path(self.temp_dir) / "numeric_no_header.csv"
        with open(self.numeric_csv_no_header, 'w', encoding='utf-8') as f:
            f.write("1.0,2.0,3.0\n4.0,5.0,6.0\n7.0,8.0,9.0\n")
        
        # Tab-delimited file
        self.tab_delimited = Path(self.temp_dir) / "tab_data.txt"
        with open(self.tab_delimited, 'w', encoding='utf-8') as f:
            f.write("header1\theader2\theader3\n1\t2\t3\n4\t5\t6\n")
        
        # Semicolon-delimited file
        self.semicolon_delimited = Path(self.temp_dir) / "semi_data.csv"
        with open(self.semicolon_delimited, 'w', encoding='utf-8') as f:
            f.write("a;b;c\n1.1;2.2;3.3\n4.4;5.5;6.6\n")
        
        # NPY file
        self.npy_file = Path(self.temp_dir) / "data.npy"
        np.save(self.npy_file, np.array([[1, 2, 3], [4, 5, 6]]))
        
        # Categorical data with header
        self.cat_csv = Path(self.temp_dir) / "categories.csv"
        with open(self.cat_csv, 'w', encoding='utf-8') as f:
            f.write("color,size,material\nred,large,wood\nblue,small,metal\ngreen,medium,plastic\n")
        
        # Categorical data with missing values
        self.cat_missing = Path(self.temp_dir) / "cat_missing.csv"
        with open(self.cat_missing, 'w', encoding='utf-8') as f:
            f.write("col1,col2\nA,X\n,Y\nB,\nC,Z\n")

        # Second file over the same three attributes as cat_csv, sharing some
        # values and introducing one, in a different first-appearance order.
        # Pairs with cat_csv in the two-input tests, which require x and y to
        # describe the same attributes.
        self.cat_csv_b = Path(self.temp_dir) / "categories_b.csv"
        with open(self.cat_csv_b, 'w', encoding='utf-8') as f:
            f.write("color,size,material\nblue,large,glass\nred,small,wood\n")
        
        # Single column categorical
        self.single_col_cat = Path(self.temp_dir) / "single_cat.txt"
        with open(self.single_col_cat, 'w', encoding='utf-8') as f:
            f.write("category\napple\nbanana\napple\norange\n")
        
        # Invalid format file
        self.invalid_file = Path(self.temp_dir) / "invalid.xyz"
        with open(self.invalid_file, 'w', encoding='utf-8') as f:
            f.write("some random content")


class TestLoadData(TestIOUtils):
    """Test load_data function."""
    
    def test_load_npy_file(self):
        """Test loading NPY files."""
        result = load_data(self.npy_file)
        expected = np.array([[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(result, expected)
    
    def test_load_csv_with_header(self):
        """Test loading CSV files with headers."""
        result = load_data(self.numeric_csv)
        expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        np.testing.assert_array_equal(result, expected)
    
    def test_load_csv_no_header(self):
        """Test loading CSV files without headers."""
        result = load_data(self.numeric_csv_no_header)
        expected = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        np.testing.assert_array_equal(result, expected)
    
    def test_load_tab_delimited(self):
        """Test loading tab-delimited files."""
        result = load_data(self.tab_delimited)
        expected = np.array([[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(result, expected)
    
    def test_load_semicolon_delimited(self):
        """Test loading semicolon-delimited files."""
        result = load_data(self.semicolon_delimited)
        expected = np.array([[1.1, 2.2, 3.3], [4.4, 5.5, 6.6]])
        np.testing.assert_array_equal(result, expected)
    
    def test_unsupported_format(self):
        """Test error handling for unsupported file formats."""
        with self.assertRaises(ValueError) as cm:
            load_data(self.invalid_file)
        self.assertIn("Unsupported file format", str(cm.exception))

    def test_extension_case_is_ignored(self):
        """DATA.CSV and ARR.NPY load: Windows does not distinguish the case."""
        upper_csv = Path(self.temp_dir) / "DATA.CSV"
        upper_csv.write_bytes(b"a,b,c\r\n1,2,3\r\n4,5,6\r\n")
        np.testing.assert_array_equal(load_data(upper_csv),
                                      [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        upper_npy = Path(self.temp_dir) / "ARR.NPY"
        upper_npy.write_bytes(self.npy_file.read_bytes())
        np.testing.assert_array_equal(load_data(upper_npy), [[1, 2, 3], [4, 5, 6]])
        with self.assertRaises(ValueError) as cm:
            load_data(Path(self.temp_dir) / "thing.XLSX")
        self.assertIn(".XLSX", str(cm.exception))

    def test_pathlib_path_input(self):
        """Test that Path objects work as input."""
        result = load_data(Path(self.numeric_csv))
        self.assertEqual(result.shape, (3, 3))


class TestLoadCategoricalData(TestIOUtils):
    """Test load_categorical_data function."""
    
    def test_load_categorical_basic(self):
        """Test basic categorical data loading."""
        encoded, mapping = load_categorical_data(self.cat_csv)
        self.assertEqual(encoded.shape, (3, 3))
        self.assertIsInstance(mapping, dict)
        self.assertEqual(len(mapping), 3)  # 3 columns
    
    def test_categorical_with_missing_values(self):
        """Test handling of missing values in categorical data."""
        encoded, mapping = load_categorical_data(self.cat_missing)
        self.assertTrue(np.any(encoded == -1))  # Missing values should be -1
        
        # Check that empty strings are not in mapping
        for col_mapping in mapping.values():
            self.assertNotIn("", col_mapping)
    
    def test_single_column_categorical(self):
        """Test single column categorical data."""
        encoded, mapping = load_categorical_data(self.single_col_cat)
        self.assertEqual(encoded.ndim, 1)
        # For single column, mapping is a dict with category->code mapping
        self.assertIn("apple", mapping.keys() if isinstance(mapping, dict) else mapping)
    
    def test_custom_delimiter(self):
        """Test custom delimiter for categorical data."""
        # Create semicolon-delimited categorical file
        semi_cat = Path(self.temp_dir) / "semi_cat.csv"
        with open(semi_cat, 'w', encoding='utf-8') as f:
            f.write("type;grade\nA;good\nB;excellent\n")
        
        encoded, mapping = load_categorical_data(semi_cat, delimiter=';')
        self.assertEqual(encoded.shape, (2, 2))
    
    def test_no_header_categorical(self):
        """Test categorical data without header."""
        encoded, mapping = load_categorical_data(self.cat_csv, skip_header=False)
        # Should include the header row in encoding
        self.assertEqual(encoded.shape[0], 4)  # 3 data rows + 1 header


class TestEncodeCategoricalData(TestIOUtils):
    """Test encode_categorical_data function."""
    
    def test_encode_string_array(self):
        """Test encoding of string numpy arrays."""
        raw_data = np.array([["red", "large"], ["blue", "small"], ["red", "medium"]])
        encoded, mapping = encode_categorical_data(raw_data)
        
        self.assertEqual(encoded.shape, raw_data.shape)
        self.assertEqual(len(mapping), 2)  # 2 columns
        self.assertTrue(np.all(encoded >= -1))  # All values >= -1 (including missing)
    
    def test_encode_with_missing_values(self):
        """Test encoding with None and empty string values."""
        raw_data = np.array([["A", "X"], [None, "Y"], ["", "Z"], ["B", ""]])
        encoded, mapping = encode_categorical_data(raw_data)
        
        # Check that missing values are encoded as -1
        self.assertTrue(np.any(encoded == -1))
        
        # Check that None and empty strings are not in mappings
        for col_mapping in mapping.values():
            self.assertNotIn(None, col_mapping)
            self.assertNotIn("", col_mapping)
            self.assertNotIn("None", col_mapping)
    
    def test_single_column_encode(self):
        """Test encoding single column data."""
        raw_data = np.array(["apple", "banana", "apple", "orange"])
        encoded, mapping = encode_categorical_data(raw_data)
        
        self.assertEqual(encoded.ndim, 1)
        self.assertEqual(len(set(encoded[encoded != -1])), 3)  # 3 unique categories


class TestPrepareData(TestIOUtils):
    """Test prepare_data function."""
    
    def test_prepare_with_filepaths(self):
        """Test preparing data from file paths."""
        x, y = prepare_data(self.numeric_csv, self.numeric_csv_no_header)
        
        self.assertIsInstance(x, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
        np.testing.assert_array_equal(x, y)  # Same data
    
    def test_prepare_with_arrays(self):
        """Test preparing data from numpy arrays."""
        arr1 = np.array([[1, 2], [3, 4]])
        arr2 = np.array([[5, 6], [7, 8]])
        
        x, y = prepare_data(arr1, arr2)
        np.testing.assert_array_equal(x, arr1)
        np.testing.assert_array_equal(y, arr2)
    
    def test_prepare_single_input(self):
        """Test preparing data with only x input."""
        x, y = prepare_data(self.numeric_csv)
        self.assertIsInstance(x, np.ndarray)
        self.assertIsNone(y)
    
    def test_prepare_mixed_inputs(self):
        """Test preparing data with mixed file/array inputs."""
        arr = np.array([[1, 2], [3, 4]])
        x, y = prepare_data(self.numeric_csv, arr)
        
        self.assertIsInstance(x, np.ndarray)
        np.testing.assert_array_equal(y, arr)
    
    def test_invalid_input_type(self):
        """Test error handling for invalid input types."""
        # Test invalid x type (not string, Path, or array)
        with self.assertRaises(TypeError):
            prepare_data(123)  # Invalid x type
        
        # Test invalid y type with valid x
        arr = np.array([[1, 2], [3, 4]])
        with self.assertRaises(TypeError):
            prepare_data(arr, 123)  # Invalid y type


class TestPrepareCategoricalData(TestIOUtils):
    """Test prepare_categorical_data function."""
    
    def test_prepare_categorical_files(self):
        """Two files over the same attributes share one vocabulary."""
        x, y = prepare_categorical_data(self.cat_csv, self.cat_csv_b)

        self.assertIsInstance(x, np.ndarray)
        self.assertIsInstance(y, np.ndarray)
        self.assertIn(x.dtype.kind, ('i', 'u'))  # Integer type
        self.assertIn(y.dtype.kind, ('i', 'u'))
        # "red" and "wood" appear in both files; same value, same code,
        # although cat_csv_b lists blue before red.
        self.assertEqual(x[0, 0], y[1, 0])   # red
        self.assertEqual(x[0, 2], y[1, 2])   # wood
    
    def test_prepare_categorical_arrays(self):
        """Test preparing categorical data from arrays."""
        raw1 = np.array([["A", "X"], ["B", "Y"]])
        raw2 = np.array([["C", "Z"], ["A", "X"]])

        x, y = prepare_categorical_data(raw1, raw2)
        self.assertIn(x.dtype.kind, ('i', 'u'))
        self.assertIn(y.dtype.kind, ('i', 'u'))

    def test_same_value_gets_same_code_on_both_sides(self):
        """One vocabulary spans x and y, whatever order values appear in.

        Encoding each side alone assigned codes by first appearance within
        that side, so these two inputs - identical records, opposite order -
        encoded identical values to different codes, and every categorical
        measure downstream compared the wrong things.
        """
        raw1 = np.array([["Red", "Large"], ["Blue", "Small"]])
        raw2 = np.array([["Blue", "Small"], ["Red", "Large"]])  # rows swapped

        x, y = prepare_categorical_data(raw1, raw2)

        np.testing.assert_array_equal(x[0], y[1])  # ("Red", "Large") both sides
        np.testing.assert_array_equal(x[1], y[0])  # ("Blue", "Small") both sides

    def test_disjoint_categories_do_not_collide(self):
        """Values appearing on only one side must not share a code."""
        x, y = prepare_categorical_data(
            np.array([["Red", "Large"], ["Blue", "Small"]]),
            np.array([["Green", "Medium"]]))

        self.assertFalse((x[0] == y[0]).any())
        self.assertFalse((x[1] == y[0]).any())

    def test_one_dimensional_pair_encodes_per_attribute(self):
        """Two 1-D records - the point-to-point shape - share the vocabulary."""
        a, b = prepare_categorical_data(
            np.array(["Red", "Large"], dtype=object),
            np.array(["Red", "Small"], dtype=object))

        self.assertEqual(a.ndim, 1)
        self.assertEqual(b.ndim, 1)
        self.assertEqual(a[0], b[0])       # same value, same code
        self.assertNotEqual(a[1], b[1])    # different values, different codes

    def test_mixed_encoded_and_raw_raises(self):
        """Codes assigned here cannot be consistent with pre-existing ones."""
        with self.assertRaises(TypeError):
            prepare_categorical_data(np.array([[0, 1]]),
                                     np.array([["Red", "Large"]]))
        with self.assertRaises(TypeError):
            prepare_categorical_data(np.array([["Red", "Large"]]),
                                     np.array([[0, 1]]))

    def test_attribute_count_mismatch_raises(self):
        with self.assertRaises(ValueError):
            prepare_categorical_data(np.array([["a", "b"]]),
                                     np.array([["a", "b", "c"]]))

    def test_prepare_already_encoded(self):
        """Test preparing already encoded categorical data."""
        encoded = np.array([[0, 1], [1, 0], [-1, 2]])  # Pre-encoded with missing
        x, y = prepare_categorical_data(encoded)
        
        np.testing.assert_array_equal(x, encoded)
        self.assertIsNone(y)
    
    def test_prepare_single_categorical(self):
        """Test preparing single categorical dataset."""
        x, y = prepare_categorical_data(self.single_col_cat)
        self.assertIsInstance(x, np.ndarray)
        self.assertIsNone(y)


class TestPrepareCategoricalDataWithMappings(TestIOUtils):
    """Test prepare_categorical_data_with_mappings function."""
    
    def test_mappings_returned(self):
        """Two raw inputs return one shared mapping, on both positions."""
        x, y, x_map, y_map = prepare_categorical_data_with_mappings(
            self.cat_csv, self.cat_csv_b
        )

        self.assertIsInstance(x_map, dict)
        self.assertIs(x_map, y_map)         # one vocabulary, not two
        self.assertEqual(len(x_map), 3)     # keyed by column
        # The shared vocabulary covers values from both files: "glass"
        # appears only in cat_csv_b.
        self.assertIn("glass", x_map[2])

    def test_attribute_count_mismatch_raises_for_files(self):
        """cat_csv has three attributes, cat_missing two; refusing beats
        encoding two datasets no measure could compare."""
        with self.assertRaises(ValueError):
            prepare_categorical_data_with_mappings(self.cat_csv, self.cat_missing)
    
    def test_already_encoded_no_mapping(self):
        """Test that already encoded data returns None mappings."""
        encoded = np.array([[0, 1], [1, 0]])
        x, y, x_map, y_map = prepare_categorical_data_with_mappings(encoded)
        
        self.assertIsNone(x_map)
        self.assertIsNone(y_map)
    
    def test_single_input_mappings(self):
        """Test mappings with single input."""
        x, y, x_map, y_map = prepare_categorical_data_with_mappings(self.cat_csv)
        
        self.assertIsInstance(x_map, dict)
        self.assertIsNone(y)
        self.assertIsNone(y_map)


class TestEdgeCases(TestIOUtils):
    """Test edge cases and error conditions."""
    
    def test_empty_file(self):
        """Test handling of empty files."""
        empty_file = Path(self.temp_dir) / "empty.csv"
        with open(empty_file, 'w', encoding='utf-8') as f:
            f.write("")  # Empty file
        
        with self.assertRaises(ValueError):
            load_categorical_data(empty_file)
    
    def test_header_only_file(self):
        """Test file with only headers."""
        header_only = Path(self.temp_dir) / "header_only.csv"
        with open(header_only, 'w', encoding='utf-8') as f:
            f.write("col1,col2\n")  # Only header
        
        with self.assertRaises(ValueError):
            load_categorical_data(header_only)
    
    def test_malformed_numeric_file(self):
        """Test malformed numeric files."""
        malformed = Path(self.temp_dir) / "malformed.csv"
        with open(malformed, 'w', encoding='utf-8') as f:
            f.write("1,2,three\n4,five,6\n")  # Mixed types
        
        with self.assertRaises(ValueError):
            load_data(malformed)
    
    def test_string_path_input(self):
        """Test string path inputs work correctly."""
        result = load_data(str(self.numeric_csv))
        self.assertIsInstance(result, np.ndarray)
    
    def test_nonexistent_file(self):
        """Test error handling for nonexistent files."""
        with self.assertRaises(FileNotFoundError):
            load_data("nonexistent_file.csv")


# ============================================================================
# Distribution I/O Tests
# ============================================================================

class TestNormalizeDistribution:
    """Test normalize_distribution function."""
    
    def test_normalize_counts(self):
        """Test normalizing raw counts to probabilities."""
        counts = np.array([50, 30, 20])
        normalized = normalize_distribution(counts)
        
        assert abs(np.sum(normalized) - 1.0) < 1e-10
        np.testing.assert_allclose(normalized, [0.5, 0.3, 0.2], atol=1e-10)
    
    def test_normalize_array_rowwise(self):
        """Test normalizing array of counts (row-wise)."""
        counts = np.array([[50, 30, 20], [60, 30, 10]])
        normalized = normalize_distribution(counts, axis=1)
        
        row_sums = np.sum(normalized, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)
    
    def test_normalize_with_smoothing(self):
        """Test normalization with smoothing."""
        counts = np.array([100, 0, 0])
        normalized = normalize_distribution(counts, epsilon=1e-10)
        
        assert abs(np.sum(normalized) - 1.0) < 1e-9
        assert np.all(normalized > 0)
    
    def test_normalize_zero_sum_warning(self):
        """Test that normalizing all-zeros raises warning."""
        zeros = np.array([0, 0, 0])
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = normalize_distribution(zeros)
            assert len(w) > 0
        
        expected = np.ones(3) / 3
        np.testing.assert_allclose(result, expected, atol=1e-10)
    
    def test_normalize_negative_error(self):
        """Test that negative values raise error."""
        negative = np.array([-10, 20, 30])
        
        with pytest.raises(ValueError, match="negative"):
            normalize_distribution(negative)


class TestValidateDistribution:
    """Test validate_distribution function."""
    
    def test_validate_valid_distribution(self):
        """Test validate_distribution with valid distribution."""
        dist = np.array([0.5, 0.3, 0.2])
        assert validate_distribution(dist)
    
    def test_validate_invalid_sum(self):
        """Test validate_distribution with invalid sum."""
        dist = np.array([0.5, 0.6])
        assert not validate_distribution(dist)
    
    def test_validate_negative(self):
        """Test validate_distribution with negative values."""
        dist = np.array([-0.1, 1.1])
        assert not validate_distribution(dist)


class TestAddSmoothing:
    """Test add_smoothing function."""
    
    def test_add_smoothing_basic(self):
        """Test add_smoothing function."""
        dist = np.array([1.0, 0.0, 0.0])
        smoothed = add_smoothing(dist, epsilon=1e-10)
        
        assert np.all(smoothed > 0)
        assert abs(np.sum(smoothed) - 1.0) < 1e-9
    
    def test_add_smoothing_laplace(self):
        """Test Laplace smoothing method."""
        dist = np.array([1.0, 0.0, 0.0])
        smoothed = add_smoothing(dist, epsilon=0.1, method='laplace')
        
        assert np.all(smoothed > 0)
        assert abs(np.sum(smoothed) - 1.0) < 1e-9


class TestPrepareDistributionData:
    """Test prepare_distribution_data function."""
    
    def test_prepare_with_normalization(self):
        """Test prepare_distribution_data with auto-normalization."""
        counts1 = np.array([50, 30, 20])
        counts2 = np.array([40, 40, 20])
        
        p, q = prepare_distribution_data(counts1, counts2, normalize=True)
        
        assert abs(np.sum(p) - 1.0) < 1e-10
        assert abs(np.sum(q) - 1.0) < 1e-10
    
    def test_prepare_with_smoothing(self):
        """Test prepare_distribution_data with smoothing."""
        counts = np.array([100, 0, 0])
        p, q = prepare_distribution_data(counts, counts, normalize=True, epsilon=1e-10)
        
        assert np.all(p > 0)
        assert np.all(q > 0)
    
    def test_prepare_validation_error(self):
        """Test prepare_distribution_data with validation."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.5, 0.6])  # Invalid
        
        with pytest.raises(ValueError):
            prepare_distribution_data(p, q, validate=True)


if __name__ == '__main__':
    # Create test suite
    suite = unittest.TestSuite()
    
    # Add all test classes
    test_classes = [
        TestLoadData,
        TestLoadCategoricalData, 
        TestEncodeCategoricalData,
        TestPrepareData,
        TestPrepareCategoricalData,
        TestPrepareCategoricalDataWithMappings,
        TestEdgeCases
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        suite.addTests(tests)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print(f"\nTests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    # Run pytest tests for distribution I/O
    print(f"\nRunning distribution I/O tests...")
    pytest.main([__file__, '-v', '-k', 'Distribution'])

class TestHeaderDetectionDoesNotEatData:
    """A first line is skipped only when it is a header, not when it is data.

    load_data tries a list of (delimiter, skiprows) combinations and returns
    the first that parses. Three of those combinations try a delimiter with
    skiprows=1 before trying it with skiprows=0, so for a headerless file with
    that delimiter the header attempt succeeded - by discarding the first row
    of data. Every semicolon, tab and space separated file without a header
    silently lost its first row, and the answer that came back was a perfectly
    ordinary array with no sign anything was missing.

    A ragged file failed the same way for a different reason: the widths
    disagree, so the no-skip attempt fails and the skip attempt succeeds on
    whatever is left.
    """

    @staticmethod
    def _write(tmp_path, name, text):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    @pytest.mark.parametrize("delimiter", [",", ";", "\t", " "])
    @pytest.mark.parametrize("header", [True, False])
    def test_every_delimiter_reads_both_rows(self, tmp_path, delimiter, header):
        from distmeasures.io import load_data

        text = (f"a{delimiter}b{delimiter}c\n" if header else "")
        text += f"1{delimiter}2{delimiter}3\n4{delimiter}5{delimiter}6\n"
        loaded = load_data(self._write(tmp_path, "data.csv", text))
        np.testing.assert_array_equal(loaded, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    @pytest.mark.parametrize("text", ["1,2,3\n4,5\n", "1,2,3\n4,5\n6,7,8\n", "1;2;3\n4;5\n"])
    def test_a_ragged_file_is_refused_rather_than_trimmed(self, tmp_path, text):
        from distmeasures.io import load_data

        with pytest.raises(ValueError, match="Could not parse file"):
            load_data(self._write(tmp_path, "ragged.csv", text))

    def test_a_header_is_still_skipped(self, tmp_path):
        from distmeasures.io import load_data

        loaded = load_data(self._write(tmp_path, "hdr.csv", "a,b,c\n1,2,3\n4,5,6\n"))
        np.testing.assert_array_equal(loaded, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_a_header_alone_reads_as_no_rows(self, tmp_path):
        from distmeasures.io import load_data

        assert load_data(self._write(tmp_path, "only.csv", "a,b,c\n")).shape == (0,)

    def test_a_file_of_words_is_still_refused(self, tmp_path):
        from distmeasures.io import load_data

        with pytest.raises(ValueError, match="Could not parse file"):
            load_data(self._write(tmp_path, "words.csv", "not,parseable,at,all\nx,y,z,w\n"))

    @pytest.mark.parametrize(
        "line,delimiter,numeric",
        [("1,2,3", ",", True), ("a,b,c", ",", False), ("1;2;3", ";", True),
         ("1 2 3", " ", True), ("x y z", " ", False), ("", ",", False),
         ("1,2,x", ",", False), ("-1.5,2e3", ",", True)],
    )
    def test_the_numeric_first_line_check(self, line, delimiter, numeric):
        """The predicate the skip decision turns on."""
        from distmeasures.io import _is_numeric_line

        assert _is_numeric_line(line, delimiter) is numeric


class TestFilesWrittenByWindowsTools:
    """Byte-level encodings that Excel, Notepad and PowerShell produce.

    Excel's 'CSV UTF-8', Notepad's 'UTF-8 with BOM' and PowerShell 5's
    ``Out-File -Encoding utf8`` start the file with a byte-order mark, and
    Excel's plain 'CSV (Comma delimited)' writes cp1252. Each case below is
    written as raw bytes, so the result does not depend on the platform or
    locale the suite runs under.
    """

    BOM = b"\xef\xbb\xbf"

    @staticmethod
    def _write(tmp_path, name, data: bytes):
        path = tmp_path / name
        path.write_bytes(data)
        return path

    @pytest.mark.parametrize("delimiter", [",", ";", "\t"])
    def test_a_bom_does_not_cost_the_first_row(self, tmp_path, delimiter):
        """The BOM used to stick to the first number, which then read as a header."""
        from distmeasures.io import load_data

        text = f"1{delimiter}2{delimiter}3\r\n4{delimiter}5{delimiter}6\r\n"
        loaded = load_data(self._write(tmp_path, "bom.csv", self.BOM + text.encode()))
        np.testing.assert_array_equal(loaded, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_a_bom_before_a_header_is_harmless(self, tmp_path):
        from distmeasures.io import load_data

        data = self.BOM + "Größe,Preis\r\n1,2\r\n3,4\r\n".encode()
        loaded = load_data(self._write(tmp_path, "bom_header.csv", data))
        np.testing.assert_array_equal(loaded, [[1.0, 2.0], [3.0, 4.0]])

    def test_a_cp1252_header_does_not_block_the_numbers(self, tmp_path):
        """Headers are skipped, so their encoding must not matter."""
        from distmeasures.io import load_data

        data = "Température,Größe\r\n1,2\r\n3,4\r\n".encode("cp1252")
        loaded = load_data(self._write(tmp_path, "ansi_header.csv", data))
        np.testing.assert_array_equal(loaded, [[1.0, 2.0], [3.0, 4.0]])

    def test_a_bom_never_becomes_part_of_a_category(self, tmp_path):
        """With skip_header=False the BOM sat in the first cell and gave it its own code."""
        from distmeasures.io import prepare_categorical_data_with_mappings

        rows = "Meknès,a\nMálaga,b\nAlmería,a\n".encode()
        with_bom = self._write(tmp_path, "bom.csv", self.BOM + rows)
        plain = self._write(tmp_path, "plain.csv", rows)
        x, y, mapping, _ = prepare_categorical_data_with_mappings(
            with_bom, plain, skip_header=False)
        np.testing.assert_array_equal(x, y)
        assert set(mapping[0]) == {"Mekn\u00e8s", "M\u00e1laga", "Almer\u00eda"}

    def test_a_cp1252_file_is_refused_with_advice(self, tmp_path):
        from distmeasures.io import load_categorical_data

        path = self._write(tmp_path, "ansi.csv", "city\nMeknès\n".encode("cp1252"))
        with pytest.raises(ValueError, match="encoding='cp1252'") as info:
            load_categorical_data(path)
        assert "ansi.csv" in str(info.value)

    def test_a_cp1252_file_loads_when_the_encoding_is_given(self, tmp_path):
        from distmeasures.io import load_categorical_data

        path = self._write(tmp_path, "ansi.csv", "city\nMeknès\nRabat\n".encode("cp1252"))
        encoded, mapping = load_categorical_data(path, encoding="cp1252")
        assert encoded.ravel().tolist() == [0, 1]
        assert "Meknès" in str(mapping)

    def test_a_quoted_line_break_survives(self, tmp_path):
        """newline='' is what the csv module requires; without it \\r\\n became \\n."""
        from distmeasures.io import _load_categorical_rows

        path = self._write(tmp_path, "quoted.csv", b'h\r\n"a\r\nb"\r\nc\r\n')
        rows = _load_categorical_rows(path)
        assert rows[0, 0] == "a\r\nb"
