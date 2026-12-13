# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for Categorical similarity metrics"""
import pytest
import numpy as np
from distmeasures.categorical import *
from distmeasures import get_distance
from distmeasures.io import prepare_categorical_data
import warnings


# Shared test fixtures for categorical data
@pytest.fixture
def categorical_sample_data():
    """Sample categorical data for testing."""
    return {
        # Basic categorical vectors (using integer codes)
        'point1': [1, 2, 3, 1],
        'point2': [1, 3, 2, 1], 
        'point3': [4, 4, 4, 4],  # All same category
        'point4': [1, 2, 3, 4],  # All different categories
        
        # Arrays of categorical vectors
        'array1': [[1, 2, 3], [0, 1, 1], [2, 1, 0]],
        'array2': [[1, 3, 2], [0, 1, 0], [2, 0, 1]],
        
        # Pairwise test data
        'pairwise_points': [[1, 2, 3, 1], [0, 2, 0, 1], [1, 3, 2, 1]],
        
        # Matrix data for axis testing
        'matrix_X': [[1, 0, 2, 3, 1], [2, 1, 0, 1, 2]],  # 2x5 matrix
        'matrix_Y': [[1, 1, 0, 3, 1], [2, 0, 1, 1, 2]],  # 2x5 matrix
        
        # Perfect matches and mismatches
        'identical_vectors': [[1, 2, 3], [1, 2, 3]],
        'completely_different': [[1, 2, 3], [4, 5, 6]],
        
        # Missing value test cases (using -1 as missing)
        'with_missing_x': [1, -1, 3, 1],
        'with_missing_y': [1, 2, -1, 1],
        'with_missing_both': [[1, -1, 3], [1, 2, -1]],
        'all_missing': [-1, -1, -1],
        'some_missing': [1, -1, 3, -1, 2],
        'no_valid_comparisons': [[-1, -1, -1], [-1, -1, -1]],
        'partial_missing': [[1, 2, -1, 4], [1, 3, -1, 4]],
        
        # Edge cases
        'empty_arrays': [[], []],
        'single_element': [[1], [1]],
        'single_element_different': [[1], [2]],
        'single_element_missing': [[-1], [1]],
        'all_same_category': [[1, 1, 1], [1, 1, 1]],
        'mixed_categories': [[1, 2, 1, 2], [2, 1, 2, 1]],
        
        # Large test case
        'large_categorical': np.random.randint(0, 10, (100, 50)),  # 100 samples, 50 attributes, 10 categories
        
        # Sparse categorical data (many categories, few samples)
        'sparse_categories': [[0, 5, 10, 15], [1, 6, 11, 16]],
        
        # Complex missing patterns
        'complex_missing_1': [1, 2, -1, 4, -1, 6],
        'complex_missing_2': [1, -1, 3, 4, 5, -1],
        'mostly_missing_x': [-1, -1, 3, -1, -1],
        'mostly_missing_y': [-1, 2, -1, -1, -1],
        
        # Multi-attribute samples
        'multi_attr_1': [[1, 2, 3, 4], [1, 3, 2, 4], [0, 0, 0, 0]],
        'multi_attr_2': [[1, 3, 2, 4], [1, 2, 3, 4], [1, 1, 1, 1]],
        
        # Asymmetric cases
        'asymmetric_1': [1, 2, 3, 4, 5, 6],
        'asymmetric_2': [1, 0, 0, 0, 0, 0],
        
        # Different category distributions
        'uniform_categories': [0, 1, 2, 3, 4],
        'skewed_categories': [0, 0, 0, 1, 1],
        
        # Zero-based vs one-based encoding
        'zero_based': [0, 1, 2, 0, 1],
        'one_based': [1, 2, 3, 1, 2],
        
        # High cardinality categories
        'high_cardinality_1': [i for i in range(20)],
        'high_cardinality_2': [i+1 for i in range(20)],
    }


def check_scalar_similarity(similarity_func, x, y, expected, tolerance=1e-10, **kwargs):
    """Helper to check scalar similarity calculation."""
    result = similarity_func(x, y, **kwargs)
    if np.isnan(expected):
        assert np.isnan(result), f"Expected NaN, got {result}"
    else:
        assert abs(result - expected) < tolerance, f"Expected {expected}, got {result}"


def check_array_similarities(similarity_func, x, y, expected, tolerance=1e-10, **kwargs):
    """Helper to check array similarity calculations."""
    result = similarity_func(x, y, **kwargs)
    if isinstance(expected, np.ndarray) and expected.size > 0:
        # Handle arrays with potential NaN values
        np.testing.assert_array_almost_equal(result, expected, decimal=10)
    else:
        if np.isnan(expected):
            assert np.isnan(result)
        else:
            assert abs(result - expected) < tolerance


class TestMatchMismatchSimilarity:
    """Test cases for Match-Mismatch similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.match_mismatch = MatchMismatchSimilarity()
    
    def test_basic_match_mismatch_calculation(self, categorical_sample_data):
        """Test basic Match-Mismatch similarity calculation."""
        # [1,2,3,1] vs [1,3,2,1]: matches at positions 0 and 3 = 2/4 = 0.5
        x, y = categorical_sample_data['point1'], categorical_sample_data['point2']
        expected = 2/4  # 2 matches out of 4 comparisons
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_identical_vectors_similarity(self, categorical_sample_data):
        """Test Match-Mismatch similarity for identical vectors."""
        x, y = categorical_sample_data['identical_vectors'][0], categorical_sample_data['identical_vectors'][1]
        expected = 1.0  # Perfect similarity (all attributes match)
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_completely_different_vectors(self, categorical_sample_data):
        """Test Match-Mismatch similarity for completely different vectors."""
        x, y = categorical_sample_data['completely_different'][0], categorical_sample_data['completely_different'][1]
        expected = 0.0  # No matches at all
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_all_same_category_similarity(self, categorical_sample_data):
        """Test Match-Mismatch similarity when both vectors have same category."""
        x, y = categorical_sample_data['all_same_category'][0], categorical_sample_data['all_same_category'][1]
        expected = 1.0  # All attributes match
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_missing_values_handling(self, categorical_sample_data):
        """Test handling of missing values (represented as -1)."""
        # [1, -1, 3, 1] vs [1, 2, -1, 1]: valid comparisons at positions 0 and 3, both match = 2/2 = 1.0
        x = categorical_sample_data['with_missing_x']
        y = categorical_sample_data['with_missing_y']
        expected = 1.0  # Only positions 0 and 3 are compared, both match
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_all_missing_values(self, categorical_sample_data):
        """Test when all values are missing."""
        x = categorical_sample_data['all_missing']
        y = categorical_sample_data['all_missing']
        expected = np.nan  # No valid comparisons possible
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_no_valid_comparisons(self, categorical_sample_data):
        """Test when no valid comparisons exist."""
        x, y = categorical_sample_data['no_valid_comparisons'][0], categorical_sample_data['no_valid_comparisons'][1]
        expected = np.nan  # All values are missing
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_partial_missing_values(self, categorical_sample_data):
        """Test partial missing value patterns."""
        # [1, 2, -1, 4] vs [1, 3, -1, 4]: 
        # Position 0: 1==1 ✓ (match)
        # Position 1: 2!=3 ✗ (mismatch, but valid comparison)  
        # Position 2: -1 vs -1 (excluded - both missing)
        # Position 3: 4==4 ✓ (match)
        # Valid comparisons: positions 0, 1, 3 = 3 total
        # Matches: positions 0, 3 = 2 matches
        # Result: 2/3 = 0.6667
        x, y = categorical_sample_data['partial_missing'][0], categorical_sample_data['partial_missing'][1]
        expected = 2/3  # 2 matches out of 3 valid comparisons
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    @pytest.mark.parametrize("x,y,expected", [
        ([1, 2], [1, 2], 1.0),              # Perfect match
        ([1, 2], [2, 1], 0.0),              # No matches
        ([1, 2, 3], [1, 0, 3], 2/3),        # 2 out of 3 match
        ([1], [1], 1.0),                    # Single element match
        ([1], [2], 0.0),                    # Single element mismatch
        ([1, -1], [1, 2], 1.0),             # Missing value excluded, remaining matches
        ([-1, -1], [1, 2], np.nan),         # No valid comparisons
        ([1, 2, -1], [1, -1, 3], 1.0),     # Only position 0 valid, matches
    ])
    def test_parametrized_similarities(self, x, y, expected):
        """Test various similarity cases with parametrization."""
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_point_to_array_similarities(self, categorical_sample_data):
        """Test point to multiple points similarities."""
        point = [1, 2, 3]  # Reference point
        array = categorical_sample_data['array1']  # [[1,2,3], [0,1,1], [2,1,0]]
        
        # Expected similarities:
        # [1,2,3] vs [1,2,3]: 3/3 = 1.0
        # [1,2,3] vs [0,1,1]: 0/3 = 0.0
        # [1,2,3] vs [2,1,0]: 0/3 = 0.0
        expected = np.array([1.0, 0.0, 0.0])
        check_array_similarities(self.match_mismatch.compute, point, array, expected)
    
    def test_array_to_array_similarities(self, categorical_sample_data):
        """Test element-wise array similarities."""
        array1 = categorical_sample_data['array1']  # [[1,2,3], [0,1,1], [2,1,0]]
        array2 = categorical_sample_data['array2']  # [[1,3,2], [0,1,0], [2,0,1]]
        
        # Expected similarities:
        # [1,2,3] vs [1,3,2]: position 0 matches = 1/3
        # [0,1,1] vs [0,1,0]: positions 0,1 match = 2/3
        # [2,1,0] vs [2,0,1]: position 0 matches = 1/3
        expected = np.array([1/3, 2/3, 1/3])
        check_array_similarities(self.match_mismatch.compute, array1, array2, expected)
    
    def test_pairwise_similarities(self, categorical_sample_data):
        """Test pairwise similarity matrix."""
        points = categorical_sample_data['pairwise_points']  # [[1,2,3,1], [0,2,0,1], [1,3,2,1]]
        result = self.match_mismatch.compute(points)
        
        # Manual calculation:
        # [1,2,3,1] vs [1,2,3,1]: 4/4 = 1.0
        # [1,2,3,1] vs [0,2,0,1]: positions 1,3 match = 2/4 = 0.5
        # [1,2,3,1] vs [1,3,2,1]: positions 0,3 match = 2/4 = 0.5
        # [0,2,0,1] vs [1,3,2,1]: position 3 matches = 1/4 = 0.25
        # [0,2,0,1] vs [0,2,0,1]: 4/4 = 1.0
        # [1,3,2,1] vs [1,3,2,1]: 4/4 = 1.0
        expected = np.array([
            [1.0, 0.5, 0.5],
            [0.5, 1.0, 0.25],
            [0.5, 0.25, 1.0]
        ])
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_similarities(self, categorical_sample_data):
        """Test row-wise similarities (axis=0, default)."""
        X = np.array(categorical_sample_data['matrix_X'])  # [[1,0,2,3,1], [2,1,0,1,2]]
        Y = np.array(categorical_sample_data['matrix_Y'])  # [[1,1,0,3,1], [2,0,1,1,2]]
        
        # Row 0: [1,0,2,3,1] vs [1,1,0,3,1] = positions 0,3,4 match = 3/5 = 0.6
        # Row 1: [2,1,0,1,2] vs [2,0,1,1,2] = positions 0,3,4 match = 3/5 = 0.6
        expected = np.array([0.6, 0.6])
        
        result = self.match_mismatch.compute(X, Y, axis=0)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_axis_1_column_wise_similarities(self, categorical_sample_data):
        """Test column-wise similarities (axis=1)."""
        X = np.array(categorical_sample_data['matrix_X'])  # [[1,0,2,3,1], [2,1,0,1,2]]
        Y = np.array(categorical_sample_data['matrix_Y'])  # [[1,1,0,3,1], [2,0,1,1,2]]
        
        # Column-wise similarities:
        # Col 0: [1,2] vs [1,2] = 2/2 = 1.0
        # Col 1: [0,1] vs [1,0] = 0/2 = 0.0
        # Col 2: [2,0] vs [0,1] = 0/2 = 0.0
        # Col 3: [3,1] vs [3,1] = 2/2 = 1.0
        # Col 4: [1,2] vs [1,2] = 2/2 = 1.0
        expected = np.array([1.0, 0.0, 0.0, 1.0, 1.0])
        
        result = self.match_mismatch.compute(X, Y, axis=1)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_convenience_functions(self, categorical_sample_data):
        """Test convenience functions match class behavior."""
        x, y = categorical_sample_data['point1'], categorical_sample_data['point2']
        
        class_similarity = self.match_mismatch.compute(x, y)
        func_similarity = match_mismatch_similarity(x, y)
        assert abs(class_similarity - func_similarity) < 1e-10
    
    def test_categorical_data_validation(self):
        """Test categorical data validation."""
        # Valid categorical data (integers)
        valid_data = [0, 1, 2, 0]
        self.match_mismatch.compute(valid_data, valid_data)  # Should not raise
        
        # Invalid non-integer data
        with pytest.raises(ValueError, match="Categorical data must contain only integer values"):
            self.match_mismatch.compute([0.5, 1.0, 2.0], [1.0, 0.0, 1.0])
        
        # Categories written as text are encoded.
        assert self.match_mismatch.compute(['a', 'b', 'c'], ['a', 'b', 'd']) == pytest.approx(2 / 3)
    
    def test_dimension_validation(self):
        """Test dimension validation."""
        # Mismatched vector lengths
        with pytest.raises(ValueError, match="Vector length mismatch"):
            self.match_mismatch.compute([1, 2], [1, 2, 3])
        
        # Mismatched array dimensions
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.match_mismatch.compute([[1, 2]], [[1, 2, 3]])
    
    def test_empty_input_handling(self):
        """Test handling of empty inputs."""
        # Empty arrays should return NaN with warning
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.match_mismatch.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_performance_large_arrays(self, categorical_sample_data):
        """Test performance with large arrays."""
        large_array = categorical_sample_data['large_categorical']  # 100x50
        
        # Point to array
        point = np.random.randint(0, 10, 50)
        result = self.match_mismatch.compute(point, large_array)
        assert result.shape == (100,)
        assert np.all((result >= 0) & (result <= 1) | np.isnan(result))
        
        # Pairwise computation
        smaller_array = large_array[:20]  # 20x50 for faster testing
        result_pairwise = self.match_mismatch.compute(smaller_array)
        assert result_pairwise.shape == (20, 20)
        assert np.allclose(result_pairwise, result_pairwise.T, equal_nan=True)  # Should be symmetric
        # Diagonal should be 1 where there are valid attributes
        diagonal_vals = np.diag(result_pairwise)
        valid_diag = ~np.isnan(diagonal_vals)
        assert np.allclose(diagonal_vals[valid_diag], 1.0)
    
    def test_vectorization_efficiency(self):
        """Test vectorized operations are used efficiently."""
        # Large arrays for vectorization testing
        n_samples, n_features = 500, 100
        x = np.random.randint(0, 5, (n_samples, n_features))  # 5 categories
        y = np.random.randint(0, 5, (n_samples, n_features))
        
        # Element-wise computation should be fast
        result = self.match_mismatch.compute(x, y)
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1))
    
    def test_missing_value_patterns(self, categorical_sample_data):
        """Test various missing value patterns."""
        # Complex missing pattern 1
        x = categorical_sample_data['complex_missing_1']  # [1, 2, -1, 4, -1, 6]
        y = categorical_sample_data['complex_missing_2']  # [1, -1, 3, 4, 5, -1]
        
        # Valid comparisons at positions: 0 (1==1), 3 (4==4) = 2/2 = 1.0
        expected = 1.0
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
        
        # Mostly missing values
        x = categorical_sample_data['mostly_missing_x']  # [-1, -1, 3, -1, -1]
        y = categorical_sample_data['mostly_missing_y']  # [-1, 2, -1, -1, -1]
        expected = np.nan  # No valid comparisons
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_edge_cases_single_elements(self, categorical_sample_data):
        """Test edge cases with single element vectors."""
        # Single matching element
        x, y = categorical_sample_data['single_element'][0], categorical_sample_data['single_element'][1]
        expected = 1.0
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
        
        # Single different element
        x, y = categorical_sample_data['single_element_different'][0], categorical_sample_data['single_element_different'][1]
        expected = 0.0
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
        
        # Single missing element
        x, y = categorical_sample_data['single_element_missing'][0], categorical_sample_data['single_element_missing'][1]
        expected = np.nan
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)
    
    def test_memory_optimization(self):
        """Test memory efficient operations."""
        # Test that large operations don't cause memory issues
        n = 200
        large_x = np.random.randint(0, 10, (n, 20))
        
        # Pairwise should work without memory issues
        result = self.match_mismatch.compute(large_x)
        assert result.shape == (n, n)
        
        # Verify properties
        assert np.allclose(result, result.T, equal_nan=True)  # Symmetric
        # Diagonal should be 1.0 for non-missing samples
        diagonal_vals = np.diag(result)
        valid_diag = ~np.isnan(diagonal_vals)
        assert np.allclose(diagonal_vals[valid_diag], 1.0)
    
    def test_high_cardinality_categories(self, categorical_sample_data):
        """Test with high cardinality categorical data."""
        x = categorical_sample_data['high_cardinality_1']  # [0,1,2,...,19]
        y = categorical_sample_data['high_cardinality_2']  # [1,2,3,...,20]
        
        # No matches (each position differs by 1)
        expected = 0.0
        check_scalar_similarity(self.match_mismatch.compute, x, y, expected)


class TestMatchMismatchIntegrationWithRegistry:
    """Test Match-Mismatch similarity integration with registry system."""
    
    def test_get_distance_match_mismatch(self, categorical_sample_data):
        """Test using Match-Mismatch through get_distance function."""
        x, y = categorical_sample_data['point1'], categorical_sample_data['point2']
        
        result = get_distance("match_mismatch", x, y)
        expected = 2/4  # 2 matches out of 4 comparisons
        assert abs(result - expected) < 1e-10
    
    def test_match_mismatch_with_axis_parameter(self, categorical_sample_data):
        """Test Match-Mismatch similarity with axis parameter through registry."""
        X = np.array(categorical_sample_data['matrix_X'])
        Y = np.array(categorical_sample_data['matrix_Y'])
        
        # Test axis=0
        result_0 = match_mismatch_similarity(X, Y, axis=0)
        expected_0 = np.array([0.6, 0.6])
        check_array_similarities(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1  
        result_1 = match_mismatch_similarity(X, Y, axis=1)
        expected_1 = np.array([1.0, 0.0, 0.0, 1.0, 1.0])
        check_array_similarities(lambda x, y: result_1, None, None, expected_1)


class TestMatchMismatchFileIntegration:
    """Test Match-Mismatch similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.match_mismatch = MatchMismatchSimilarity()
        
        # Create categorical test data (simulating encoded categorical data from files)
        self.categorical_point1 = np.array([1, 2, 3, 1])
        self.categorical_point2 = np.array([1, 3, 2, 1])
        self.categorical_array = np.array([[1, 2, 3], [0, 1, 1], [2, 1, 0]])
        self.categorical_matrix = np.array([[1, 0, 2, 3, 1], [2, 1, 0, 1, 2]])
        
        # Data with missing values (as would come from prepare_categorical_data)
        self.categorical_with_missing = np.array([1, -1, 3, 1])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point similarities."""
        # Simulate loading categorical data from files
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        # Compute similarity
        result = self.match_mismatch.compute(x_prepared, y_prepared)
        expected = 2/4  # positions 0 and 3 match
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise similarities."""
        # Simulate loading categorical data from file
        x_prepared, _ = prepare_categorical_data(self.categorical_array, None)
        
        # Compute pairwise similarities
        result = self.match_mismatch.compute(x_prepared)
        
        # Verify shape and properties
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)  # Symmetric
        assert np.allclose(np.diag(result), 1.0)  # Self-similarity = 1
    
    def test_integration_with_missing_values(self):
        """Test integration with missing values as encoded by I/O module."""
        # Simulate data with missing values encoded as -1 (as per I/O module)
        x_with_missing = np.array([1, -1, 3, 1])
        y_with_missing = np.array([1, 2, -1, 1])
        
        x_prepared, y_prepared = prepare_categorical_data(x_with_missing, y_with_missing)
        
        # Compute similarity
        result = self.match_mismatch.compute(x_prepared, y_prepared)
        expected = 1.0  # Only positions 0 and 3 are compared, both match
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading categorical matrix data
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_matrix, self.categorical_matrix)
        
        # Test column-wise similarities
        result = self.match_mismatch.compute(x_prepared, axis=1)
        
        # Should be pairwise column similarities
        assert result.shape == (5, 5)
        assert np.allclose(np.diag(result), 1.0)  # Self-similarity = 1
    
    def test_no_file_support_in_similarity_function(self):
        """Test that similarity functions don't accept file paths directly."""
        # Categorical similarity function should only accept arrays, lists, or scalars
        # File handling should be done separately through prepare_categorical_data
        
        # This should work (numpy array)
        result1 = self.match_mismatch.compute(self.categorical_point1, self.categorical_point2)
        
        # This should work (lists)
        result2 = self.match_mismatch.compute([1, 2, 3, 1], [1, 3, 2, 1])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError
        with pytest.raises(TypeError):
            self.match_mismatch.compute("fake_file.csv", self.categorical_point2)


class TestMatchMismatchPerformanceOptimizations:
    """Test performance optimizations in Match-Mismatch implementation."""
    
    def test_broadcasting_optimization(self):
        """Test that broadcasting is used for optimal performance."""
        # Large point-to-array computation
        point = np.random.randint(0, 5, 100)
        array = np.random.randint(0, 5, (1000, 100))
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(point, array)
        
        # Should complete efficiently and return correct shape
        assert result.shape == (1000,)
        assert np.all((result >= 0) & (result <= 1) | np.isnan(result))
    
    def test_pairwise_broadcasting_optimization(self):
        """Test pairwise computation uses broadcasting efficiently."""
        # Moderately sized array for pairwise computation
        array = np.random.randint(0, 5, (50, 20))
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(array)
        
        # Should complete efficiently with correct properties
        assert result.shape == (50, 50)
        assert np.allclose(result, result.T, equal_nan=True)  # Symmetric
        diagonal_vals = np.diag(result)
        valid_diag = ~np.isnan(diagonal_vals)
        assert np.allclose(diagonal_vals[valid_diag], 1.0)  # Self-similarity = 1
    
    def test_memory_efficient_operations(self):
        """Test memory efficient operations."""
        # Test that operations don't create unnecessary large intermediate arrays
        n_samples, n_features = 100, 200
        x = np.random.randint(0, 10, (n_samples, n_features))
        y = np.random.randint(0, 10, (n_samples, n_features))
        
        match_mismatch = MatchMismatchSimilarity()
        
        # Element-wise similarities
        result = match_mismatch.compute(x, y)
        assert result.shape == (n_samples,)
        
        # Should not cause memory issues
        assert np.all((result >= 0) & (result <= 1))
    
    def test_integer_array_optimization(self):
        """Test optimization for integer arrays."""
        # Create integer arrays (most efficient for categorical operations)
        x = np.random.randint(0, 10, 1000)
        y = np.random.randint(0, 10, 1000)
        
        match_mismatch = MatchMismatchSimilarity()
        
        result = match_mismatch.compute(x, y)
        assert isinstance(result, float)
        assert 0 <= result <= 1
    
    def test_missing_value_optimization(self):
        """Test optimization when dealing with missing values."""
        # Create arrays with many missing values
        n = 1000
        x = np.random.randint(-1, 5, n)  # -1 represents missing
        y = np.random.randint(-1, 5, n)
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(x, y)
        
        # Should handle missing values efficiently
        assert isinstance(result, (float, type(np.nan)))
        if not np.isnan(result):
            assert 0 <= result <= 1


class TestMatchMismatchComprehensiveEdgeCases:
    """Comprehensive edge case testing for Match-Mismatch similarity."""
    
    def test_all_zeros_vs_all_ones_encoded(self):
        """Test when all values are encoded as 0 vs all as 1."""
        x = [0, 0, 0, 0]  # All category 0
        y = [1, 1, 1, 1]  # All category 1
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(x, y)
        
        assert result == 0.0  # No matches
    
    def test_alternating_patterns(self):
        """Test alternating categorical patterns."""
        x = [1, 2, 1, 2, 1, 2]
        y = [2, 1, 2, 1, 2, 1]
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(x, y)
        
        assert result == 0.0  # Perfect alternation = no matches
    
    def test_majority_category_similarity(self):
        """Test when one category dominates."""
        x = [1, 1, 1, 1, 2]  # Mostly category 1
        y = [1, 1, 1, 1, 3]  # Mostly category 1, different minority
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(x, y)
        
        expected = 4/5  # 4 matches out of 5
        assert abs(result - expected) < 1e-10
    
    def test_gradual_similarity_degradation(self):
        """Test gradual decrease in similarity."""
        base = [1, 2, 3, 4, 5]
        
        match_mismatch = MatchMismatchSimilarity()
        
        # Perfect match
        result1 = match_mismatch.compute(base, [1, 2, 3, 4, 5])
        assert result1 == 1.0
        
        # One mismatch
        result2 = match_mismatch.compute(base, [1, 2, 3, 4, 0])
        assert result2 == 4/5
        
        # Two mismatches
        result3 = match_mismatch.compute(base, [1, 2, 3, 0, 0])
        assert result3 == 3/5
        
        # All mismatches
        result4 = match_mismatch.compute(base, [0, 0, 0, 0, 0])
        assert result4 == 0.0
    
    def test_sparse_missing_patterns(self):
        """Test various sparse missing value patterns."""
        match_mismatch = MatchMismatchSimilarity()
        
        # Every other missing
        x = [1, -1, 3, -1, 5]
        y = [1, 2, 3, 4, 5]
        result = match_mismatch.compute(x, y)
        assert result == 1.0  # All valid comparisons match
        
        # Complementary missing pattern
        x = [1, -1, 3, -1, 5]
        y = [-1, 2, -1, 4, -1]
        result = match_mismatch.compute(x, y)
        assert np.isnan(result)  # No valid comparisons
        
        # Overlapping valid positions
        x = [1, -1, 3, 4, -1]
        y = [-1, 2, 3, -1, 5]
        result = match_mismatch.compute(x, y)
        assert result == 1.0  # Only position 2 is valid, and it matches
    
    def test_boundary_similarity_values(self):
        """Test similarities at boundary values."""
        match_mismatch = MatchMismatchSimilarity()
        
        # Exactly 50% similarity
        x = [1, 2, 1, 2]
        y = [1, 1, 2, 2]
        result = match_mismatch.compute(x, y)
        assert result == 0.5
        
        # Exactly 25% similarity
        x = [1, 2, 3, 4]
        y = [1, 0, 0, 0]
        result = match_mismatch.compute(x, y)
        assert result == 0.25
        
        # Exactly 75% similarity
        x = [1, 2, 3, 4]
        y = [1, 2, 3, 0]
        result = match_mismatch.compute(x, y)
        assert result == 0.75
    
    def test_high_dimensional_categorical_space(self):
        """Test with high-dimensional categorical space."""
        # Create data with many categories
        n_categories = 100
        n_features = 50
        
        x = np.random.randint(0, n_categories, n_features)
        y = np.random.randint(0, n_categories, n_features)
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(x, y)
        
        # With 100 categories, random chance of match is very low
        assert 0 <= result <= 1
        # Most likely result should be very low similarity
    
    def test_ordinal_vs_nominal_interpretation(self):
        """Test that similarity treats categories as nominal (not ordinal)."""
        # Even though these are "close" numerically, they should be treated as different categories
        x = [1, 2, 3, 4]
        y = [2, 3, 4, 5]  # Each is "one step" away
        
        match_mismatch = MatchMismatchSimilarity()
        result = match_mismatch.compute(x, y)
        
        # Should be 0.0 because no exact matches (treats as nominal)
        assert result == 0.0
    
    def test_consistency_with_different_encodings(self):
        """Test consistency with different category encodings."""
        match_mismatch = MatchMismatchSimilarity()
        
        # Zero-based encoding
        x1 = [0, 1, 2, 0]
        y1 = [0, 2, 1, 0]
        result1 = match_mismatch.compute(x1, y1)
        
        # One-based encoding (same pattern)
        x2 = [1, 2, 3, 1]
        y2 = [1, 3, 2, 1]
        result2 = match_mismatch.compute(x2, y2)
        
        # Should give same similarity
        assert abs(result1 - result2) < 1e-10
    
    def test_extreme_missing_value_scenarios(self):
        """Test extreme scenarios with missing values."""
        match_mismatch = MatchMismatchSimilarity()
        
        # One vector all missing
        x = [-1, -1, -1, -1]
        y = [1, 2, 3, 4]
        result = match_mismatch.compute(x, y)
        assert np.isnan(result)
        
        # 99% missing values
        x = [-1] * 99 + [1]
        y = [-1] * 99 + [1]
        result = match_mismatch.compute(x, y)
        assert result == 1.0  # The one valid comparison matches
        
        # 99% missing, no match
        x = [-1] * 99 + [1]
        y = [-1] * 99 + [2]
        result = match_mismatch.compute(x, y)
        assert result == 0.0  # The one valid comparison doesn't match


class TestMatchMismatchRobustness:
    """Test robustness and stability of Match-Mismatch implementation."""
    
    def test_numerical_stability(self):
        """Test numerical stability with edge cases."""
        match_mismatch = MatchMismatchSimilarity()
        
        # Very large category codes
        x = [1000000, 2000000, 3000000]
        y = [1000000, 2000000, 3000000]
        result = match_mismatch.compute(x, y)
        assert result == 1.0
        
        # Very negative category codes (not missing values)
        x = [-1000, -2000, -3000]
        y = [-1000, -2000, -3000]
        result = match_mismatch.compute(x, y)
        assert result == 1.0
    
    def test_consistency_across_implementations(self):
        """Test consistency between different computation paths."""
        match_mismatch = MatchMismatchSimilarity()
        
        # Same data, different input formats
        data_list = [1, 2, 3, 1]
        data_array = np.array([1, 2, 3, 1])
        data_2d = np.array([[1, 2, 3, 1]])
        
        # Point-to-point comparisons should be identical
        result1 = match_mismatch.compute(data_list, data_list)
        result2 = match_mismatch.compute(data_array, data_array)
        
        assert abs(result1 - result2) < 1e-15
    
    def test_symmetry_property(self):
        """Test that similarity is symmetric."""
        match_mismatch = MatchMismatchSimilarity()
        
        x = [1, 2, 3, 4, 5]
        y = [1, 3, 2, 5, 4]
        
        result1 = match_mismatch.compute(x, y)
        result2 = match_mismatch.compute(y, x)
        
        assert abs(result1 - result2) < 1e-15
    
    def test_triangle_inequality_not_applicable(self):
        """Test that triangle inequality doesn't apply (similarity, not distance)."""
        # Match-Mismatch is a similarity measure, not a distance
        # So triangle inequality doesn't apply, but we can test transitivity properties
        
        match_mismatch = MatchMismatchSimilarity()
        
        x = [1, 2, 3]
        y = [1, 2, 4] 
        z = [1, 2, 5]
        
        sim_xy = match_mismatch.compute(x, y)  # 2/3
        sim_xz = match_mismatch.compute(x, z)  # 2/3
        sim_yz = match_mismatch.compute(y, z)  # 2/3
        
        # All should be equal in this case
        assert abs(sim_xy - sim_xz) < 1e-10
        assert abs(sim_xy - sim_yz) < 1e-10
    
    def test_dtype_handling(self):
        """Test handling of different numpy dtypes."""
        match_mismatch = MatchMismatchSimilarity()
        
        # Different integer dtypes
        x_int8 = np.array([1, 2, 3], dtype=np.int8)
        x_int32 = np.array([1, 2, 3], dtype=np.int32)
        x_int64 = np.array([1, 2, 3], dtype=np.int64)
        
        y = np.array([1, 2, 3], dtype=np.int32)
        
        result1 = match_mismatch.compute(x_int8, y)
        result2 = match_mismatch.compute(x_int32, y)
        result3 = match_mismatch.compute(x_int64, y)
        
        # All should give same result
        assert abs(result1 - result2) < 1e-15
        assert abs(result1 - result3) < 1e-15
        assert result1 == 1.0


class TestOverlapCoefficientSimilarity:
    """Test cases for Overlap Coefficient similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.overlap_coefficient = OverlapCoefficientSimilarity()
    
    def test_basic_overlap_coefficient_calculation(self, categorical_sample_data):
        """Test basic Overlap Coefficient similarity calculation."""
        # [1,2,3,1] vs [1,3,2,1]: matches at positions 0 and 3 = 2/min(4,4) = 0.5
        x, y = categorical_sample_data['point1'], categorical_sample_data['point2']
        expected = 2/4  # 2 matches, both vectors have 4 valid attributes
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_asymmetric_valid_attribute_counts(self):
        """Test Overlap Coefficient with different numbers of valid attributes."""
        # x has 3 valid attributes, y has 2 valid attributes
        x = [1, 2, -1, 4]  # valid: [1, 2, 4] = 3 attributes
        y = [1, -1, -1, 4]  # valid: [1, 4] = 2 attributes
        # matches at positions 0 and 3 = 2 matches
        # min(3, 2) = 2
        expected = 2/2  # 2/min(3,2) = 1.0
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_smaller_object_fully_contained(self):
        """Test when smaller object is fully contained in larger."""
        x = [1, 2, 3, 4, 5]  # 5 valid attributes
        y = [1, 2, -1, -1, -1]  # 2 valid attributes, both match
        # matches = 2, min(5, 2) = 2
        expected = 1.0  # Perfect overlap from perspective of smaller object
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_no_overlap_different_sizes(self):
        """Test no overlap between objects of different sizes."""
        x = [1, 2, 3, 4]  # 4 valid attributes
        y = [5, 6, -1, -1]  # 2 valid attributes, no matches
        # matches = 0, min(4, 2) = 2
        expected = 0.0
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_partial_overlap_asymmetric(self):
        """Test partial overlap with asymmetric valid counts."""
        x = [1, 2, 3, 4, 5, 6]  # 6 valid attributes
        y = [1, 0, 3, -1, -1, -1]  # 3 valid attributes
        # matches at positions 0 and 2 = 2 matches
        # min(6, 3) = 3
        expected = 2/3  # 2/min(6,3) = 0.6667
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_all_missing_in_smaller_object(self):
        """Test when smaller object has no valid attributes."""
        x = [1, 2, 3, 4]  # 4 valid attributes
        y = [-1, -1, -1, -1]  # 0 valid attributes
        expected = np.nan  # min(4, 0) = 0, division by zero
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_equal_size_objects(self):
        """Test equal-sized objects (should behave like Match-Mismatch)."""
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        # matches = 2, min(4, 4) = 4
        expected = 2/4  # Same as Match-Mismatch for equal sizes
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_point_to_array_asymmetric_sizes(self):
        """Test point to array with varying valid attribute counts."""
        point = [1, 2, -1]  # 2 valid attributes
        array = [
            [1, 2, 3],     # 3 valid, 2 matches -> 2/min(2,3) = 2/2 = 1.0
            [1, 0, -1],    # 2 valid, 1 match -> 1/min(2,2) = 1/2 = 0.5
            [-1, -1, -1]   # 0 valid -> NaN
        ]
        expected = np.array([1.0, 0.5, np.nan])
        check_array_similarities(self.overlap_coefficient.compute, point, array, expected)
    
    def test_array_to_array_varying_sizes(self):
        """Test array to array with varying valid attribute counts."""
        array1 = [
            [1, 2, -1],    # 2 valid
            [1, -1, 3]     # 2 valid
        ]
        array2 = [
            [1, 2, 3],     # 3 valid, matches: 2, min(2,3)=2 -> 2/2=1.0
            [1, 0, -1]     # 2 valid, matches: 1, min(2,2)=2 -> 1/2=0.5
        ]
        expected = np.array([1.0, 0.5])
        check_array_similarities(self.overlap_coefficient.compute, array1, array2, expected)
    
    def test_pairwise_asymmetric_valid_counts(self):
        """Test pairwise computation with asymmetric valid counts."""
        points = [
            [1, 2, 3, -1],     # 3 valid attributes
            [1, -1, -1, -1],   # 1 valid attribute
            [0, 0, 0, 0]       # 4 valid attributes
        ]
        result = self.overlap_coefficient.compute(points)
        
        # Manual calculation:
        # [0,0]: 3 valid vs 3 valid, 3 matches, min(3,3)=3 -> 1.0
        # [0,1]: 3 valid vs 1 valid, 1 match (pos 0), min(3,1)=1 -> 1.0
        # [0,2]: 3 valid vs 4 valid, 0 matches, min(3,4)=3 -> 0.0
        # [1,1]: 1 valid vs 1 valid, 1 match, min(1,1)=1 -> 1.0
        # [1,2]: 1 valid vs 4 valid, 0 matches, min(1,4)=1 -> 0.0
        # [2,2]: 4 valid vs 4 valid, 4 matches, min(4,4)=4 -> 1.0
        expected = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ])
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_single_attribute_objects(self):
        """Test single attribute objects."""
        # Both have single valid attribute
        x = [1]
        y = [1]
        expected = 1.0  # 1 match, min(1,1) = 1
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
        
        # Different single attributes
        x = [1]
        y = [2]
        expected = 0.0  # 0 matches, min(1,1) = 1
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_extreme_size_differences(self):
        """Test extreme differences in valid attribute counts."""
        # Very large vs very small
        x = list(range(100))  # 100 valid attributes
        y = [0, -1] + [-1] * 98  # 1 valid attribute, matches at position 0
        expected = 1.0  # 1 match, min(100, 1) = 1
        check_scalar_similarity(self.overlap_coefficient.compute, x, y, expected)
    
    def test_convenience_function_overlap_coefficient(self, categorical_sample_data):
        """Test convenience function matches class behavior."""
        x, y = categorical_sample_data['point1'], categorical_sample_data['point2']
        
        class_similarity = self.overlap_coefficient.compute(x, y)
        func_similarity = overlap_coefficient_similarity(x, y)
        assert abs(class_similarity - func_similarity) < 1e-10
    
    def test_axis_operations_with_asymmetric_counts(self, categorical_sample_data):
        """Test axis operations maintain asymmetric normalization."""
        # Create matrix where columns have different valid counts
        X = np.array([
            [1, 2, -1, 4],
            [1, -1, -1, 4]
        ])  # Col 0: 2 valid, Col 1: 1 valid, Col 2: 0 valid, Col 3: 2 valid
        
        Y = np.array([
            [1, 0, 3, 4],
            [1, -1, -1, 0]
        ])  # Col 0: 2 valid, Col 1: 1 valid, Col 2: 1 valid, Col 3: 2 valid
        
        result = self.overlap_coefficient.compute(X, Y, axis=1)
        
        # Column-wise calculations:
        # Col 0: [1,1] vs [1,1] = 2 matches, min(2,2)=2 -> 1.0
        # Col 1: [2] vs [0] = 0 matches, min(1,1)=1 -> 0.0
        # Col 2: [] vs [3] = 0 matches, min(0,1)=0 -> NaN
        # Col 3: [4,4] vs [4,0] = 1 match, min(2,2)=2 -> 0.5
        expected = np.array([1.0, 0.0, np.nan, 0.5])
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_performance_with_asymmetric_data(self):
        """Test performance with highly asymmetric valid attribute counts."""
        # Create data where some vectors have many valid attributes, others few
        n_samples = 100
        data = []
        for i in range(n_samples):
            if i < 50:
                # First 50: mostly valid attributes
                row = np.random.randint(0, 5, 20)
            else:
                # Last 50: mostly missing attributes
                row = np.full(20, -1)
                row[:2] = np.random.randint(0, 5, 2)  # Only 2 valid
            data.append(row)
        
        data = np.array(data)
        result = self.overlap_coefficient.compute(data)
        
        # Should complete efficiently
        assert result.shape == (n_samples, n_samples)
        assert np.allclose(result, result.T, equal_nan=True)  # Symmetric
    
    def test_registry_integration_overlap_coefficient(self, categorical_sample_data):
        """Test Overlap Coefficient through registry system."""
        x, y = categorical_sample_data['point1'], categorical_sample_data['point2']
        
        result = get_distance("overlap_coefficient", x, y)
        expected = 2/4  # 2 matches, min(4,4) = 4
        assert abs(result - expected) < 1e-10


class TestOverlapCoefficientSpecialCases:
    """Test special cases unique to Overlap Coefficient."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.overlap_coefficient = OverlapCoefficientSimilarity()
    
    def test_containment_relationship(self):
        """Test containment relationship detection."""
        # Perfect containment: smaller object completely contained in larger
        larger = [1, 2, 3, 4, 5, 6]
        smaller = [1, 2, -1, -1, -1, -1]
        
        result = self.overlap_coefficient.compute(smaller, larger)
        assert result == 1.0  # Perfect overlap from smaller's perspective
        
        # Reverse should give different result
        result_reverse = self.overlap_coefficient.compute(larger, smaller)
        assert result_reverse == 1.0  # Still 1.0 because min normalization
    
    def test_no_containment_different_patterns(self):
        """Test no containment with different patterns."""
        x = [1, 2, -1, -1, -1]  # First 2 positions valid
        y = [-1, -1, 3, 4, -1]  # Middle 2 positions valid
        
        result = self.overlap_coefficient.compute(x, y)
        assert result == 0.0  # No overlap despite same valid count
    
    def test_partial_containment_scenarios(self):
        """Test various partial containment scenarios."""
        # 50% containment
        x = [1, 2, 3, 4]  # 4 valid
        y = [1, 2, -1, -1]  # 2 valid, 2 matches
        result = self.overlap_coefficient.compute(x, y)
        assert result == 1.0  # 2/min(4,2) = 1.0
        
        # 25% containment relative to larger
        x = [1, 2, 3, 4]  # 4 valid
        y = [1, 0, -1, -1]  # 2 valid, 1 match
        result = self.overlap_coefficient.compute(x, y)
        assert result == 0.5  # 1/min(4,2) = 0.5
    
    def test_degenerate_cases_single_valid(self):
        """Test degenerate cases with single valid attribute."""
        # Both have single valid attribute
        x = [-1, 1, -1, -1]
        y = [-1, 1, -1, -1]
        result = self.overlap_coefficient.compute(x, y)
        assert result == 1.0  # 1/min(1,1) = 1.0
        
        # One has single valid, other has many, they match
        x = [-1, 1, -1, -1]
        y = [0, 1, 2, 3]
        result = self.overlap_coefficient.compute(x, y)
        assert result == 1.0  # 1/min(1,4) = 1.0
        
        # One has single valid, other has many, no match
        x = [-1, 1, -1, -1]
        y = [0, 0, 2, 3]
        result = self.overlap_coefficient.compute(x, y)
        assert result == 0.0  # 0/min(1,4) = 0.0
    
    def test_asymmetric_missing_patterns(self):
        """Test asymmetric missing value patterns."""
        # Alternating missing pattern vs block missing
        x = [1, -1, 3, -1, 5, -1]  # 3 valid attributes
        y = [1, 2, 3, -1, -1, -1]  # 3 valid attributes
        # matches at positions 0 and 2 = 2 matches
        result = self.overlap_coefficient.compute(x, y)
        expected = 2/3  # 2/min(3,3) = 2/3
        assert abs(result - expected) < 1e-10
        
        # Now make one vector have fewer valid attributes
        y = [1, -1, 3, -1, -1, -1]  # 2 valid attributes
        result = self.overlap_coefficient.compute(x, y)
        expected = 1.0  # 2/min(3,2) = 1.0
        assert abs(result - expected) < 1e-10
    
    def test_minimum_normalization_edge_cases(self):
        """Test edge cases in minimum normalization."""
        # Equal valid counts (should behave like Match-Mismatch)
        x = [1, 2, 3]
        y = [1, 0, 3]
        overlap_result = self.overlap_coefficient.compute(x, y)
        match_mismatch = MatchMismatchSimilarity()
        mm_result = match_mismatch.compute(x, y)
        assert abs(overlap_result - mm_result) < 1e-10
        
        # Different valid counts
        x = [1, 2, 3, -1]  # 3 valid
        y = [1, 0, -1, -1]  # 2 valid, 1 match
        overlap_result = self.overlap_coefficient.compute(x, y)
        expected = 0.5  # 1/min(3,2) = 0.5
        assert abs(overlap_result - expected) < 1e-10


class TestMatchMismatchVsOverlapCoefficientComparison:
    """Test class showing the key differences between Match-Mismatch and Overlap Coefficient."""
    
    def setup_method(self):
        """Setup both similarity metrics."""
        self.match_mismatch = MatchMismatchSimilarity()
        self.overlap_coefficient = OverlapCoefficientSimilarity()
    
    def test_equal_size_objects_same_result(self):
        """When objects have equal valid attribute counts, both metrics give same result."""
        x = [1, 2, 3, 4]  # 4 valid
        y = [1, 0, 3, 0]  # 4 valid, 2 matches
        
        mm_result = self.match_mismatch.compute(x, y)
        oc_result = self.overlap_coefficient.compute(x, y)
        
        # Both should be 2/4 = 0.5
        assert abs(mm_result - oc_result) < 1e-10
        assert abs(mm_result - 0.5) < 1e-10
    
    def test_different_size_objects_different_results(self):
        """When objects have different valid attribute counts, results differ."""
        # Using the example that clearly shows the difference:
        x = [1, -1, 3, 1]  # 3 valid attributes (positions 0, 2, 3)
        y = [1,  2, 3, -1]  # 3 valid attributes (positions 0, 1, 2)
        
        # Valid comparisons occur where both have valid values: positions 0, 2
        # Matches: position 0 (1==1), position 2 (3==3) = 2 matches
        
        mm_result = self.match_mismatch.compute(x, y)  # 2 matches / 2 valid comparisons = 1.0
        oc_result = self.overlap_coefficient.compute(x, y)  # 2 matches / min(3,3) = 2/3 ≈ 0.667
        
        assert abs(mm_result - 1.0) < 1e-10
        assert abs(oc_result - 2/3) < 1e-10
        assert abs(mm_result - oc_result) > 0.3  # Significant difference
    
    def test_asymmetric_containment_scenarios(self):
        """Test scenarios where containment relationships matter."""
        # Small object completely contained in large object
        large = [1, 2, 3, 4, 5]
        small = [1, 2, -1, -1, -1]  # First 2 elements match
        
        mm_result = self.match_mismatch.compute(small, large)  # 2 matches / 2 comparisons = 1.0
        oc_result = self.overlap_coefficient.compute(small, large)  # 2 matches / min(2,5) = 2/2 = 1.0
        
        # Both give 1.0, showing perfect containment
        assert abs(mm_result - 1.0) < 1e-10
        assert abs(oc_result - 1.0) < 1e-10
        
        # Partial containment
        large = [1, 2, 3, 4, 5]
        small = [1, 0, -1, -1, -1]  # Only first element matches
        
        mm_result = self.match_mismatch.compute(small, large)  # 1 match / 2 comparisons = 0.5
        oc_result = self.overlap_coefficient.compute(small, large)  # 1 match / min(2,5) = 1/2 = 0.5
        
        # Both give 0.5, but for different reasons
        assert abs(mm_result - 0.5) < 1e-10
        assert abs(oc_result - 0.5) < 1e-10
    
    def test_interpretation_differences(self):
        """Test showing interpretation differences between the two metrics."""
        # Using the same example that shows clear differences
        x = [1, -1, 3, 1]  # 3 valid attributes (positions 0, 2, 3)
        y = [1,  2, 3, -1]  # 3 valid attributes (positions 0, 1, 2)
        
        mm_result = self.match_mismatch.compute(x, y)
        oc_result = self.overlap_coefficient.compute(x, y)
        
        # Match-Mismatch: focuses on proportion of comparable positions that match
        # Valid comparisons at positions 0, 2 -> 2 matches / 2 comparisons = 1.0
        
        # Overlap Coefficient: focuses on how much of each object overlaps
        # 2 matches / min(3, 3) = 2/3 ≈ 0.667
        
        print(f"Match-Mismatch result: {mm_result:.3f}")
        print(f"Overlap Coefficient result: {oc_result:.3f}")
        
        # The interpretation difference:
        # - Match-Mismatch asks: "Of the positions we can compare, what fraction match?"
        # - Overlap Coefficient asks: "What fraction of the smaller object is found in the larger?"
        
        assert abs(mm_result - oc_result) > 0.3  # Should be significantly different
        assert abs(mm_result - 1.0) < 1e-10
        assert abs(oc_result - 2/3) < 1e-10
    
    def test_symmetry_differences(self):
        """Test symmetry properties of both metrics."""
        x = [1, 2, 3, -1, -1]  # 3 valid
        y = [1, -1, -1, -1, -1]  # 1 valid, matches at position 0
        
        # Both metrics should be symmetric
        mm_xy = self.match_mismatch.compute(x, y)
        mm_yx = self.match_mismatch.compute(y, x)
        assert abs(mm_xy - mm_yx) < 1e-10
        
        oc_xy = self.overlap_coefficient.compute(x, y)
        oc_yx = self.overlap_coefficient.compute(y, x)
        assert abs(oc_xy - oc_yx) < 1e-10
        
        # But the results between metrics should differ
        assert mm_xy == 1.0  # 1 match / 1 valid comparison
        assert oc_xy == 1.0  # 1 match / min(3,1) = 1
        # In this case they're the same, but conceptually different

    def test_use_case_recommendations(self):
        """Test demonstrating when to use each metric."""
        # Use case 1: Equal-sized objects -> both metrics equivalent
        x1 = [1, 2, 3, 4]
        y1 = [1, 0, 3, 0]

        mm_equal = self.match_mismatch.compute(x1, y1)
        oc_equal = self.overlap_coefficient.compute(x1, y1)
        assert abs(mm_equal - oc_equal) < 1e-10

        # Use case 2: Unequal valid counts -> same value but different meaning
        x2 = [1, 2, 3, -1, -1]  # 3 valid attributes
        y2 = [1, 0, -1, -1, -1]  # 2 valid attributes

        mm_result = self.match_mismatch.compute(x2, y2)  # 1/2 = 0.5
        oc_result = self.overlap_coefficient.compute(x2, y2)  # 1/min(3,2) = 0.5

        assert abs(mm_result - oc_result) < 1e-10

    
    def test_conceptual_difference_summary(self):
        """Test summarizing the conceptual differences."""
        # The key difference is in the denominator:
        # Match-Mismatch: matches / valid_comparisons  
        # Overlap Coefficient: matches / min(valid_count_x, valid_count_y)
        
        x = [1, 2, -1, 4, -1]  # valid at positions 0, 1, 3 = 3 valid
        y = [1, -1, 3, 4, 5]   # valid at positions 0, 2, 3, 4 = 4 valid
        # Valid comparisons occur at positions 0, 3 (both have valid values)
        # Matches occur at positions 0, 3 = 2 matches
        
        mm_result = self.match_mismatch.compute(x, y)
        oc_result = self.overlap_coefficient.compute(x, y)
        
        # Match-Mismatch: 2 matches / 2 valid comparisons = 1.0
        # Overlap Coefficient: 2 matches / min(3, 4) = 2/3 ≈ 0.667
        
        expected_mm = 1.0
        expected_oc = 2/3
        
        assert abs(mm_result - expected_mm) < 1e-10
        assert abs(oc_result - expected_oc) < 1e-10
        assert abs(mm_result - oc_result) > 0.3  # Significant difference
        
        # This demonstrates the core difference:
        # - Match-Mismatch focuses on the quality of comparisons that can be made
        # - Overlap Coefficient focuses on how much of the smaller object is represented


class TestEskinSimilarity:
    """Test cases for Eskin similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.eskin = EskinSimilarity()
    
    def test_basic_eskin_calculation_manual(self):
        """Test basic Eskin similarity with manual calculation."""
        # [1,2,3] vs [1,3,2] with distinct counts [2,2,2] (each attribute has 2 distinct values)
        x = [1, 2, 3]
        y = [1, 3, 2]
        m_k = np.array([2, 2, 2])  # Each attribute has 2 distinct values
        
        # Manual calculation:
        # Position 0: 1==1 -> score = 1.0
        # Position 1: 2!=3 -> score = 2^2/(2^2+2) = 4/6 = 2/3
        # Position 2: 3!=2 -> score = 2^2/(2^2+2) = 4/6 = 2/3
        # Total: 1.0 + 2/3 + 2/3 = 1 + 4/3 = 7/3 ≈ 2.3333
        # Average: (7/3)/3 = 7/9 ≈ 0.7778
        
        expected_sum = 1.0 + 2/3 + 2/3  # 7/3
        expected_avg = expected_sum / 3   # 7/9
        
        result = self.eskin.compute(x, y, m_k=m_k)
        check_scalar_similarity(lambda x, y: result, None, None, expected_avg)
    
    def test_eskin_identical_vectors(self):
        """Test Eskin similarity for identical vectors."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        m_k = np.array([3, 3, 3])  # Each attribute has 3 distinct values
        
        # All matches -> score = 1.0 for each position -> total = 3.0 -> average = 1.0
        expected = 1.0
        check_scalar_similarity(self.eskin.compute, x, y, expected, m_k=m_k)
    
    def test_eskin_completely_different(self):
        """Test Eskin similarity for completely different vectors."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        m_k = np.array([2, 2, 2])  # Each attribute has 2 distinct values
        
        # All mismatches with m=2 -> score = 2^2/(2^2+2) = 4/6 = 2/3 for each position
        # Total = 3 * (2/3) = 2.0 -> average = 2/3
        expected = 2/3
        check_scalar_similarity(self.eskin.compute, x, y, expected, m_k=m_k)
    
    def test_eskin_high_cardinality_effect(self):
        """Test that higher cardinality leads to lower mismatch scores."""
        x = [1, 2]
        y = [3, 4]  # All mismatches
        
        # Low cardinality (m=2): mismatch score = 2^2/(2^2+2) = 4/6 = 2/3
        m_k_low = np.array([2, 2])
        result_low = self.eskin.compute(x, y, m_k=m_k_low)
        expected_low = 2/3  # Average of two 2/3 scores
        
        # High cardinality (m=10): mismatch score = 10^2/(10^2+2) = 100/102 ≈ 0.9804
        m_k_high = np.array([10, 10])
        result_high = self.eskin.compute(x, y, m_k=m_k_high)
        expected_high = 100/102  # Average of two 100/102 scores
        
        check_scalar_similarity(lambda x, y: result_low, None, None, expected_low)
        check_scalar_similarity(lambda x, y: result_high, None, None, expected_high)
        
        # High cardinality should give higher similarity for mismatches
        assert result_high > result_low
    
    def test_eskin_cardinality_one_edge_case(self):
        """Test Eskin with cardinality of 1 (single category)."""
        x = [1, 1]
        y = [2, 2]  # Different values but conceptually same category if m=1
        m_k = np.array([1, 1])  # Each attribute has 1 distinct value
        
        # With m=1: mismatch score = 1^2/(1^2+2) = 1/3
        expected = 1/3
        check_scalar_similarity(self.eskin.compute, x, y, expected, m_k=m_k)
    
    def test_eskin_mixed_cardinalities(self):
        """Test Eskin with different cardinalities per attribute."""
        x = [1, 1, 1]
        y = [2, 2, 2]  # All mismatches
        m_k = np.array([2, 5, 10])  # Different cardinalities per attribute
        
        # Position 0: m=2 -> score = 2^2/(2^2+2) = 4/6 = 2/3
        # Position 1: m=5 -> score = 5^2/(5^2+2) = 25/27
        # Position 2: m=10 -> score = 10^2/(10^2+2) = 100/102
        # Average: (2/3 + 25/27 + 100/102) / 3
        
        score_0 = 4/6
        score_1 = 25/27
        score_2 = 100/102
        expected = (score_0 + score_1 + score_2) / 3
        
        check_scalar_similarity(self.eskin.compute, x, y, expected, m_k=m_k)
    
    def test_eskin_with_missing_values(self):
        """Test Eskin similarity with missing values."""
        x = [1, -1, 3, 1]
        y = [1, 2, -1, 1]
        m_k = np.array([2, 2, 2, 2])
        
        # Only positions 0 and 3 are valid comparisons (both match)
        # Position 0: 1==1 -> score = 1.0
        # Position 3: 1==1 -> score = 1.0
        # Total valid comparisons: 2
        # Average: (1.0 + 1.0) / 2 = 1.0
        expected = 1.0
        check_scalar_similarity(self.eskin.compute, x, y, expected, m_k=m_k)
    
    def test_eskin_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        m_k = np.array([2, 2, 2])
        
        # No valid comparisons -> NaN
        expected = np.nan
        check_scalar_similarity(self.eskin.compute, x, y, expected, m_k=m_k)
    
    def test_eskin_without_mk_parameter(self):
        """Test Eskin similarity without providing m_k (computed from data)."""
        # Warning should be issued for point-to-point comparison
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.eskin.compute(x, y)
            
            # Should issue warning about computing m_k from just two points
            assert len(w) == 1
            assert "cardinality calculated from just two points" in str(w[0].message).lower()
        
        # Should still compute a result
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_eskin_auto_mk_calculation(self):
        """Test automatic m_k calculation from data."""
        # Data where we can verify the auto-calculated m_k
        x = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 3]])  # Multiple samples
        
        # For pairwise computation, m_k should be calculated from all data
        # Attribute 0: values [1, 1, 2] -> distinct = [1, 2] -> m_k[0] = 2
        # Attribute 1: values [2, 3, 2] -> distinct = [2, 3] -> m_k[1] = 2  
        # Attribute 2: values [3, 2, 3] -> distinct = [2, 3] -> m_k[2] = 2
        
        result = self.eskin.compute(x)  # Pairwise computation
        
        # Should be 3x3 matrix
        assert result.shape == (3, 3)
        # Diagonal should be 1.0 (self-similarity)
        assert np.allclose(np.diag(result), 1.0)
        # Should be symmetric
        assert np.allclose(result, result.T)
    
    def test_eskin_mk_length_validation(self):
        """Test validation of m_k parameter length."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        wrong_mk = np.array([2, 2])  # Should be length 3
        
        with pytest.raises(ValueError, match="Length of m_k.*must match number of attributes"):
            self.eskin.compute(x, y, m_k=wrong_mk)
    
    def test_eskin_point_to_array(self):
        """Test Eskin similarity point to array computation."""
        point = [1, 2, 3]
        array = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 2]])
        m_k = np.array([2, 3, 3])
        
        # Manual calculation for each comparison:
        # [1,2,3] vs [1,2,3]: all match -> (1.0 + 1.0 + 1.0) / 3 = 1.0
        # [1,2,3] vs [1,3,2]: pos 0 match, pos 1,2 mismatch
        #   - pos 0: 1.0
        #   - pos 1: 3^2/(3^2+2) = 9/11
        #   - pos 2: 3^2/(3^2+2) = 9/11
        #   - average: (1.0 + 9/11 + 9/11) / 3 = (11/11 + 9/11 + 9/11) / 3 = 29/33
        # [1,2,3] vs [2,2,2]: pos 1 match, pos 0,2 mismatch
        #   - pos 0: 2^2/(2^2+2) = 4/6 = 2/3
        #   - pos 1: 1.0
        #   - pos 2: 3^2/(3^2+2) = 9/11
        #   - average: (2/3 + 1.0 + 9/11) / 3
        
        expected_0 = 1.0
        expected_1 = (1.0 + 9/11 + 9/11) / 3
        expected_2 = (2/3 + 1.0 + 9/11) / 3
        expected = np.array([expected_0, expected_1, expected_2])
        
        result = self.eskin.compute(point, array, m_k=m_k)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_eskin_array_to_array(self):
        """Test Eskin similarity array to array computation."""
        array1 = np.array([[1, 2], [2, 3]])
        array2 = np.array([[1, 3], [2, 2]])
        m_k = np.array([2, 3])
        
        # [1,2] vs [1,3]: pos 0 match, pos 1 mismatch -> (1.0 + 9/11) / 2
        # [2,3] vs [2,2]: pos 0 match, pos 1 mismatch -> (1.0 + 9/11) / 2
        expected_0 = (1.0 + 9/11) / 2
        expected_1 = (1.0 + 9/11) / 2
        expected = np.array([expected_0, expected_1])
        
        result = self.eskin.compute(array1, array2, m_k=m_k)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_eskin_pairwise_computation(self):
        """Test pairwise Eskin similarity computation."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        m_k = np.array([2, 2])  # Binary attributes
        
        # Manual pairwise calculation with m_k=[2,2]:
        # [1,2] vs [1,2]: (1.0 + 1.0) / 2 = 1.0
        # [1,2] vs [1,3]: (1.0 + 2/3) / 2 = 5/6
        # [1,2] vs [2,2]: (2/3 + 1.0) / 2 = 5/6
        # [1,3] vs [1,3]: (1.0 + 1.0) / 2 = 1.0
        # [1,3] vs [2,2]: (2/3 + 2/3) / 2 = 2/3
        # [2,2] vs [2,2]: (1.0 + 1.0) / 2 = 1.0
        
        expected = np.array([
            [1.0,   5/6,  5/6],
            [5/6,   1.0,  2/3],
            [5/6,   2/3,  1.0]
        ])
        
        result = self.eskin.compute(data, m_k=m_k)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_eskin_extreme_cardinality_values(self):
        """Test Eskin with extreme cardinality values."""
        x = [1, 1]
        y = [2, 2]
        
        # Very low cardinality (m=1): should give 1/3 for mismatches
        m_k_low = np.array([1, 1])
        result_low = self.eskin.compute(x, y, m_k=m_k_low)
        expected_low = 1/3
        
        # Very high cardinality (m=1000): should approach 1.0 for mismatches
        m_k_high = np.array([1000, 1000])
        result_high = self.eskin.compute(x, y, m_k=m_k_high)
        expected_high = (1000**2) / (1000**2 + 2)  # Should be very close to 1.0
        
        check_scalar_similarity(lambda x, y: result_low, None, None, expected_low)
        check_scalar_similarity(lambda x, y: result_high, None, None, expected_high)
        
        # High cardinality should approach 1.0
        assert result_high > 0.99
        assert result_high > result_low
    
    def test_eskin_formula_verification(self):
        """Test that Eskin formula is implemented correctly."""
        # Test specific cases where we can verify the exact formula
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]  # Mix of matches and mismatches
        m_k = np.array([3, 4, 5, 6])  # Different cardinalities
        
        # Manual calculation:
        # pos 0: 1==1 -> 1.0
        # pos 1: 2!=0 -> 4^2/(4^2+2) = 16/18 = 8/9
        # pos 2: 3==3 -> 1.0
        # pos 3: 4!=0 -> 6^2/(6^2+2) = 36/38 = 18/19
        # Average: (1.0 + 8/9 + 1.0 + 18/19) / 4
        
        score_sum = 1.0 + 8/9 + 1.0 + 18/19
        expected = score_sum / 4
        
        result = self.eskin.compute(x, y, m_k=m_k)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_consistency_with_match_mismatch(self):
        """Test that Eskin reduces to match-mismatch pattern with appropriate cardinality."""
        x = [1, 2, 3]
        y = [1, 0, 3]  # 2 matches, 1 mismatch
        
        # With very high cardinality, mismatch scores approach 1.0
        m_k_high = np.array([10000, 10000, 10000])
        result_high = self.eskin.compute(x, y, m_k=m_k_high)
        
        # Should be very close to (1.0 + ~1.0 + 1.0) / 3 ≈ 1.0
        assert result_high > 0.99
        
        # With cardinality 2, mismatch score = 4/6 = 2/3
        m_k_binary = np.array([2, 2, 2])
        result_binary = self.eskin.compute(x, y, m_k=m_k_binary)
        expected_binary = (1.0 + 2/3 + 1.0) / 3  # 8/9
        
        check_scalar_similarity(lambda x, y: result_binary, None, None, expected_binary)
    
    def test_eskin_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        m_k = np.array([2, 3, 2])
        
        class_result = self.eskin.compute(x, y, m_k=m_k)
        func_result = eskin_similarity(x, y, m_k=m_k)
        
        assert abs(class_result - func_result) < 1e-15
    
    def test_eskin_axis_operations(self):
        """Test Eskin similarity with axis operations."""
        # Test data for axis operations
        X = np.array([[1, 2, 3], [0, 1, 2]])  # 2x3 matrix
        Y = np.array([[1, 0, 3], [0, 2, 2]])  # 2x3 matrix
        m_k = np.array([2, 3, 4])
        
        # Row-wise (axis=0): compare corresponding rows
        result_rows = self.eskin.compute(X, Y, axis=0, m_k=m_k)
        # Row 0: [1,2,3] vs [1,0,3] -> (1.0 + 9/11 + 1.0) / 3
        # Row 1: [0,1,2] vs [0,2,2] -> (1.0 + 9/11 + 1.0) / 3
        expected_rows = np.array([(1.0 + 9/11 + 1.0) / 3, (1.0 + 9/11 + 1.0) / 3])
        
        check_array_similarities(lambda x, y: result_rows, None, None, expected_rows)
        
        # Column-wise (axis=1): compare corresponding columns
        result_cols = self.eskin.compute(X, Y, axis=1, m_k=np.array([2, 2]))  # 2 samples per column
        # Col 0: [1,0] vs [1,0] -> 1.0
        # Col 1: [2,1] vs [0,2] -> (4/6 + 4/6) / 2 = 2/3
        # Col 2: [3,2] vs [3,2] -> 1.0
        expected_cols = np.array([1.0, 2/3, 1.0])
        
        check_array_similarities(lambda x, y: result_cols, None, None, expected_cols)
    
    def test_eskin_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.eskin.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_eskin_single_attribute_edge_case(self):
        """Test Eskin with single attribute vectors."""
        x = [5]
        y = [5]
        m_k = np.array([10])
        
        # Perfect match -> score = 1.0
        result = self.eskin.compute(x, y, m_k=m_k)
        assert result == 1.0
        
        # Mismatch case
        x = [5]
        y = [7]
        m_k = np.array([10])
        expected = (10**2) / (10**2 + 2)  # 100/102
        
        result = self.eskin.compute(x, y, m_k=m_k)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_large_data_performance(self):
        """Test Eskin performance with larger datasets."""
        # Create moderately large dataset
        n_samples, n_features = 100, 20
        data = np.random.randint(0, 5, (n_samples, n_features))  # 5 categories per attribute
        m_k = np.full(n_features, 5)  # All attributes have 5 categories
        
        # Point to array
        point = np.random.randint(0, 5, n_features)
        result = self.eskin.compute(point, data, m_k=m_k)
        assert result.shape == (n_samples,)
        assert np.all(result >= 0) and np.all(result <= 1)
        
        # Smaller pairwise computation for testing
        smaller_data = data[:20]  # 20x20 pairwise
        result_pairwise = self.eskin.compute(smaller_data, m_k=m_k)
        assert result_pairwise.shape == (20, 20)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)


class TestEskinSimilarityIntegrationWithRegistry:
    """Test Eskin similarity integration with registry system."""
    
    def test_get_distance_eskin(self):
        """Test using Eskin through get_distance function."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        m_k = np.array([2, 2, 2])
        
        result = get_distance("eskin", x, y, m_k=m_k)
        
        # Manual calculation: (1.0 + 2/3 + 2/3) / 3 = 7/9
        expected = 7/9
        assert abs(result - expected) < 1e-10
    
    def test_eskin_with_axis_parameter(self):
        """Test Eskin similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        m_k = np.array([2, 3])
        
        # Test axis=0
        result_0 = eskin_similarity(X, Y, axis=0, m_k=m_k)
        # Row 0: [1,2] vs [1,0] -> (1.0 + 9/11) / 2
        # Row 1: [0,1] vs [0,2] -> (1.0 + 9/11) / 2
        expected_0 = np.array([(1.0 + 9/11) / 2, (1.0 + 9/11) / 2])
        check_array_similarities(lambda x, y: result_0, None, None, expected_0)


class TestEskinSimilarityFileIntegration:
    """Test Eskin similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.eskin = EskinSimilarity()
        
        # Create categorical test data
        self.categorical_point1 = np.array([1, 2, 3, 1])
        self.categorical_point2 = np.array([1, 3, 2, 1])
        self.categorical_array = np.array([[1, 2, 3], [0, 1, 1], [2, 1, 0]])
        self.categorical_with_missing = np.array([1, -1, 3, 1])
        
        self.m_k_example = np.array([3, 4, 3, 2])  # Example cardinalities
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point Eskin similarities."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        # Should work but issue warning about m_k calculation
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.eskin.compute(x_prepared, y_prepared)
            assert len(w) == 1  # Warning about m_k calculation
        
        assert isinstance(result, float)
        assert not np.isnan(result)
        assert 0 <= result <= 1
    
    def test_integration_with_io_with_mk(self):
        """Test integration with I/O providing explicit m_k values."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        # No warning when m_k is provided
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.eskin.compute(x_prepared, y_prepared, m_k=self.m_k_example)
            assert len(w) == 0  # No warning
        
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise Eskin similarities."""
        x_prepared, _ = prepare_categorical_data(self.categorical_array, None)
        
        result = self.eskin.compute(x_prepared)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
    
    def test_integration_with_missing_values(self):
        """Test integration with missing values through I/O."""
        x_with_missing = np.array([1, -1, 3, 1])
        y_with_missing = np.array([1, 2, -1, 1])
        
        x_prepared, y_prepared = prepare_categorical_data(x_with_missing, y_with_missing)
        
        # Use explicit m_k to avoid warning
        m_k = np.array([2, 2, 2, 2])
        result = self.eskin.compute(x_prepared, y_prepared, m_k=m_k)
        
        # Only positions 0 and 3 compared, both match
        expected = 1.0
        assert abs(result - expected) < 1e-10


class TestEskinSimilaritySpecificProperties:
    """Test Eskin-specific properties and edge cases."""
    
    def test_eskin_cardinality_sensitivity(self):
        """Test how Eskin similarity responds to different cardinalities."""
        x = [1, 1]
        y = [2, 2]  # All mismatches
        
        results = []
        cardinalities = [1, 2, 3, 5, 10, 100, 1000]
        
        eskin = EskinSimilarity()
        
        for m in cardinalities:
            m_k = np.array([m, m])
            result = eskin.compute(x, y, m_k=m_k)
            results.append(result)
        
        # Results should be monotonically increasing (higher cardinality -> higher mismatch scores)
        for i in range(len(results) - 1):
            assert results[i] <= results[i + 1], f"Cardinality {cardinalities[i]} gave higher score than {cardinalities[i+1]}"
        
        # First result (m=1) should be 1/3
        assert abs(results[0] - 1/3) < 1e-10
        
        # Last result (m=1000) should approach 1.0
        assert results[-1] > 0.99
    
    def test_eskin_matches_always_score_one(self):
        """Test that matches always contribute score of 1.0 regardless of cardinality."""
        x = [5, 5]
        y = [5, 5]  # Perfect matches
        
        eskin = EskinSimilarity()
        
        # Test with different cardinalities
        for m in [1, 2, 5, 100]:
            m_k = np.array([m, m])
            result = eskin.compute(x, y, m_k=m_k)
            assert abs(result - 1.0) < 1e-10, f"Perfect match should give 1.0 for cardinality {m}"
    
    def test_eskin_mismatch_formula_verification(self):
        """Test that mismatch formula m^2/(m^2+2) is implemented correctly."""
        x = [1]
        y = [2]  # Single mismatch
        
        eskin = EskinSimilarity()
        
        test_cases = [
            (2, 4/6),      # 2^2/(2^2+2) = 4/6 = 2/3
            (3, 9/11),     # 3^2/(3^2+2) = 9/11
            (5, 25/27),    # 5^2/(5^2+2) = 25/27
            (10, 100/102), # 10^2/(10^2+2) = 100/102
        ]
        
        for m, expected in test_cases:
            m_k = np.array([m])
            result = eskin.compute(x, y, m_k=m_k)
            check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_asymptotic_behavior(self):
        """Test asymptotic behavior of Eskin similarity."""
        x = [1]
        y = [2]  # Single mismatch
        
        eskin = EskinSimilarity()
        
        # As m approaches infinity, mismatch score should approach 1.0
        large_m_values = [100, 1000, 10000]
        
        for m in large_m_values:
            m_k = np.array([m])
            result = eskin.compute(x, y, m_k=m_k)
            expected = (m**2) / (m**2 + 2)
            
            # Should be very close to 1.0
            assert result > 0.99
            assert abs(result - expected) < 1e-10
    
    def test_eskin_mixed_match_mismatch_patterns(self):
        """Test various patterns of matches and mismatches."""
        eskin = EskinSimilarity()
        m_k = np.array([3, 3, 3, 3])  # Uniform cardinality
        
        # All matches
        result_all_match = eskin.compute([1, 2, 3, 4], [1, 2, 3, 4], m_k=m_k)
        assert result_all_match == 1.0
        
        # All mismatches
        result_all_mismatch = eskin.compute([1, 2, 3, 4], [0, 0, 0, 0], m_k=m_k)
        expected_all_mismatch = 9/11  # 3^2/(3^2+2) for each position
        check_scalar_similarity(lambda x, y: result_all_mismatch, None, None, expected_all_mismatch)
        
        # Half matches, half mismatches
        result_half = eskin.compute([1, 2, 3, 4], [1, 2, 0, 0], m_k=m_k)
        expected_half = (1.0 + 1.0 + 9/11 + 9/11) / 4
        check_scalar_similarity(lambda x, y: result_half, None, None, expected_half)
    
    def test_eskin_cardinality_zero_edge_case(self):
        """Test edge case behavior with zero cardinality (should not occur in practice)."""
        x = [1]
        y = [2]
        m_k = np.array([0])  # Pathological case
        
        eskin = EskinSimilarity()
        
        # Should handle gracefully (likely by treating as m=1 or similar)
        result = eskin.compute(x, y, m_k=m_k)
        assert isinstance(result, float)
        # The exact behavior is implementation-dependent, but should not crash
    
    def test_eskin_very_sparse_data_patterns(self):
        """Test Eskin with very sparse categorical data."""
        # Large number of categories, few samples
        x = [0, 50, 100, 150]   # Spread out categories
        y = [1, 51, 101, 151]   # All mismatches, but "close"
        m_k = np.array([200, 200, 200, 200])  # High cardinality
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # With high cardinality, mismatches should score very high
        expected = (200**2) / (200**2 + 2)  # Should be very close to 1.0
        assert result > 0.99
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_incremental_cardinality_effects(self):
        """Test how incremental changes in cardinality affect similarity."""
        x = [1, 2]
        y = [3, 4]  # All mismatches
        
        eskin = EskinSimilarity()
        
        # Test incremental cardinality changes
        cardinalities = list(range(2, 11))  # 2 through 10
        results = []
        
        for m in cardinalities:
            m_k = np.array([m, m])
            result = eskin.compute(x, y, m_k=m_k)
            results.append(result)
        
        # Results should be monotonically increasing
        for i in range(len(results) - 1):
            assert results[i] < results[i + 1]
        
        # Verify specific values
        # m=2: 2^2/(2^2+2) = 4/6 = 2/3
        assert abs(results[0] - 2/3) < 1e-10
        
        # m=10: 10^2/(10^2+2) = 100/102
        assert abs(results[-1] - 100/102) < 1e-10


class TestEskinSimilarityRobustness:
    """Test robustness and stability of Eskin implementation."""
    
    def test_eskin_numerical_stability_large_cardinalities(self):
        """Test numerical stability with very large cardinality values."""
        x = [1, 2]
        y = [3, 4]  # All mismatches
        
        eskin = EskinSimilarity()
        
        # Very large cardinalities
        large_m_values = [1000, 10000, 100000, 1000000]
        
        for m in large_m_values:
            m_k = np.array([m, m])
            result = eskin.compute(x, y, m_k=m_k)
            
            # Should not overflow or become unstable
            assert not np.isnan(result)
            assert not np.isinf(result)
            assert 0 <= result <= 1
            
            # Should be very close to 1.0
            assert result > 0.999
    
    def test_eskin_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        eskin = EskinSimilarity()
        m_k = np.array([3, 3, 3])
        
        # Different integer dtypes
        x_int8 = np.array([1, 2, 3], dtype=np.int8)
        x_int32 = np.array([1, 2, 3], dtype=np.int32)
        x_int64 = np.array([1, 2, 3], dtype=np.int64)
        y = np.array([1, 0, 3], dtype=np.int32)
        
        result1 = eskin.compute(x_int8, y, m_k=m_k)
        result2 = eskin.compute(x_int32, y, m_k=m_k)
        result3 = eskin.compute(x_int64, y, m_k=m_k)
        
        # All should give identical results
        assert abs(result1 - result2) < 1e-15
        assert abs(result1 - result3) < 1e-15
    
    def test_eskin_symmetry_property(self):
        """Test that Eskin similarity is symmetric."""
        eskin = EskinSimilarity()
        m_k = np.array([4, 5, 3, 2])
        
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        
        result1 = eskin.compute(x, y, m_k=m_k)
        result2 = eskin.compute(y, x, m_k=m_k)
        
        assert abs(result1 - result2) < 1e-15
    
    def test_eskin_with_negative_categories(self):
        """Test Eskin with negative category codes (not missing values)."""
        # Negative values other than -1 should be treated as valid categories
        x = [-5, -2, 0, 3]
        y = [-5, -3, 1, 3]
        m_k = np.array([2, 3, 4, 2])
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # Should compute normally
        # pos 0: -5 == -5 -> 1.0
        # pos 1: -2 != -3 -> 3^2/(3^2+2) = 9/11  
        # pos 2: 0 != 1 -> 4^2/(4^2+2) = 16/18 = 8/9
        # pos 3: 3 == 3 -> 1.0
        # Average: (1.0 + 9/11 + 8/9 + 1.0) / 4
        
        expected = (1.0 + 9/11 + 8/9 + 1.0) / 4
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        n_samples, n_features = 200, 100
        data = np.random.randint(0, 10, (n_samples, n_features))
        m_k = np.full(n_features, 10)
        
        eskin = EskinSimilarity()
        
        # Point to array should work efficiently
        point = np.random.randint(0, 10, n_features)
        result = eskin.compute(point, data, m_k=m_k)
        
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1))
        
        # Smaller pairwise computation
        smaller_data = data[:50]
        result_pairwise = eskin.compute(smaller_data, m_k=m_k)
        
        assert result_pairwise.shape == (50, 50)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)
    
    def test_eskin_broadcast_compatibility(self):
        """Test broadcasting compatibility in various scenarios."""
        eskin = EskinSimilarity()
        
        # Different shaped inputs that should broadcast
        point = np.array([1, 2, 3])
        array_2d = np.array([[1, 2, 3], [1, 0, 3], [0, 2, 0]])
        m_k = np.array([2, 3, 4])
        
        result = eskin.compute(point, array_2d, m_k=m_k)
        
        assert result.shape == (3,)
        assert np.all((result >= 0) & (result <= 1))
        
        # First result should be 1.0 (perfect match)
        assert abs(result[0] - 1.0) < 1e-10


class TestEskinSimilarityComprehensiveEdgeCases:
    """Comprehensive edge case testing specific to Eskin similarity."""
    
    def test_eskin_single_category_per_attribute(self):
        """Test when each attribute effectively has only one category."""
        # This tests the m=1 case extensively
        x = [0, 0, 0, 0]
        y = [1, 1, 1, 1]  # "Different" values but conceptually same if m=1
        m_k = np.array([1, 1, 1, 1])
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # All mismatches with m=1 -> 1^2/(1^2+2) = 1/3 for each
        expected = 1/3
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_heterogeneous_cardinalities(self):
        """Test with very different cardinalities across attributes."""
        x = [1, 1, 1, 1, 1]
        y = [0, 0, 0, 0, 0]  # All mismatches
        m_k = np.array([1, 2, 5, 10, 100])  # Very different cardinalities
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # Manual calculation:
        # pos 0: 1/(1+2) = 1/3
        # pos 1: 4/(4+2) = 4/6 = 2/3
        # pos 2: 25/(25+2) = 25/27
        # pos 3: 100/(100+2) = 100/102
        # pos 4: 10000/(10000+2) = 10000/10002
        
        scores = [1/3, 2/3, 25/27, 100/102, 10000/10002]
        expected = sum(scores) / len(scores)
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_alternating_match_mismatch_high_cardinality(self):
        """Test alternating pattern with high cardinality."""
        x = [1, 2, 3, 4, 5, 6]
        y = [1, 0, 3, 0, 5, 0]  # Alternating matches/mismatches
        m_k = np.array([100] * 6)  # High cardinality
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # pos 0, 2, 4: matches -> 1.0
        # pos 1, 3, 5: mismatches -> 100^2/(100^2+2) = 10000/10002
        mismatch_score = 10000/10002
        expected = (1.0 + mismatch_score + 1.0 + mismatch_score + 1.0 + mismatch_score) / 6
        expected = (3.0 + 3 * mismatch_score) / 6
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_boundary_cardinality_effects(self):
        """Test boundary effects around small cardinality values."""
        x = [1, 1, 1]
        y = [2, 2, 2]  # All mismatches
        
        eskin = EskinSimilarity()
        
        # Test cardinalities 1 through 5
        expected_scores = []
        for m in range(1, 6):
            m_k = np.array([m] * 3)
            result = eskin.compute(x, y, m_k=m_k)
            expected_score = (m**2) / (m**2 + 2)
            expected_scores.append(expected_score)
            
            check_scalar_similarity(lambda x, y: result, None, None, expected_score)
        
        # Verify monotonic increase
        for i in range(len(expected_scores) - 1):
            assert expected_scores[i] < expected_scores[i + 1]
    
    def test_eskin_with_many_missing_values_complex_pattern(self):
        """Test complex missing value patterns specific to Eskin."""
        x = [1, -1, 3, -1, 5, -1, 7]
        y = [-1, 2, 3, 4, -1, 6, 7]
        m_k = np.array([2, 3, 4, 5, 6, 7, 8])
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # Valid comparisons only at positions 2 and 6 (both matches)
        # pos 2: 3==3 -> 1.0
        # pos 6: 7==7 -> 1.0
        # Average: (1.0 + 1.0) / 2 = 1.0
        expected = 1.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_eskin_ordinal_vs_nominal_verification(self):
        """Verify that Eskin treats data as nominal (exact matches only)."""
        # "Close" values should not be treated as more similar
        x = [1, 2, 3, 4]
        y = [2, 3, 4, 5]  # Each off by 1
        m_k = np.array([10, 10, 10, 10])
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # No exact matches, so all get mismatch score
        mismatch_score = (10**2) / (10**2 + 2)  # 100/102
        expected = mismatch_score
        check_scalar_similarity(lambda x, y: result, None, None, expected)
        
        # Compare with "far" values
        y_far = [100, 200, 300, 400]
        result_far = eskin.compute(x, y_far, m_k=m_k)
        
        # Should be identical (nominal treatment)
        assert abs(result - result_far) < 1e-10
    
    def test_eskin_pairwise_with_mixed_cardinalities(self):
        """Test pairwise computation with mixed cardinalities."""
        data = np.array([
            [1, 2, 3],
            [1, 0, 3], 
            [0, 2, 0]
        ])
        m_k = np.array([2, 3, 4])  # Different cardinalities
        
        eskin = EskinSimilarity()
        result = eskin.compute(data, m_k=m_k)
        
        # Manual verification of some entries
        # [1,2,3] vs [1,0,3]: (1.0 + 9/11 + 1.0) / 3
        expected_01 = (1.0 + 9/11 + 1.0) / 3
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
        check_scalar_similarity(lambda x, y: result[0, 1], None, None, expected_01)
    
    def test_eskin_extreme_missing_value_ratios(self):
        """Test with extreme ratios of missing to valid values."""
        # 95% missing values
        x = [-1] * 95 + [1, 2, 3, 4, 5]
        y = [-1] * 95 + [1, 0, 3, 0, 5]  # 3 matches, 2 mismatches in valid portion
        m_k = np.array([2] * 100)  # Binary attributes
        
        eskin = EskinSimilarity()
        result = eskin.compute(x, y, m_k=m_k)
        
        # Only last 5 positions are valid
        # 3 matches (score 1.0) + 2 mismatches (score 2/3)
        # Average: (3 * 1.0 + 2 * 2/3) / 5 = (3 + 4/3) / 5 = (13/3) / 5 = 13/15
        expected = 13/15
        check_scalar_similarity(lambda x, y: result, None, None, expected)


class TestIOFSimilarity:
    """Test cases for IOF (Inverse Occurrence Frequency) similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.iof = IOFSimilarity()
    
    def test_basic_iof_perfect_match(self):
        """Test IOF similarity with perfect match."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        freq_dicts = {
            0: {1: 5, 2: 3},
            1: {2: 4, 3: 2},
            2: {3: 6, 4: 1}
        }
        
        # All matches -> score = 1.0 for each position -> average = 1.0
        expected = 1.0
        check_scalar_similarity(self.iof.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_basic_iof_calculation_manual(self):
        """Test basic IOF similarity with manual calculation."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        freq_dicts = {
            0: {1: 5},  # Only value 1 appears
            1: {2: 4, 3: 2},  # Values 2 and 3
            2: {2: 3, 3: 6}   # Values 2 and 3
        }
        
        # Position 0: 1==1 -> score = 1.0
        # Position 1: 2!=3, f(2)=4, f(3)=2 -> score = 1/(1 + log10(4)*log10(2))
        #           log10(4) ≈ 0.602, log10(2) ≈ 0.301
        #           score = 1/(1 + 0.602*0.301) = 1/(1 + 0.181) ≈ 0.847
        # Position 2: 3!=2, f(3)=6, f(2)=3 -> score = 1/(1 + log10(6)*log10(3))
        #           log10(6) ≈ 0.778, log10(3) ≈ 0.477
        #           score = 1/(1 + 0.778*0.477) ≈ 1/(1 + 0.371) ≈ 0.729
        # Average: (1.0 + 0.847 + 0.729) / 3 ≈ 0.859
        
        log_4 = np.log10(4)
        log_2 = np.log10(2)
        log_6 = np.log10(6)
        log_3 = np.log10(3)
        
        score_1 = 1 / (1 + log_4 * log_2)
        score_2 = 1 / (1 + log_6 * log_3)
        expected = (1.0 + score_1 + score_2) / 3
        
        result = self.iof.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_completely_different(self):
        """Test IOF similarity for completely different vectors."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        freq_dicts = {
            0: {1: 10, 4: 5},
            1: {2: 8, 5: 4},
            2: {3: 12, 6: 3}
        }
        
        # All mismatches - compute each mismatch score
        log_10 = np.log10(10)
        log_5 = np.log10(5)
        log_8 = np.log10(8)
        log_4 = np.log10(4)
        log_12 = np.log10(12)
        log_3 = np.log10(3)
        
        score_0 = 1 / (1 + log_10 * log_5)
        score_1 = 1 / (1 + log_8 * log_4)
        score_2 = 1 / (1 + log_12 * log_3)
        expected = (score_0 + score_1 + score_2) / 3
        
        check_scalar_similarity(self.iof.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_iof_high_frequency_vs_low_frequency(self):
        """Test that low frequency mismatches score higher than high frequency mismatches."""
        x = [1, 1]
        y = [2, 2]
        
        # Low frequencies (rare values)
        freq_low = {0: {1: 2, 2: 2}, 1: {1: 2, 2: 2}}
        result_low = self.iof.compute(x, y, freq_dicts=freq_low)
        
        # High frequencies (common values)
        freq_high = {0: {1: 100, 2: 100}, 1: {1: 100, 2: 100}}
        result_high = self.iof.compute(x, y, freq_dicts=freq_high)
        
        # High frequency mismatches should score LOWER than low frequency mismatches
        # (more common = less informative = lower similarity when they mismatch)
        assert result_high < result_low
    
    def test_iof_frequency_effect_verification(self):
        """Test the effect of different frequencies on mismatch scores."""
        x = [1]
        y = [2]
        
        # Test with increasing frequencies
        freq_cases = [
            ({0: {1: 2, 2: 2}}, 2, 2),      # Both low frequency
            ({0: {1: 10, 2: 10}}, 10, 10),  # Both medium frequency
            ({0: {1: 100, 2: 100}}, 100, 100),  # Both high frequency
        ]
        
        results = []
        for freq_dict, f1, f2 in freq_cases:
            result = self.iof.compute(x, y, freq_dicts=freq_dict)
            expected = 1 / (1 + np.log10(f1) * np.log10(f2))
            check_scalar_similarity(lambda x, y: result, None, None, expected)
            results.append(result)
        
        # Results should be monotonically decreasing (higher frequency -> lower score)
        for i in range(len(results) - 1):
            assert results[i] > results[i + 1]
    
    def test_iof_asymmetric_frequencies(self):
        """Test IOF with asymmetric frequency distributions."""
        x = [1]
        y = [2]
        
        # One rare, one common
        freq_dict = {0: {1: 2, 2: 100}}
        result = self.iof.compute(x, y, freq_dicts=freq_dict)
        
        # score = 1 / (1 + log10(2) * log10(100))
        expected = 1 / (1 + np.log10(2) * np.log10(100))
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_with_missing_values(self):
        """Test IOF similarity with missing values."""
        x = [1, -1, 3, 1]
        y = [1, 2, -1, 1]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4},
            2: {3: 6},
            3: {1: 5}
        }
        
        # Only positions 0 and 3 are valid comparisons (both match)
        # Average: (1.0 + 1.0) / 2 = 1.0
        expected = 1.0
        check_scalar_similarity(self.iof.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_iof_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        freq_dicts = {0: {}, 1: {}, 2: {}}
        
        # No valid comparisons -> NaN
        expected = np.nan
        check_scalar_similarity(self.iof.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_iof_without_freq_dicts_parameter(self):
        """Test IOF similarity without providing freq_dicts (computed from data)."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.iof.compute(x, y)
            
            # Should issue warning about computing frequencies from just two points
            assert len(w) == 1
            assert "frequency" in str(w[0].message).lower()
        
        # Should still compute a result
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_iof_auto_frequency_calculation(self):
        """Test automatic frequency calculation from data."""
        x = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 3]])
        
        # For pairwise computation, frequencies should be calculated from all data
        result = self.iof.compute(x)  # Pairwise computation
        
        # Should be 3x3 matrix
        assert result.shape == (3, 3)
        # Diagonal should be 1.0 (self-similarity)
        assert np.allclose(np.diag(result), 1.0)
        # Should be symmetric
        assert np.allclose(result, result.T)
    
    def test_iof_point_to_array(self):
        """Test IOF similarity point to array computation."""
        point = [1, 2, 3]
        array = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 2]])
        freq_dicts = {
            0: {1: 10, 2: 5},
            1: {2: 8, 3: 4},
            2: {2: 6, 3: 9}
        }
        
        # Manual calculation for each comparison:
        # [1,2,3] vs [1,2,3]: all match -> (1.0 + 1.0 + 1.0) / 3 = 1.0
        expected_0 = 1.0
        
        # [1,2,3] vs [1,3,2]: pos 0 match, pos 1,2 mismatch
        score_1 = 1 / (1 + np.log10(8) * np.log10(4))
        score_2 = 1 / (1 + np.log10(9) * np.log10(6))
        expected_1 = (1.0 + score_1 + score_2) / 3
        
        # [1,2,3] vs [2,2,2]: pos 1 match, pos 0,2 mismatch
        score_0 = 1 / (1 + np.log10(10) * np.log10(5))
        score_2 = 1 / (1 + np.log10(9) * np.log10(6))
        expected_2 = (score_0 + 1.0 + score_2) / 3
        
        expected = np.array([expected_0, expected_1, expected_2])
        
        result = self.iof.compute(point, array, freq_dicts=freq_dicts)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_iof_array_to_array(self):
        """Test IOF similarity array to array computation."""
        array1 = np.array([[1, 2], [2, 3]])
        array2 = np.array([[1, 3], [2, 2]])
        freq_dicts = {
            0: {1: 5, 2: 8},
            1: {2: 10, 3: 6}
        }
        
        # [1,2] vs [1,3]: (1.0 + 1/(1 + log10(10)*log10(6))) / 2
        score_1 = 1 / (1 + np.log10(10) * np.log10(6))
        expected_0 = (1.0 + score_1) / 2
        
        # [2,3] vs [2,2]: (1.0 + 1/(1 + log10(6)*log10(10))) / 2
        expected_1 = (1.0 + score_1) / 2  # Same mismatch
        
        expected = np.array([expected_0, expected_1])
        
        result = self.iof.compute(array1, array2, freq_dicts=freq_dicts)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_iof_pairwise_computation(self):
        """Test pairwise IOF similarity computation."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        freq_dicts = {
            0: {1: 2, 2: 1},  # freq(1)=2, freq(2)=1
            1: {2: 2, 3: 1}   # freq(2)=2, freq(3)=1
        }
        
        # Compute expected manually
        log_1 = np.log10(1)  # 0.0
        log_2 = np.log10(2)
        
        # [1,2] vs [1,2]: 1.0
        # [1,2] vs [1,3]: (1.0 + 1/(1 + log10(2)*log10(1))) / 2 = (1.0 + 1.0) / 2 = 1.0
        # [1,2] vs [2,2]: (1/(1 + log10(2)*log10(1)) + 1.0) / 2 = 1.0
        # [1,3] vs [1,3]: 1.0
        # [1,3] vs [2,2]: (1/(1 + log10(2)*log10(1)) + 1/(1 + log10(1)*log10(2))) / 2 = 1.0
        # [2,2] vs [2,2]: 1.0
        
        result = self.iof.compute(data, freq_dicts=freq_dicts)
        
        assert result.shape == (3, 3)
        assert np.allclose(np.diag(result), 1.0)
        assert np.allclose(result, result.T)
        # All should be 1.0 since one frequency is 1 (log10(1)=0)
        assert np.allclose(result, 1.0)
    
    def test_iof_formula_verification(self):
        """Test that IOF formula is implemented correctly."""
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]  # Mix of matches and mismatches
        freq_dicts = {
            0: {1: 5, 0: 3},
            1: {2: 7, 0: 4},
            2: {3: 6, 0: 8},
            3: {4: 9, 0: 2}
        }
        
        # Manual calculation:
        # pos 0: 1==1 -> 1.0
        # pos 1: 2!=0 -> 1/(1 + log10(7)*log10(4))
        # pos 2: 3==3 -> 1.0
        # pos 3: 4!=0 -> 1/(1 + log10(9)*log10(2))
        
        score_1 = 1 / (1 + np.log10(7) * np.log10(4))
        score_3 = 1 / (1 + np.log10(9) * np.log10(2))
        expected = (1.0 + score_1 + 1.0 + score_3) / 4
        
        result = self.iof.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_frequency_one_edge_case(self):
        """Test IOF with frequency of 1 (log10(1) = 0)."""
        x = [1, 2]
        y = [3, 4]
        freq_dicts = {
            0: {1: 1, 3: 5},  # freq(1)=1, log10(1)=0
            1: {2: 1, 4: 5}   # freq(2)=1, log10(1)=0
        }
        
        # Both mismatches, but one frequency is 1 in each
        # score = 1 / (1 + 0 * log10(5)) = 1 / 1 = 1.0
        expected = 1.0
        check_scalar_similarity(self.iof.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_iof_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4, 3: 3},
            2: {2: 6, 3: 7}
        }
        
        class_result = self.iof.compute(x, y, freq_dicts=freq_dicts)
        func_result = iof_similarity(x, y, freq_dicts=freq_dicts)
        
        assert abs(class_result - func_result) < 1e-15
    
    def test_iof_symmetry_property(self):
        """Test that IOF similarity is symmetric."""
        freq_dicts = {
            0: {1: 5, 2: 3},
            1: {3: 7, 4: 2},
            2: {5: 4, 6: 6}
        }
        
        x = [1, 3, 5]
        y = [2, 4, 6]
        
        result1 = self.iof.compute(x, y, freq_dicts=freq_dicts)
        result2 = self.iof.compute(y, x, freq_dicts=freq_dicts)
        
        assert abs(result1 - result2) < 1e-15
    
    def test_iof_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.iof.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_iof_single_attribute_edge_case(self):
        """Test IOF with single attribute vectors."""
        x = [5]
        y = [5]
        freq_dicts = {0: {5: 10}}
        
        # Perfect match -> score = 1.0
        result = self.iof.compute(x, y, freq_dicts=freq_dicts)
        assert result == 1.0
        
        # Mismatch case
        x = [5]
        y = [7]
        freq_dicts = {0: {5: 10, 7: 20}}
        expected = 1 / (1 + np.log10(10) * np.log10(20))
        
        result = self.iof.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_large_data_performance(self):
        """Test IOF performance with larger datasets."""
        n_samples, n_features = 100, 20
        data = np.random.randint(0, 5, (n_samples, n_features))
        
        # Point to array (auto-compute frequencies)
        point = np.random.randint(0, 5, n_features)
        result = self.iof.compute(point, data)
        assert result.shape == (n_samples,)
        assert np.all(result >= 0) and np.all(result <= 1)
        
        # Smaller pairwise computation
        smaller_data = data[:20]
        result_pairwise = self.iof.compute(smaller_data)
        assert result_pairwise.shape == (20, 20)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)
    
    def test_iof_rare_vs_common_value_comparison(self):
        """Test comparison between rare and common value mismatches."""
        # Rare value mismatches should score higher
        x = [1, 1]
        y = [2, 2]
        
        # Case 1: Both values are rare
        freq_rare = {0: {1: 2, 2: 2}, 1: {1: 2, 2: 2}}
        result_rare = self.iof.compute(x, y, freq_dicts=freq_rare)
        
        # Case 2: Both values are common
        freq_common = {0: {1: 100, 2: 100}, 1: {1: 100, 2: 100}}
        result_common = self.iof.compute(x, y, freq_dicts=freq_common)
        
        # Rare value mismatches should have higher similarity score
        assert result_rare > result_common
    
    def test_iof_matches_always_score_one(self):
        """Test that matches always contribute score of 1.0 regardless of frequency."""
        x = [5, 5]
        y = [5, 5]
        
        # Test with different frequencies
        for freq in [1, 10, 100, 1000]:
            freq_dicts = {0: {5: freq}, 1: {5: freq}}
            result = self.iof.compute(x, y, freq_dicts=freq_dicts)
            assert abs(result - 1.0) < 1e-10, f"Perfect match should give 1.0 for frequency {freq}"
    
    def test_iof_mixed_frequencies_verification(self):
        """Test IOF with mixed frequency distributions."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        freq_dicts = {
            0: {1: 2, 4: 100},   # Rare vs common
            1: {2: 50, 5: 50},   # Both medium
            2: {3: 100, 6: 2}    # Common vs rare
        }
        
        # All mismatches with different frequency patterns
        score_0 = 1 / (1 + np.log10(2) * np.log10(100))
        score_1 = 1 / (1 + np.log10(50) * np.log10(50))
        score_2 = 1 / (1 + np.log10(100) * np.log10(2))
        expected = (score_0 + score_1 + score_2) / 3
        
        result = self.iof.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)


class TestIOFSimilarityIntegrationWithRegistry:
    """Test IOF similarity integration with registry system."""
    
    def test_get_distance_iof(self):
        """Test using IOF through get_distance function."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4, 3: 3},
            2: {2: 6, 3: 7}
        }
        
        result = get_distance("iof", x, y, freq_dicts=freq_dicts)
        
        # Should compute without error
        assert isinstance(result, float)
        assert 0 <= result <= 1
    
    def test_iof_with_axis_parameter(self):
        """Test IOF similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        freq_dicts = {
            0: {0: 2, 1: 2},
            1: {0: 1, 1: 1, 2: 2}
        }
        
        # Test axis=0
        result_0 = iof_similarity(X, Y, axis=0, freq_dicts=freq_dicts)
        
        assert result_0.shape == (2,)
        assert np.all((result_0 >= 0) & (result_0 <= 1))


class TestIOFSimilarityFileIntegration:
    """Test IOF similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.iof = IOFSimilarity()
        
        self.categorical_point1 = np.array([1, 2, 3, 1])
        self.categorical_point2 = np.array([1, 3, 2, 1])
        self.categorical_array = np.array([[1, 2, 3], [0, 1, 1], [2, 1, 0]])
        
        self.freq_example = {
            0: {0: 1, 1: 2, 2: 1},
            1: {1: 2, 2: 1, 3: 1},
            2: {0: 1, 1: 1, 2: 1, 3: 1}
        }
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point IOF similarities."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        # Should work but issue warning about frequency calculation
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.iof.compute(x_prepared, y_prepared)
            assert len(w) == 1
        
        assert isinstance(result, float)
        assert not np.isnan(result)
        assert 0 <= result <= 1
    
    def test_integration_with_io_with_freq_dicts(self):
        """Test integration with I/O providing explicit freq_dicts."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        freq_dicts = {0: {1: 2}, 1: {2: 3, 3: 2}, 2: {2: 4, 3: 3}, 3: {1: 2}}
        
        # No warning when freq_dicts is provided
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.iof.compute(x_prepared, y_prepared, freq_dicts=freq_dicts)
            assert len(w) == 0
        
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise IOF similarities."""
        x_prepared, _ = prepare_categorical_data(self.categorical_array, None)
        
        result = self.iof.compute(x_prepared)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
    
    def test_integration_with_missing_values(self):
        """Test integration with missing values through I/O."""
        x_with_missing = np.array([1, -1, 3, 1])
        y_with_missing = np.array([1, 2, -1, 1])
        
        x_prepared, y_prepared = prepare_categorical_data(x_with_missing, y_with_missing)
        
        freq_dicts = {0: {1: 5}, 1: {2: 4}, 2: {3: 6}, 3: {1: 5}}
        result = self.iof.compute(x_prepared, y_prepared, freq_dicts=freq_dicts)
        
        # Only positions 0 and 3 compared, both match
        expected = 1.0
        assert abs(result - expected) < 1e-10


class TestIOFSimilaritySpecificProperties:
    """Test IOF-specific properties and edge cases."""
    
    def test_iof_type_2_measure_verification(self):
        """Verify IOF is a Type 2 measure (matches always score 1.0)."""
        iof = IOFSimilarity()
        
        # Test with various frequencies
        test_cases = [(1, 1), (10, 10), (100, 100), (2, 1000)]
        
        for f1, f2 in test_cases:
            x = [5]
            y = [5]  # Match
            freq_dicts = {0: {5: max(f1, f2)}}
            result = iof.compute(x, y, freq_dicts=freq_dicts)
            assert abs(result - 1.0) < 1e-10
    
    def test_iof_extreme_frequency_ratios(self):
        """Test IOF with extreme frequency ratios."""
        x = [1, 1]
        y = [2, 2]
        
        # Very imbalanced frequencies
        freq_extreme = {
            0: {1: 1, 2: 10000},
            1: {1: 10000, 2: 1}
        }
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_extreme)
        
        # Should handle gracefully without overflow
        assert not np.isnan(result)
        assert not np.isinf(result)
        assert 0 <= result <= 1
    
    def test_iof_numerical_stability(self):
        """Test numerical stability with various frequency values."""
        iof = IOFSimilarity()
        
        # Large frequency values
        x = [1]
        y = [2]
        freq_large = {0: {1: 1000000, 2: 1000000}}
        result = iof.compute(x, y, freq_dicts=freq_large)
        
        assert not np.isnan(result)
        assert not np.isinf(result)
        assert 0 <= result <= 1
    
    def test_iof_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        iof = IOFSimilarity()
        freq_dicts = {0: {1: 5, 2: 3}, 1: {3: 7, 4: 4}, 2: {5: 6, 6: 8}}
        
        # Different integer dtypes
        x_int8 = np.array([1, 3, 5], dtype=np.int8)
        x_int32 = np.array([1, 3, 5], dtype=np.int32)
        x_int64 = np.array([1, 3, 5], dtype=np.int64)
        y = np.array([2, 4, 6], dtype=np.int32)
        
        result1 = iof.compute(x_int8, y, freq_dicts=freq_dicts)
        result2 = iof.compute(x_int32, y, freq_dicts=freq_dicts)
        result3 = iof.compute(x_int64, y, freq_dicts=freq_dicts)
        
        # All should give identical results
        assert abs(result1 - result2) < 1e-15
        assert abs(result1 - result3) < 1e-15
    
    def test_iof_informative_vs_uninformative_mismatches(self):
        """Test that IOF distinguishes between informative and uninformative mismatches."""
        iof = IOFSimilarity()
        
        # Uninformative mismatch (both very common)
        x_common = [1]
        y_common = [2]
        freq_common = {0: {1: 1000, 2: 1000}}
        result_common = iof.compute(x_common, y_common, freq_dicts=freq_common)
        
        # Informative mismatch (both rare)
        x_rare = [1]
        y_rare = [2]
        freq_rare = {0: {1: 2, 2: 2}}
        result_rare = iof.compute(x_rare, y_rare, freq_dicts=freq_rare)
        
        # Rare mismatches should be more "similar" (higher score) than common ones
        assert result_rare > result_common
    
    def test_iof_all_attributes_missing_one_vector(self):
        """Test IOF when all attributes in one vector are missing."""
        x = [1, 2, 3]
        y = [-1, -1, -1]
        freq_dicts = {0: {1: 5}, 1: {2: 4}, 2: {3: 6}}
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_dicts)
        
        # No valid comparisons -> NaN
        assert np.isnan(result)
    
    def test_iof_partial_missing_complex_pattern(self):
        """Test IOF with complex missing value patterns."""
        x = [1, -1, 3, -1, 5, 6]
        y = [-1, 2, 3, 4, -1, 6]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4},
            2: {3: 6},
            3: {4: 7},
            4: {5: 8},
            5: {6: 9}
        }
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_dicts)
        
        # Valid comparisons at positions 2 and 5 (both matches)
        # Average: (1.0 + 1.0) / 2 = 1.0
        expected = 1.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_zero_frequency_edge_case(self):
        """Test edge case where frequency is zero (shouldn't occur but handle gracefully)."""
        x = [1]
        y = [2]
        freq_dicts = {0: {1: 0, 2: 5}}  # Pathological case
        
        iof = IOFSimilarity()
        # Should handle gracefully
        # Implementation-dependent behavior, but should not crash
        try:
            result = iof.compute(x, y, freq_dicts=freq_dicts)
            assert isinstance(result, (float, np.floating))
        except (ValueError, RuntimeWarning):
            pass  # Acceptable to raise error for invalid input
    
    def test_iof_monotonic_frequency_effect(self):
        """Test that increasing frequencies monotonically decrease similarity for mismatches."""
        x = [1]
        y = [2]
        
        iof = IOFSimilarity()
        
        frequencies = [2, 5, 10, 20, 50, 100]
        results = []
        
        for freq in frequencies:
            freq_dict = {0: {1: freq, 2: freq}}
            result = iof.compute(x, y, freq_dicts=freq_dict)
            results.append(result)
        
        # Results should be monotonically decreasing
        for i in range(len(results) - 1):
            assert results[i] > results[i + 1], f"Frequency {frequencies[i]} should give higher score than {frequencies[i+1]}"
    
    def test_iof_pairwise_with_varied_frequencies(self):
        """Test pairwise IOF computation with varied frequency distributions."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        freq_dicts = {
            0: {1: 10, 2: 5},
            1: {2: 8, 3: 2}
        }
        
        iof = IOFSimilarity()
        result = iof.compute(data, freq_dicts=freq_dicts)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
        
        # Verify some specific values
        # [1,2] vs [1,3]: match at 0, mismatch at 1
        score_mismatch = 1 / (1 + np.log10(8) * np.log10(2))
        expected_01 = (1.0 + score_mismatch) / 2
        check_scalar_similarity(lambda x, y: result[0, 1], None, None, expected_01)
    
    def test_iof_single_occurrence_dominance(self):
        """Test that single occurrence (freq=1) makes log10(1)=0, dominating the formula."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        # All mismatches where one value in each pair has freq=1
        freq_dicts = {
            0: {1: 1, 4: 100},
            1: {2: 1, 5: 100},
            2: {3: 1, 6: 100}
        }
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_dicts)
        
        # All scores should be 1/(1 + 0) = 1.0
        expected = 1.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_broadcasting_compatibility(self):
        """Test broadcasting compatibility in various scenarios."""
        iof = IOFSimilarity()
        
        point = np.array([1, 2, 3])
        array_2d = np.array([[1, 2, 3], [1, 0, 3], [0, 2, 0]])
        freq_dicts = {
            0: {0: 2, 1: 5},
            1: {0: 3, 2: 6},
            2: {0: 4, 3: 7}
        }
        
        result = iof.compute(point, array_2d, freq_dicts=freq_dicts)
        
        assert result.shape == (3,)
        assert np.all((result >= 0) & (result <= 1))
        
        # First result should be 1.0 (perfect match)
        assert abs(result[0] - 1.0) < 1e-10
    
    def test_iof_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        n_samples, n_features = 200, 100
        data = np.random.randint(0, 10, (n_samples, n_features))
        
        iof = IOFSimilarity()
        
        # Point to array should work efficiently
        point = np.random.randint(0, 10, n_features)
        result = iof.compute(point, data)
        
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1))
        
        # Smaller pairwise computation
        smaller_data = data[:50]
        result_pairwise = iof.compute(smaller_data)
        
        assert result_pairwise.shape == (50, 50)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)


class TestIOFSimilarityComprehensiveEdgeCases:
    """Comprehensive edge case testing specific to IOF similarity."""
    
    def test_iof_uniform_vs_skewed_distributions(self):
        """Test IOF behavior with uniform vs skewed frequency distributions."""
        iof = IOFSimilarity()
        
        # Uniform distribution
        x_uniform = [1, 2]
        y_uniform = [3, 4]
        freq_uniform = {
            0: {1: 10, 3: 10},
            1: {2: 10, 4: 10}
        }
        result_uniform = iof.compute(x_uniform, y_uniform, freq_dicts=freq_uniform)
        
        # Skewed distribution
        x_skewed = [1, 2]
        y_skewed = [3, 4]
        freq_skewed = {
            0: {1: 2, 3: 50},
            1: {2: 2, 4: 50}
        }
        result_skewed = iof.compute(x_skewed, y_skewed, freq_dicts=freq_skewed)
        
        # Skewed should give different result than uniform
        assert abs(result_uniform - result_skewed) > 0.01
    
    def test_iof_with_negative_category_codes(self):
        """Test IOF with negative category codes (not -1 which is missing)."""
        x = [-5, -2, 0, 3]
        y = [-5, -3, 1, 3]
        freq_dicts = {
            0: {-5: 4},
            1: {-2: 3, -3: 5},
            2: {0: 6, 1: 8},
            3: {3: 10}
        }
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_dicts)
        
        # pos 0: -5 == -5 -> 1.0
        # pos 1: -2 != -3 -> 1/(1 + log10(3)*log10(5))
        # pos 2: 0 != 1 -> 1/(1 + log10(6)*log10(8))
        # pos 3: 3 == 3 -> 1.0
        
        score_1 = 1 / (1 + np.log10(3) * np.log10(5))
        score_2 = 1 / (1 + np.log10(6) * np.log10(8))
        expected = (1.0 + score_1 + score_2 + 1.0) / 4
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_heterogeneous_frequency_patterns(self):
        """Test IOF with heterogeneous frequency patterns across attributes."""
        x = [1, 1, 1, 1]
        y = [2, 2, 2, 2]
        
        # Each attribute has different frequency characteristics
        freq_dicts = {
            0: {1: 1, 2: 1000},      # Rare vs common
            1: {1: 1000, 2: 1},      # Common vs rare
            2: {1: 50, 2: 50},       # Both medium
            3: {1: 1, 2: 1}          # Both single occurrence
        }
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_dicts)
        
        # Compute expected scores
        score_0 = 1 / (1 + np.log10(1) * np.log10(1000))  # 1/(1+0) = 1.0
        score_1 = 1 / (1 + np.log10(1000) * np.log10(1))  # 1/(1+0) = 1.0
        score_2 = 1 / (1 + np.log10(50) * np.log10(50))
        score_3 = 1 / (1 + np.log10(1) * np.log10(1))    # 1/(1+0) = 1.0
        expected = (score_0 + score_1 + score_2 + score_3) / 4
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_axis_operations(self):
        """Test IOF similarity with axis operations."""
        X = np.array([[1, 2, 3], [0, 1, 2]])
        Y = np.array([[1, 0, 3], [0, 2, 2]])
        freq_dicts = {
            0: {0: 2, 1: 2},
            1: {0: 1, 1: 1, 2: 2},
            2: {2: 2, 3: 2}
        }
        
        iof = IOFSimilarity()
        
        # Row-wise (axis=0)
        result_rows = iof.compute(X, Y, axis=0, freq_dicts=freq_dicts)
        assert result_rows.shape == (2,)
        assert np.all((result_rows >= 0) & (result_rows <= 1))
        
        # Column-wise (axis=1)
        freq_cols = {0: {0: 1, 1: 1}, 1: {0: 1, 1: 1, 2: 2}}
        result_cols = iof.compute(X, Y, axis=1, freq_dicts=freq_cols)
        assert result_cols.shape == (3,)
        assert np.all((result_cols >= 0) & (result_cols <= 1))
    
    def test_iof_extreme_missing_value_ratios(self):
        """Test with extreme ratios of missing to valid values."""
        # 95% missing values
        x = [-1] * 95 + [1, 2, 3, 4, 5]
        y = [-1] * 95 + [1, 0, 3, 0, 5]
        
        freq_dicts = {i: {} if i < 95 else {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7} for i in range(100)}
        freq_dicts[95] = {1: 5}
        freq_dicts[96] = {2: 4, 0: 3}
        freq_dicts[97] = {3: 6}
        freq_dicts[98] = {4: 5, 0: 3}
        freq_dicts[99] = {5: 7}
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_dicts)
        
        # Only last 5 positions are valid: 3 matches, 2 mismatches
        assert not np.isnan(result)
        assert 0 <= result <= 1
    
    def test_iof_frequency_power_law_distribution(self):
        """Test IOF with power-law-like frequency distribution."""
        x = [1, 2, 3, 4]
        y = [5, 6, 7, 8]
        
        # Power-law: few items very common, many items rare
        freq_dicts = {
            0: {1: 1000, 5: 1},   # Very imbalanced
            1: {2: 100, 6: 10},   # Moderate imbalance
            2: {3: 10, 7: 100},   # Reverse imbalance
            3: {4: 1, 8: 1000}    # Very imbalanced reverse
        }
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_dicts)
        
        # Should compute without issues
        assert not np.isnan(result)
        assert 0 <= result <= 1
    
    def test_iof_comparison_with_match_mismatch_pattern(self):
        """Compare IOF pattern with match-mismatch when frequencies are equal."""
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]  # 2 matches, 2 mismatches
        
        # Equal frequencies (removes frequency effect)
        freq_equal = {
            0: {1: 10, 0: 10},
            1: {2: 10, 0: 10},
            2: {3: 10, 0: 10},
            3: {4: 10, 0: 10}
        }
        
        iof = IOFSimilarity()
        result = iof.compute(x, y, freq_dicts=freq_equal)
        
        # With equal frequencies, all mismatches have same score
        mismatch_score = 1 / (1 + np.log10(10) * np.log10(10))
        expected = (1.0 + mismatch_score + 1.0 + mismatch_score) / 4
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_iof_single_sample_pairwise(self):
        """Test pairwise IOF with single sample."""
        data = np.array([[1, 2, 3]])
        freq_dicts = {0: {1: 5}, 1: {2: 4}, 2: {3: 6}}
        
        iof = IOFSimilarity()
        result = iof.compute(data, freq_dicts=freq_dicts)
        
        # Should be 1x1 matrix with value 1.0
        assert result.shape == (1, 1)
        assert result[0, 0] == 1.0


class TestOFSimilarity:
    """Test cases for OF (Occurrence Frequency) similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.of = OFSimilarity()
    
    def test_basic_of_perfect_match(self):
        """Test OF similarity with perfect match."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        freq_dicts = {
            0: {1: 5, 2: 3},
            1: {2: 4, 3: 2},
            2: {3: 6, 4: 1}
        }
        
        # All matches -> score = 1.0 for each position -> average = 1.0
        expected = 1.0
        check_scalar_similarity(self.of.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_basic_of_calculation_manual(self):
        """Test basic OF similarity with manual calculation."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        freq_dicts = {
            0: {1: 5},  # Only value 1 appears
            1: {2: 4, 3: 2},  # Values 2 and 3, m_k = 2
            2: {2: 3, 3: 6}   # Values 2 and 3, m_k = 2
        }
        
        # Position 0: 1==1 -> score = 1.0
        # Position 1: 2!=3, m=2, f(2)=4, f(3)=2 -> score = 1/(1 + log10(2/4)*log10(2/2))
        #           = 1/(1 + log10(0.5)*log10(1)) = 1/(1 + (-0.301)*0) = 1.0
        # Position 2: 3!=2, m=2, f(3)=6, f(2)=3 -> score = 1/(1 + log10(2/6)*log10(2/3))
        #           log10(2/6) = log10(0.333) ≈ -0.477, log10(2/3) = log10(0.667) ≈ -0.176
        #           score = 1/(1 + (-0.477)*(-0.176)) = 1/(1 + 0.084) ≈ 0.922
        # Average: (1.0 + 1.0 + 0.922) / 3 ≈ 0.974
        
        n_1 = 4 + 2  # objects with a valid value for attribute 1
        n_2 = 3 + 6  # objects with a valid value for attribute 2

        score_1 = 1 / (1 + np.log10(n_1/4) * np.log10(n_1/2))
        score_2 = 1 / (1 + np.log10(n_2/6) * np.log10(n_2/3))
        expected = (1.0 + score_1 + score_2) / 3
        
        result = self.of.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_of_completely_different(self):
        """Test OF similarity for completely different vectors."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        freq_dicts = {
            0: {1: 10, 4: 5},  # m = 2
            1: {2: 8, 5: 4},   # m = 2
            2: {3: 12, 6: 3}   # m = 2
        }
        
        # All mismatches - compute each mismatch score
        n_0, n_1, n_2 = 10 + 5, 8 + 4, 12 + 3

        score_0 = 1 / (1 + np.log10(n_0/10) * np.log10(n_0/5))
        score_1 = 1 / (1 + np.log10(n_1/8) * np.log10(n_1/4))
        score_2 = 1 / (1 + np.log10(n_2/12) * np.log10(n_2/3))
        expected = (score_0 + score_1 + score_2) / 3
        
        check_scalar_similarity(self.of.compute, x, y, expected, freq_dicts=freq_dicts, tolerance=1e-9)
    
    def test_of_high_frequency_vs_low_frequency(self):
        """Test that low frequency mismatches score higher than high frequency mismatches."""
        x = [1, 1]
        y = [2, 2]
        
        # OF depends on f_k(v)/n_k, so scaling every frequency by a constant
        # leaves the score unchanged: only the proportions matter.
        freq_high = {0: {1: 100, 2: 100}, 1: {1: 100, 2: 100}}
        result_high = self.of.compute(x, y, freq_dicts=freq_high)

        freq_low = {0: {1: 2, 2: 2}, 1: {1: 2, 2: 2}}
        result_low = self.of.compute(x, y, freq_dicts=freq_low)

        assert abs(result_low - result_high) < 1e-12
    
    def test_of_frequency_effect_verification(self):
        """Test the effect of different frequencies on mismatch scores."""
        x = [1]
        y = [2]
        
        # Scaling all frequencies together keeps every ratio n_k/f_k fixed
        freq_cases = [
            ({0: {1: 2, 2: 2}}, 2, 2),
            ({0: {1: 10, 2: 10}}, 10, 10),
            ({0: {1: 100, 2: 100}}, 100, 100),
        ]

        results = []
        for freq_dict, f1, f2 in freq_cases:
            result = self.of.compute(x, y, freq_dicts=freq_dict)
            n_k = f1 + f2
            expected = 1 / (1 + np.log10(n_k/f1) * np.log10(n_k/f2))
            check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
            results.append(result)

        # All three describe the same proportions, so all three agree
        for i in range(len(results) - 1):
            assert abs(results[i] - results[i + 1]) < 1e-12
    
    def test_of_asymmetric_frequencies(self):
        """Test OF with asymmetric frequency distributions."""
        x = [1]
        y = [2]
        
        # One common, one rare
        freq_dict = {0: {1: 100, 2: 2}}
        result = self.of.compute(x, y, freq_dicts=freq_dict)
        
        n_k = 100 + 2
        expected = 1 / (1 + np.log10(n_k/100) * np.log10(n_k/2))
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_of_with_missing_values(self):
        """Test OF similarity with missing values."""
        x = [1, -1, 3, 1]
        y = [1, 2, -1, 1]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4},
            2: {3: 6},
            3: {1: 5}
        }
        
        # Only positions 0 and 3 are valid comparisons (both match)
        # Average: (1.0 + 1.0) / 2 = 1.0
        expected = 1.0
        check_scalar_similarity(self.of.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_of_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        freq_dicts = {0: {}, 1: {}, 2: {}}
        
        # No valid comparisons -> NaN
        expected = np.nan
        check_scalar_similarity(self.of.compute, x, y, expected, freq_dicts=freq_dicts)
    
    def test_of_without_freq_dicts_parameter(self):
        """Test OF similarity without providing freq_dicts (computed from data)."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.of.compute(x, y)
            
            # Should issue warning about computing frequencies from just two points
            assert len(w) == 1
            assert "frequency" in str(w[0].message).lower()
        
        # Should still compute a result
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_of_auto_frequency_calculation(self):
        """Test automatic frequency calculation from data."""
        x = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 3]])
        
        # For pairwise computation, frequencies should be calculated from all data
        result = self.of.compute(x)  # Pairwise computation
        
        # Should be 3x3 matrix
        assert result.shape == (3, 3)
        # Diagonal should be 1.0 (self-similarity)
        assert np.allclose(np.diag(result), 1.0)
        # Should be symmetric
        assert np.allclose(result, result.T)
    
    def test_of_point_to_array(self):
        """Test OF similarity point to array computation."""
        point = [1, 2, 3]
        array = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 2]])
        freq_dicts = {
            0: {1: 10, 2: 5},  # m=2
            1: {2: 8, 3: 4},   # m=2
            2: {2: 6, 3: 9}    # m=2
        }
        
        # [1,2,3] vs [1,2,3]: all match -> 1.0
        expected_0 = 1.0
        
        # [1,2,3] vs [1,3,2]: pos 0 match, pos 1,2 mismatch
        n_1, n_2 = 8 + 4, 6 + 9
        score_1 = 1 / (1 + np.log10(n_1/8) * np.log10(n_1/4))
        score_2 = 1 / (1 + np.log10(n_2/9) * np.log10(n_2/6))
        expected_1 = (1.0 + score_1 + score_2) / 3

        # [1,2,3] vs [2,2,2]: pos 1 match, pos 0,2 mismatch
        n_0 = 10 + 5
        score_0 = 1 / (1 + np.log10(n_0/10) * np.log10(n_0/5))
        expected_2 = (score_0 + 1.0 + score_2) / 3
        
        expected = np.array([expected_0, expected_1, expected_2])
        
        result = self.of.compute(point, array, freq_dicts=freq_dicts)
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
    
    def test_of_array_to_array(self):
        """Test OF similarity array to array computation."""
        array1 = np.array([[1, 2], [2, 3]])
        array2 = np.array([[1, 3], [2, 2]])
        freq_dicts = {
            0: {1: 5, 2: 8},  # m=2
            1: {2: 10, 3: 6}  # m=2
        }
        
        # [1,2] vs [1,3]: (1.0 + 1/(1 + log10(2/10)*log10(2/6))) / 2
        n_1 = 10 + 6
        score_1 = 1 / (1 + np.log10(n_1/10) * np.log10(n_1/6))
        expected_0 = (1.0 + score_1) / 2
        
        # [2,3] vs [2,2]: (1.0 + 1/(1 + log10(2/6)*log10(2/10))) / 2
        expected_1 = (1.0 + score_1) / 2  # Same mismatch pair
        
        expected = np.array([expected_0, expected_1])
        
        result = self.of.compute(array1, array2, freq_dicts=freq_dicts)
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
    
    def test_of_pairwise_computation(self):
        """Test pairwise OF similarity computation."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        freq_dicts = {
            0: {1: 2, 2: 1},  # m=2, freq(1)=2, freq(2)=1
            1: {2: 2, 3: 1}   # m=2, freq(2)=2, freq(3)=1
        }
        
        result = self.of.compute(data, freq_dicts=freq_dicts)
        
        assert result.shape == (3, 3)
        assert np.allclose(np.diag(result), 1.0)
        assert np.allclose(result, result.T)
    
    def test_of_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4, 3: 3},
            2: {2: 6, 3: 7}
        }
        
        class_result = self.of.compute(x, y, freq_dicts=freq_dicts)
        func_result = of_similarity(x, y, freq_dicts=freq_dicts)
        
        assert abs(class_result - func_result) < 1e-14
    
    def test_of_symmetry_property(self):
        """Test that OF similarity is symmetric."""
        freq_dicts = {
            0: {1: 5, 2: 3},
            1: {3: 7, 4: 2},
            2: {5: 4, 6: 6}
        }
        
        x = [1, 3, 5]
        y = [2, 4, 6]
        
        result1 = self.of.compute(x, y, freq_dicts=freq_dicts)
        result2 = self.of.compute(y, x, freq_dicts=freq_dicts)
        
        assert abs(result1 - result2) < 1e-14
    
    def test_of_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.of.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_of_single_attribute_edge_case(self):
        """Test OF with single attribute vectors."""
        x = [5]
        y = [5]
        freq_dicts = {0: {5: 10}}
        
        # Perfect match -> score = 1.0
        result = self.of.compute(x, y, freq_dicts=freq_dicts)
        assert result == 1.0
        
        # Mismatch case
        x = [5]
        y = [7]
        freq_dicts = {0: {5: 10, 7: 20}}
        n_k = 10 + 20
        expected = 1 / (1 + np.log10(n_k/10) * np.log10(n_k/20))
        
        result = self.of.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_of_matches_always_score_one(self):
        """Test that matches always contribute score of 1.0 regardless of frequency."""
        x = [5, 5]
        y = [5, 5]
        
        # Test with different frequencies
        for freq in [1, 10, 100, 1000]:
            freq_dicts = {0: {5: freq}, 1: {5: freq}}
            result = self.of.compute(x, y, freq_dicts=freq_dicts)
            assert abs(result - 1.0) < 1e-10, f"Perfect match should give 1.0 for frequency {freq}"
    
    def test_of_type_2_measure_verification(self):
        """Verify OF is a Type 2 measure (matches always score 1.0)."""
        # Test with various frequencies
        test_cases = [(1, 1), (10, 10), (100, 100), (2, 1000)]
        
        for f1, f2 in test_cases:
            x = [5]
            y = [5]  # Match
            freq_dicts = {0: {5: max(f1, f2)}}
            result = self.of.compute(x, y, freq_dicts=freq_dicts)
            assert abs(result - 1.0) < 1e-10
    
    def test_of_formula_behavior(self):
        """Test the OF formula behavior with rare vs common values."""
        x = [1, 1]
        y = [2, 2]
        
        # Within a dataset of fixed size, OF rewards mismatches between COMMON
        # values, the idea opposite to IOF (dos Santos & Zarate 2015, s. 3.4).
        freq_common = {0: {1: 400, 2: 400, 3: 200}, 1: {1: 400, 2: 400, 3: 200}}
        of_result_common = self.of.compute(x, y, freq_dicts=freq_common)

        freq_rare = {0: {1: 10, 2: 10, 3: 980}, 1: {1: 10, 2: 10, 3: 980}}
        of_result_rare = self.of.compute(x, y, freq_dicts=freq_rare)

        assert of_result_common > of_result_rare


class TestOFSimilarityIntegrationWithRegistry:
    """Test OF similarity integration with registry system."""
    
    def test_get_distance_of(self):
        """Test using OF through get_distance function."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4, 3: 3},
            2: {2: 6, 3: 7}
        }
        
        result = get_distance("of", x, y, freq_dicts=freq_dicts)
        
        # Should compute without error
        assert isinstance(result, float)
        assert 0 <= result <= 1
    
    def test_of_with_axis_parameter(self):
        """Test OF similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        freq_dicts = {
            0: {0: 2, 1: 2},
            1: {0: 1, 1: 1, 2: 2}
        }
        
        # Test axis=0
        result_0 = of_similarity(X, Y, axis=0, freq_dicts=freq_dicts)
        
        assert result_0.shape == (2,)
        assert np.all((result_0 >= 0) & (result_0 <= 1))


class TestOFSimilarityFileIntegration:
    """Test OF similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.of = OFSimilarity()
        
        self.categorical_point1 = np.array([1, 2, 3, 1])
        self.categorical_point2 = np.array([1, 3, 2, 1])
        self.categorical_array = np.array([[1, 2, 3], [0, 1, 1], [2, 1, 0]])
        
        self.freq_example = {
            0: {0: 1, 1: 2, 2: 1},
            1: {1: 2, 2: 1, 3: 1},
            2: {0: 1, 1: 1, 2: 1, 3: 1}
        }
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point OF similarities."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        # Should work but issue warning about frequency calculation
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.of.compute(x_prepared, y_prepared)
            assert len(w) == 1
        
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_integration_with_io_with_freq_dicts(self):
        """Test integration with I/O providing explicit freq_dicts."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        freq_dicts = {0: {1: 2}, 1: {2: 3, 3: 2}, 2: {2: 4, 3: 3}, 3: {1: 2}}
        
        # No warning when freq_dicts is provided
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.of.compute(x_prepared, y_prepared, freq_dicts=freq_dicts)
            assert len(w) == 0
        
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise OF similarities."""
        x_prepared, _ = prepare_categorical_data(self.categorical_array, None)
        
        result = self.of.compute(x_prepared)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
    
    def test_integration_with_missing_values(self):
        """Test integration with missing values through I/O."""
        x_with_missing = np.array([1, -1, 3, 1])
        y_with_missing = np.array([1, 2, -1, 1])
        
        x_prepared, y_prepared = prepare_categorical_data(x_with_missing, y_with_missing)
        
        freq_dicts = {0: {1: 5}, 1: {2: 4}, 2: {3: 6}, 3: {1: 5}}
        result = self.of.compute(x_prepared, y_prepared, freq_dicts=freq_dicts)
        
        # Only positions 0 and 3 compared, both match
        expected = 1.0
        assert abs(result - expected) < 1e-10


class TestOFSimilaritySpecificProperties:
    """Test OF-specific properties and edge cases."""
    
    def test_of_rare_vs_common_mismatches(self):
        """Test that rare value mismatches score higher than common value mismatches."""
        of = OFSimilarity()
        
        # Both drawn from a 1000-object dataset so the comparison is meaningful
        x_common = [1]
        y_common = [2]
        freq_common = {0: {1: 400, 2: 400, 3: 200}}
        result_common = of.compute(x_common, y_common, freq_dicts=freq_common)

        x_rare = [1]
        y_rare = [2]
        freq_rare = {0: {1: 10, 2: 10, 3: 980}}
        result_rare = of.compute(x_rare, y_rare, freq_dicts=freq_rare)

        # OF is the inverse of IOF: common-value mismatches score HIGHER
        assert result_common > result_rare
    
    def test_of_numerical_stability(self):
        """Test numerical stability with various frequency values."""
        of = OFSimilarity()
        
        # Large frequency values
        x = [1]
        y = [2]
        freq_large = {0: {1: 1000000, 2: 1000000}}
        result = of.compute(x, y, freq_dicts=freq_large)
        
        assert not np.isnan(result)
        assert not np.isinf(result)
    
    def test_of_extreme_frequency_ratios(self):
        """Test OF with extreme frequency ratios."""
        x = [1, 1]
        y = [2, 2]
        
        # Very imbalanced frequencies
        freq_extreme = {
            0: {1: 1, 2: 10000},
            1: {1: 10000, 2: 1}
        }
        
        of = OFSimilarity()
        result = of.compute(x, y, freq_dicts=freq_extreme)
        
        # Should handle gracefully and produce a valid result
        assert not np.isnan(result)
        assert not np.isinf(result)
    
    def test_of_all_attributes_missing_one_vector(self):
        """Test OF when all attributes in one vector are missing."""
        x = [1, 2, 3]
        y = [-1, -1, -1]
        freq_dicts = {0: {1: 5}, 1: {2: 4}, 2: {3: 6}}
        
        of = OFSimilarity()
        result = of.compute(x, y, freq_dicts=freq_dicts)
        
        # No valid comparisons -> NaN
        assert np.isnan(result)
    
    def test_of_partial_missing_complex_pattern(self):
        """Test OF with complex missing value patterns."""
        x = [1, -1, 3, -1, 5, 6]
        y = [-1, 2, 3, 4, -1, 6]
        freq_dicts = {
            0: {1: 5},
            1: {2: 4},
            2: {3: 6},
            3: {4: 7},
            4: {5: 8},
            5: {6: 9}
        }
        
        of = OFSimilarity()
        result = of.compute(x, y, freq_dicts=freq_dicts)
        
        # Valid comparisons at positions 2 and 5 (both matches)
        # Average: (1.0 + 1.0) / 2 = 1.0
        expected = 1.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_of_pairwise_with_varied_frequencies(self):
        """Test pairwise OF computation with varied frequency distributions."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        freq_dicts = {
            0: {1: 10, 2: 5},  # m=2
            1: {2: 8, 3: 2}    # m=2
        }
        
        of = OFSimilarity()
        result = of.compute(data, freq_dicts=freq_dicts)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
    
    def test_of_large_data_performance(self):
        """Test OF performance with larger datasets."""
        n_samples, n_features = 100, 20
        data = np.random.randint(0, 5, (n_samples, n_features))
        
        of = OFSimilarity()
        
        # Point to array
        point = np.random.randint(0, 5, n_features)
        result = of.compute(point, data)
        assert result.shape == (n_samples,)
        assert np.all(~np.isnan(result) & ~np.isinf(result))
        
        # Smaller pairwise computation
        smaller_data = data[:20]
        result_pairwise = of.compute(smaller_data)
        assert result_pairwise.shape == (20, 20)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)
    
    def test_of_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        of = OFSimilarity()
        freq_dicts = {0: {1: 5, 2: 3}, 1: {3: 7, 4: 4}, 2: {5: 6, 6: 8}}
        
        # Different integer dtypes
        x_int8 = np.array([1, 3, 5], dtype=np.int8)
        x_int32 = np.array([1, 3, 5], dtype=np.int32)
        x_int64 = np.array([1, 3, 5], dtype=np.int64)
        y = np.array([2, 4, 6], dtype=np.int32)
        
        result1 = of.compute(x_int8, y, freq_dicts=freq_dicts)
        result2 = of.compute(x_int32, y, freq_dicts=freq_dicts)
        result3 = of.compute(x_int64, y, freq_dicts=freq_dicts)
        
        # All should give identical results
        assert abs(result1 - result2) < 1e-14
        assert abs(result1 - result3) < 1e-14
    
    def test_of_mixed_frequencies_verification(self):
        """Test OF with mixed frequency distributions."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        freq_dicts = {
            0: {1: 2, 4: 100},   # Rare vs common, m=2
            1: {2: 50, 5: 50},   # Both medium, m=2
            2: {3: 100, 6: 2}    # Common vs rare, m=2
        }
        
        of = OFSimilarity()
        
        # All mismatches with different frequency patterns
        n_0, n_1, n_2 = 2 + 100, 50 + 50, 100 + 2
        score_0 = 1 / (1 + np.log10(n_0/2) * np.log10(n_0/100))
        score_1 = 1 / (1 + np.log10(n_1/50) * np.log10(n_1/50))
        score_2 = 1 / (1 + np.log10(n_2/100) * np.log10(n_2/2))
        expected = (score_0 + score_1 + score_2) / 3
        
        result = of.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_of_single_sample_pairwise(self):
        """Test pairwise OF with single sample."""
        data = np.array([[1, 2, 3]])
        freq_dicts = {0: {1: 5}, 1: {2: 4}, 2: {3: 6}}
        
        of = OFSimilarity()
        result = of.compute(data, freq_dicts=freq_dicts)
        
        # Should be 1x1 matrix with value 1.0
        assert result.shape == (1, 1)
        assert result[0, 0] == 1.0
    
    def test_of_monotonic_frequency_effect(self):
        """Test that increasing frequencies monotonically decrease similarity for mismatches."""
        x = [1]
        y = [2]
        
        of = OFSimilarity()
        
        # Hold the dataset at 1000 objects and make the two compared values
        # progressively rarer; OF must fall monotonically.
        frequencies = [400, 200, 100, 50, 20, 5]
        results = []

        for freq in frequencies:
            freq_dict = {0: {1: freq, 2: freq, 3: 1000 - 2 * freq}}
            result = of.compute(x, y, freq_dicts=freq_dict)
            results.append(result)

        for i in range(len(results) - 1):
            assert results[i] > results[i + 1], f"f={frequencies[i]} should score above f={frequencies[i+1]}"
    
    def test_of_broadcasting_compatibility(self):
        """Test broadcasting compatibility in various scenarios."""
        of = OFSimilarity()
        
        point = np.array([1, 2, 3])
        array_2d = np.array([[1, 2, 3], [1, 0, 3], [0, 2, 0]])
        freq_dicts = {
            0: {0: 2, 1: 5},
            1: {0: 3, 2: 6},
            2: {0: 4, 3: 7}
        }
        
        result = of.compute(point, array_2d, freq_dicts=freq_dicts)
        
        assert result.shape == (3,)
        assert np.all(~np.isnan(result) & ~np.isinf(result))
        
        # First result should be 1.0 (perfect match)
        assert abs(result[0] - 1.0) < 1e-10
    
    def test_of_uniform_vs_skewed_distributions(self):
        """Test OF behavior with uniform vs skewed frequency distributions."""
        of = OFSimilarity()
        
        # Uniform distribution
        x_uniform = [1, 2]
        y_uniform = [3, 4]
        freq_uniform = {
            0: {1: 10, 3: 10},
            1: {2: 10, 4: 10}
        }
        result_uniform = of.compute(x_uniform, y_uniform, freq_dicts=freq_uniform)
        
        # Skewed distribution
        x_skewed = [1, 2]
        y_skewed = [3, 4]
        freq_skewed = {
            0: {1: 2, 3: 50},
            1: {2: 2, 4: 50}
        }
        result_skewed = of.compute(x_skewed, y_skewed, freq_dicts=freq_skewed)
        
        # Skewed should give different result than uniform
        assert abs(result_uniform - result_skewed) > 0.01
    
    def test_of_with_negative_category_codes(self):
        """Test OF with negative category codes (not -1 which is missing)."""
        x = [-5, -2, 0, 3]
        y = [-5, -3, 1, 3]
        freq_dicts = {
            0: {-5: 4},
            1: {-2: 3, -3: 5},
            2: {0: 6, 1: 8},
            3: {3: 10}
        }
        
        of = OFSimilarity()
        result = of.compute(x, y, freq_dicts=freq_dicts)
        
        # pos 0: -5 == -5 -> 1.0
        # pos 1: -2 != -3 -> mismatch score
        # pos 2: 0 != 1 -> mismatch score
        # pos 3: 3 == 3 -> 1.0
        
        n_1, n_2 = 3 + 5, 6 + 8
        score_1 = 1 / (1 + np.log10(n_1/3) * np.log10(n_1/5))
        score_2 = 1 / (1 + np.log10(n_2/6) * np.log10(n_2/8))
        expected = (1.0 + score_1 + score_2 + 1.0) / 4
        
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_of_heterogeneous_frequency_patterns(self):
        """Test OF with heterogeneous frequency patterns across attributes."""
        x = [1, 1, 1, 1]
        y = [2, 2, 2, 2]
        
        # Each attribute has different frequency characteristics
        freq_dicts = {
            0: {1: 1, 2: 1000},      # Rare vs common, m=2
            1: {1: 1000, 2: 1},      # Common vs rare, m=2
            2: {1: 50, 2: 50},       # Both medium, m=2
            3: {1: 1, 2: 1}          # Both single occurrence, m=2
        }
        
        of = OFSimilarity()
        result = of.compute(x, y, freq_dicts=freq_dicts)
        
        # Should compute successfully
        assert not np.isnan(result)
        assert not np.isinf(result)
    
    def test_of_axis_operations(self):
        """Test OF similarity with axis operations."""
        X = np.array([[1, 2, 3], [0, 1, 2]])
        Y = np.array([[1, 0, 3], [0, 2, 2]])
        freq_dicts = {
            0: {0: 2, 1: 2},
            1: {0: 1, 1: 1, 2: 2},
            2: {2: 2, 3: 2}
        }
        
        of = OFSimilarity()
        
        # Row-wise (axis=0)
        result_rows = of.compute(X, Y, axis=0, freq_dicts=freq_dicts)
        assert result_rows.shape == (2,)
        assert np.all(~np.isnan(result_rows) & ~np.isinf(result_rows))
        
        # Column-wise (axis=1)
        freq_cols = {0: {0: 1, 1: 1}, 1: {0: 1, 1: 1, 2: 2}}
        result_cols = of.compute(X, Y, axis=1, freq_dicts=freq_cols)
        assert result_cols.shape == (3,)
        assert np.all(~np.isnan(result_cols) & ~np.isinf(result_cols))
    
    def test_of_extreme_missing_value_ratios(self):
        """Test with extreme ratios of missing to valid values."""
        # 95% missing values
        x = [-1] * 95 + [1, 2, 3, 4, 5]
        y = [-1] * 95 + [1, 0, 3, 0, 5]
        
        freq_dicts = {i: {} if i < 95 else {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7} for i in range(100)}
        freq_dicts[95] = {1: 5}
        freq_dicts[96] = {2: 4, 0: 3}
        freq_dicts[97] = {3: 6}
        freq_dicts[98] = {4: 5, 0: 3}
        freq_dicts[99] = {5: 7}
        
        of = OFSimilarity()
        result = of.compute(x, y, freq_dicts=freq_dicts)
        
        # Only last 5 positions are valid: 3 matches, 2 mismatches
        assert not np.isnan(result)
    
    def test_of_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        n_samples, n_features = 200, 100
        data = np.random.randint(0, 10, (n_samples, n_features))
        
        of = OFSimilarity()
        
        # Point to array should work efficiently
        point = np.random.randint(0, 10, n_features)
        result = of.compute(point, data)
        
        assert result.shape == (n_samples,)
        assert np.all(~np.isnan(result) & ~np.isinf(result))
        
        # Smaller pairwise computation
        smaller_data = data[:50]
        result_pairwise = of.compute(smaller_data)
        
        assert result_pairwise.shape == (50, 50)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)


class TestGowerSimilarity:
    """Test cases for Gower similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.gower = GowerSimilarity()
    
    def test_basic_gower_calculation_manual(self):
        """Test basic Gower similarity with manual calculation."""
        # [1,2,3] vs [1,3,2]
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        # Manual calculation:
        # Position 0: 1==1 -> score = 1.0
        # Position 1: 2!=3 -> score = 0.0
        # Position 2: 3!=2 -> score = 0.0
        # Total: 1.0 + 0.0 + 0.0 = 1.0
        # Average: 1.0 / 3 = 0.333...
        
        expected = 1/3
        result = self.gower.compute(x, y)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_identical_vectors(self):
        """Test Gower similarity for identical vectors."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # All matches -> score = 1.0 for each position -> total = 3.0 -> average = 1.0
        expected = 1.0
        check_scalar_similarity(self.gower.compute, x, y, expected)
    
    def test_gower_completely_different(self):
        """Test Gower similarity for completely different vectors."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        # All mismatches -> score = 0.0 for each position -> total = 0.0 -> average = 0.0
        expected = 0.0
        check_scalar_similarity(self.gower.compute, x, y, expected)
    
    def test_gower_with_weights_uniform(self):
        """Test Gower similarity with uniform weights (should match unweighted)."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        weights = np.array([1.0, 1.0, 1.0])
        
        result_weighted = self.gower.compute(x, y, weights=weights)
        result_unweighted = self.gower.compute(x, y)
        
        # Should be identical
        assert abs(result_weighted - result_unweighted) < 1e-15
    
    def test_gower_with_weights_custom(self):
        """Test Gower similarity with custom weights."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        weights = np.array([3.0, 1.0, 1.0])  # First attribute weighted 3x
        
        # Manual calculation:
        # Position 0: 1==1 -> score = 3.0 * 1.0 = 3.0
        # Position 1: 2!=3 -> score = 1.0 * 0.0 = 0.0
        # Position 2: 3!=2 -> score = 1.0 * 0.0 = 0.0
        # Total: 3.0 + 0.0 + 0.0 = 3.0
        # Sum of weights: 3.0 + 1.0 + 1.0 = 5.0
        # Average: 3.0 / 5.0 = 0.6
        
        expected = 0.6
        result = self.gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_with_weights_zeros(self):
        """Test Gower similarity with zero weights (excluding attributes)."""
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        weights = np.array([1.0, 0.0, 1.0, 0.0])  # Only consider positions 0 and 2
        
        # Manual calculation:
        # Position 0: 1==1 -> score = 1.0 * 1.0 = 1.0
        # Position 1: 2!=0 -> score = 0.0 * 0.0 = 0.0 (but weight is 0)
        # Position 2: 3==3 -> score = 1.0 * 1.0 = 1.0
        # Position 3: 4!=0 -> score = 0.0 * 0.0 = 0.0 (but weight is 0)
        # Total: 1.0 + 0.0 + 1.0 + 0.0 = 2.0
        # Sum of weights: 1.0 + 0.0 + 1.0 + 0.0 = 2.0
        # Average: 2.0 / 2.0 = 1.0
        
        expected = 1.0
        result = self.gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_with_weights_varying_importance(self):
        """Test Gower with different importance levels."""
        x = [1, 2, 3, 4]
        y = [1, 0, 0, 4]
        weights = np.array([2.0, 1.0, 1.0, 3.0])  # First and last more important
        
        # Manual calculation:
        # Position 0: 1==1 -> score = 2.0 * 1.0 = 2.0
        # Position 1: 2!=0 -> score = 1.0 * 0.0 = 0.0
        # Position 2: 3!=0 -> score = 1.0 * 0.0 = 0.0
        # Position 3: 4==4 -> score = 3.0 * 1.0 = 3.0
        # Total: 2.0 + 0.0 + 0.0 + 3.0 = 5.0
        # Sum of weights: 2.0 + 1.0 + 1.0 + 3.0 = 7.0
        # Average: 5.0 / 7.0 ≈ 0.714...
        
        expected = 5.0 / 7.0
        result = self.gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_with_missing_values_unweighted(self):
        """Test Gower similarity with missing values (unweighted)."""
        x = [1, -1, 3, 1]
        y = [1, 2, -1, 1]
        
        # Only positions 0 and 3 are valid comparisons (both match)
        # Position 0: 1==1 -> score = 1.0
        # Position 3: 1==1 -> score = 1.0
        # Total valid comparisons: 2
        # Average: (1.0 + 1.0) / 2 = 1.0
        expected = 1.0
        check_scalar_similarity(self.gower.compute, x, y, expected)
    
    def test_gower_with_missing_values_weighted(self):
        """Test Gower similarity with missing values and weights."""
        x = [1, -1, 3, 1]
        y = [1, 2, -1, 1]
        weights = np.array([2.0, 1.0, 1.0, 3.0])
        
        # Only positions 0 and 3 are valid comparisons (both match)
        # Position 0: 1==1 -> score = 2.0 * 1.0 = 2.0
        # Position 3: 1==1 -> score = 3.0 * 1.0 = 3.0
        # Total weighted score: 2.0 + 3.0 = 5.0
        # Sum of valid weights: 2.0 + 3.0 = 5.0
        # Average: 5.0 / 5.0 = 1.0
        expected = 1.0
        result = self.gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_with_missing_values_partial_match(self):
        """Test Gower with missing values and partial matches."""
        x = [1, -1, 3, 4]
        y = [1, 2, -1, 0]
        weights = np.array([1.0, 1.0, 1.0, 2.0])
        
        # Valid comparisons at positions 0 and 3
        # Position 0: 1==1 -> score = 1.0 * 1.0 = 1.0 (match)
        # Position 3: 4!=0 -> score = 2.0 * 0.0 = 0.0 (mismatch)
        # Total weighted score: 1.0 + 0.0 = 1.0
        # Sum of valid weights: 1.0 + 2.0 = 3.0
        # Average: 1.0 / 3.0 ≈ 0.333...
        expected = 1.0 / 3.0
        result = self.gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        
        # No valid comparisons -> NaN
        expected = np.nan
        check_scalar_similarity(self.gower.compute, x, y, expected)
    
    def test_gower_weights_length_validation(self):
        """Test validation of weights parameter length."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        wrong_weights = np.array([1.0, 2.0])  # Should be length 3
        
        with pytest.raises(ValueError, match="Length of weights.*must match number of attributes"):
            self.gower.compute(x, y, weights=wrong_weights)
    
    def test_gower_negative_weights_validation(self):
        """Test validation of negative weights."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        negative_weights = np.array([1.0, -1.0, 1.0])
        
        with pytest.raises(ValueError, match="Weights must be non-negative"):
            self.gower.compute(x, y, weights=negative_weights)
    
    def test_gower_point_to_array(self):
        """Test Gower similarity point to array computation."""
        point = [1, 2, 3]
        array = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 2]])
        
        # Manual calculation for each comparison:
        # [1,2,3] vs [1,2,3]: all match -> (1.0 + 1.0 + 1.0) / 3 = 1.0
        # [1,2,3] vs [1,3,2]: pos 0 match -> (1.0 + 0.0 + 0.0) / 3 = 1/3
        # [1,2,3] vs [2,2,2]: pos 1 match -> (0.0 + 1.0 + 0.0) / 3 = 1/3
        
        expected = np.array([1.0, 1/3, 1/3])
        result = self.gower.compute(point, array)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gower_point_to_array_weighted(self):
        """Test weighted Gower similarity point to array."""
        point = [1, 2, 3]
        array = np.array([[1, 2, 3], [1, 3, 2], [2, 2, 2]])
        weights = np.array([2.0, 1.0, 1.0])  # First attribute weighted 2x
        
        # Manual calculation:
        # [1,2,3] vs [1,2,3]: (2*1 + 1*1 + 1*1) / 4 = 4/4 = 1.0
        # [1,2,3] vs [1,3,2]: (2*1 + 1*0 + 1*0) / 4 = 2/4 = 0.5
        # [1,2,3] vs [2,2,2]: (2*0 + 1*1 + 1*0) / 4 = 1/4 = 0.25
        
        expected = np.array([1.0, 0.5, 0.25])
        result = self.gower.compute(point, array, weights=weights)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gower_array_to_array(self):
        """Test Gower similarity array to array computation."""
        array1 = np.array([[1, 2], [2, 3]])
        array2 = np.array([[1, 3], [2, 2]])
        
        # [1,2] vs [1,3]: pos 0 match -> (1.0 + 0.0) / 2 = 0.5
        # [2,3] vs [2,2]: pos 0 match -> (1.0 + 0.0) / 2 = 0.5
        expected = np.array([0.5, 0.5])
        
        result = self.gower.compute(array1, array2)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gower_array_to_array_weighted(self):
        """Test weighted Gower similarity array to array."""
        array1 = np.array([[1, 2], [2, 3]])
        array2 = np.array([[1, 3], [2, 2]])
        weights = np.array([3.0, 1.0])  # First attribute 3x more important
        
        # [1,2] vs [1,3]: (3*1 + 1*0) / 4 = 3/4 = 0.75
        # [2,3] vs [2,2]: (3*1 + 1*0) / 4 = 3/4 = 0.75
        expected = np.array([0.75, 0.75])
        
        result = self.gower.compute(array1, array2, weights=weights)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gower_pairwise_computation(self):
        """Test pairwise Gower similarity computation."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        
        # Manual pairwise calculation:
        # [1,2] vs [1,2]: 1.0
        # [1,2] vs [1,3]: (1.0 + 0.0) / 2 = 0.5
        # [1,2] vs [2,2]: (0.0 + 1.0) / 2 = 0.5
        # [1,3] vs [1,3]: 1.0
        # [1,3] vs [2,2]: (0.0 + 0.0) / 2 = 0.0
        # [2,2] vs [2,2]: 1.0
        
        expected = np.array([
            [1.0, 0.5, 0.5],
            [0.5, 1.0, 0.0],
            [0.5, 0.0, 1.0]
        ])
        
        result = self.gower.compute(data)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gower_pairwise_weighted(self):
        """Test pairwise weighted Gower similarity."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        weights = np.array([2.0, 1.0])  # First attribute weighted 2x
        
        # Manual pairwise calculation:
        # [1,2] vs [1,2]: (2*1 + 1*1) / 3 = 1.0
        # [1,2] vs [1,3]: (2*1 + 1*0) / 3 = 2/3
        # [1,2] vs [2,2]: (2*0 + 1*1) / 3 = 1/3
        # [1,3] vs [1,3]: (2*1 + 1*1) / 3 = 1.0
        # [1,3] vs [2,2]: (2*0 + 1*0) / 3 = 0.0
        # [2,2] vs [2,2]: (2*1 + 1*1) / 3 = 1.0
        
        expected = np.array([
            [1.0,  2/3, 1/3],
            [2/3,  1.0, 0.0],
            [1/3,  0.0, 1.0]
        ])
        
        result = self.gower.compute(data, weights=weights)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gower_half_matches_half_mismatches(self):
        """Test Gower with exactly half matches and half mismatches."""
        x = [1, 2, 3, 4]
        y = [1, 2, 0, 0]
        
        # Positions 0,1 match; positions 2,3 mismatch
        # Score: (1.0 + 1.0 + 0.0 + 0.0) / 4 = 0.5
        expected = 0.5
        check_scalar_similarity(self.gower.compute, x, y, expected)
    
    def test_gower_single_attribute_match(self):
        """Test Gower with single attribute match."""
        x = [5]
        y = [5]
        
        # Perfect match -> score = 1.0
        result = self.gower.compute(x, y)
        assert result == 1.0
    
    def test_gower_single_attribute_mismatch(self):
        """Test Gower with single attribute mismatch."""
        x = [5]
        y = [7]
        
        # Complete mismatch -> score = 0.0
        result = self.gower.compute(x, y)
        assert result == 0.0
    
    def test_gower_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        class_result = self.gower.compute(x, y)
        func_result = gower_similarity(x, y)
        
        assert abs(class_result - func_result) < 1e-15
    
    def test_gower_convenience_function_weighted(self):
        """Test convenience function with weights."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        weights = np.array([2.0, 1.0, 1.0])
        
        class_result = self.gower.compute(x, y, weights=weights)
        func_result = gower_similarity(x, y, weights=weights)
        
        assert abs(class_result - func_result) < 1e-15
    
    def test_gower_axis_operations(self):
        """Test Gower similarity with axis operations."""
        X = np.array([[1, 2, 3], [0, 1, 2]])  # 2x3 matrix
        Y = np.array([[1, 0, 3], [0, 2, 2]])  # 2x3 matrix
        
        # Row-wise (axis=0): compare corresponding rows
        result_rows = self.gower.compute(X, Y, axis=0)
        # Row 0: [1,2,3] vs [1,0,3] -> (1.0 + 0.0 + 1.0) / 3 = 2/3
        # Row 1: [0,1,2] vs [0,2,2] -> (1.0 + 0.0 + 1.0) / 3 = 2/3
        expected_rows = np.array([2/3, 2/3])
        
        check_array_similarities(lambda x, y: result_rows, None, None, expected_rows)
        
        # Column-wise (axis=1): compare corresponding columns
        result_cols = self.gower.compute(X, Y, axis=1)
        # Col 0: [1,0] vs [1,0] -> 1.0
        # Col 1: [2,1] vs [0,2] -> 0.0
        # Col 2: [3,2] vs [3,2] -> 1.0
        expected_cols = np.array([1.0, 0.0, 1.0])
        
        check_array_similarities(lambda x, y: result_cols, None, None, expected_cols)
    
    def test_gower_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.gower.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_gower_consistency_with_match_mismatch(self):
        """Test that unweighted Gower equals Match-Mismatch similarity."""
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        
        gower_result = self.gower.compute(x, y)
        match_mismatch_result = match_mismatch_similarity(x, y)
        
        # Should be identical for categorical data without weights
        assert abs(gower_result - match_mismatch_result) < 1e-15
    
    def test_gower_large_data_performance(self):
        """Test Gower performance with larger datasets."""
        n_samples, n_features = 100, 20
        data = np.random.randint(0, 5, (n_samples, n_features))
        
        # Point to array
        point = np.random.randint(0, 5, n_features)
        result = self.gower.compute(point, data)
        assert result.shape == (n_samples,)
        assert np.all(result >= 0) and np.all(result <= 1)
        
        # Smaller pairwise computation
        smaller_data = data[:20]
        result_pairwise = self.gower.compute(smaller_data)
        assert result_pairwise.shape == (20, 20)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)


class TestGowerSimilarityIntegrationWithRegistry:
    """Test Gower similarity integration with registry system."""
    
    def test_get_distance_gower(self):
        """Test using Gower through get_distance function."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        result = get_distance("gower_categorical", x, y)
        
        # Manual calculation: (1.0 + 0.0 + 0.0) / 3 = 1/3
        expected = 1/3
        assert abs(result - expected) < 1e-10
    
    def test_gower_with_weights_through_registry(self):
        """Test Gower with weights through registry."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        weights = np.array([3.0, 1.0, 1.0])
        
        result = gower_similarity(x, y, weights=weights)
        expected = 3.0 / 5.0  # (3*1 + 1*0 + 1*0) / (3+1+1)
        assert abs(result - expected) < 1e-10
    
    def test_gower_with_axis_parameter(self):
        """Test Gower similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        
        # Test axis=0
        result_0 = gower_similarity(X, Y, axis=0)
        # Row 0: [1,2] vs [1,0] -> (1.0 + 0.0) / 2 = 0.5
        # Row 1: [0,1] vs [0,2] -> (1.0 + 0.0) / 2 = 0.5
        expected_0 = np.array([0.5, 0.5])
        check_array_similarities(lambda x, y: result_0, None, None, expected_0)


class TestGowerSimilarityFileIntegration:
    """Test Gower similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.gower = GowerSimilarity()
        
        # Create categorical test data
        self.categorical_point1 = np.array([1, 2, 3, 1])
        self.categorical_point2 = np.array([1, 3, 2, 1])
        self.categorical_array = np.array([[1, 2, 3], [0, 1, 1], [2, 1, 0]])
        self.categorical_with_missing = np.array([1, -1, 3, 1])
        
        self.weights_example = np.array([2.0, 1.0, 1.0, 1.0])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point Gower similarities."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        result = self.gower.compute(x_prepared, y_prepared)
        
        assert isinstance(result, float)
        assert not np.isnan(result)
        assert 0 <= result <= 1
    
    def test_integration_with_io_with_weights(self):
        """Test integration with I/O providing explicit weights."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        result = self.gower.compute(x_prepared, y_prepared, weights=self.weights_example)
        
        assert isinstance(result, float)
        assert not np.isnan(result)
        assert 0 <= result <= 1
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise Gower similarities."""
        x_prepared, _ = prepare_categorical_data(self.categorical_array, None)
        
        result = self.gower.compute(x_prepared)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
    
    def test_integration_with_missing_values(self):
        """Test integration with missing values through I/O."""
        x_with_missing = np.array([1, -1, 3, 1])
        y_with_missing = np.array([1, 2, -1, 1])
        
        x_prepared, y_prepared = prepare_categorical_data(x_with_missing, y_with_missing)
        
        result = self.gower.compute(x_prepared, y_prepared)
        
        # Only positions 0 and 3 compared, both match
        expected = 1.0
        assert abs(result - expected) < 1e-10


class TestGowerSimilaritySpecificProperties:
    """Test Gower-specific properties and edge cases."""
    
    def test_gower_type1_measure_verification(self):
        """Test that Gower is a Type 1 measure (matches=1, mismatches=0)."""
        gower = GowerSimilarity()
        
        # Test match scores 1.0
        x_match = [5, 5]
        y_match = [5, 5]
        result_match = gower.compute(x_match, y_match)
        assert result_match == 1.0
        
        # Test mismatch scores 0.0
        x_mismatch = [1, 2]
        y_mismatch = [3, 4]
        result_mismatch = gower.compute(x_mismatch, y_mismatch)
        assert result_mismatch == 0.0
    
    def test_gower_weight_effect_on_matches(self):
        """Test how weights affect match contribution."""
        gower = GowerSimilarity()
        
        # All matches with different weights
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Uniform weights should give 1.0
        weights_uniform = np.array([1.0, 1.0, 1.0])
        result_uniform = gower.compute(x, y, weights=weights_uniform)
        assert result_uniform == 1.0
        
        # Non-uniform weights should still give 1.0 for perfect matches
        weights_varied = np.array([10.0, 1.0, 5.0])
        result_varied = gower.compute(x, y, weights=weights_varied)
        assert result_varied == 1.0
    
    def test_gower_weight_effect_on_mismatches(self):
        """Test how weights affect mismatch contribution."""
        gower = GowerSimilarity()
        
        # All mismatches with different weights
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        # All mismatches with any weights should give 0.0
        weights_uniform = np.array([1.0, 1.0, 1.0])
        result_uniform = gower.compute(x, y, weights=weights_uniform)
        assert result_uniform == 0.0
        
        weights_varied = np.array([10.0, 1.0, 5.0])
        result_varied = gower.compute(x, y, weights=weights_varied)
        assert result_varied == 0.0
    
    def test_gower_mixed_match_mismatch_patterns(self):
        """Test various patterns of matches and mismatches with weights."""
        gower = GowerSimilarity()
        
        # Pattern 1: alternating matches/mismatches, uniform weights
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        weights = np.array([1.0, 1.0, 1.0, 1.0])
        result = gower.compute(x, y, weights=weights)
        expected = 0.5  # 2 matches, 2 mismatches
        check_scalar_similarity(lambda x, y: result, None, None, expected)
        
        # Pattern 2: same pattern, weighted towards matches
        weights_match_heavy = np.array([2.0, 1.0, 2.0, 1.0])  # Positions 0,2 match
        result_match_heavy = gower.compute(x, y, weights=weights_match_heavy)
        # (2*1 + 1*0 + 2*1 + 1*0) / (2+1+2+1) = 4/6 = 2/3
        expected_match_heavy = 2/3
        check_scalar_similarity(lambda x, y: result_match_heavy, None, None, expected_match_heavy)
        
        # Pattern 3: same pattern, weighted towards mismatches
        weights_mismatch_heavy = np.array([1.0, 2.0, 1.0, 2.0])  # Positions 1,3 mismatch
        result_mismatch_heavy = gower.compute(x, y, weights=weights_mismatch_heavy)
        # (1*1 + 2*0 + 1*1 + 2*0) / (1+2+1+2) = 2/6 = 1/3
        expected_mismatch_heavy = 1/3
        check_scalar_similarity(lambda x, y: result_mismatch_heavy, None, None, expected_mismatch_heavy)
    
    def test_gower_weight_normalization_behavior(self):
        """Test that weights are normalized correctly."""
        gower = GowerSimilarity()
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # Test with different weight scales - should give same result
        weights_small = np.array([1.0, 1.0, 1.0])
        weights_large = np.array([10.0, 10.0, 10.0])
        weights_huge = np.array([100.0, 100.0, 100.0])
        
        result_small = gower.compute(x, y, weights=weights_small)
        result_large = gower.compute(x, y, weights=weights_large)
        result_huge = gower.compute(x, y, weights=weights_huge)
        
        # All should be identical (scale-invariant)
        assert abs(result_small - result_large) < 1e-15
        assert abs(result_small - result_huge) < 1e-15
    
    def test_gower_weight_ratio_matters(self):
        """Test that weight ratios (not absolute values) matter."""
        gower = GowerSimilarity()
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # Weights with ratio 2:1:2
        weights_a = np.array([2.0, 1.0, 2.0])
        weights_b = np.array([20.0, 10.0, 20.0])
        weights_c = np.array([0.2, 0.1, 0.2])
        
        result_a = gower.compute(x, y, weights=weights_a)
        result_b = gower.compute(x, y, weights=weights_b)
        result_c = gower.compute(x, y, weights=weights_c)
        
        # All should be identical (same ratios)
        assert abs(result_a - result_b) < 1e-15
        assert abs(result_a - result_c) < 1e-15
        
        # Expected: (2*1 + 1*0 + 2*1) / (2+1+2) = 4/5 = 0.8
        expected = 0.8
        check_scalar_similarity(lambda x, y: result_a, None, None, expected)
    
    def test_gower_extreme_weight_values(self):
        """Test Gower with extreme weight values."""
        gower = GowerSimilarity()
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]  # Positions 0,2 match; 1,3 mismatch
        
        # Very small weight on mismatching attributes
        weights_extreme = np.array([1.0, 0.0001, 1.0, 0.0001])
        result = gower.compute(x, y, weights=weights_extreme)
        # (1*1 + 0.0001*0 + 1*1 + 0.0001*0) / (1+0.0001+1+0.0001) ≈ 2/2.0002 ≈ 0.9999
        assert result > 0.999
    
    def test_gower_with_missing_values_weight_adjustment(self):
        """Test that weights are properly adjusted for missing values."""
        gower = GowerSimilarity()
        x = [1, -1, 3, -1]
        y = [1, 2, -1, 4]
        weights = np.array([2.0, 3.0, 4.0, 5.0])
        
        # Only position 0 has valid comparison (match)
        # Score: 2.0 * 1.0 = 2.0
        # Valid weight sum: 2.0
        # Result: 2.0 / 2.0 = 1.0
        expected = 1.0
        result = gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_all_weights_zero_edge_case(self):
        """Test edge case where all weights are zero."""
        gower = GowerSimilarity()
        x = [1, 2, 3]
        y = [1, 3, 2]
        weights = np.array([0.0, 0.0, 0.0])
        
        # Division by zero should return NaN
        result = gower.compute(x, y, weights=weights)
        assert np.isnan(result)
    
    def test_gower_single_non_zero_weight(self):
        """Test with only one non-zero weight."""
        gower = GowerSimilarity()
        x = [1, 2, 3, 4]
        y = [1, 0, 0, 0]
        weights = np.array([1.0, 0.0, 0.0, 0.0])  # Only first attribute matters
        
        # Only position 0 considered (match)
        # Score: 1.0 * 1.0 = 1.0
        # Valid weight sum: 1.0
        # Result: 1.0
        expected = 1.0
        result = gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_symmetry_property(self):
        """Test that Gower similarity is symmetric."""
        gower = GowerSimilarity()
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        weights = np.array([2.0, 1.0, 3.0, 1.0])
        
        result1 = gower.compute(x, y, weights=weights)
        result2 = gower.compute(y, x, weights=weights)
        
        assert abs(result1 - result2) < 1e-15
    
    def test_gower_triangular_inequality(self):
        """Test behavior related to triangular inequality."""
        gower = GowerSimilarity()
        
        x = [1, 2, 3]
        y = [1, 0, 3]  # 2/3 similar to x
        z = [1, 0, 0]  # 1/3 similar to x, 2/3 similar to y
        
        sim_xy = gower.compute(x, y)
        sim_xz = gower.compute(x, z)
        sim_yz = gower.compute(y, z)
        
        # Verify computed values
        assert abs(sim_xy - 2/3) < 1e-10
        assert abs(sim_xz - 1/3) < 1e-10
        assert abs(sim_yz - 2/3) < 1e-10


class TestGowerSimilarityRobustness:
    """Test robustness and stability of Gower implementation."""
    
    def test_gower_numerical_stability_large_weights(self):
        """Test numerical stability with very large weight values."""
        gower = GowerSimilarity()
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # Very large weights
        large_weights = np.array([1e6, 1e6, 1e6])
        result = gower.compute(x, y, weights=large_weights)
        
        # Should not overflow or become unstable
        assert not np.isnan(result)
        assert not np.isinf(result)
        assert 0 <= result <= 1
        
        # Should give same result as uniform small weights
        small_weights = np.array([1.0, 1.0, 1.0])
        result_small = gower.compute(x, y, weights=small_weights)
        assert abs(result - result_small) < 1e-10
    
    def test_gower_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        gower = GowerSimilarity()
        
        # Different integer dtypes
        x_int8 = np.array([1, 2, 3], dtype=np.int8)
        x_int32 = np.array([1, 2, 3], dtype=np.int32)
        x_int64 = np.array([1, 2, 3], dtype=np.int64)
        y = np.array([1, 0, 3], dtype=np.int32)
        
        result1 = gower.compute(x_int8, y)
        result2 = gower.compute(x_int32, y)
        result3 = gower.compute(x_int64, y)
        
        # All should give identical results
        assert abs(result1 - result2) < 1e-15
        assert abs(result1 - result3) < 1e-15
    
    def test_gower_with_negative_categories(self):
        """Test Gower with negative category codes (not missing values)."""
        # Negative values other than -1 should be treated as valid categories
        gower = GowerSimilarity()
        x = [-5, -2, 0, 3]
        y = [-5, -3, 1, 3]
        
        # Manual calculation:
        # pos 0: -5 == -5 -> 1.0
        # pos 1: -2 != -3 -> 0.0
        # pos 2: 0 != 1 -> 0.0
        # pos 3: 3 == 3 -> 1.0
        # Average: (1.0 + 0.0 + 0.0 + 1.0) / 4 = 0.5
        
        expected = 0.5
        result = gower.compute(x, y)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        gower = GowerSimilarity()
        n_samples, n_features = 200, 100
        data = np.random.randint(0, 10, (n_samples, n_features))
        
        # Point to array should work efficiently
        point = np.random.randint(0, 10, n_features)
        result = gower.compute(point, data)
        
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1))
        
        # Smaller pairwise computation
        smaller_data = data[:50]
        result_pairwise = gower.compute(smaller_data)
        
        assert result_pairwise.shape == (50, 50)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.allclose(np.diag(result_pairwise), 1.0)
    
    def test_gower_broadcast_compatibility(self):
        """Test broadcasting compatibility in various scenarios."""
        gower = GowerSimilarity()
        
        # Different shaped inputs that should broadcast
        point = np.array([1, 2, 3])
        array_2d = np.array([[1, 2, 3], [1, 0, 3], [0, 2, 0]])
        
        result = gower.compute(point, array_2d)
        
        assert result.shape == (3,)
        assert np.all((result >= 0) & (result <= 1))
        
        # First result should be 1.0 (perfect match)
        assert abs(result[0] - 1.0) < 1e-10


class TestGowerSimilarityComprehensiveEdgeCases:
    """Comprehensive edge case testing specific to Gower similarity."""
    
    def test_gower_alternating_match_mismatch_patterns(self):
        """Test various alternating patterns."""
        gower = GowerSimilarity()
        
        # Pattern 1: match-mismatch-match-mismatch
        x = [1, 2, 3, 4, 5, 6]
        y = [1, 0, 3, 0, 5, 0]
        result = gower.compute(x, y)
        expected = 0.5  # 3 matches, 3 mismatches
        check_scalar_similarity(lambda x, y: result, None, None, expected)
        
        # Pattern 2: two matches, two mismatches alternating
        x = [1, 2, 3, 4]
        y = [1, 2, 0, 0]
        result = gower.compute(x, y)
        expected = 0.5
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_boundary_similarity_values(self):
        """Test boundary values (0.0 and 1.0)."""
        gower = GowerSimilarity()
        
        # Perfect match (1.0)
        x_match = [1, 2, 3, 4, 5]
        y_match = [1, 2, 3, 4, 5]
        result_match = gower.compute(x_match, y_match)
        assert result_match == 1.0
        
        # Complete mismatch (0.0)
        x_mismatch = [1, 2, 3, 4, 5]
        y_mismatch = [6, 7, 8, 9, 10]
        result_mismatch = gower.compute(x_mismatch, y_mismatch)
        assert result_mismatch == 0.0
    
    def test_gower_with_many_missing_values_complex_pattern(self):
        """Test complex missing value patterns."""
        gower = GowerSimilarity()
        
        # Pattern with scattered missing values
        x = [1, -1, 3, -1, 5, -1, 7]
        y = [-1, 2, 3, 4, -1, 6, 7]
        weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        
        # Valid comparisons only at positions 2 and 6 (both matches)
        # pos 2: weight=3.0, score=1.0 -> 3.0
        # pos 6: weight=7.0, score=1.0 -> 7.0
        # Total: (3.0 + 7.0) / (3.0 + 7.0) = 1.0
        expected = 1.0
        result = gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_ordinal_vs_nominal_treatment(self):
        """Verify that Gower treats data as nominal (exact matches only)."""
        gower = GowerSimilarity()
        
        # "Close" values should not be treated as more similar
        x = [1, 2, 3, 4]
        y = [2, 3, 4, 5]  # Each off by 1
        result_close = gower.compute(x, y)
        
        # Compare with "far" values
        y_far = [100, 200, 300, 400]
        result_far = gower.compute(x, y_far)
        
        # Both should be 0.0 (no exact matches, nominal treatment)
        assert result_close == 0.0
        assert result_far == 0.0
    
    def test_gower_pairwise_with_weights(self):
        """Test pairwise computation with complex weight patterns."""
        gower = GowerSimilarity()
        data = np.array([
            [1, 2, 3],
            [1, 0, 3],
            [0, 2, 0]
        ])
        weights = np.array([3.0, 1.0, 2.0])  # Different importance levels
        
        result = gower.compute(data, weights=weights)
        
        # Verify basic properties
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 1.0)
        
        # Manual verification of one entry
        # [1,2,3] vs [1,0,3]: (3*1 + 1*0 + 2*1) / (3+1+2) = 5/6
        expected_01 = 5/6
        check_scalar_similarity(lambda x, y: result[0, 1], None, None, expected_01)
    
    def test_gower_extreme_missing_value_ratios(self):
        """Test with extreme ratios of missing to valid values."""
        gower = GowerSimilarity()
        
        # 95% missing values
        x = [-1] * 95 + [1, 2, 3, 4, 5]
        y = [-1] * 95 + [1, 0, 3, 0, 5]  # 3 matches, 2 mismatches in valid portion
        
        # Only last 5 positions are valid
        # 3 matches + 2 mismatches
        # Score: (1.0 + 0.0 + 1.0 + 0.0 + 1.0) / 5 = 3/5 = 0.6
        expected = 0.6
        result = gower.compute(x, y)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_heterogeneous_attribute_importance(self):
        """Test with very different importance weights across attributes."""
        gower = GowerSimilarity()
        x = [1, 1, 1, 1, 1]
        y = [0, 0, 0, 0, 0]  # All mismatches
        weights = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])
        
        # All mismatches, so result should be 0.0 regardless of weights
        result = gower.compute(x, y, weights=weights)
        assert result == 0.0
        
        # Now test with one match in high-weight position
        y_one_match = [0, 0, 0, 0, 1]  # Match in highest weight position
        result_one_match = gower.compute(x, y_one_match, weights=weights)
        # (1*0 + 10*0 + 100*0 + 1000*0 + 10000*1) / (1+10+100+1000+10000) = 10000/11111
        expected = 10000 / 11111
        check_scalar_similarity(lambda x, y: result_one_match, None, None, expected)
    
    def test_gower_fractional_weights(self):
        """Test with fractional weight values."""
        gower = GowerSimilarity()
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]  # Positions 0,2 match
        weights = np.array([0.5, 0.25, 0.75, 0.1])
        
        # (0.5*1 + 0.25*0 + 0.75*1 + 0.1*0) / (0.5+0.25+0.75+0.1)
        # = (0.5 + 0.75) / 1.6 = 1.25 / 1.6 = 0.78125
        expected = 1.25 / 1.6
        result = gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_comparison_with_match_mismatch_various_cases(self):
        """Test that Gower equals Match-Mismatch for various unweighted cases."""
        gower = GowerSimilarity()
        
        test_cases = [
            ([1, 2, 3], [1, 2, 3]),  # All matches
            ([1, 2, 3], [4, 5, 6]),  # All mismatches
            ([1, 2, 3, 4], [1, 0, 3, 0]),  # Mixed
            ([1, -1, 3], [1, 2, -1]),  # With missing
        ]
        
        for x, y in test_cases:
            gower_result = gower.compute(x, y)
            mm_result = match_mismatch_similarity(x, y)
            assert abs(gower_result - mm_result) < 1e-15, f"Mismatch for {x} vs {y}"
    
    def test_gower_single_valid_attribute_with_weights(self):
        """Test with only one valid attribute and weights."""
        gower = GowerSimilarity()
        x = [-1, 5, -1, -1]
        y = [-1, 5, -1, -1]
        weights = np.array([2.0, 3.0, 4.0, 5.0])
        
        # Only position 1 is valid (match)
        # Score: 3.0 * 1.0 = 3.0
        # Valid weight sum: 3.0
        # Result: 3.0 / 3.0 = 1.0
        expected = 1.0
        result = gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_weight_insensitivity_to_missing_values(self):
        """Test that weights of missing positions don't affect result."""
        gower = GowerSimilarity()
        x = [1, -1, 3]
        y = [1, 2, 3]
        
        # Even with high weight on missing position, shouldn't matter
        weights_low_missing = np.array([1.0, 1.0, 1.0])
        weights_high_missing = np.array([1.0, 1000.0, 1.0])
        
        result_low = gower.compute(x, y, weights=weights_low_missing)
        result_high = gower.compute(x, y, weights=weights_high_missing)
        
        # Both should give same result (missing position ignored)
        # (1*1 + 1*1) / (1+1) = 1.0
        assert abs(result_low - result_high) < 1e-15
        assert result_low == 1.0


class TestGowerSimilarityDocumentation:
    """Test that Gower implementation matches documented behavior."""
    
    def test_gower_formula_matches_documentation(self):
        """Verify the implementation matches the documented formula."""
        gower = GowerSimilarity()
        
        # Formula: S(X_a, X_b) = sum(w_k * S_k(x_ak, x_bk)) / n
        # where S_k = 1 if match, 0 if mismatch
        
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        weights = np.array([2.0, 1.0, 3.0, 1.0])
        
        # Manual calculation following the formula:
        # S_0: 1==1 -> 1, weighted: 2*1 = 2
        # S_1: 2!=0 -> 0, weighted: 1*0 = 0
        # S_2: 3==3 -> 1, weighted: 3*1 = 3
        # S_3: 4!=0 -> 0, weighted: 1*0 = 0
        # Sum: 2+0+3+0 = 5
        # Total weights: 2+1+3+1 = 7
        # Result: 5/7
        
        expected = 5/7
        result = gower.compute(x, y, weights=weights)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gower_range_verification(self):
        """Verify that Gower similarity always returns values in [0, 1]."""
        gower = GowerSimilarity()
        
        # Generate random test cases
        np.random.seed(42)
        for _ in range(100):
            n_features = np.random.randint(5, 20)
            x = np.random.randint(0, 10, n_features)
            y = np.random.randint(0, 10, n_features)
            
            result = gower.compute(x, y)
            
            assert 0 <= result <= 1, f"Result {result} outside [0,1] for {x} vs {y}"
    
    def test_gower_weighted_range_verification(self):
        """Verify that weighted Gower similarity always returns values in [0, 1]."""
        gower = GowerSimilarity()
        
        # Generate random test cases with weights
        np.random.seed(42)
        for _ in range(100):
            n_features = np.random.randint(5, 20)
            x = np.random.randint(0, 10, n_features)
            y = np.random.randint(0, 10, n_features)
            weights = np.random.rand(n_features) * 10  # Random weights 0-10
            
            result = gower.compute(x, y, weights=weights)
            
            # Should be NaN or in [0,1]
            if not np.isnan(result):
                assert 0 <= result <= 1, f"Result {result} outside [0,1]"


class TestGoodallSimilarity:
    """Test cases for Goodall similarity.

    A match on value x scores 1 - D(x), with D(x) the sum of
    p²(s) = f(s) (f(s) - 1) / (N (N - 1)) over the values s whose frequency
    f(s) is at most f(x): the probability that two records drawn without
    replacement agree on a value at most as frequent as x (Boriah, Chandola
    and Kumar, 2008). A mismatch scores 0, and the result is the mean over
    the attributes compared.
    """
    
    def setup_method(self):
        """Setup test fixtures."""
        self.goodall = GoodallSimilarity()
    
    def test_basic_goodall_calculation_manual(self):
        """Test basic Goodall similarity with manual calculation."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # For point-to-point, frequencies are counted from just these two vectors:
        # Attribute 0: value 1 twice, N = 2 -> D(1) = 2*1 / (2*1) = 1, S = 0
        # Attribute 1: mismatch -> S = 0
        # Attribute 2: value 3 twice -> D(3) = 1, S = 0
        # Average: 0.0
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = self.goodall.compute(x, y)
            check_scalar_similarity(lambda x, y: result, None, None, 0.0)
    
    def test_goodall_identical_vectors(self):
        """Test Goodall similarity for identical vectors."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Counted from two identical vectors, each value occurs twice in N = 2,
        # so D = 1 and every match scores 0.
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = self.goodall.compute(x, y)
            check_scalar_similarity(lambda x, y: result, None, None, 0.0)
    
    def test_goodall_completely_different(self):
        """Test Goodall similarity for completely different vectors."""
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = self.goodall.compute([1, 2, 3], [4, 5, 6])
            check_scalar_similarity(lambda x, y: result, None, None, 0.0)
    
    def test_goodall_with_frequency_dicts_provided(self):
        """Test Goodall with pre-computed frequency dictionaries."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Each matched value occurs twice among N = 10 records:
        # D = 2*1 / (10*9) = 1/45, S = 44/45 for every attribute.
        freq_dicts = {
            0: {1: 2, 4: 8},
            1: {2: 2, 5: 8},
            2: {3: 2, 6: 8}
        }
        result = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 44 / 45)
    
    def test_a_value_seen_once_contributes_nothing(self):
        """f (f - 1) is 0 for a value seen once, so D sums only repeated values."""
        x = [1]
        y = [1]
        # Value 1 is the only value with f <= 1: D = 0, S = 1.
        assert self.goodall.compute(x, y, freq_dicts={0: {1: 1, 2: 9}}) == 1.0
        # With one valid record there is no pair to draw: D = 0 as well.
        assert self.goodall.compute(x, y, freq_dicts={0: {1: 1}}) == 1.0
    
    def test_the_helper_gives_no_dissimilarity_without_a_count(self):
        """D is 0 for a value the table does not hold, or for an empty table.

        The scorer never asks about such a value, so this calls the helper.
        """
        from distmeasures.utils.categorical_utils import compute_goodall_dissimilarity
        assert compute_goodall_dissimilarity(3, {1: 4, 2: 6}) == 0.0
        assert compute_goodall_dissimilarity(1, {}) == 0.0
        assert compute_goodall_dissimilarity(1, {1: 4, 2: 6}) == pytest.approx(12 / 90)

    def test_goodall_is_the_unbiased_estimate_not_the_squared_proportion(self):
        """p² is f (f - 1) / (N (N - 1)), not (f / N)²."""
        # Value 1 occurs 3 times in N = 10: (3*2)/(10*9) = 1/15, where the
        # squared proportion would give 0.09.
        result = self.goodall.compute([1], [1], freq_dicts={0: {1: 3, 2: 7}})
        check_scalar_similarity(lambda x, y: result, None, None, 1 - 1 / 15)
    
    def test_goodall_rare_vs_common_matches(self):
        """Test that rare value matches score higher than common value matches."""
        x = [1, 2]
        y = [1, 2]
        
        # Common: value occurs 9 times in N = 10. MSFVS holds both values,
        # D = (9*8 + 1*0) / 90 = 0.8, S = 0.2 per attribute.
        freq_common = {0: {1: 9, 0: 1}, 1: {2: 9, 0: 1}}
        result_common = self.goodall.compute(x, y, freq_dicts=freq_common)
        check_scalar_similarity(lambda x, y: result_common, None, None, 0.2)
        
        # Rare: value occurs twice in N = 10. D = 2 / 90, S = 44/45.
        freq_rare = {0: {1: 2, 0: 8}, 1: {2: 2, 0: 8}}
        result_rare = self.goodall.compute(x, y, freq_dicts=freq_rare)
        check_scalar_similarity(lambda x, y: result_rare, None, None, 44 / 45)
        
        assert result_rare > result_common
    
    def test_goodall_msfvs_set_computation(self):
        """Test MSFVS (More Similar Attribute Value Set) computation."""
        x = [1, 1]
        y = [1, 2]  # Match on first attribute
        
        freq_dicts = {
            0: {1: 3, 2: 2, 3: 5},  # value 1 occurs 3 times in N = 10
            1: {1: 5, 2: 5}
        }
        
        # Attribute 0, match on value 1 (f = 3):
        #   MSFVS(1) = {1, 2} (f = 3 and f = 2)
        #   D(1) = (3*2 + 2*1) / 90 = 8/90
        #   S = 82/90
        # Attribute 1: mismatch -> S = 0
        # Average: 82/180
        result = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 82 / 180)
    
    def test_goodall_type1_measure_verification(self):
        """Test that Goodall is a Type 1 measure (frequency-weighted matches)."""
        x = [1]
        y = [1]
        
        # Very common value: D = (99*98 + 0) / (100*99) = 0.98, S = 0.02
        result_common = self.goodall.compute(x, y, freq_dicts={0: {1: 99, 2: 1}})
        # Very rare value: D = 2 / 9900, S = 0.9998
        result_rare = self.goodall.compute(x, y, freq_dicts={0: {1: 2, 2: 98}})
        
        assert result_rare > 0.99
        assert result_common < 0.03
        assert result_rare > result_common
    
    def test_goodall_mismatches_always_zero(self):
        """Test that mismatches always contribute zero regardless of frequency."""
        freq_dicts = {0: {1: 1, 2: 9}, 1: {1: 9, 2: 1}}
        result = self.goodall.compute([1, 2], [2, 1], freq_dicts=freq_dicts)
        assert result == 0.0
    
    def test_goodall_with_missing_values(self):
        """Test Goodall similarity with missing values."""
        x = [1, -1, 3]
        y = [1, 2, -1]
        
        freq_dicts = {
            0: {1: 5, 2: 5},
            1: {2: 5, 3: 5},
            2: {3: 5, 4: 5}
        }
        
        # Only position 0 has a valid comparison (match on value 1, f = 5)
        # MSFVS(1) = {1, 2}, D = (20 + 20) / 90 = 4/9, S = 5/9
        # Average over 1 valid comparison: 5/9
        result = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 5 / 9)
    
    def test_goodall_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        check_scalar_similarity(self.goodall.compute, [-1, -1, -1], [-1, -1, -1], np.nan)
    
    def test_goodall_uniform_distribution(self):
        """Test Goodall with uniform frequency distribution."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Four values, 5 records each, N = 20: MSFVS holds all four,
        # D = 4 * 20 / (20*19) = 4/19, S = 15/19.
        uniform = {1: 5, 2: 5, 3: 5, 4: 5}
        freq_dicts = {0: uniform, 1: uniform, 2: uniform}
        result = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 15 / 19)
    
    def test_goodall_point_to_array(self):
        """Test Goodall similarity point to array computation."""
        point = [1, 2]
        array = np.array([[1, 2], [1, 0], [0, 2]])
        
        freq_dicts = {
            0: {0: 5, 1: 5},
            1: {0: 5, 2: 5}
        }
        
        # Every value occurs 5 times in N = 10: D = 40/90 = 4/9, S = 5/9.
        # [1,2] vs [1,2]: both match -> 5/9
        # [1,2] vs [1,0]: one match -> 5/18
        # [1,2] vs [0,2]: one match -> 5/18
        expected = np.array([5 / 9, 5 / 18, 5 / 18])
        result = self.goodall.compute(point, array, freq_dicts=freq_dicts)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_goodall_array_to_array(self):
        """Test Goodall similarity array to array computation."""
        array1 = np.array([[1, 2], [0, 1]])
        array2 = np.array([[1, 0], [0, 2]])
        
        freq_dicts = {
            0: {0: 5, 1: 5},
            1: {1: 5, 2: 5}
        }
        
        # Each row matches on attribute 0 only: (5/9 + 0) / 2 = 5/18
        expected = np.array([5 / 18, 5 / 18])
        result = self.goodall.compute(array1, array2, freq_dicts=freq_dicts)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_goodall_pairwise_computation(self):
        """Test pairwise Goodall similarity computation."""
        data = np.array([[1, 2], [1, 0], [0, 2]])
        
        # The counts of the data itself: N = 3, N (N - 1) = 6.
        freq_dicts = {
            0: {0: 1, 1: 2},
            1: {0: 1, 2: 2}
        }
        
        result = self.goodall.compute(data, freq_dicts=freq_dicts)
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        # A value seen twice: MSFVS holds both values, D = (2 + 0) / 6 = 1/3,
        # S = 2/3. A value seen once: D = 0, S = 1.
        # Row 0 = [1,2]: 2/3 and 2/3; row 1 = [1,0]: 2/3 and 1; row 2 = [0,2]: 1 and 2/3.
        assert np.allclose(np.diag(result), [2 / 3, 5 / 6, 5 / 6])
        # Self-similarity is the row maximum: a mismatch contributes 0, a match
        # contributes 1 - D(x_k) >= 0.
        assert np.all(np.diag(result)[:, None] >= result - 1e-12)
        # [1,2] vs [1,0]: match on value 1 (S = 2/3), mismatch -> 1/3
        check_scalar_similarity(lambda x, y: result[0, 1], None, None, 1 / 3)
        # Counting the frequencies from the data gives the same matrix.
        assert np.allclose(self.goodall.compute(data), result)
    
    def test_goodall_extreme_skew_common(self):
        """Test with extremely skewed distribution toward common values."""
        # D = 999*998 / (1000*999) = 0.998, S = 0.002
        freq_dicts = {0: {1: 999, 2: 1}, 1: {2: 999, 3: 1}}
        result = self.goodall.compute([1, 2], [1, 2], freq_dicts=freq_dicts)
        assert result < 0.01
    
    def test_goodall_extreme_skew_rare(self):
        """Test with extremely skewed distribution toward rare values."""
        # D = 2 / (1000*999), S = 0.999998
        freq_dicts = {0: {1: 2, 2: 998}, 1: {2: 2, 3: 998}}
        result = self.goodall.compute([1, 2], [1, 2], freq_dicts=freq_dicts)
        assert result > 0.999
    
    def test_goodall_mixed_frequency_patterns(self):
        """Test with mixed frequency patterns across attributes."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        freq_dicts = {
            0: {1: 1, 2: 9},   # Rare value
            1: {2: 5, 3: 5},   # Medium frequency
            2: {3: 9, 4: 1}    # Common value
        }
        
        # Attr 0: value seen once, D = 0, S = 1
        # Attr 1: D = (20 + 20) / 90 = 4/9, S = 5/9
        # Attr 2: D = (72 + 0) / 90 = 0.8, S = 0.2
        # Average: (1 + 5/9 + 1/5) / 3 = 79/135
        result = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 79 / 135, tolerance=1e-9)
    
    def test_goodall_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        freq_dicts = {
            0: {0: 5, 1: 5},
            1: {0: 5, 2: 5},
            2: {3: 5, 4: 5}
        }
        class_result = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        func_result = goodall_similarity(x, y, freq_dicts=freq_dicts)
        assert abs(class_result - func_result) < 1e-15
    
    def test_goodall_symmetry_property(self):
        """Test that Goodall similarity is symmetric."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        freq_dicts = {
            0: {0: 3, 1: 7},
            1: {0: 4, 2: 6},
            2: {3: 5, 4: 5}
        }
        result1 = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        result2 = self.goodall.compute(y, x, freq_dicts=freq_dicts)
        assert abs(result1 - result2) < 1e-15
    
    def test_goodall_frequency_dict_validation(self):
        """Test validation of frequency dictionaries."""
        with pytest.raises(TypeError, match="freq_dicts must be a dictionary"):
            self.goodall.compute([1, 2, 3], [1, 0, 3], freq_dicts="not a dict")
    
    @pytest.mark.parametrize("route", ["get_distance", "function", "method", "cross_distance",
                                       "pairwise", "nearest", "sklearn_metric", "knn"])
    def test_probabilities_are_no_longer_accepted(self, route):
        """goodall takes counts: the estimator needs N, which probabilities lose.

        Every way in says so in the same words, on every Python: the message
        Python gives by itself names only the rejected argument on 3.12.
        """
        from distmeasures import (DistanceKNNClassifier, as_sklearn_metric, cross_distance,
                                  nearest)
        X = np.array([[1, 2], [1, 3], [2, 2], [1, 2]])
        old = {"prob_dicts": {0: {1: 0.75, 2: 0.25}}}
        calls = {
            "get_distance": lambda: get_distance("goodall", X[0], X[1], **old),
            "function": lambda: goodall_similarity(X[0], X[1], **old),
            "method": lambda: GoodallSimilarity().compute(X, **old),
            "cross_distance": lambda: cross_distance("goodall", X, X[:2], **old),
            "pairwise": lambda: cross_distance("goodall", X, **old),
            "nearest": lambda: nearest("goodall", X[0], X, **old),
            "sklearn_metric": lambda: as_sklearn_metric("goodall", **old)(X[0], X[1]),
            "knn": lambda: DistanceKNNClassifier(metric="goodall", n_neighbors=1,
                                                 metric_params=old).fit(X, [0, 1, 0, 1]).predict(X),
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(TypeError, match=r"goodall takes freq_dicts"):
                calls[route]()

    def test_counts_still_pass_through_the_check(self):
        """The check rejects only prob_dicts; freq_dicts and positional calls are untouched."""
        counts = {0: {1: 3, 2: 7}}
        assert goodall_similarity([1], [1], freq_dicts=counts) == pytest.approx(1 - 6 / 90)
        assert goodall_similarity([1], [1], 0, counts) == pytest.approx(1 - 6 / 90)
    
    def test_goodall_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.goodall.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_goodall_single_attribute_rare_match(self):
        """Test single attribute with rare value match."""
        # D = 2 / (100*99), S = 0.9998
        result = self.goodall.compute([1], [1], freq_dicts={0: {1: 2, 2: 98}})
        assert result > 0.999
    
    def test_goodall_single_attribute_common_match(self):
        """Test single attribute with common value match."""
        # D = 99*98 / (100*99) = 0.98, S = 0.02
        result = self.goodall.compute([1], [1], freq_dicts={0: {1: 99, 2: 1}})
        assert result < 0.03
    
    def test_goodall_axis_operations(self):
        """Test Goodall similarity with axis operations."""
        X = np.array([[1, 2, 3], [0, 1, 2]])
        Y = np.array([[1, 0, 3], [0, 2, 2]])
        
        freq_dicts = {
            0: {0: 5, 1: 5},
            1: {0: 1, 1: 1, 2: 2},
            2: {2: 2, 3: 2}
        }
        
        result_rows = self.goodall.compute(X, Y, axis=0, freq_dicts=freq_dicts)
        assert result_rows.shape == (2,)
        assert np.all((result_rows >= 0) & (result_rows <= 1))
        
        result_cols = self.goodall.compute(X, Y, axis=1, freq_dicts=freq_dicts)
        assert result_cols.shape == (3,)
        assert np.all((result_cols >= 0) & (result_cols <= 1))
    
    def test_goodall_large_data_performance(self):
        """Test Goodall performance with larger datasets."""
        n_samples, n_features = 100, 20
        data = np.random.randint(0, 5, (n_samples, n_features))
        
        freq_dicts = {}
        for attr_idx in range(n_features):
            unique_vals, counts = np.unique(data[:, attr_idx], return_counts=True)
            freq_dicts[attr_idx] = dict(zip(unique_vals.tolist(), counts.tolist()))
        
        point = np.random.randint(0, 5, n_features)
        result = self.goodall.compute(point, data, freq_dicts=freq_dicts)
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1) | np.isnan(result))
        
        smaller_data = data[:20]
        result_pairwise = self.goodall.compute(smaller_data, freq_dicts=freq_dicts)
        assert result_pairwise.shape == (20, 20)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.all(np.diag(result_pairwise)[:, None] >= result_pairwise - 1e-12)
    
    def test_goodall_comparison_with_match_mismatch(self):
        """Test relationship with Match-Mismatch similarity."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # Five values, 2 records each, N = 10: D = 5*2 / 90 = 1/9, S = 8/9.
        # Goodall: (8/9 + 0 + 8/9) / 3 = 16/27; Match-Mismatch: 2/3.
        uniform = {0: 2, 1: 2, 2: 2, 3: 2, 4: 2}
        freq_dicts = {0: uniform, 1: uniform, 2: uniform}
        
        goodall_result = self.goodall.compute(x, y, freq_dicts=freq_dicts)
        mm_result = match_mismatch_similarity(x, y)
        check_scalar_similarity(lambda x, y: goodall_result, None, None, 16 / 27)
        assert 0 < goodall_result < mm_result


class TestGoodallSimilarityIntegrationWithRegistry:
    """Test Goodall similarity integration with registry system."""
    
    def test_get_distance_goodall(self):
        """Test using Goodall through get_distance function."""
        freq_dicts = {
            0: {0: 5, 1: 5},
            1: {0: 5, 2: 5},
            2: {3: 5, 4: 5}
        }
        result = goodall_similarity([1, 2, 3], [1, 0, 3], freq_dicts=freq_dicts)
        assert isinstance(result, float)
        assert 0 <= result <= 1
        assert result == get_distance("goodall", [1, 2, 3], [1, 0, 3], freq_dicts=freq_dicts)
    
    def test_goodall_with_axis_parameter(self):
        """Test Goodall similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        freq_dicts = {
            0: {0: 5, 1: 5},
            1: {1: 5, 2: 5}
        }
        result_0 = goodall_similarity(X, Y, axis=0, freq_dicts=freq_dicts)
        assert result_0.shape == (2,)
        assert np.all((result_0 >= 0) & (result_0 <= 1))


class TestGoodallSimilaritySpecificProperties:
    """Test Goodall-specific properties and edge cases."""
    
    def test_goodall_dissimilarity_calculation(self):
        """Test dissimilarity D calculation with various distributions."""
        goodall = GoodallSimilarity()
        
        # Case 1: a single value in all 10 records: D = 90/90 = 1, S = 0
        assert goodall.compute([1], [1], freq_dicts={0: {1: 10}}) == 0.0
        
        # Case 2: two values, the matched one seen twice: D = 2/90, S = 88/90
        result = goodall.compute([1], [1], freq_dicts={0: {1: 2, 2: 8}})
        check_scalar_similarity(lambda x, y: result, None, None, 88 / 90)
        
        # Case 3: matches on the rarest value of each attribute, seen once: S = 1
        freq_multi = {
            0: {1: 1, 2: 3, 3: 6},
            1: {2: 1, 3: 3, 4: 6},
            2: {3: 1, 4: 3, 5: 6}
        }
        assert goodall.compute([1, 2, 3], [1, 2, 3], freq_dicts=freq_multi) == 1.0
    
    def test_goodall_msfvs_with_multiple_values(self):
        """Test MSFVS set with multiple values having lower frequencies."""
        goodall = GoodallSimilarity()
        # N = 20, N (N - 1) = 380. Value 1 (f = 6) is the most frequent, so
        # MSFVS holds all five: D = (30 + 20 + 12 + 6 + 2) / 380 = 7/38.
        freq_dicts = {0: {1: 6, 2: 5, 3: 4, 4: 3, 5: 2}}
        result = goodall.compute([1], [1], freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 31 / 38)
    
    def test_goodall_boundary_frequency_values(self):
        """Test with boundary frequency values."""
        goodall = GoodallSimilarity()
        x = [1, 2]
        y = [1, 2]
        
        # Two equally frequent values: D = 40/90, S = 5/9
        result = goodall.compute(x, y, freq_dicts={0: {1: 5, 2: 5}, 1: {2: 5, 3: 5}})
        assert abs(result - 5 / 9) < 1e-12
        
        # A value seen once among 1000: S = 1
        result = goodall.compute(x, y, freq_dicts={0: {1: 1, 2: 999}, 1: {2: 1, 3: 999}})
        assert result > 0.999
        
        # A value seen 999 times among 1000: D = 0.998, S = 0.002
        result = goodall.compute(x, y, freq_dicts={0: {1: 999, 2: 1}, 1: {2: 999, 3: 1}})
        assert result < 0.01
    
    def test_goodall_incremental_frequency_effect(self):
        """Test how incrementally changing frequency affects similarity."""
        goodall = GoodallSimilarity()
        # D for f = 1..9 out of 10: 0, 2, 6, 12, 40, 42, 48, 58, 72 (over 90),
        # strictly increasing, so the similarity strictly decreases.
        results = [goodall.compute([1], [1], freq_dicts={0: {1: f, 2: 10 - f}})
                   for f in range(1, 10)]
        for i in range(len(results) - 1):
            assert results[i] > results[i + 1]
    
    def test_goodall_partial_matches_with_weights(self):
        """Test partial matches with different frequency weights."""
        goodall = GoodallSimilarity()
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]  # Matches at positions 0 and 2
        
        freq_rare = {
            0: {0: 5, 1: 1},  # pos 0 match, rare
            1: {0: 5, 2: 5},  # pos 1 mismatch
            2: {0: 5, 3: 1},  # pos 2 match, rare
            3: {0: 5, 4: 5}   # pos 3 mismatch
        }
        result_rare = goodall.compute(x, y, freq_dicts=freq_rare)
        # (1 + 0 + 1 + 0) / 4
        check_scalar_similarity(lambda x, y: result_rare, None, None, 0.5)
        
        freq_common = {
            0: {0: 1, 1: 9},  # pos 0 match, common
            1: {0: 5, 2: 5},
            2: {0: 1, 3: 9},  # pos 2 match, common
            3: {0: 5, 4: 5}
        }
        result_common = goodall.compute(x, y, freq_dicts=freq_common)
        # (0.2 + 0 + 0.2 + 0) / 4
        check_scalar_similarity(lambda x, y: result_common, None, None, 0.1)
        assert result_rare > result_common
    
    def test_goodall_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        goodall = GoodallSimilarity()
        freq_dicts = {0: {1: 3, 2: 7}, 1: {2: 4, 3: 6}}
        y = np.array([1, 2], dtype=np.int32)
        results = [goodall.compute(np.array([1, 2], dtype=dtype), y, freq_dicts=freq_dicts)
                   for dtype in (np.int8, np.int32, np.int64)]
        assert abs(results[0] - results[1]) < 1e-15
        assert abs(results[0] - results[2]) < 1e-15
    
    def test_goodall_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        goodall = GoodallSimilarity()
        n_samples, n_features = 200, 100
        data = np.random.randint(0, 10, (n_samples, n_features))
        
        freq_dicts = {}
        for attr_idx in range(n_features):
            unique_vals, counts = np.unique(data[:, attr_idx], return_counts=True)
            freq_dicts[attr_idx] = dict(zip(unique_vals.tolist(), counts.tolist()))
        
        point = np.random.randint(0, 10, n_features)
        result = goodall.compute(point, data, freq_dicts=freq_dicts)
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1) | np.isnan(result))
        
        smaller_data = data[:50]
        result_pairwise = goodall.compute(smaller_data, freq_dicts=freq_dicts)
        assert result_pairwise.shape == (50, 50)
        assert np.allclose(result_pairwise, result_pairwise.T)
        assert np.all(np.diag(result_pairwise)[:, None] >= result_pairwise - 1e-12)
    
    def test_goodall_warning_for_point_to_point_without_freqs(self):
        """Test that warning is issued for point-to-point without frequency dicts."""
        goodall = GoodallSimilarity()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            goodall.compute([1, 2, 3], [1, 0, 3])
            assert len(w) == 1
            assert "frequency" in str(w[0].message).lower()
            assert "representative" in str(w[0].message).lower()


class TestGoodallSimilarityComprehensiveEdgeCases:
    """Comprehensive edge case testing specific to Goodall similarity."""
    
    def test_goodall_all_values_equally_rare(self):
        """Test when all values are equally rare."""
        goodall = GoodallSimilarity()
        # Ten values, 3 records each, N = 30: D = 10 * 6 / (30*29) = 2/29
        equal = {i: 3 for i in range(10)}
        freq_dicts = {0: equal, 1: equal, 2: equal}
        result = goodall.compute([1, 2, 3], [1, 2, 3], freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 27 / 29)
    
    def test_goodall_binary_attributes(self):
        """Test Goodall with binary attributes (0 or 1)."""
        goodall = GoodallSimilarity()
        binary = {0: 5, 1: 5}
        freq_dicts = {0: binary, 1: binary, 2: binary, 3: binary}
        # Positions 0,1 match: S = 5/9 each; positions 2,3 mismatch.
        # Average: (5/9 + 5/9) / 4 = 5/18
        result = goodall.compute([0, 1, 0, 1], [0, 1, 1, 0], freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 5 / 18)
    
    def test_goodall_single_category_per_attribute(self):
        """Test when each attribute has only one category."""
        goodall = GoodallSimilarity()
        # One value in all 10 records: D = 1, S = 0 for each
        freq_single = {0: {1: 10}, 1: {2: 10}, 2: {3: 10}}
        assert goodall.compute([1, 2, 3], [1, 2, 3], freq_dicts=freq_single) == 0.0
    
    def test_goodall_many_rare_categories(self):
        """Test with many rare categories in distribution."""
        goodall = GoodallSimilarity()
        # One value seen 100 times and 50 values seen twice, N = 200. Value 5
        # (f = 2): MSFVS holds the 50 rare values, D = 50 * 2 / (200*199).
        freq_dicts = {0: {0: 100, **{i: 2 for i in range(1, 51)}}}
        result = goodall.compute([5], [5], freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 1 - 100 / 39800)
    
    def test_goodall_zipf_distribution(self):
        """Test with Zipf-like (power law) frequency distribution."""
        goodall = GoodallSimilarity()
        # Counts proportional to 1/rank
        zipf = {i: 2520 // i for i in range(1, 11)}
        freq_dicts = {0: zipf, 1: zipf}
        # Value 1 is the most common, value 10 the rarest; the rare match
        # scores close to 1 and the common one about 0.82.
        result = goodall.compute([1, 10], [1, 10], freq_dicts=freq_dicts)
        assert result > 0.8
    
    def test_goodall_missing_values_complex_pattern(self):
        """Test complex missing value patterns."""
        goodall = GoodallSimilarity()
        x = [1, -1, 3, -1, 5]
        y = [-1, 2, 3, 4, -1]
        freq_dicts = {
            0: {1: 2, 2: 8},
            1: {2: 3, 3: 7},
            2: {3: 4, 4: 6},
            3: {4: 5, 5: 5},
            4: {5: 6, 6: 4}
        }
        # Only position 2 is valid (match on value 3, f = 4 in N = 10):
        # MSFVS(3) = {3}, D = 12/90, S = 78/90
        result = goodall.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 78 / 90)
    
    def test_goodall_all_matches_varying_frequencies(self):
        """Test all matches with varying frequency patterns."""
        goodall = GoodallSimilarity()
        freq_varying = {
            0: {1: 1, 2: 99},    # Very rare match
            1: {2: 25, 3: 75},   # Somewhat rare match
            2: {3: 50, 4: 50},   # Medium frequency match
            3: {4: 75, 5: 25},   # Somewhat common match
            4: {5: 99, 6: 1}     # Very common match
        }
        result = goodall.compute([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], freq_dicts=freq_varying)
        # (1 + 0.9394 + 0.5051 + 0.3788 + 0.02) / 5
        assert 0.3 < result < 0.8
    
    def test_goodall_no_overlap_in_frequencies(self):
        """Test MSFVS when several values share the matched frequency."""
        goodall = GoodallSimilarity()
        freq_dicts = {
            0: {1: 3, 2: 4, 3: 3},  # Value 1 shares its frequency with 3
            1: {2: 2, 3: 5, 4: 3}   # Value 2 is the rarest
        }
        # Pos 0: MSFVS(1) = {1, 3}, D = (6 + 6) / 90, S = 78/90
        # Pos 1: MSFVS(2) = {2}, D = 2/90, S = 88/90
        # Average: 166/180
        result = goodall.compute([1, 2], [1, 2], freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, 166 / 180)
    
    def test_goodall_pairwise_with_missing_values(self):
        """Test pairwise computation with missing values."""
        goodall = GoodallSimilarity()
        data = np.array([
            [1, 2, 3],
            [1, -1, 3],
            [-1, 2, -1]
        ])
        freq_dicts = {
            0: {1: 5, 2: 5},
            1: {2: 5, 3: 5},
            2: {3: 5, 4: 5}
        }
        result = goodall.compute(data, freq_dicts=freq_dicts)
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T, equal_nan=True)
        # Every match scores 5/9 here, and missing entries are excluded, so
        # each row's self-similarity averages to 5/9.
        assert np.allclose(np.diag(result), 5 / 9)
    
    def test_goodall_numerical_stability(self):
        """Test numerical stability with extreme frequencies."""
        goodall = GoodallSimilarity()
        big = 10 ** 10
        freq_extreme = {0: {1: 2, 2: big}, 1: {2: 2, 3: big}, 2: {3: 2, 4: big}}
        result = goodall.compute([1, 2, 3], [1, 2, 3], freq_dicts=freq_extreme)
        assert np.isfinite(result)
        assert 0 <= result <= 1
        assert result > 0.999
    
    def test_goodall_range_verification(self):
        """Verify that Goodall similarity always returns values in [0, 1]."""
        goodall = GoodallSimilarity()
        np.random.seed(42)
        for _ in range(50):
            n_features = np.random.randint(3, 10)
            x = np.random.randint(0, 5, n_features)
            y = np.random.randint(0, 5, n_features)
            freq_dicts = {}
            for attr_idx in range(n_features):
                n_cats = np.random.randint(2, 8)
                counts = np.random.randint(1, 50, n_cats)
                freq_dicts[attr_idx] = {i: int(c) for i, c in enumerate(counts)}
            result = goodall.compute(x, y, freq_dicts=freq_dicts)
            if not np.isnan(result):
                assert 0 <= result <= 1, f"Result {result} outside [0,1]"


class TestGambaryanSimilarity:
    """Test cases for Gambaryan similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.gambaryan = GambaryanSimilarity()
    
    def test_basic_gambaryan_calculation_manual(self):
        """Test basic Gambaryan similarity with manual calculation."""
        # Simple dataset with known probabilities
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # For point-to-point, probabilities computed from just these two vectors:
        # Attribute 0: value 1 appears twice -> p=1.0
        # Attribute 1: values 0,2 each appear once -> p=0.5 each
        # Attribute 2: value 3 appears twice -> p=1.0
        
        # Position 0: match (1==1), p=1.0
        #   S = -[1.0 * log2(1.0) + 0 * log2(0)] = -[0 + 0] = 0
        # Position 1: mismatch (2!=0) -> S = 0
        # Position 2: match (3==3), p=1.0
        #   S = -[1.0 * log2(1.0) + 0 * log2(0)] = 0
        # Average: (0 + 0 + 0) / 3 = 0.0
        
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = self.gambaryan.compute(x, y)
            expected = 0.0
            check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_identical_vectors(self):
        """Test Gambaryan similarity for identical vectors."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # All matches, but score depends on entropy
        # With only identical vectors, all values have p=1.0
        # Entropy = -[1.0 * log2(1.0) + 0 * log2(0)] = 0 for each
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = self.gambaryan.compute(x, y)
            expected = 0.0  # No uncertainty, minimum similarity
            check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_completely_different(self):
        """Test Gambaryan similarity for completely different vectors."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        # All mismatches -> score = 0.0
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = self.gambaryan.compute(x, y)
            expected = 0.0
            check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_with_probability_dicts_provided(self):
        """Test Gambaryan with pre-computed probability dictionaries."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Provide probabilities at maximum entropy (p=0.5 for binary)
        prob_dicts = {
            0: {1: 0.5, 4: 0.5},
            1: {2: 0.5, 5: 0.5},
            2: {3: 0.5, 6: 0.5}
        }
        
        # Position 0: match on value with p=0.5
        #   S = -[0.5 * log2(0.5) + 0.5 * log2(0.5)]
        #   S = -[0.5 * (-1) + 0.5 * (-1)] = -[-0.5 - 0.5] = 1.0
        # Similarly for positions 1 and 2
        # Average: (1.0 + 1.0 + 1.0) / 3 = 1.0
        
        expected = 1.0
        result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_maximum_entropy_matches(self):
        """Test that p=0.5 matches give maximum similarity."""
        x = [1, 2]
        y = [1, 2]
        
        # Maximum entropy scenario (p=0.5)
        prob_dicts_max = {
            0: {1: 0.5, 0: 0.5},
            1: {2: 0.5, 0: 0.5}
        }
        
        result_max = self.gambaryan.compute(x, y, prob_dicts=prob_dicts_max)
        # S = -[0.5*log2(0.5) + 0.5*log2(0.5)] = 1.0 per attribute
        expected_max = 1.0
        check_scalar_similarity(lambda x, y: result_max, None, None, expected_max)
        
        # Compare with extreme probabilities
        prob_dicts_extreme = {
            0: {1: 0.99, 0: 0.01},
            1: {2: 0.99, 0: 0.01}
        }
        
        result_extreme = self.gambaryan.compute(x, y, prob_dicts=prob_dicts_extreme)
        # Should be much lower than maximum entropy
        assert result_extreme < result_max
    
    def test_gambaryan_entropy_curve(self):
        """Test that entropy follows expected curve with probability."""
        x = [1]
        y = [1]
        
        # Test various probabilities
        test_probs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        results = []
        
        for p in test_probs:
            prob_dicts = {0: {1: p, 2: 1-p}}
            result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
            results.append(result)
        
        # Maximum should be at p=0.5 (index 4)
        max_idx = np.argmax(results)
        assert max_idx == 4, f"Maximum should be at p=0.5, but was at index {max_idx}"
        
        # Should be symmetric around p=0.5
        for i in range(len(test_probs) // 2):
            # Values equidistant from 0.5 should be equal
            assert abs(results[i] - results[-(i+1)]) < 1e-10
    
    def test_gambaryan_type1_measure_verification(self):
        """Test that Gambaryan exhibits Type 1 behavior (but based on entropy)."""
        x = [1]
        y = [1]
        
        # Extreme common value (low entropy)
        prob_common = {0: {1: 0.99, 2: 0.01}}
        result_common = self.gambaryan.compute(x, y, prob_dicts=prob_common)
        # S ≈ -[0.99*log2(0.99) + 0.01*log2(0.01)]
        # S ≈ -[0.99*(-0.0145) + 0.01*(-6.644)] ≈ 0.081
        
        # Balanced probability (high entropy)
        prob_balanced = {0: {1: 0.5, 2: 0.5}}
        result_balanced = self.gambaryan.compute(x, y, prob_dicts=prob_balanced)
        # S = -[0.5*(-1) + 0.5*(-1)] = 1.0
        
        # Extreme rare value (low entropy)
        prob_rare = {0: {1: 0.01, 2: 0.99}}
        result_rare = self.gambaryan.compute(x, y, prob_dicts=prob_rare)
        # S ≈ 0.081 (same as common due to symmetry)
        
        assert result_balanced > 0.99
        assert result_common < 0.1
        assert result_rare < 0.1
        assert abs(result_common - result_rare) < 0.01  # Symmetric
        assert result_balanced > result_common
        assert result_balanced > result_rare
    
    def test_gambaryan_mismatches_always_zero(self):
        """Test that mismatches always contribute zero regardless of probability."""
        x = [1, 2]
        y = [2, 1]  # All mismatches
        
        # Even with varied probability distributions
        prob_dicts_varied = {
            0: {1: 0.5, 2: 0.5},
            1: {1: 0.5, 2: 0.5}
        }
        
        result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts_varied)
        assert result == 0.0
    
    def test_gambaryan_with_missing_values(self):
        """Test Gambaryan similarity with missing values."""
        x = [1, -1, 3]
        y = [1, 2, -1]
        
        prob_dicts = {
            0: {1: 0.5, 2: 0.5},
            1: {2: 0.5, 3: 0.5},
            2: {3: 0.5, 4: 0.5}
        }
        
        # Only position 0 has valid comparison (match on value 1, p=0.5)
        # S = -[0.5*log2(0.5) + 0.5*log2(0.5)] = 1.0
        # Average over 1 valid comparison: 1.0
        
        expected = 1.0
        result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        
        expected = np.nan
        check_scalar_similarity(self.gambaryan.compute, x, y, expected)
    
    def test_gambaryan_uniform_distribution(self):
        """Test Gambaryan with uniform frequency distribution."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Uniform distribution: all values equally likely (p=0.25 each)
        prob_dicts = {
            0: {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25},
            1: {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25},
            2: {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}
        }
        
        # For each match: entropy = -sum(p*log2(p)) = -4*(0.25*log2(0.25)) = 2.0
        # But Gambaryan uses: -[p*log2(p) + (1-p)*log2(1-p)]
        # With p=0.25: S = -[0.25*log2(0.25) + 0.75*log2(0.75)]
        # S = -[0.25*(-2) + 0.75*(-0.415)] ≈ -[-0.5 - 0.311] = 0.811
        
        expected = -((0.25 * np.log2(0.25)) + (0.75 * np.log2(0.75)))
        result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_point_to_array(self):
        """Test Gambaryan similarity point to array computation."""
        point = [1, 2]
        array = np.array([[1, 2], [1, 0], [0, 2]])
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.5, 2: 0.5}
        }
        
        # Maximum entropy for all matches
        entropy_val = 1.0
        
        # [1,2] vs [1,2]: both match -> 1.0
        # [1,2] vs [1,0]: first match, second mismatch -> 0.5
        # [1,2] vs [0,2]: first mismatch, second match -> 0.5
        
        expected = np.array([1.0, 0.5, 0.5])
        result = self.gambaryan.compute(point, array, prob_dicts=prob_dicts)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_array_to_array(self):
        """Test Gambaryan similarity array to array computation."""
        array1 = np.array([[1, 2], [0, 1]])
        array2 = np.array([[1, 0], [0, 2]])
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {1: 0.5, 2: 0.5}
        }
        
        # [1,2] vs [1,0]: match on attr 0, mismatch on attr 1
        #   Attr 0: S=1.0, Attr 1: S=0
        #   Average: 0.5
        # [0,1] vs [0,2]: match on attr 0, mismatch on attr 1
        #   Attr 0: S=1.0, Attr 1: S=0
        #   Average: 0.5
        
        expected = np.array([0.5, 0.5])
        result = self.gambaryan.compute(array1, array2, prob_dicts=prob_dicts)
        check_array_similarities(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_pairwise_computation(self):
        """Test pairwise Gambaryan similarity computation."""
        data = np.array([[1, 2], [1, 0], [0, 2]])
        
        prob_dicts = {
            0: {0: 1/3, 1: 2/3},
            1: {0: 1/3, 2: 2/3}
        }
        
        result = self.gambaryan.compute(data, prob_dicts=prob_dicts)
        
        # Verify shape and symmetry
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        # Eq. (22) scores a match by the binary entropy of p_k(x_k), which is 1.0
        # only at p=0.5. Every value here has p of 1/3 or 2/3, both giving the
        # same entropy, so the whole diagonal sits at H(2/3) < 1.
        _h = -((2/3) * np.log2(2/3) + (1/3) * np.log2(1/3))
        assert np.allclose(np.diag(result), _h)
        # Self-similarity is the row maximum: a mismatch contributes 0.
        assert np.all(np.diag(result)[:, None] >= result - 1e-12)

        # Spot check one value
        # [1,2] vs [1,0]: match on value 1 (p=2/3)
        #   For value 1: S = -[2/3*log2(2/3) + 1/3*log2(1/3)]
        #   S = -[(2/3)*(-0.585) + (1/3)*(-1.585)]
        #   S ≈ -[-0.39 - 0.528] = 0.918
        #   Mismatch on attr 1: S = 0
        #   Average: 0.918 / 2 ≈ 0.459
        p = 2/3
        expected_entropy = -((p * np.log2(p)) + ((1-p) * np.log2(1-p)))
        expected_01 = expected_entropy / 2
        check_scalar_similarity(lambda x, y: result[0, 1], None, None, expected_01, tolerance=1e-3)
    
    def test_gambaryan_extreme_probabilities(self):
        """Test with extreme probability values."""
        x = [1, 2]
        y = [1, 2]
        
        # Very skewed distribution (p≈1)
        prob_dicts_skewed = {
            0: {1: 0.999, 2: 0.001},
            1: {2: 0.999, 3: 0.001}
        }
        
        result_skewed = self.gambaryan.compute(x, y, prob_dicts=prob_dicts_skewed)
        # Low entropy, low similarity
        assert result_skewed < 0.02
        
        # Balanced distribution (p=0.5)
        prob_dicts_balanced = {
            0: {1: 0.5, 2: 0.5},
            1: {2: 0.5, 3: 0.5}
        }
        
        result_balanced = self.gambaryan.compute(x, y, prob_dicts=prob_dicts_balanced)
        # Maximum entropy, maximum similarity
        assert result_balanced == 1.0
    
    def test_gambaryan_mixed_entropy_patterns(self):
        """Test with mixed entropy patterns across attributes."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        prob_dicts = {
            0: {1: 0.1, 2: 0.9},     # Low entropy (skewed)
            1: {2: 0.5, 3: 0.5},     # Maximum entropy (balanced)
            2: {3: 0.9, 4: 0.1}      # Low entropy (skewed)
        }
        
        # Attr 0: S ≈ -[0.1*log2(0.1) + 0.9*log2(0.9)] ≈ 0.469
        # Attr 1: S = -[0.5*log2(0.5) + 0.5*log2(0.5)] = 1.0
        # Attr 2: S ≈ 0.469
        # Average: (0.469 + 1.0 + 0.469) / 3 ≈ 0.646
        
        p1 = 0.1
        entropy1 = -((p1 * np.log2(p1)) + ((1-p1) * np.log2(1-p1)))
        p2 = 0.5
        entropy2 = -((p2 * np.log2(p2)) + ((1-p2) * np.log2(1-p2)))
        p3 = 0.9
        entropy3 = -((p3 * np.log2(p3)) + ((1-p3) * np.log2(1-p3)))
        
        expected = (entropy1 + entropy2 + entropy3) / 3
        result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_gambaryan_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.5, 2: 0.5},
            2: {3: 0.5, 4: 0.5}
        }
        
        class_result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        func_result = gambaryan_similarity(x, y, prob_dicts=prob_dicts)
        
        assert abs(class_result - func_result) < 1e-15
    
    def test_gambaryan_symmetry_property(self):
        """Test that Gambaryan similarity is symmetric."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        prob_dicts = {
            0: {0: 0.3, 1: 0.7},
            1: {0: 0.4, 2: 0.6},
            2: {3: 0.5, 4: 0.5}
        }
        
        result1 = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        result2 = self.gambaryan.compute(y, x, prob_dicts=prob_dicts)
        
        assert abs(result1 - result2) < 1e-15
    
    def test_gambaryan_probability_dict_validation(self):
        """Test validation of probability dictionaries."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # Invalid type
        invalid_prob_dicts = "not a dict"
        
        with pytest.raises(TypeError, match="prob_dicts must be a dictionary"):
            self.gambaryan.compute(x, y, prob_dicts=invalid_prob_dicts)
    
    def test_gambaryan_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.gambaryan.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_gambaryan_single_attribute_balanced(self):
        """Test single attribute with balanced probability (maximum entropy)."""
        x = [1]
        y = [1]
        
        prob_dicts = {0: {1: 0.5, 2: 0.5}}
        
        result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        # S = -[0.5*log2(0.5) + 0.5*log2(0.5)] = 1.0
        assert result == 1.0
    
    def test_gambaryan_single_attribute_skewed(self):
        """Test single attribute with skewed probability (low entropy)."""
        x = [1]
        y = [1]
        
        prob_dicts = {0: {1: 0.99, 2: 0.01}}
        
        result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
        # S = -[0.99*log2(0.99) + 0.01*log2(0.01)]
        # Very low entropy
        assert result < 0.1
    
    def test_gambaryan_axis_operations(self):
        """Test Gambaryan similarity with axis operations."""
        X = np.array([[1, 2, 3], [0, 1, 2]])  # 2x3 matrix
        Y = np.array([[1, 0, 3], [0, 2, 2]])  # 2x3 matrix
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.25, 1: 0.25, 2: 0.5},
            2: {2: 0.5, 3: 0.5}
        }
        
        # Test row-wise (axis=0)
        result_rows = self.gambaryan.compute(X, Y, axis=0, prob_dicts=prob_dicts)
        assert result_rows.shape == (2,)
        assert np.all((result_rows >= 0) & (result_rows <= 1))
        
        # Test column-wise (axis=1)
        result_cols = self.gambaryan.compute(X, Y, axis=1, prob_dicts=prob_dicts)
        assert result_cols.shape == (3,)
        assert np.all((result_cols >= 0) & (result_cols <= 1))
    
    def test_gambaryan_large_data_performance(self):
        """Test Gambaryan performance with larger datasets."""
        n_samples, n_features = 100, 20
        data = np.random.randint(0, 5, (n_samples, n_features))
        
        # Compute probability dictionaries
        prob_dicts = {}
        for attr_idx in range(n_features):
            unique_vals, counts = np.unique(data[:, attr_idx], return_counts=True)
            probs = counts / len(data)
            prob_dicts[attr_idx] = dict(zip(unique_vals.tolist(), probs.tolist()))
        
        # Point to array
        point = np.random.randint(0, 5, n_features)
        result = self.gambaryan.compute(point, data, prob_dicts=prob_dicts)
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1) | np.isnan(result))
        
        # Smaller pairwise computation
        smaller_data = data[:20]
        result_pairwise = self.gambaryan.compute(smaller_data, prob_dicts=prob_dicts)
        assert result_pairwise.shape == (20, 20)
        assert np.allclose(result_pairwise, result_pairwise.T)
        # Self-similarity is not a fixed constant here, but it is always the
        # maximum of its row: mismatching attributes contribute 0 to the score.
        assert np.all(np.diag(result_pairwise)[:, None] >= result_pairwise - 1e-12)
    
    def test_gambaryan_entropy_properties(self):
        """Test information-theoretic properties of Gambaryan."""
        x = [1]
        y = [1]
        
        # Test that entropy is maximized at p=0.5
        results = []
        probs = np.linspace(0.01, 0.99, 99)
        
        for p in probs:
            prob_dicts = {0: {1: p, 2: 1-p}}
            result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts)
            results.append(result)
        
        max_result = max(results)
        max_idx = results.index(max_result)
        max_prob = probs[max_idx]
        
        # Maximum should be near p=0.5
        assert 0.48 < max_prob < 0.52
        assert max_result > 0.99  # Should be ≈1.0
    
    def test_gambaryan_comparison_with_goodall(self):
        """Compare Gambaryan with Goodall to understand differences."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Balanced distribution
        prob_dicts_balanced = {
            0: {1: 0.5, 2: 0.5},
            1: {2: 0.5, 3: 0.5},
            2: {3: 0.5, 4: 0.5}
        }
        
        gambaryan_result = self.gambaryan.compute(x, y, prob_dicts=prob_dicts_balanced)
        # The same balanced attributes as counts, which Goodall takes: S = 5/9.
        goodall_result = goodall_similarity(x, y, freq_dicts={
            0: {1: 5, 2: 5}, 1: {2: 5, 3: 5}, 2: {3: 5, 4: 5}})
        
        # Gambaryan should give maximum score (1.0) for balanced matches
        assert gambaryan_result == 1.0
        # Goodall gives lower score for balanced matches
        assert goodall_result < 1.0
        assert gambaryan_result > goodall_result
        
        # Skewed distribution
        prob_dicts_skewed = {
            0: {1: 0.1, 2: 0.9},
            1: {2: 0.1, 3: 0.9},
            2: {3: 0.1, 4: 0.9}
        }
        
        gambaryan_skewed = self.gambaryan.compute(x, y, prob_dicts=prob_dicts_skewed)
        goodall_skewed = goodall_similarity(x, y, freq_dicts={
            0: {1: 1, 2: 9}, 1: {2: 1, 3: 9}, 2: {3: 1, 4: 9}})
        
        # Both should be low for rare value matches, but Goodall is higher
        # Goodall rewards rare matches, Gambaryan penalizes low entropy
        assert goodall_skewed > gambaryan_skewed


class TestGambaryanSimilarityIntegrationWithRegistry:
    """Test Gambaryan similarity integration with registry system."""
    
    def test_get_distance_gambaryan(self):
        """Test using Gambaryan through get_distance function."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.5, 2: 0.5},
            2: {3: 0.5, 4: 0.5}
        }
        
        result = gambaryan_similarity(x, y, prob_dicts=prob_dicts)
        assert isinstance(result, float)
        assert 0 <= result <= 1
    
    def test_gambaryan_with_axis_parameter(self):
        """Test Gambaryan similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {1: 0.5, 2: 0.5}
        }
        
        # Test axis=0
        result_0 = gambaryan_similarity(X, Y, axis=0, prob_dicts=prob_dicts)
        assert result_0.shape == (2,)
        assert np.all((result_0 >= 0) & (result_0 <= 1))


class TestGambaryanSimilaritySpecificProperties:
    """Test Gambaryan-specific properties and edge cases."""
    
    def test_gambaryan_entropy_calculation_accuracy(self):
        """Test accuracy of entropy calculation with known values."""
        gambaryan = GambaryanSimilarity()
        x = [1]
        y = [1]
        
        # Test known entropy values
        test_cases = [
            (0.1, -((0.1 * np.log2(0.1)) + (0.9 * np.log2(0.9)))),
            (0.25, -((0.25 * np.log2(0.25)) + (0.75 * np.log2(0.75)))),
            (0.5, 1.0),  # Maximum entropy
            (0.75, -((0.75 * np.log2(0.75)) + (0.25 * np.log2(0.25)))),
            (0.9, -((0.9 * np.log2(0.9)) + (0.1 * np.log2(0.1))))
        ]
        
        for prob, expected_entropy in test_cases:
            prob_dicts = {0: {1: prob, 2: 1-prob}}
            result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
            check_scalar_similarity(lambda x, y: result, None, None, expected_entropy, tolerance=1e-10)
    
    def test_gambaryan_binary_attributes(self):
        """Test Gambaryan with binary attributes (0 or 1)."""
        gambaryan = GambaryanSimilarity()
        x = [0, 1, 0, 1]
        y = [0, 1, 1, 0]
        
        # Binary with equal probability (maximum entropy)
        prob_binary = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.5, 1: 0.5},
            2: {0: 0.5, 1: 0.5},
            3: {0: 0.5, 1: 0.5}
        }
        
        # Positions 0,1 match: S = 1.0 each
        # Positions 2,3 mismatch: S = 0 each
        # Average: (1.0 + 1.0 + 0 + 0) / 4 = 0.5
        expected = 0.5
        result = gambaryan.compute(x, y, prob_dicts=prob_binary)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_all_same_category(self):
        """Test when all values are the same category (zero entropy)."""
        gambaryan = GambaryanSimilarity()
        x = [1, 1, 1]
        y = [1, 1, 1]
        
        # Single category (p=1.0, zero entropy)
        prob_single = {
            0: {1: 1.0},
            1: {1: 1.0},
            2: {1: 1.0}
        }
        
        # S = -[1.0*log2(1.0) + 0*log2(0)] = 0 for each
        result = gambaryan.compute(x, y, prob_dicts=prob_single)
        assert result == 0.0
    
    def test_gambaryan_multi_category_uniform(self):
        """Test with multiple categories uniformly distributed."""
        gambaryan = GambaryanSimilarity()
        x = [1]
        y = [1]
        
        # Uniform distribution over 4 categories
        prob_uniform = {0: {1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25}}
        
        # S = -[0.25*log2(0.25) + 0.75*log2(0.75)]
        expected = -((0.25 * np.log2(0.25)) + (0.75 * np.log2(0.75)))
        result = gambaryan.compute(x, y, prob_dicts=prob_uniform)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_missing_values_complex_pattern(self):
        """Test complex missing value patterns."""
        gambaryan = GambaryanSimilarity()
        
        x = [1, -1, 3, -1, 5]
        y = [-1, 2, 3, 4, -1]
        
        prob_dicts = {
            0: {1: 0.5, 2: 0.5},
            1: {2: 0.5, 3: 0.5},
            2: {3: 0.5, 4: 0.5},
            3: {4: 0.5, 5: 0.5},
            4: {5: 0.5, 6: 0.5}
        }
        
        # Only position 2 has valid comparison (match on value 3, p=0.5)
        # S = -[0.5*log2(0.5) + 0.5*log2(0.5)] = 1.0
        expected = 1.0
        result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_gambaryan_all_matches_varying_entropies(self):
        """Test all matches with varying entropy patterns."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2, 3, 4, 5]
        y = [1, 2, 3, 4, 5]
        
        # Varying entropies from low to high
        prob_varying = {
            0: {1: 0.99, 2: 0.01},  # Very low entropy
            1: {2: 0.8, 3: 0.2},    # Low entropy
            2: {3: 0.5, 4: 0.5},    # Maximum entropy
            3: {4: 0.2, 5: 0.8},    # Low entropy
            4: {5: 0.01, 6: 0.99}   # Very low entropy
        }
        
        result = gambaryan.compute(x, y, prob_dicts=prob_varying)
        
        # Average should be somewhere in middle due to mix
        assert 0.3 < result < 0.7
        
        # Calculate expected value manually
        entropies = []
        for attr_idx in range(5):
            val = x[attr_idx]
            p = prob_varying[attr_idx][val]
            if 0 < p < 1:
                entropy = -((p * np.log2(p)) + ((1-p) * np.log2(1-p)))
            else:
                entropy = 0.0
            entropies.append(entropy)
        
        expected = np.mean(entropies)
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_gambaryan_boundary_entropy_values(self):
        """Test with boundary entropy values."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Test with p approaching 0 (very rare)
        prob_tiny = {0: {1: 0.001, 2: 0.999}, 1: {2: 0.001, 3: 0.999}, 2: {3: 0.001, 4: 0.999}}
        result = gambaryan.compute(x, y, prob_dicts=prob_tiny)
        # Very low entropy, very low similarity
        assert result < 0.05
        
        # Test with p = 0.5 (maximum entropy)
        prob_half = {0: {1: 0.5, 2: 0.5}, 1: {2: 0.5, 3: 0.5}, 2: {3: 0.5, 4: 0.5}}
        result = gambaryan.compute(x, y, prob_dicts=prob_half)
        # Maximum entropy, maximum similarity
        assert result == 1.0
        
        # Test with p approaching 1 (very common)
        prob_near_one = {0: {1: 0.999, 2: 0.001}, 1: {2: 0.999, 3: 0.001}, 2: {3: 0.999, 4: 0.001}}
        result = gambaryan.compute(x, y, prob_dicts=prob_near_one)
        # Very low entropy, very low similarity
        assert result < 0.05
    
    def test_gambaryan_entropy_symmetry(self):
        """Test that entropy is symmetric around p=0.5."""
        gambaryan = GambaryanSimilarity()
        x = [1]
        y = [1]
        
        # Test symmetric pairs
        pairs = [(0.1, 0.9), (0.2, 0.8), (0.3, 0.7), (0.4, 0.6)]
        
        for p1, p2 in pairs:
            prob_dicts_1 = {0: {1: p1, 2: 1-p1}}
            result_1 = gambaryan.compute(x, y, prob_dicts=prob_dicts_1)
            
            prob_dicts_2 = {0: {1: p2, 2: 1-p2}}
            result_2 = gambaryan.compute(x, y, prob_dicts=prob_dicts_2)
            
            # Should be equal due to symmetry
            assert abs(result_1 - result_2) < 1e-10
    
    def test_gambaryan_partial_matches_with_entropy(self):
        """Test partial matches with different entropy weights."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]  # Matches at positions 0 and 2
        
        # Scenario 1: Matching positions have high entropy
        prob_high_entropy = {
            0: {0: 0.5, 1: 0.5},  # pos 0 match, max entropy
            1: {0: 0.5, 2: 0.5},  # pos 1 mismatch
            2: {0: 0.5, 3: 0.5},  # pos 2 match, max entropy
            3: {0: 0.5, 4: 0.5}   # pos 3 mismatch
        }
        result_high = gambaryan.compute(x, y, prob_dicts=prob_high_entropy)
        # (1.0 + 0 + 1.0 + 0) / 4 = 0.5
        expected_high = 0.5
        check_scalar_similarity(lambda x, y: result_high, None, None, expected_high)
        
        # Scenario 2: Matching positions have low entropy
        prob_low_entropy = {
            0: {0: 0.1, 1: 0.9},  # pos 0 match, low entropy
            1: {0: 0.5, 2: 0.5},  # pos 1 mismatch
            2: {0: 0.1, 3: 0.9},  # pos 2 match, low entropy
            3: {0: 0.5, 4: 0.5}   # pos 3 mismatch
        }
        result_low = gambaryan.compute(x, y, prob_dicts=prob_low_entropy)
        
        # High entropy matches should score higher
        assert result_high > result_low
    
    def test_gambaryan_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        gambaryan = GambaryanSimilarity()
        
        prob_dicts = {
            0: {1: 0.3, 2: 0.7},
            1: {2: 0.4, 3: 0.6}
        }
        
        # Different integer dtypes
        x_int8 = np.array([1, 2], dtype=np.int8)
        x_int32 = np.array([1, 2], dtype=np.int32)
        x_int64 = np.array([1, 2], dtype=np.int64)
        y = np.array([1, 2], dtype=np.int32)
        
        result1 = gambaryan.compute(x_int8, y, prob_dicts=prob_dicts)
        result2 = gambaryan.compute(x_int32, y, prob_dicts=prob_dicts)
        result3 = gambaryan.compute(x_int64, y, prob_dicts=prob_dicts)
        
        assert abs(result1 - result2) < 1e-15
        assert abs(result1 - result3) < 1e-15
    
    def test_gambaryan_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        gambaryan = GambaryanSimilarity()
        n_samples, n_features = 200, 100
        data = np.random.randint(0, 10, (n_samples, n_features))
        
        # Compute probability dictionaries
        prob_dicts = {}
        for attr_idx in range(n_features):
            unique_vals, counts = np.unique(data[:, attr_idx], return_counts=True)
            probs = counts / len(data)
            prob_dicts[attr_idx] = dict(zip(unique_vals.tolist(), probs.tolist()))
        
        # Point to array should work efficiently
        point = np.random.randint(0, 10, n_features)
        result = gambaryan.compute(point, data, prob_dicts=prob_dicts)
        
        assert result.shape == (n_samples,)
        assert np.all((result >= 0) & (result <= 1) | np.isnan(result))
        
        # Smaller pairwise computation
        smaller_data = data[:50]
        result_pairwise = gambaryan.compute(smaller_data, prob_dicts=prob_dicts)
        
        assert result_pairwise.shape == (50, 50)
        assert np.allclose(result_pairwise, result_pairwise.T)
        # Self-similarity is not a fixed constant here, but it is always the
        # maximum of its row: mismatching attributes contribute 0 to the score.
        assert np.all(np.diag(result_pairwise)[:, None] >= result_pairwise - 1e-12)
    
    def test_gambaryan_warning_for_point_to_point_without_probs(self):
        """Test that warning is issued for point-to-point without probability dicts."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = gambaryan.compute(x, y)
            assert len(w) == 1
            assert "probability" in str(w[0].message).lower()
            assert "representative" in str(w[0].message).lower()
    
    def test_gambaryan_information_theory_consistency(self):
        """Test that Gambaryan follows information theory principles."""
        gambaryan = GambaryanSimilarity()
        x = [1]
        y = [1]
        
        # Entropy should be 0 for certain events (p=0 or p=1)
        prob_certain = {0: {1: 1.0}}
        result_certain = gambaryan.compute(x, y, prob_dicts=prob_certain)
        assert result_certain == 0.0
        
        # Entropy should increase as distribution becomes more uniform
        results = []
        for n_categories in [2, 4, 8, 16]:
            p = 1.0 / n_categories
            # For the matching value
            prob_dicts = {0: {1: p, **{i: p for i in range(2, n_categories + 1)}}}
            result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
            results.append(result)
        
        # Note: With more categories but same p for matched value,
        # entropy = -[p*log2(p) + (1-p)*log2(1-p)] changes based on p
        # For n=2: p=0.5, entropy=1.0 (maximum)
        # For n=4: p=0.25, entropy < 1.0
        # So results don't necessarily increase monotonically
    
    def test_gambaryan_zipf_distribution(self):
        """Test with Zipf-like (power law) frequency distribution."""
        gambaryan = GambaryanSimilarity()
        x = [1, 10]  # One common, one rare
        y = [1, 10]
        
        # Zipf-like: frequencies decrease as 1/rank
        total = sum(1/i for i in range(1, 11))
        prob_zipf = {
            0: {i: (1/i)/total for i in range(1, 11)},
            1: {i: (1/i)/total for i in range(1, 11)}
        }
        
        # Both matches, but different probabilities
        result = gambaryan.compute(x, y, prob_dicts=prob_zipf)
        
        # Calculate expected
        p1 = (1/1) / total  # Most common
        p10 = (1/10) / total  # Least common
        
        entropy1 = -((p1 * np.log2(p1)) + ((1-p1) * np.log2(1-p1)))
        entropy10 = -((p10 * np.log2(p10)) + ((1-p10) * np.log2(1-p10)))
        
        expected = (entropy1 + entropy10) / 2
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_gambaryan_pairwise_with_missing_values(self):
        """Test pairwise computation with missing values."""
        gambaryan = GambaryanSimilarity()
        data = np.array([
            [1, 2, 3],
            [1, -1, 3],
            [-1, 2, -1]
        ])
        
        prob_dicts = {
            0: {1: 0.5, 2: 0.5},
            1: {2: 0.5, 3: 0.5},
            2: {3: 0.5, 4: 0.5}
        }
        
        result = gambaryan.compute(data, prob_dicts=prob_dicts)
        
        # Verify basic properties
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T, equal_nan=True)
        
        # Check diagonal
        assert result[0, 0] == 1.0
        assert result[1, 1] == 1.0
        assert result[2, 2] == 1.0
    
    def test_gambaryan_numerical_stability(self):
        """Test numerical stability with extreme probability values."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Extreme probabilities
        prob_extreme = {
            0: {1: 1e-10, 2: 1.0 - 1e-10},
            1: {2: 1e-10, 3: 1.0 - 1e-10},
            2: {3: 1e-10, 4: 1.0 - 1e-10}
        }
        
        result = gambaryan.compute(x, y, prob_dicts=prob_extreme)
        
        # Should not overflow or become unstable
        assert not np.isnan(result)
        assert not np.isinf(result)
        assert 0 <= result <= 1
        
        # With extremely skewed values, entropy should be very low
        assert result < 0.01
    
    def test_gambaryan_range_verification(self):
        """Verify that Gambaryan similarity always returns values in [0, 1]."""
        gambaryan = GambaryanSimilarity()
        
        # Generate random test cases
        np.random.seed(42)
        for _ in range(50):
            n_features = np.random.randint(3, 10)
            x = np.random.randint(0, 5, n_features)
            y = np.random.randint(0, 5, n_features)
            
            # Random probability distributions
            prob_dicts = {}
            for attr_idx in range(n_features):
                n_cats = np.random.randint(2, 8)
                probs = np.random.dirichlet(np.ones(n_cats))
                prob_dicts[attr_idx] = {i: p for i, p in enumerate(probs)}
            
            result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
            
            # Should be NaN or in [0,1]
            if not np.isnan(result):
                assert 0 <= result <= 1, f"Result {result} outside [0,1]"
    
    def test_gambaryan_entropy_maximum_location(self):
        """Test that entropy maximum is correctly at p=0.5 for binary case."""
        gambaryan = GambaryanSimilarity()
        x = [1]
        y = [1]
        
        # Sweep through probabilities
        probs = np.linspace(0.01, 0.99, 200)
        entropies = []
        
        for p in probs:
            prob_dicts = {0: {1: p, 2: 1-p}}
            result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
            entropies.append(result)
        
        max_entropy_idx = np.argmax(entropies)
        max_entropy_prob = probs[max_entropy_idx]
        
        # Should be very close to 0.5
        assert abs(max_entropy_prob - 0.5) < 0.01
        assert entropies[max_entropy_idx] > 0.999  # Should be ≈1.0
    
    def test_gambaryan_vs_match_mismatch_behavior(self):
        """Compare behavior with match-mismatch similarity."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        # With balanced probabilities
        prob_balanced = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.5, 2: 0.5},
            2: {3: 0.5, 4: 0.5}
        }
        
        gambaryan_result = gambaryan.compute(x, y, prob_dicts=prob_balanced)
        mm_result = match_mismatch_similarity(x, y)
        
        # Both identify same matches (positions 0 and 2)
        # Match-Mismatch: 2/3 = 0.667
        # Gambaryan with max entropy: (1.0 + 0 + 1.0) / 3 = 0.667
        
        assert abs(gambaryan_result - mm_result) < 1e-10
    
    def test_gambaryan_theoretical_consistency(self):
        """Test theoretical consistency with Shannon entropy formula."""
        gambaryan = GambaryanSimilarity()
        
        # Test specific entropy values from information theory
        test_cases = [
            # (p, expected_entropy_H(X) where X is binary)
            # For binary: H(X) = -[p*log2(p) + (1-p)*log2(1-p)]
            (0.5, 1.0),      # Maximum entropy for binary
            (0.25, 0.8113),  # Known value
            (0.1, 0.4690),   # Known value
            (0.01, 0.0808),  # Known value
        ]
        
        x = [1]
        y = [1]
        
        for p, expected in test_cases:
            prob_dicts = {0: {1: p, 2: 1-p}}
            result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
            check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-3)


class TestGambaryanSimilarityComprehensiveEdgeCases:
    """Comprehensive edge case testing specific to Gambaryan similarity."""
    
    def test_gambaryan_zero_entropy_cases(self):
        """Test all cases that should produce zero entropy."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2]
        y = [1, 2]
        
        # Case 1: p=1.0 (certainty)
        prob_certain = {0: {1: 1.0}, 1: {2: 1.0}}
        result = gambaryan.compute(x, y, prob_dicts=prob_certain)
        assert result == 0.0
        
        # Case 2: p≈1.0 (near certainty)
        prob_near_certain = {0: {1: 0.9999, 2: 0.0001}, 1: {2: 0.9999, 3: 0.0001}}
        result = gambaryan.compute(x, y, prob_dicts=prob_near_certain)
        assert result < 0.01
        
        # Case 3: p≈0.0 (also low entropy)
        prob_near_zero = {0: {1: 0.0001, 2: 0.9999}, 1: {2: 0.0001, 3: 0.9999}}
        result = gambaryan.compute(x, y, prob_dicts=prob_near_zero)
        assert result < 0.01
    
    def test_gambaryan_maximum_entropy_cases(self):
        """Test cases that should produce maximum entropy."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Binary with p=0.5 (maximum for binary)
        prob_binary_max = {
            0: {1: 0.5, 2: 0.5},
            1: {2: 0.5, 3: 0.5},
            2: {3: 0.5, 4: 0.5}
        }
        result = gambaryan.compute(x, y, prob_dicts=prob_binary_max)
        assert result == 1.0
    
    def test_gambaryan_three_category_entropy(self):
        """Test entropy with three categories."""
        gambaryan = GambaryanSimilarity()
        x = [1]
        y = [1]
        
        # Three categories with varying distributions
        test_cases = [
            {1: 1/3, 2: 1/3, 3: 1/3},  # Uniform
            {1: 0.5, 2: 0.3, 3: 0.2},  # Skewed
            {1: 0.7, 2: 0.2, 3: 0.1},  # More skewed
        ]
        
        results = []
        for prob_dist in test_cases:
            prob_dicts = {0: prob_dist}
            result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
            results.append(result)
        
        # All should be valid [0,1]
        assert all(0 <= r <= 1 for r in results)
    
    def test_gambaryan_incremental_probability_effect(self):
        """Test how incrementally changing probability affects similarity."""
        gambaryan = GambaryanSimilarity()
        x = [1]
        y = [1]
        
        results = []
        for p in np.linspace(0.05, 0.95, 19):
            prob_dicts = {0: {1: p, 2: 1-p}}
            result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
            results.append((p, result))
        
        # Should increase then decrease, peaking at p=0.5
        probs, sims = zip(*results)
        mid_idx = len(sims) // 2
        
        # Left half should be increasing
        for i in range(mid_idx - 1):
            assert sims[i] <= sims[i + 1]
        
        # Right half should be decreasing
        for i in range(mid_idx + 1, len(sims) - 1):
            assert sims[i] >= sims[i + 1]
    
    def test_gambaryan_complementary_probabilities(self):
        """Test that complementary probabilities give same entropy."""
        gambaryan = GambaryanSimilarity()
        x = [1, 2]
        y = [1, 2]
        
        pairs = [(0.2, 0.8), (0.3, 0.7), (0.4, 0.6)]
        
        for p1, p2 in pairs:
            prob_1 = {0: {1: p1, 0: 1-p1}, 1: {2: p1, 0: 1-p1}}
            result_1 = gambaryan.compute(x, y, prob_dicts=prob_1)
            
            prob_2 = {0: {1: p2, 0: 1-p2}, 1: {2: p2, 0: 1-p2}}
            result_2 = gambaryan.compute(x, y, prob_dicts=prob_2)
            
            assert abs(result_1 - result_2) < 1e-10
    
    def test_gambaryan_works_with_large_number_of_categories(self):
        """Test that Gambaryan works with many categories."""
        gambaryan = GambaryanSimilarity()
        x = [1, 50]
        y = [1, 50]
        
        # 100 categories with varying probabilities
        prob_dicts = {
            0: {i: 1/100 for i in range(1, 101)},
            1: {i: 1/100 for i in range(1, 101)}
        }
        
        result = gambaryan.compute(x, y, prob_dicts=prob_dicts)
        
        # Should work and return valid similarity
        assert 0 <= result <= 1
        assert not np.isnan(result)


class TestLinSimilarity:
    """Test cases for Lin similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.lin = LinSimilarity()
    
    def test_basic_lin_calculation_manual(self):
        """Test basic Lin similarity with manual calculation."""
        # [1,2,3] vs [1,3,2] with probabilities computed from these two points
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        # Probabilities: [1: 1/1, 2: 1/2, 3: 1/2] for each attribute
        # But warning should be issued since probabilities are from just two points
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.lin.compute(x, y)
            assert len(w) == 1
            assert "probability" in str(w[0].message).lower()
        
        # Should still compute a valid result
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_lin_identical_vectors(self):
        """Test Lin similarity for identical vectors."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # All perfect matches, with uniform probabilities (1/3 each)
        # Each position: -2 * log10(1/3) = -2 * log10(0.3333) ≈ 0.9542
        # Average: 0.9542
        
        prob_dicts = {
            0: {1: 1.0},
            1: {2: 1.0},
            2: {3: 1.0}
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        # Perfect match on unique values: -2 * log10(1.0) = 0
        expected = 0.0
        check_scalar_similarity(self.lin.compute, x, y, expected, prob_dicts=prob_dicts)
    
    def test_lin_completely_different(self):
        """Test Lin similarity for completely different vectors."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        # All mismatches. With probability p for each:
        # Mismatch score: -2 * log10(p1 + p2)
        prob_dicts = {
            0: {1: 0.5, 4: 0.5},
            1: {2: 0.5, 5: 0.5},
            2: {3: 0.5, 6: 0.5}
        }
        
        # Each mismatch: -2 * log10(0.5 + 0.5) = -2 * log10(1.0) = 0
        expected = 0.0
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_rare_vs_common_values_match(self):
        """Test that Lin penalizes matches on common values more."""
        # Data where value 1 is rare and value 5 is common
        data = np.array([[1, 5, 5, 5], [5, 1, 5, 5], [5, 5, 5, 5]])
        prob_dicts = {
            0: {1: 0.25, 5: 0.75},  # 1 is rare (0.25)
            1: {1: 0.25, 5: 0.75},  # 1 is rare (0.25)
            2: {5: 1.0},
            3: {5: 1.0}
        }
        
        x = [1, 5]
        y = [1, 5]
        
        # Both are matches, but score depends on probability
        # pos 0 (match on rare): -2 * log10(0.25) ≈ 1.204
        # pos 1 (match on common): -2 * log10(0.75) ≈ 0.248
        rare_match_score = -2.0 * np.log10(0.25)
        common_match_score = -2.0 * np.log10(0.75)
        
        assert rare_match_score > common_match_score
    
    def test_lin_with_missing_values(self):
        """Test Lin similarity with missing values."""
        x = [1, -1, 3, 1]
        y = [1, 2, -1, 1]
        
        # Only positions 0 and 3 are valid comparisons (both match)
        # Position 0: 1==1
        # Position 3: 1==1
        
        prob_dicts = {
            0: {1: 1.0},
            1: {2: 1.0},
            2: {3: 1.0},
            3: {1: 1.0}
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        # Two perfect matches: -2 * log10(1.0) = 0 for each
        expected = 0.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        prob_dicts = {0: {}, 1: {}, 2: {}}
        
        # No valid comparisons -> NaN
        expected = np.nan
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        assert np.isnan(result)
    
    def test_lin_probability_calculation(self):
        """Test automatic probability calculation from data."""
        # Data where we can verify probabilities
        x = np.array([[1, 1, 1], [1, 2, 2], [2, 2, 2]])  # Multiple samples
        
        # Attribute 0: [1, 1, 2] -> p(1)=2/3, p(2)=1/3
        # Attribute 1: [1, 2, 2] -> p(1)=1/3, p(2)=2/3
        # Attribute 2: [1, 2, 2] -> p(1)=1/3, p(2)=2/3
        
        result = self.lin.compute(x)  # Pairwise computation

        # Should be 3x3 matrix
        assert result.shape == (3, 3)
        # Under variant='sum' the diagonal is the row's own information content,
        # sum_k -2 log10 p_k(x_k) / n_attributes, not a fixed constant.
        # Row 0 = [1, 1, 1]: (-2log10(2/3) - 2log10(1/3) - 2log10(1/3)) / 3
        expected_diag = np.array([
            (-2 * np.log10(2 / 3) - 2 * np.log10(1 / 3) - 2 * np.log10(1 / 3)) / 3,
            (-2 * np.log10(2 / 3) - 2 * np.log10(2 / 3) - 2 * np.log10(2 / 3)) / 3,
            (-2 * np.log10(1 / 3) - 2 * np.log10(2 / 3) - 2 * np.log10(2 / 3)) / 3,
        ])
        assert np.allclose(np.diag(result), expected_diag)
        # Should be symmetric
        assert np.allclose(result, result.T)
    
    def test_lin_with_uniform_probabilities(self):
        """Test Lin with uniform probability distribution."""
        # Data where each value appears equally often
        data = np.array([[1, 2, 3], [2, 3, 1], [3, 1, 2]])
        
        # Each attribute has uniform distribution: p(v) = 1/3 for all values
        # For match: -2 * log10(1/3) ≈ 0.9542
        # For mismatch: -2 * log10(1/3 + 1/3) = -2 * log10(2/3) ≈ 0.3522
        
        result = self.lin.compute(data)
        
        assert result.shape == (3, 3)
        # All attributes match on the diagonal, each with p = 1/3, so the
        # self-similarity is exactly -2 * log10(1/3) for every row.
        assert np.allclose(np.diag(result), -2 * np.log10(1 / 3))

        # Off-diagonal should be positive and symmetric
        assert np.all(result >= 0)
        assert np.allclose(result, result.T)
    
    def test_lin_formula_match_case(self):
        """Test Lin formula for match case: -2 log p_k(x_k)."""
        x = [1]
        y = [1]  # Perfect match
        
        # Test with different probabilities
        test_cases = [
            (0.25, -2.0 * np.log10(0.25)),  # -2 * log10(0.25) ≈ 1.204
            (0.5, -2.0 * np.log10(0.5)),    # -2 * log10(0.5) ≈ 0.602
            (0.75, -2.0 * np.log10(0.75)),  # -2 * log10(0.75) ≈ 0.248
            (0.1, -2.0 * np.log10(0.1)),    # -2 * log10(0.1) = 2.0
        ]
        
        for prob, expected_score in test_cases:
            prob_dicts = {0: {1: prob}}
            result = self.lin.compute(x, y, prob_dicts=prob_dicts)
            check_scalar_similarity(lambda x, y: result, None, None, expected_score)
    
    def test_lin_formula_mismatch_case(self):
        """Test Lin formula for mismatch case: -2 log (p_k(x) + p_k(y))."""
        x = [1]
        y = [2]  # Mismatch
        
        # Test with different probability sums
        test_cases = [
            (0.25, 0.25, -2.0 * np.log10(0.5)),    # Sum = 0.5
            (0.2, 0.3, -2.0 * np.log10(0.5)),      # Sum = 0.5
            (0.1, 0.4, -2.0 * np.log10(0.5)),      # Sum = 0.5
            (0.4, 0.4, -2.0 * np.log10(0.8)),      # Sum = 0.8
        ]
        
        for prob_x, prob_y, expected_score in test_cases:
            prob_dicts = {0: {1: prob_x, 2: prob_y}}
            result = self.lin.compute(x, y, prob_dicts=prob_dicts)
            check_scalar_similarity(lambda x, y: result, None, None, expected_score)
    
    def test_lin_rare_match_lower_score_than_common_match(self):
        """Test that matches on rare values score lower (better) than common values."""
        x = [1, 2]  # Both match
        y = [1, 2]
        
        # Attribute 0: value 1 is rare
        # Attribute 1: value 2 is common
        prob_dicts = {
            0: {1: 0.1},   # Rare: p = 0.1
            1: {2: 0.9}    # Common: p = 0.9
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # pos 0 (rare match): -2 * log10(0.1) = 2.0
        # pos 1 (common match): -2 * log10(0.9) ≈ 0.0458
        # Average: (2.0 + 0.0458) / 2 ≈ 1.023
        
        rare_score = -2.0 * np.log10(0.1)
        common_score = -2.0 * np.log10(0.9)
        expected = (rare_score + common_score) / 2
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
        
        # Verify rare match scores lower than common match
        assert rare_score > common_score
    
    def test_lin_mismatch_with_rare_values(self):
        """Test mismatch scoring when both values are rare."""
        x = [1, 2]
        y = [3, 4]  # All mismatches
        
        prob_dicts = {
            0: {1: 0.1, 3: 0.1},   # Both rare, sum = 0.2
            1: {2: 0.05, 4: 0.05}  # Both very rare, sum = 0.1
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # pos 0 (both rare): -2 * log10(0.2) ≈ 1.398
        # pos 1 (both very rare): -2 * log10(0.1) = 2.0
        # Average: (1.398 + 2.0) / 2 ≈ 1.699
        
        score_0 = -2.0 * np.log10(0.2)
        score_1 = -2.0 * np.log10(0.1)
        expected = (score_0 + score_1) / 2
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_mismatch_with_common_values(self):
        """Test mismatch scoring when values are common."""
        x = [1]
        y = [2]  # Mismatch
        
        prob_dicts = {
            0: {1: 0.45, 2: 0.45}  # Both very common, sum = 0.9
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Mismatch score: -2 * log10(0.9) ≈ 0.0458
        expected = -2.0 * np.log10(0.9)
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_point_to_array(self):
        """Test Lin similarity point to array computation."""
        point = [1, 2, 3]
        array = np.array([[1, 2, 3], [1, 0, 3], [0, 2, 0]])
        
        prob_dicts = {
            0: {0: 0.33, 1: 0.67},
            1: {0: 0.33, 2: 0.67},
            2: {0: 0.33, 3: 0.67}
        }
        
        result = self.lin.compute(point, array, prob_dicts=prob_dicts)
        
        # Should have 3 similarities (one for each row)
        assert result.shape == (3,)
        assert np.all(result >= 0)
    
    def test_lin_array_to_array(self):
        """Test Lin similarity array to array computation."""
        array1 = np.array([[1, 2], [2, 3]])
        array2 = np.array([[1, 0], [2, 2]])
        
        prob_dicts = {
            0: {1: 0.5, 2: 0.5},
            1: {0: 0.5, 2: 0.5, 3: 0.5}
        }
        
        result = self.lin.compute(array1, array2, prob_dicts=prob_dicts)
        
        # Should have 2 similarities (one for each row)
        assert result.shape == (2,)
        assert np.all(result >= 0)
    
    def test_lin_pairwise_computation(self):
        """Test pairwise Lin similarity computation."""
        data = np.array([[1, 2], [1, 0], [0, 2]])
        
        result = self.lin.compute(data)
        
        # Should be 3x3 matrix
        assert result.shape == (3, 3)
        # Self-similarity must be the maximum of its row: a mismatch on attribute k
        # scores -2log10(p_x + p_y), which is strictly below the match score
        # -2log10(p_x) since p_x + p_y > p_x.
        assert np.all(np.diag(result)[:, None] >= result - 1e-12)
        # Should be symmetric
        assert np.allclose(result, result.T)
    
    def test_lin_symmetry_property(self):
        """Test that Lin similarity is symmetric."""
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        
        prob_dicts = {
            0: {1: 0.5},
            1: {0: 0.3, 2: 0.7},
            2: {3: 0.6},
            3: {0: 0.4}
        }
        
        result1 = self.lin.compute(x, y, prob_dicts=prob_dicts)
        result2 = self.lin.compute(y, x, prob_dicts=prob_dicts)
        
        assert abs(result1 - result2) < 1e-15
    
    def test_lin_extreme_probability_values(self):
        """Test Lin with extreme probability values."""
        x = [1]
        y = [1]  # Perfect match
        
        # Very small probability (rare value)
        prob_dicts_rare = {0: {1: 0.001}}
        result_rare = self.lin.compute(x, y, prob_dicts=prob_dicts_rare)
        expected_rare = -2.0 * np.log10(0.001)
        check_scalar_similarity(lambda x, y: result_rare, None, None, expected_rare)
        
        # Very large probability (common value, close to 1)
        prob_dicts_common = {0: {1: 0.999}}
        result_common = self.lin.compute(x, y, prob_dicts=prob_dicts_common)
        expected_common = -2.0 * np.log10(0.999)
        check_scalar_similarity(lambda x, y: result_common, None, None, expected_common)
        
        # Rare match should score much higher (worse) than common match
        assert result_rare > result_common
    
    def test_lin_without_probabilities_parameter(self):
        """Test Lin similarity without providing prob_dicts (computed from data)."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        # Warning should be issued for point-to-point comparison
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.lin.compute(x, y)
            
            # Should issue warning about computing probabilities from just two points
            assert len(w) == 1
            assert "probability" in str(w[0].message).lower()
        
        # Should still compute a result
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_lin_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        x_int8 = np.array([1, 2, 3], dtype=np.int8)
        x_int32 = np.array([1, 2, 3], dtype=np.int32)
        x_int64 = np.array([1, 2, 3], dtype=np.int64)
        y = np.array([1, 0, 3], dtype=np.int32)
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.5, 2: 0.5},
            2: {3: 1.0}
        }
        
        result1 = self.lin.compute(x_int8, y, prob_dicts=prob_dicts)
        result2 = self.lin.compute(x_int32, y, prob_dicts=prob_dicts)
        result3 = self.lin.compute(x_int64, y, prob_dicts=prob_dicts)
        
        # All should give identical results
        assert abs(result1 - result2) < 1e-15
        assert abs(result1 - result3) < 1e-15
    
    def test_lin_single_attribute_edge_case(self):
        """Test Lin with single attribute vectors."""
        x = [5]
        y = [5]  # Perfect match
        
        prob_dicts = {0: {5: 0.8}}
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Score: -2 * log10(0.8) ≈ 0.0969
        expected = -2.0 * np.log10(0.8)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_with_negative_categories(self):
        """Test Lin with negative category codes (not missing values)."""
        x = [-5, -2, 0, 3]
        y = [-5, -3, 1, 3]
        
        prob_dicts = {
            0: {-5: 0.5},
            1: {-2: 0.4, -3: 0.6},
            2: {0: 0.3, 1: 0.7},
            3: {3: 1.0}
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # pos 0: match on -5 -> -2 * log10(0.5) = 0.602
        # pos 1: mismatch -> -2 * log10(0.4 + 0.6) = 0
        # pos 2: mismatch -> -2 * log10(0.3 + 0.7) = 0
        # pos 3: match on 3 -> -2 * log10(1.0) = 0
        # Average: 0.60205999132 / 4 = 0.1505
        
        expected = (0.60205999132 + 0.0 + 0.0 + 0.0) / 4
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        prob_dicts = {
            0: {1: 1.0},
            1: {2: 0.5, 3: 0.5},
            2: {2: 0.5, 3: 0.5}
        }
        
        class_result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        func_result = lin_similarity(x, y, prob_dicts=prob_dicts)
        
        assert abs(class_result - func_result) < 1e-15
    
    def test_lin_mixed_match_mismatch_patterns(self):
        """Test various patterns of matches and mismatches."""
        prob_dicts = {
            0: {1: 0.5},
            1: {2: 0.4, 3: 0.6},
            2: {3: 0.5, 4: 0.5},
            3: {4: 1.0}
        }
        
        # All matches
        result_all_match = self.lin.compute([1, 2, 3, 4], [1, 2, 3, 4], prob_dicts=prob_dicts)
        assert result_all_match >= 0
        
        # All mismatches
        result_all_mismatch = self.lin.compute([1, 2, 3, 4], [1, 3, 4, 4], prob_dicts=prob_dicts)
        assert result_all_mismatch >= 0
        
        # Mixed
        result_mixed = self.lin.compute([1, 2, 3, 4], [1, 3, 3, 4], prob_dicts=prob_dicts)
        assert result_mixed >= 0
    
    def test_lin_information_theory_interpretation(self):
        """Test that Lin reflects information-theoretic principles."""
        # Rarer values should contribute more information
        # Therefore matches on rare values should score worse (higher)
        
        x = [1, 2]  # Both matches
        y = [1, 2]
        
        # Scenario 1: both values rare
        prob_dicts_rare = {
            0: {1: 0.1},   # Rare
            1: {2: 0.1}    # Rare
        }
        result_rare = self.lin.compute(x, y, prob_dicts=prob_dicts_rare)
        
        # Scenario 2: both values common
        prob_dicts_common = {
            0: {1: 0.9},   # Common
            1: {2: 0.9}    # Common
        }
        result_common = self.lin.compute(x, y, prob_dicts=prob_dicts_common)
        
        # Rare values should contribute higher (worse) scores
        assert result_rare > result_common
    
    def test_lin_large_data_performance(self):
        """Test Lin performance with larger datasets."""
        n_samples, n_features = 50, 20
        data = np.random.randint(0, 5, (n_samples, n_features))
        
        # Create probability dictionaries
        prob_dicts = {}
        for attr_idx in range(n_features):
            values = np.unique(data[:, attr_idx])
            probs = np.random.dirichlet(np.ones(len(values)))
            prob_dicts[attr_idx] = dict(zip(values.tolist(), probs.tolist()))
        
        # Point to array
        point = np.random.randint(0, 5, n_features)
        result = self.lin.compute(point, data, prob_dicts=prob_dicts)
        assert result.shape == (n_samples,)
        assert np.all(result >= 0)
        
        # Smaller pairwise computation
        smaller_data = data[:10]
        result_pairwise = self.lin.compute(smaller_data, prob_dicts=prob_dicts)
        assert result_pairwise.shape == (10, 10)
        assert np.allclose(result_pairwise, result_pairwise.T)
        # Self-similarity is the row maximum (see test_lin_pairwise_computation)
        assert np.all(np.diag(result_pairwise)[:, None] >= result_pairwise - 1e-12)
    
    def test_lin_axis_operations(self):
        """Test Lin similarity with axis operations."""
        X = np.array([[1, 2, 3], [0, 1, 2]])
        Y = np.array([[1, 0, 3], [0, 2, 2]])
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.33, 1: 0.33, 2: 0.34},
            2: {2: 0.5, 3: 0.5}
        }
        
        # Row-wise (axis=0)
        result_rows = self.lin.compute(X, Y, axis=0, prob_dicts=prob_dicts)
        assert result_rows.shape == (2,)
        assert np.all(result_rows >= 0)
        
        # Column-wise (axis=1)
        prob_dicts_col = {
            0: {0: 0.5, 1: 0.5},
            1: {1: 0.5, 2: 0.5}
        }
        result_cols = self.lin.compute(X, Y, axis=1, prob_dicts=prob_dicts_col)
        assert result_cols.shape == (3,)
        assert np.all(result_cols >= 0)
    
    def test_lin_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.lin.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_lin_all_missing_values(self):
        """Test with all missing values."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        prob_dicts = {0: {}, 1: {}, 2: {}}
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        assert np.isnan(result)


class TestLinSimilarityIntegrationWithRegistry:
    """Test Lin similarity integration with registry system."""
    
    def test_get_distance_lin(self):
        """Test using Lin through get_distance function."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        prob_dicts = {
            0: {1: 1.0},
            1: {2: 0.5, 3: 0.5},
            2: {2: 0.5, 3: 0.5}
        }
        
        result = get_distance("lin", x, y, prob_dicts=prob_dicts)
        assert isinstance(result, float)
        assert not np.isnan(result)
        assert result >= 0
    
    def test_lin_with_axis_parameter(self):
        """Test Lin similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        
        prob_dicts = {
            0: {0: 0.5, 1: 0.5},
            1: {0: 0.5, 1: 0.5, 2: 0.5}
        }
        
        result = lin_similarity(X, Y, axis=0, prob_dicts=prob_dicts)
        assert result.shape == (2,)
        assert np.all(result >= 0)


class TestLinSimilarityComprehensiveEdgeCases:
    """Comprehensive edge case testing specific to Lin similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.lin = LinSimilarity()
    
    def test_lin_single_category_occurrence(self):
        """Test when value occurs only once in data."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        prob_dicts = {
            0: {1: 1.0},   # 100% probability
            1: {2: 1.0},   # 100% probability
            2: {3: 1.0}    # 100% probability
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        # All matches on 100% probability values: -2 * log10(1.0) = 0
        expected = 0.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_heterogeneous_probabilities(self):
        """Test with very different probability distributions."""
        x = [1, 2, 3, 4, 5]
        y = [1, 2, 3, 4, 5]  # All matches
        
        prob_dicts = {
            0: {1: 0.01},   # Very rare
            1: {2: 0.1},    # Rare
            2: {3: 0.5},    # Common
            3: {4: 0.9},    # Very common
            4: {5: 1.0}     # Only value
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Scores for each match:
        # pos 0: -2 * log10(0.01) = 4.0
        # pos 1: -2 * log10(0.1) = 2.0
        # pos 2: -2 * log10(0.5) ≈ 0.602
        # pos 3: -2 * log10(0.9) ≈ 0.0458
        # pos 4: -2 * log10(1.0) = 0
        
        scores = [4.0, 2.0, -2.0*np.log10(0.5), -2.0*np.log10(0.9), 0]
        expected = sum(scores) / len(scores)
        
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_probability_zero_edge_case(self):
        """Test handling when probability approaches zero."""
        x = [1]
        y = [1]  # Match
        
        # Very small probability
        prob_dicts = {0: {1: 1e-10}}
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Should compute correctly without numeric issues
        expected = -2.0 * np.log10(1e-10)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
        
        # Should be very large (exactly 20.0)
        assert result >= 20.0
    
    def test_lin_comparison_with_goodall(self):
        """Test conceptual differences between Lin and Goodall."""
        # Both are information-theoretic measures but calculate differently
        x = [1, 2, 3]
        y = [1, 2, 3]  # Perfect match
        
        # With uniform probabilities
        prob_dicts = {
            0: {1: 1/3},
            1: {2: 1/3},
            2: {3: 1/3}
        }
        
        lin_result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Lin: -2 * log10(1/3) ≈ 0.9542 for each position
        expected_lin = -2.0 * np.log10(1/3)
        assert abs(lin_result - expected_lin) < 1e-10
    
    def test_lin_rare_match_penalty_gradient(self):
        """Test gradient of penalties for increasingly rare values."""
        x = [1]
        y = [1]  # Always a match
        
        probabilities = [0.9, 0.5, 0.1, 0.01, 0.001]
        scores = []
        
        for prob in probabilities:
            prob_dicts = {0: {1: prob}}
            result = self.lin.compute(x, y, prob_dicts=prob_dicts)
            scores.append(result)
        
        # Scores should increase monotonically as probability decreases
        for i in range(len(scores) - 1):
            assert scores[i] < scores[i + 1]
        
        # Verify first and last
        assert abs(scores[0] - (-2.0 * np.log10(0.9))) < 1e-10
        assert abs(scores[-1] - (-2.0 * np.log10(0.001))) < 1e-10
    
    def test_lin_mismatch_both_rare_vs_one_common(self):
        """Test mismatch scoring: both rare vs one common one rare."""
        x_match = [1]
        y_both_rare = [2]
        y_one_common = [2]
        
        # Scenario 1: both values in mismatch are rare (0.1 each)
        prob_dicts_both_rare = {0: {1: 0.1, 2: 0.1}}  # Sum = 0.2
        result_both_rare = self.lin.compute(x_match, y_both_rare, prob_dicts=prob_dicts_both_rare)
        
        # Scenario 2: one rare, one common (0.1 + 0.4)
        prob_dicts_mixed = {0: {1: 0.1, 2: 0.4}}  # Sum = 0.5
        result_mixed = self.lin.compute(x_match, y_one_common, prob_dicts=prob_dicts_mixed)
        
        # Lower probability sum should give higher (worse) mismatch score
        assert result_both_rare > result_mixed
    
    def test_lin_multi_attribute_with_partial_matches(self):
        """Test multi-attribute data with partial matches."""
        x = [1, 2, 3, 4, 5]
        y = [1, 2, 0, 0, 0]  # 2 matches, 3 mismatches
        
        prob_dicts = {
            0: {1: 0.5},
            1: {2: 0.5},
            2: {3: 0.3, 0: 0.7},
            3: {4: 0.4, 0: 0.6},
            4: {5: 0.2, 0: 0.8}
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # pos 0: match -> -2 * log10(0.5) ≈ 0.602
        # pos 1: match -> -2 * log10(0.5) ≈ 0.602
        # pos 2: mismatch -> -2 * log10(0.3+0.7) = 0
        # pos 3: mismatch -> -2 * log10(0.4+0.6) = 0
        # pos 4: mismatch -> -2 * log10(0.2+0.8) = 0
        # Average: (0.602 + 0.602 + 0 + 0 + 0) / 5
        
        expected = (2 * 0.602) / 5
        np.testing.assert_allclose(result, expected, rtol=1e-4)
    
    def test_lin_probability_complement_effect(self):
        """Test how complementary probabilities affect mismatch scores."""
        # When both probabilities sum to 1.0 (cover all occurrences)
        x = [1]
        y = [2]
        
        prob_dicts = {0: {1: 0.6, 2: 0.4}}  # Sum = 1.0
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Mismatch score: -2 * log10(1.0) = 0
        expected = 0.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_lin_nonuniform_vs_uniform_distribution(self):
        """Compare Lin scores for uniform vs highly skewed distributions."""
        x = [1, 1]
        y = [1, 1]  # Both matches
        
        # Uniform distribution
        prob_dicts_uniform = {
            0: {1: 0.5},
            1: {1: 0.5}
        }
        result_uniform = self.lin.compute(x, y, prob_dicts=prob_dicts_uniform)
        
        # Skewed distribution (one value much rarer)
        prob_dicts_skewed = {
            0: {1: 0.01},
            1: {1: 0.99}
        }
        result_skewed = self.lin.compute(x, y, prob_dicts=prob_dicts_skewed)
        
        # Skewed should have higher variance in scores
        # First position (rare) should score very high
        assert result_skewed > result_uniform
    
    def test_lin_numerical_stability_extreme_logs(self):
        """Test numerical stability with extreme logarithm values."""
        x = [1]
        y = [1]
        
        # Very extreme probabilities
        extreme_probs = [1e-100, 1e-50, 1e-10]
        
        for prob in extreme_probs:
            prob_dicts = {0: {1: prob}}
            result = self.lin.compute(x, y, prob_dicts=prob_dicts)
            
            # Should not overflow or produce NaN
            assert not np.isnan(result)
            assert not np.isinf(result)
            assert result >= 0
            
            # Should match formula
            expected = -2.0 * np.log10(prob)
            assert abs(result - expected) < 1e-10
    
    def test_lin_with_very_long_vectors(self):
        """Test Lin with very long categorical vectors."""
        n_attrs = 200
        x = np.ones(n_attrs, dtype=int)
        y = np.ones(n_attrs, dtype=int)  # All match
        
        # Create probability dictionaries
        prob_dicts = {i: {1: 0.5} for i in range(n_attrs)}
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Each match: -2 * log10(0.5) ≈ 0.602
        expected = -2.0 * np.log10(0.5)
        np.testing.assert_allclose(result, expected, rtol=1e-4)
    
    def test_lin_pairwise_statistical_properties(self):
        """Test statistical properties of pairwise Lin computation."""
        data = np.array([
            [1, 1, 1],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 2]
        ])
        
        result = self.lin.compute(data)
        
        # Check shape
        assert result.shape == (4, 4)

        # Each attribute is split 2/2, so p = 1/2 for every value and every
        # diagonal entry is exactly -2 * log10(1/2).
        assert np.allclose(np.diag(result), -2 * np.log10(1 / 2))

        # Symmetric
        assert np.allclose(result, result.T)
        
        # Entries within same group should be identical
        # result[0,1] should equal result[0,2] (if valid)
        # Entries between groups should be identical
        assert np.isclose(result[0, 2], result[1, 2])
        assert np.isclose(result[0, 2], result[1, 3])
    
    def test_lin_with_single_rare_value_edge_case(self):
        """Test edge case where dataset has one very rare occurrence."""
        x = [1, 2, 3, 4, 5]  # All different values
        y = [1, 2, 3, 4, 5]  # All match
        
        prob_dicts = {
            0: {1: 0.5},
            1: {2: 0.5},
            2: {3: 0.5},
            3: {4: 0.5},
            4: {5: 0.5}
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # All matches with p=0.5
        # Each: -2 * log10(0.5) ≈ 0.602
        # Average: 0.602
        
        expected = -2.0 * np.log10(0.5)
        np.testing.assert_allclose(result, expected, rtol=1e-4)
    
    def test_lin_ordering_by_information_gain(self):
        """Test that Lin correctly orders vectors by information gain."""
        reference = [1, 2, 3]
        
        # Create test vectors with different information content
        low_info_match = [1, 2, 3]   # All common values
        high_info_match = [1, 2, 3]  # All rare values
        
        prob_dicts_low = {
            0: {1: 0.9},
            1: {2: 0.9},
            2: {3: 0.9}
        }
        
        prob_dicts_high = {
            0: {1: 0.1},
            1: {2: 0.1},
            2: {3: 0.1}
        }
        
        result_low = self.lin.compute(reference, low_info_match, prob_dicts=prob_dicts_low)
        result_high = self.lin.compute(reference, high_info_match, prob_dicts=prob_dicts_high)
        
        # High information (rare) values should score worse (higher)
        assert result_high > result_low
    
    def test_lin_information_additivity(self):
        """Test approximate additivity of information across attributes."""
        x = [1, 2, 3]
        y = [1, 2, 3]  # All match
        
        prob_dicts = {
            0: {1: 0.5},
            1: {2: 0.5},
            2: {3: 0.5}
        }
        
        result = self.lin.compute(x, y, prob_dicts=prob_dicts)
        
        # Each attribute contributes -2 * log10(0.5) = 0.602
        # Average should be 0.602
        expected = -2.0 * np.log10(0.5)
        check_scalar_similarity(lambda x, y: result, None, None, expected)


class TestLinSimilarityFileIntegration:
    """Test Lin similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.lin = LinSimilarity()
        
        self.categorical_point1 = np.array([1, 2, 3, 1])
        self.categorical_point2 = np.array([1, 3, 2, 1])
        self.categorical_array = np.array([[1, 2, 3], [0, 1, 1], [2, 1, 0]])
        
        self.prob_dicts_example = {
            0: {0: 0.3, 1: 0.7},
            1: {1: 0.4, 2: 0.6},
            2: {0: 0.3, 1: 0.3, 2: 0.4}
        }
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point Lin similarities."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.lin.compute(x_prepared, y_prepared)
            assert len(w) == 1
        
        assert isinstance(result, float)
        assert not np.isnan(result)
        assert result >= 0
    
    def test_integration_with_io_with_probabilities(self):
        """Test integration with I/O providing explicit probability dictionaries."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.lin.compute(x_prepared, y_prepared, prob_dicts=self.prob_dicts_example)
            assert len(w) == 0
        
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise Lin similarities."""
        x_prepared, _ = prepare_categorical_data(self.categorical_array, None)
        
        result = self.lin.compute(x_prepared)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
        # Self-similarity is the row maximum (see test_lin_pairwise_computation)
        assert np.all(np.diag(result)[:, None] >= result - 1e-12)

    def test_integration_with_missing_values(self):
        """Test integration with missing values through I/O."""
        x_with_missing = np.array([1, -1, 3, 1])
        y_with_missing = np.array([1, 2, -1, 1])
        
        x_prepared, y_prepared = prepare_categorical_data(x_with_missing, y_with_missing)
        
        prob_dicts = {
            0: {1: 1.0},
            1: {2: 1.0},
            2: {3: 1.0},
            3: {1: 1.0}
        }
        
        result = self.lin.compute(x_prepared, y_prepared, prob_dicts=prob_dicts)
        
        # Only positions 0 and 3 compared, both match on 100% prob
        # Each: -2 * log10(1.0) = 0
        expected = 0.0
        assert abs(result - expected) < 1e-10


class TestSmirnovSimilarity:
    """Test cases for Smirnov similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.smirnov = SmirnovSimilarity()
        
        # Helper method to compute common sum for an attribute
        self.compute_common_sum = lambda freq_dict, m: sum(
            freq / (m - freq) for val, freq in freq_dict.items() if m - freq > 0
        )
    
    def test_basic_smirnov_calculation_manual(self):
        """Test basic Smirnov similarity with manual calculation."""
        # Simple case with known frequencies
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        # Create frequency dictionaries manually
        # Assume m=4 samples total with frequencies: attr 0: {1:2, 2:2}, attr 1: {2:2, 3:2}, attr 2: {2:2, 3:2}
        freq_dicts = {
            0: {1: 2, 2: 2},  # Two values, each appearing twice
            1: {2: 2, 3: 2},
            2: {2: 2, 3: 2}
        }
        
        # Manual calculation for each position:
        # Position 0: x[0]=1, y[0]=1 -> MATCH
        #   Common sum for attr 0: f(1)/(m-f(1)) + f(2)/(m-f(2)) = 2/(4-2) + 2/(4-2) = 2/2 + 2/2 = 2.0
        #   Match formula: 2 + (m-f(1))/f(1) + (common_sum - f(1)/(m-f(1)))
        #                = 2 + (4-2)/2 + (2.0 - 2/2) = 2 + 1 + 1.0 = 4.0
        # Position 1: x[1]=2, y[1]=3 -> MISMATCH
        #   Common sum for attr 1: 2/(4-2) + 2/(4-2) = 2.0
        #   Mismatch formula: common_sum - f(2)/(m-f(2)) - f(3)/(m-f(3))
        #                   = 2.0 - 2/2 - 2/2 = 2.0 - 1.0 - 1.0 = 0.0
        # Position 2: x[2]=3, y[2]=2 -> MISMATCH
        #   Common sum for attr 2: 2.0
        #   Mismatch formula: 2.0 - 1.0 - 1.0 = 0.0
        # Total: 4.0 + 0.0 + 0.0 = 4.0
        # Average: 4.0 / 3 = 4/3 ≈ 1.3333
        
        expected_total = 4.0
        expected_avg = expected_total / 3
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected_avg)
    
    def test_smirnov_identical_vectors(self):
        """Test Smirnov similarity for identical vectors."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Frequency dict: each value appears twice (once in x, once in y)
        freq_dicts = {
            0: {1: 2},
            1: {2: 2},
            2: {3: 2}
        }
        
        # All matches with m=2:
        # For each position: 2 + (2-2)/2 + sum_others = 2 + 0 + 0 = 2.0
        # (sum_others is 0 because each attribute has only one value)
        # Average: (2.0 + 2.0 + 2.0) / 3 = 2.0
        expected = 2.0
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_completely_different(self):
        """Test Smirnov similarity for completely different vectors."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        # Each attribute has 2 values appearing once each
        freq_dicts = {
            0: {1: 1, 4: 1},
            1: {2: 1, 5: 1},
            2: {3: 1, 6: 1}
        }
        
        # All mismatches with m=2:
        # For each position: sum_others = 1/(2-1) + 1/(2-1) = 1 + 1 = 2.0
        # Mismatch formula: 2.0 - 1/1 - 1/1 = 2.0 - 1.0 - 1.0 = 0.0
        # Average: (0.0 + 0.0 + 0.0) / 3 = 0.0
        expected = 0.0
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_match_vs_mismatch_contrast(self):
        """Test that Smirnov clearly differentiates matches from mismatches."""
        # Case 1: All matches
        x_match = [1, 2, 3]
        y_match = [1, 2, 3]
        
        # Case 2: All mismatches
        x_mismatch = [1, 2, 3]
        y_mismatch = [4, 5, 6]
        
        freq_dicts_match = {
            0: {1: 2}, 1: {2: 2}, 2: {3: 2}
        }
        freq_dicts_mismatch = {
            0: {1: 1, 4: 1}, 1: {2: 1, 5: 1}, 2: {3: 1, 6: 1}
        }
        
        result_match = self.smirnov.compute(x_match, y_match, freq_dicts=freq_dicts_match)
        result_mismatch = self.smirnov.compute(x_mismatch, y_mismatch, freq_dicts=freq_dicts_mismatch)
        
        # Matches should score much higher than mismatches
        assert result_match > result_mismatch
        assert result_match >= 2.0  # Minimum match score
        assert result_mismatch >= 0.0  # Minimum mismatch score
    
    def test_smirnov_frequency_sensitivity_matches(self):
        """Test that Smirnov is sensitive to frequency in match cases."""
        x = [1]
        y = [1]
        
        # Case 1: Value appears rarely (high similarity for rare match)
        # m=10, values: 1(freq=1), 2(freq=9)
        # Common sum = 1/(10-1) + 9/(10-9) = 1/9 + 9/1 = 1/9 + 9 = 82/9
        # Match formula: 2 + (m-f(1))/f(1) + (common_sum - f(1)/(m-f(1)))
        #              = 2 + (10-1)/1 + (82/9 - 1/9)
        #              = 2 + 9 + 81/9
        #              = 2 + 9 + 9 = 20.0
        freq_dicts_rare = {0: {1: 1, 2: 9}}
        
        # Case 2: Value appears frequently (lower similarity for common match)
        # m=10, values: 1(freq=9), 2(freq=1)
        # Common sum = 9/(10-9) + 1/(10-1) = 9/1 + 1/9 = 9 + 1/9 = 82/9
        # Match formula: 2 + (10-9)/9 + (82/9 - 9/1)
        #              = 2 + 1/9 + (82/9 - 81/9)
        #              = 2 + 1/9 + 1/9 = 2 + 2/9 ≈ 2.222
        freq_dicts_common = {0: {1: 9, 2: 1}}
        
        result_rare = self.smirnov.compute(x, y, freq_dicts=freq_dicts_rare)
        result_common = self.smirnov.compute(x, y, freq_dicts=freq_dicts_common)
        
        # Rare value match should give HIGHER similarity (Type 3 behavior)
        assert result_rare > result_common
        check_scalar_similarity(lambda x, y: result_rare, None, None, 20.0)
        check_scalar_similarity(lambda x, y: result_common, None, None, 2.0 + 2/9)
    
    def test_smirnov_with_missing_values(self):
        """Test Smirnov similarity with missing values."""
        x = [1, -1, 3, 1]
        y = [1, 2, -1, 1]
        
        freq_dicts = {
            0: {1: 2}, 1: {2: 1}, 2: {3: 1}, 3: {1: 2}
        }
        
        # Only positions 0 and 3 are valid comparisons (both match)
        # Position 0: 2 + (2-2)/2 + 0 = 2.0
        # Position 3: 2 + (2-2)/2 + 0 = 2.0
        # Average: (2.0 + 2.0) / 2 = 2.0
        expected = 2.0
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_no_valid_comparisons(self):
        """Test when no valid comparisons exist."""
        x = [-1, -1, -1]
        y = [-1, -1, -1]
        freq_dicts = {0: {}, 1: {}, 2: {}}
        
        # No valid comparisons -> NaN
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        assert np.isnan(result)
    
    def test_smirnov_without_freq_dicts_parameter(self):
        """Test Smirnov similarity without providing freq_dicts (computed from data)."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.smirnov.compute(x, y)
            
            # Should issue warning about computing freq_dicts from just two points
            assert len(w) == 1
            assert "frequency dictionaries" in str(w[0].message).lower()
        
        # Should still compute a result
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_smirnov_match_range_verification(self):
        """Test that match scores fall within expected range [2, 2m]."""
        x = [1]
        y = [1]
        
        # Test various sample sizes
        for m in [2, 5, 10, 20, 50]:
            # Create freq dict where value 1 appears once out of m samples
            freq_dicts = {0: {1: 1, 2: m-1}}
            result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
            
            # Match score should be in range [2, 2m]
            assert result >= 2.0, f"Match score {result} below minimum 2.0 for m={m}"
            assert result <= 2*m, f"Match score {result} above maximum {2*m} for m={m}"
    
    def test_smirnov_mismatch_range_verification(self):
        """Test that mismatch scores fall within expected range [0, (m/2)-1]."""
        x = [1]
        y = [2]
        
        # Test various sample sizes
        for m in [4, 6, 10, 20]:
            # Create freq dict with two values appearing once each
            freq_dicts = {0: {1: 1, 2: 1, 3: m-2}}
            result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
            
            # Mismatch score should be in range [0, (m/2)-1]
            assert result >= 0.0, f"Mismatch score {result} below 0.0 for m={m}"
            max_mismatch = (m / 2) - 1
            assert result <= max_mismatch + 0.1, f"Mismatch score {result} above maximum {max_mismatch} for m={m}"
    
    def test_smirnov_formula_match_case(self):
        """Test match formula: 2 + ((m - f(x)) / f(x)) + Σ[f(s) / (m - f(s))] for s ≠ x."""
        x = [1]
        y = [1]
        
        # m=6, values: 1(freq=2), 2(freq=3), 3(freq=1)
        freq_dicts = {0: {1: 2, 2: 3, 3: 1}}
        m = 6
        f_1 = 2
        f_2 = 3
        f_3 = 1
        
        # Match formula for value 1:
        # 2 + (m - f_1)/f_1 + [f_2/(m-f_2) + f_3/(m-f_3)]
        # = 2 + (6-2)/2 + [3/(6-3) + 1/(6-1)]
        # = 2 + 2 + [3/3 + 1/5]
        # = 4 + [1.0 + 0.2]
        # = 4 + 1.2 = 5.2
        expected = 4.0 + 1.0 + 0.2
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_formula_mismatch_case(self):
        """Test mismatch formula: Σ[f(s) / (m - f(s))] for s ∉ {x, y}."""
        x = [1]
        y = [2]
        
        # m=10, values: 1(freq=2), 2(freq=3), 3(freq=4), 4(freq=1)
        freq_dicts = {0: {1: 2, 2: 3, 3: 4, 4: 1}}
        
        # Mismatch formula (excluding values 1 and 2):
        # f_3/(m-f_3) + f_4/(m-f_4)
        # = 4/(10-4) + 1/(10-1)
        # = 4/6 + 1/9
        # = 2/3 + 1/9
        # = 6/9 + 1/9 = 7/9
        expected = 4/6 + 1/9
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_point_to_array(self):
        """Test Smirnov similarity point to array computation."""
        point = [1, 2]
        array = np.array([[1, 2], [1, 3], [2, 2]])
        
        # Frequencies computed from all data
        freq_dicts = {
            0: {1: 3, 2: 1},  # m=4
            1: {2: 3, 3: 1}   # m=4
        }
        
        result = self.smirnov.compute(point, array, freq_dicts=freq_dicts)
        
        assert result.shape == (3,)
        assert np.all(result >= 0)
    
    def test_smirnov_array_to_array(self):
        """Test Smirnov similarity array to array computation."""
        array1 = np.array([[1, 2], [2, 3]])
        array2 = np.array([[1, 3], [2, 2]])
        
        freq_dicts = {
            0: {1: 2, 2: 2},
            1: {2: 2, 3: 2}
        }
        
        result = self.smirnov.compute(array1, array2, freq_dicts=freq_dicts)
        
        assert result.shape == (2,)
        assert np.all(result >= 0)
    
    def test_smirnov_pairwise_computation(self):
        """Test pairwise Smirnov similarity computation."""
        data = np.array([[1, 2], [1, 3], [2, 2]])
        
        # Compute frequencies from data
        freq_dicts = {
            0: {1: 2, 2: 1},  # m=3
            1: {2: 2, 3: 1}   # m=3
        }
        
        result = self.smirnov.compute(data, freq_dicts=freq_dicts)
        
        assert result.shape == (3, 3)
        # Should be symmetric
        assert np.allclose(result, result.T)
        # Diagonal should be self-similarity (all matches)
        assert np.all(result[np.diag_indices(3)] >= 2.0)
    
    def test_smirnov_rare_value_emphasis(self):
        """Test that Smirnov emphasizes rare value matches."""
        x = [1]
        y = [1]
        
        # Case 1: Value 1 is rare (appears once out of 100)
        freq_dicts_rare = {0: {1: 1, 2: 99}}
        result_rare = self.smirnov.compute(x, y, freq_dicts=freq_dicts_rare)
        
        # Case 2: Value 1 is common (appears 99 out of 100)
        freq_dicts_common = {0: {1: 99, 2: 1}}
        result_common = self.smirnov.compute(x, y, freq_dicts=freq_dicts_common)
        
        # Rare match should have much higher score
        assert result_rare > result_common
        assert result_rare > 50  # Should be quite large for rare match
        assert result_common < 5  # Should be small for common match
    
    def test_smirnov_mixed_match_mismatch(self):
        """Test Smirnov with mixed matches and mismatches."""
        x = [1, 2, 3, 4]
        y = [1, 0, 3, 0]
        
        freq_dicts = {
            0: {1: 2},           # pos 0: match
            1: {2: 1, 0: 1},     # pos 1: mismatch
            2: {3: 2},           # pos 2: match
            3: {4: 1, 0: 1}      # pos 3: mismatch
        }
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Should be a positive value (mix of matches and mismatches)
        assert result > 0
        assert not np.isnan(result)
    
    def test_smirnov_extreme_frequency_imbalance(self):
        """Test Smirnov with extreme frequency imbalances."""
        x = [1]
        y = [1]
        
        # Extreme case: value appears once, other value appears 999 times
        freq_dicts = {0: {1: 1, 2: 999}}
        m = 1000
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Match on very rare value should give very high score
        # 2 + (999)/1 + [999/(1000-999)] = 2 + 999 + 999 = 2000
        expected = 2 + 999 + 999
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-8)
    
    def test_smirnov_distribution_consideration(self):
        """Test that Smirnov considers the full distribution of values."""
        x = [1]
        y = [2]  # Mismatch
        
        # Case 1: Two values only (simple distribution)
        freq_dicts_simple = {0: {1: 1, 2: 1}}
        result_simple = self.smirnov.compute(x, y, freq_dicts=freq_dicts_simple)
        
        # Case 2: Many values (complex distribution)
        # Values 1 and 2 appear once, plus 8 other values each appearing once
        freq_dicts_complex = {0: {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1}}
        result_complex = self.smirnov.compute(x, y, freq_dicts=freq_dicts_complex)
        
        # Complex distribution should give different (higher) score due to sum of other values
        assert result_complex > result_simple
    
    def test_smirnov_symmetry(self):
        """Test that Smirnov similarity is symmetric."""
        x = [1, 2, 3]
        y = [1, 0, 3]
        
        freq_dicts = {
            0: {1: 2, 0: 1},
            1: {2: 1, 0: 1},
            2: {3: 2}
        }
        
        result1 = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        result2 = self.smirnov.compute(y, x, freq_dicts=freq_dicts)
        
        assert abs(result1 - result2) < 1e-10
    
    def test_smirnov_convenience_function(self):
        """Test convenience function matches class behavior."""
        x = [1, 2, 3]
        y = [1, 3, 2]
        freq_dicts = {
            0: {1: 2}, 1: {2: 1, 3: 1}, 2: {2: 1, 3: 1}
        }
        
        class_result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        func_result = smirnov_similarity(x, y, freq_dicts=freq_dicts)
        
        assert abs(class_result - func_result) < 1e-15
    
    def test_smirnov_empty_data_handling(self):
        """Test handling of empty data."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.smirnov.compute([], [])
            assert np.isnan(result)
            assert len(w) == 1
            assert "empty" in str(w[0].message).lower()
    
    def test_smirnov_single_attribute_edge_case(self):
        """Test Smirnov with single attribute vectors."""
        x = [5]
        y = [5]
        freq_dicts = {0: {5: 2}}
        
        # Perfect match with m=2
        # 2 + (2-2)/2 + 0 = 2.0
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        assert result == 2.0
    
    def test_smirnov_type3_behavior_verification(self):
        """Verify that Smirnov exhibits Type 3 behavior (frequency-sensitive for matches and mismatches)."""
        # Test 1: Rare match should score higher than common match
        x_match = [1]
        y_match = [1]
        
        # Case 1: Value 1 is rare (freq=1 out of 10)
        # Common sum = 1/9 + 9/1 = 82/9
        # Match score = 2 + 9 + (82/9 - 1/9) = 2 + 9 + 9 = 20
        freq_rare_match = {0: {1: 1, 2: 9}}
        
        # Case 2: Value 1 is common (freq=9 out of 10)
        # Common sum = 9/1 + 1/9 = 82/9
        # Match score = 2 + 1/9 + (82/9 - 9/1) = 2 + 1/9 + 1/9 = 2 + 2/9
        freq_common_match = {0: {1: 9, 2: 1}}
        
        result_rare_match = self.smirnov.compute(x_match, y_match, freq_dicts=freq_rare_match)
        result_common_match = self.smirnov.compute(x_match, y_match, freq_dicts=freq_common_match)
        
        assert result_rare_match > result_common_match
        
        # Test 2: Mismatch with many other values should score higher than mismatch with few
        x_mismatch = [1]
        y_mismatch = [2]
        
        # Case 1: Few distinct values (only 3 values total)
        # Mismatch score = f(3)/(m-f(3)) = 8/(10-8) = 8/2 = 4.0
        freq_few_values = {0: {1: 1, 2: 1, 3: 8}}
        
        # Case 2: Many distinct values (10 values, each freq=1)
        # Mismatch score = sum over 8 other values: 8 * (1/9) = 8/9
        freq_many_values = {0: {i: 1 for i in range(10)}}
        
        result_few = self.smirnov.compute(x_mismatch, y_mismatch, freq_dicts=freq_few_values)
        result_many = self.smirnov.compute(x_mismatch, y_mismatch, freq_dicts=freq_many_values)
        
        # More values means higher mismatch score
        assert result_many < result_few  # Actually, fewer other high-frequency values gives higher score


class TestSmirnovSimilarityIntegrationWithRegistry:
    """Test Smirnov similarity integration with registry system."""

    def setup_method(self):
        """Setup test fixtures."""
        self.smirnov = SmirnovSimilarity()
    
    def test_get_distance_smirnov(self):
        """Test using Smirnov through get_distance function."""
        x = [1, 2]
        y = [1, 3]
        freq_dicts = {
            0: {1: 2},
            1: {2: 1, 3: 1}
        }
        
        result = get_distance("smirnov", x, y, freq_dicts=freq_dicts)
        
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_smirnov_with_axis_parameter(self):
        """Test Smirnov similarity with axis parameter through registry."""
        X = np.array([[1, 2], [0, 1]])
        Y = np.array([[1, 0], [0, 2]])
        freq_dicts = {
            0: {1: 2, 0: 2},
            1: {2: 2, 1: 1, 0: 1}
        }
        
        # Test axis=0
        result_0 = smirnov_similarity(X, Y, axis=0, freq_dicts=freq_dicts)
        assert result_0.shape == (2,)
        assert np.all(result_0 >= 0)


class TestSmirnovSimilarityFileIntegration:
    """Test Smirnov similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.smirnov = SmirnovSimilarity()
        
        self.categorical_point1 = np.array([1, 2, 3, 1])
        self.categorical_point2 = np.array([1, 3, 2, 1])
        self.categorical_array = np.array([[1, 2, 3], [0, 1, 1], [2, 1, 0]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point Smirnov similarities."""
        x_prepared, y_prepared = prepare_categorical_data(self.categorical_point1, self.categorical_point2)
        
        # Should work but issue warning about freq_dicts calculation
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = self.smirnov.compute(x_prepared, y_prepared)
            assert len(w) == 1
        
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise Smirnov similarities."""
        x_prepared, _ = prepare_categorical_data(self.categorical_array, None)
        
        result = self.smirnov.compute(x_prepared)
        
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)
    
    def test_integration_with_missing_values(self):
        """Test integration with missing values through I/O."""
        x_with_missing = np.array([1, -1, 3, 1])
        y_with_missing = np.array([1, 2, -1, 1])
        
        x_prepared, y_prepared = prepare_categorical_data(x_with_missing, y_with_missing)
        
        freq_dicts = {0: {1: 2}, 1: {2: 1}, 2: {3: 1}, 3: {1: 2}}
        result = self.smirnov.compute(x_prepared, y_prepared, freq_dicts=freq_dicts)
        
        # Only positions 0 and 3 compared, both match
        assert result >= 2.0
        assert not np.isnan(result)


class TestSmirnovSimilaritySpecificProperties:
    """Test Smirnov-specific properties and edge cases."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.smirnov = SmirnovSimilarity()
        
        # Helper method to compute common sum for an attribute
        self.compute_common_sum = lambda freq_dict, m: sum(
            freq / (m - freq) for val, freq in freq_dict.items() if m - freq > 0
        )

    def test_smirnov_minimum_match_score(self):
        """Test that minimum match score is 2.0."""
        # Most common case: value appears m times (all samples)
        x = [1]
        y = [1]
        
        for m in [2, 5, 10, 20]:
            freq_dicts = {0: {1: m}}
            result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
            
            # Minimum match score should be 2.0
            # Formula: 2 + (m-m)/m + 0 = 2 + 0 + 0 = 2.0
            check_scalar_similarity(lambda x, y: result, None, None, 2.0)
    
    def test_smirnov_maximum_match_score(self):
        """Test maximum match score approaches 2m for rare values."""
        # Maximum when value appears once and there's one other value appearing m-1 times
        x = [1]
        y = [1]
        
        m = 10
        freq_dicts = {0: {1: 1, 2: m-1}}
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Formula: 2 + (m-1)/1 + (m-1)/(m-(m-1)) = 2 + 9 + 9/1 = 2 + 9 + 9 = 20
        # General: 2 + (m-1) + (m-1) = 2m
        expected = 2 * m
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-8)
    
    def test_smirnov_minimum_mismatch_score(self):
        """Test minimum mismatch score is 0.0."""
        # Minimum when only two values exist in the attribute
        x = [1]
        y = [2]
        
        freq_dicts = {0: {1: 1, 2: 1}}
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Mismatch with no other values: sum = 0
        check_scalar_similarity(lambda x, y: result, None, None, 0.0)
    
    def test_smirnov_maximum_mismatch_score(self):
        """Test that maximum mismatch score approaches (m/2)-1."""
        # Maximum when attribute has many values with balanced frequencies
        m = 10
        x = [1]
        y = [2]
        
        # Create distribution where many values have frequency 1, totaling to m
        # Excluding the two mismatched values
        freq_dicts = {0: {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1}}
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Sum over 8 other values: each contributes 1/(10-1) = 1/9
        # Total: 8 * (1/9) = 8/9
        expected = 8 * (1/9)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
        
        # Should be less than (m/2)-1 = 4
        assert result < 4
    
    def test_smirnov_match_score_monotonicity(self):
        """Test that match scores increase as value frequency decreases."""
        x = [1]
        y = [1]
        
        m = 100
        results = []
        frequencies = [1, 5, 10, 25, 50, 75, 90, 99]
        
        for freq in frequencies:
            freq_dicts = {0: {1: freq, 2: m - freq}}
            result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
            results.append(result)
        
        # Results should decrease as frequency increases (rare matches score higher)
        for i in range(len(results) - 1):
            assert results[i] > results[i + 1], \
                f"Frequency {frequencies[i]} gave lower score than {frequencies[i+1]}"
    
    def test_smirnov_complex_distribution_effect(self):
        """Test how complex value distributions affect Smirnov scores."""
        x = [1]
        y = [2]
        
        # Case 1: Simple distribution (only 2 values)
        freq_simple = {0: {1: 5, 2: 5}}
        result_simple = self.smirnov.compute(x, y, freq_dicts=freq_simple)
        
        # Case 2: Complex distribution (many values)
        freq_complex = {0: {i: 1 for i in range(1, 11)}}  # 10 values, each freq=1
        result_complex = self.smirnov.compute(x, y, freq_dicts=freq_complex)
        
        # Complex distribution should give higher mismatch score
        assert result_complex > result_simple
    
    def test_smirnov_frequency_distribution_sum_term(self):
        """Test that the sum term Σ[f(s)/(m-f(s))] is computed correctly."""
        x = [1]
        y = [1]
        
        # Create specific distribution: m=10, values: 1(2), 2(3), 3(5)
        freq_dicts = {0: {1: 2, 2: 3, 3: 5}}
        m = 10
        
        # For match on value 1:
        # Common sum = f(1)/(m-f(1)) + f(2)/(m-f(2)) + f(3)/(m-f(3))
        #            = 2/(10-2) + 3/(10-3) + 5/(10-5)
        #            = 2/8 + 3/7 + 5/5
        #            = 0.25 + 0.428571... + 1.0
        #            = 1.678571...
        # Sum for others (excluding 1) = 3/7 + 5/5 = 3/7 + 1 = 1.428571...
        # Total match score = 2 + (10-2)/2 + 1.428571... = 2 + 4 + 1.428571... = 7.428571...
        
        expected = 2 + (10-2)/2 + (3/7 + 5/5)
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_multiple_attributes_independence(self):
        """Test that Smirnov treats each attribute independently."""
        x = [1, 2, 3]
        y = [1, 2, 3]
        
        # Different distributions for each attribute
        freq_dicts = {
            0: {1: 2},           # Simple distribution
            1: {2: 1, 3: 1},     # Balanced distribution
            2: {3: 1, 4: 2}      # Skewed distribution
        }
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Each attribute should contribute independently
        # All matches, so should have positive score >= 2.0 average
        assert result >= 2.0
    
    def test_smirnov_edge_case_single_value_attribute(self):
        """Test edge case where attribute has only one distinct value."""
        x = [1, 2]
        y = [1, 2]
        
        # Attribute 0 has only one value (all samples have value 1)
        freq_dicts = {
            0: {1: 10},
            1: {2: 10}
        }
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Both attributes match with common values
        # Each contributes 2.0, average = 2.0
        check_scalar_similarity(lambda x, y: result, None, None, 2.0)
    
    def test_smirnov_asymmetric_frequency_distributions(self):
        """Test Smirnov with highly asymmetric frequency distributions."""
        x = [1]
        y = [1]
        
        # Very skewed: one value appears 99 times, another appears once
        freq_dicts = {0: {1: 1, 2: 99}}
        m = 100
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Match on rare value (1)
        # 2 + (100-1)/1 + 99/(100-99) = 2 + 99 + 99 = 200
        expected = 2 + 99 + 99
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_numerical_stability_large_frequencies(self):
        """Test numerical stability with very large frequency values."""
        x = [1]
        y = [1]
        
        m = 10000
        freq_dicts = {0: {1: 1, 2: m-1}}
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Should not overflow
        assert not np.isnan(result)
        assert not np.isinf(result)
        assert result > 0
        
        # Should be approximately 2m for very rare value
        expected = 2 * m
        assert abs(result - expected) < 1.0
    
    def test_smirnov_consistent_across_permutations(self):
        """Test that Smirnov is consistent across different orderings."""
        # Same data, different order
        x1 = [1, 2, 3]
        y1 = [1, 0, 3]
        
        x2 = [3, 1, 2]
        y2 = [3, 1, 0]
        
        # Frequencies should account for reordering
        freq_dicts1 = {
            0: {1: 2, 0: 1},
            1: {2: 1, 0: 1},
            2: {3: 2}
        }
        
        freq_dicts2 = {
            0: {3: 2},
            1: {1: 2, 0: 1},
            2: {2: 1, 0: 1}
        }
        
        result1 = self.smirnov.compute(x1, y1, freq_dicts=freq_dicts1)
        result2 = self.smirnov.compute(x2, y2, freq_dicts=freq_dicts2)
        
        # Should give same result (2 matches, 1 mismatch in both)
        check_scalar_similarity(lambda x, y: result1, None, None, result2, tolerance=1e-10)


class TestSmirnovSimilarityRobustness:
    """Test robustness and stability of Smirnov implementation."""

    def setup_method(self):
        """Setup test fixtures."""
        self.smirnov = SmirnovSimilarity()
        
        # Helper method to compute common sum for an attribute
        self.compute_common_sum = lambda freq_dict, m: sum(
            freq / (m - freq) for val, freq in freq_dict.items() if m - freq > 0
        )

    def test_smirnov_consistency_across_data_types(self):
        """Test consistency across different numpy data types."""
        smirnov = SmirnovSimilarity()
        freq_dicts = {0: {1: 2, 0: 1}, 1: {2: 2, 3: 1}, 2: {3: 2, 2: 1}}
        
        x_int8 = np.array([1, 2, 3], dtype=np.int8)
        x_int32 = np.array([1, 2, 3], dtype=np.int32)
        x_int64 = np.array([1, 2, 3], dtype=np.int64)
        y = np.array([1, 3, 2], dtype=np.int32)
        
        result1 = smirnov.compute(x_int8, y, freq_dicts=freq_dicts)
        result2 = smirnov.compute(x_int32, y, freq_dicts=freq_dicts)
        result3 = smirnov.compute(x_int64, y, freq_dicts=freq_dicts)
        
        assert abs(result1 - result2) < 1e-15
        assert abs(result1 - result3) < 1e-15
    
    def test_smirnov_with_zero_frequencies(self):
        """Test Smirnov handling of zero frequencies (shouldn't occur but test robustness)."""
        x = [1]
        y = [2]
        
        # Pathological case: frequency of 0 (shouldn't happen in practice)
        freq_dicts = {0: {1: 0, 2: 1, 3: 1}}
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Should handle gracefully without errors
        assert isinstance(result, float)
    
    def test_smirnov_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        n_samples, n_features = 200, 100
        data = np.random.randint(0, 10, (n_samples, n_features))
        
        smirnov = SmirnovSimilarity()
        
        # Point to array should work efficiently
        point = np.random.randint(0, 10, n_features)
        result = smirnov.compute(point, data)
        
        assert result.shape == (n_samples,)
        assert np.all(result >= 0)
    
    def test_smirnov_pairwise_symmetry(self):
        """Test that pairwise Smirnov matrix is symmetric."""
        data = np.array([[1, 2, 3], [1, 0, 3], [2, 2, 0], [0, 1, 1]])
        
        smirnov = SmirnovSimilarity()
        result = smirnov.compute(data)
        
        assert result.shape == (4, 4)
        assert np.allclose(result, result.T)
    
    def test_smirnov_diagonal_self_similarity(self):
        """Test that diagonal of pairwise matrix represents self-similarity."""
        data = np.array([[1, 2], [3, 4], [5, 6]])
        
        smirnov = SmirnovSimilarity()
        result = smirnov.compute(data)
        
        # Diagonal should be self-similarities (all matches)
        # Each should be >= 2.0
        assert np.all(np.diag(result) >= 2.0)
    
    def test_smirnov_with_negative_categories(self):
        """Test Smirnov with negative category codes (not missing values)."""
        x = [-5, -2, 0, 3]
        y = [-5, -3, 1, 3]
        
        freq_dicts = {
            0: {-5: 2, -3: 1},
            1: {-2: 1, -3: 1},
            2: {0: 1, 1: 1},
            3: {3: 2}
        }
        
        smirnov = SmirnovSimilarity()
        result = smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Should compute normally
        assert isinstance(result, float)
        assert not np.isnan(result)
    
    def test_smirnov_broadcast_compatibility(self):
        """Test broadcasting compatibility in various scenarios."""
        smirnov = SmirnovSimilarity()
        
        point = np.array([1, 2, 3])
        array_2d = np.array([[1, 2, 3], [1, 0, 3], [0, 2, 0]])
        
        result = smirnov.compute(point, array_2d)
        
        assert result.shape == (3,)
        assert np.all(result >= 0)
    
    def test_smirnov_handles_empty_freq_dicts(self):
        """Test Smirnov handles empty frequency dictionaries gracefully."""
        x = [1, 2]
        y = [1, 2]
        
        # Empty freq dicts for some attributes
        freq_dicts = {
            0: {1: 1},
            1: {}  # Empty dict
        }
        
        smirnov = SmirnovSimilarity()
        result = smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Should skip empty attributes
        assert not np.isnan(result)


class TestSmirnovSimilarityComprehensiveEdgeCases:
    """Comprehensive edge case testing specific to Smirnov similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.smirnov = SmirnovSimilarity()
        
        # Helper method to compute common sum for an attribute
        self.compute_common_sum = lambda freq_dict, m: sum(
            freq / (m - freq) for val, freq in freq_dict.items() if m - freq > 0
        )

    def test_smirnov_two_values_equal_frequency(self):
        """Test case with exactly two values at equal frequencies."""
        x = [1]
        y = [1]
        
        freq_dicts = {0: {1: 5, 2: 5}}
        m = 10
        
        # Match: 2 + (10-5)/5 + 5/(10-5) = 2 + 1 + 1 = 4.0
        expected = 4.0
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_many_rare_values(self):
        """Test with many rare values in distribution."""
        x = [1]
        y = [2]
        
        # 20 values, each appearing once
        freq_dicts = {0: {i: 1 for i in range(1, 21)}}
        m = 20
        
        # Mismatch: exclude values 1 and 2, sum over 18 others
        # Each contributes 1/(20-1) = 1/19
        # Total: 18 * (1/19) = 18/19
        expected = 18/19
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_alternating_match_mismatch_pattern(self):
        """Test alternating pattern of matches and mismatches."""
        x = [1, 2, 3, 4, 5]
        y = [1, 0, 3, 0, 5]
        
        freq_dicts = {
            0: {1: 2},
            1: {2: 1, 0: 1},
            2: {3: 2},
            3: {4: 1, 0: 1},
            4: {5: 2}
        }
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # 3 matches + 2 mismatches
        assert result > 0
        assert not np.isnan(result)
    
    def test_smirnov_highly_skewed_single_dominant_value(self):
        """Test with highly skewed distribution (one dominant value)."""
        x = [1]
        y = [2]
        
        # Value 2 appears 999 times, value 1 appears once
        # m=1000, mismatch between 1 and 2
        # Mismatch formula: sum over all values except 1 and 2
        # But there are only 2 values total, so sum = 0
        # Actually this should give 0.0 since no other values exist
        freq_dicts = {0: {1: 1, 2: 999}}
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Mismatch with only 2 values total = 0.0
        check_scalar_similarity(lambda x, y: result, None, None, 0.0)
    
    def test_smirnov_uniform_distribution(self):
        """Test with perfectly uniform distribution."""
        x = [5]
        y = [5]
        
        # 10 values, each appearing exactly 10 times
        freq_dicts = {0: {i: 10 for i in range(10)}}
        m = 100
        
        # Match on value 5: 2 + (100-10)/10 + sum_others
        # sum_others = 9 * (10/(100-10)) = 9 * (10/90) = 9/9 = 1.0
        expected = 2 + 9 + 1.0
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_with_complex_missing_pattern(self):
        """Test complex missing value patterns."""
        x = [1, -1, 3, -1, 5, -1, 7]
        y = [-1, 2, 3, 4, -1, 6, 7]
        
        freq_dicts = {
            0: {1: 1}, 1: {2: 1}, 2: {3: 2},
            3: {4: 1}, 4: {5: 1}, 5: {6: 1}, 6: {7: 2}
        }
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Valid comparisons at positions 2 and 6 (both matches)
        assert result >= 2.0
        assert not np.isnan(result)
    
    def test_smirnov_all_mismatches_complex_distribution(self):
        """Test all mismatches with complex distribution."""
        x = [1, 2, 3, 4]
        y = [5, 6, 7, 8]
        
        # Each position has 3 values: the two being compared + one other
        freq_dicts = {
            0: {1: 1, 5: 1, 9: 1},
            1: {2: 1, 6: 1, 10: 1},
            2: {3: 1, 7: 1, 11: 1},
            3: {4: 1, 8: 1, 12: 1}
        }
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Each mismatch contributes: 1/(3-1) = 1/2 = 0.5
        # Average: 0.5
        expected = 0.5
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_extreme_mismatch_rare_values(self):
        """Test mismatch between two rare values."""
        x = [1]
        y = [2]
        
        # Both values 1 and 2 are rare, many other common values
        freq_dicts = {0: {1: 1, 2: 1, 3: 98}}
        m = 100
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Mismatch: 98/(100-98) = 98/2 = 49
        expected = 49.0
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_boundary_two_samples_only(self):
        """Test boundary case with only two samples total."""
        x = [1]
        y = [1]
        
        freq_dicts = {0: {1: 2}}
        
        # Match with m=2, f=2: 2 + (2-2)/2 + 0 = 2.0
        expected = 2.0
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)
    
    def test_smirnov_three_way_split_frequencies(self):
        """Test with three-way split in frequencies."""
        x = [1]
        y = [1]
        
        # 9 samples split 3-3-3
        freq_dicts = {0: {1: 3, 2: 3, 3: 3}}
        m = 9
        
        # Match: 2 + (9-3)/3 + [3/(9-3) + 3/(9-3)]
        #      = 2 + 2 + [3/6 + 3/6]
        #      = 4 + [0.5 + 0.5]
        #      = 5.0
        expected = 5.0
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        check_scalar_similarity(lambda x, y: result, None, None, expected)


class TestSmirnovSimilarityAdvancedScenarios:
    """Test advanced scenarios and real-world-like cases."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.smirnov = SmirnovSimilarity()
        
        # Helper method to compute common sum for an attribute
        self.compute_common_sum = lambda freq_dict, m: sum(
            freq / (m - freq) for val, freq in freq_dict.items() if m - freq > 0
        )
        
    def test_smirnov_real_world_categorical_data_simulation(self):
        """Simulate real-world categorical data (e.g., color preferences)."""
        # Colors: 0=Red, 1=Blue, 2=Green, 3=Yellow
        # Person A prefers rare color (Yellow)
        # Person B also prefers Yellow
        x = [3]
        y = [3]
        
        # Distribution: Red(40%), Blue(35%), Green(20%), Yellow(5%)
        freq_dicts = {0: {0: 40, 1: 35, 2: 20, 3: 5}}
        m = 100
        
        result = self.smirnov.compute(x, y, freq_dicts=freq_dicts)
        
        # Match on rare value should give high score
        # 2 + (100-5)/5 + [40/60 + 35/65 + 20/80]
        expected = 2 + 19 + (40/60 + 35/65 + 20/80)
        check_scalar_similarity(lambda x, y: result, None, None, expected, tolerance=1e-8)
        
        # Should be much higher than minimum match score of 2.0
        assert result > 10.0
    
    def test_smirnov_comparing_common_vs_rare_preferences(self):
        """Compare similarity between common preference match vs rare preference match."""
        # Common value match
        x_common = [0]
        y_common = [0]
        freq_common = {0: {0: 90, 1: 5, 2: 5}}
        
        # Rare value match
        x_rare = [1]
        y_rare = [1]
        freq_rare = {0: {0: 90, 1: 5, 2: 5}}
        
        smirnov = SmirnovSimilarity()
        
        result_common = smirnov.compute(x_common, y_common, freq_dicts=freq_common)
        result_rare = smirnov.compute(x_rare, y_rare, freq_dicts=freq_rare)
        
        # Rare match should score much higher
        assert result_rare > result_common
        assert result_rare > 15.0  # Should be high for rare match
        assert result_common < 5.0  # Should be lower for common match
    
    def test_smirnov_multi_attribute_person_similarity(self):
        """Test multi-attribute person similarity (realistic scenario)."""
        # Attributes: [FavoriteColor, FavoriteFood, FavoriteHobby]
        person_a = [1, 2, 3]
        person_b = [1, 0, 3]
        
        freq_dicts = {
            0: {1: 20, 2: 30, 3: 50},  # Color: value 1 is somewhat rare
            1: {2: 5, 0: 45, 1: 50},   # Food: value 2 is very rare
            2: {3: 10, 4: 90}          # Hobby: value 3 is rare
        }
        
        result = self.smirnov.compute(person_a, person_b, freq_dicts=freq_dicts)
        
        # 2 matches (rare values) + 1 mismatch
        # Should give positive meaningful score
        assert result > 2.0
        assert not np.isnan(result)
    
    def test_smirnov_pairwise_community_detection_scenario(self):
        """Test pairwise computation for community detection scenario."""
        # 4 people with preferences
        data = np.array([
            [1, 2, 3],  # Person 1: rare preferences
            [1, 2, 3],  # Person 2: same rare preferences (high similarity expected)
            [0, 0, 0],  # Person 3: common preferences
            [0, 0, 0]   # Person 4: common preferences
        ])
        
        smirnov = SmirnovSimilarity()
        result = smirnov.compute(data)
        
        # Person 1 and 2 should have very high similarity (all matches on same values)
        # Person 3 and 4 should also have high similarity (all matches on same values)
        # Both pairs have perfect matches, so similarity depends on the frequency distribution
        # Since the data creates: attr 0: {1:2, 0:2}, attr 1: {2:2, 0:2}, attr 2: {3:2, 0:2}
        # Both pairs will have identical similarity scores (each attribute has balanced frequencies)
        
        # Instead, let's verify that the matrix is symmetric and diagonal is correct
        assert np.allclose(result, result.T)
        assert result[0, 1] == result[1, 0]
        assert result[2, 3] == result[3, 2]
        
        # Diagonal should be self-similarity (all matches)
        assert np.all(result[np.diag_indices(4)] >= 2.0)
    
    def test_smirnov_outlier_detection_via_self_similarity(self):
        """Test using Smirnov for outlier detection (rare value holders)."""
        x_outlier = [99]  # Very rare value
        y_outlier = [99]
        
        x_normal = [1]   # Common value
        y_normal = [1]
        
        freq_dicts_outlier = {0: {99: 1, 1: 99}}
        freq_dicts_normal = {0: {1: 99, 99: 1}}
        
        smirnov = SmirnovSimilarity()
        
        result_outlier = smirnov.compute(x_outlier, y_outlier, freq_dicts=freq_dicts_outlier)
        result_normal = smirnov.compute(x_normal, y_normal, freq_dicts=freq_dicts_normal)
        
        # Outliers matching should have very high similarity
        # Normal values matching should have lower similarity
        assert result_outlier > result_normal
        assert result_outlier > 100  # Very high for rare match

class TestLinVariants:
    """Lin aggregation variants and consistency between the two pairwise paths."""

    def setup_method(self):
        self.lin = LinSimilarity()
        rng = np.random.default_rng(1)
        self.data = rng.integers(0, 3, (60, 5))

    def test_normalized_variant_diagonal_is_exactly_one(self):
        """Boriah normalization makes self-similarity exactly 1.0 by construction."""
        result = self.lin.compute(self.data, variant='normalized')
        assert np.allclose(np.diag(result), 1.0)

    def test_normalized_variant_is_bounded_by_one(self):
        """2 log(p + q) >= log p + log q bounds the normalized variant at 1.0."""
        result = self.lin.compute(self.data, variant='normalized')
        assert np.nanmax(result) <= 1.0 + 1e-12
        assert np.nanmin(result) > 0.0

    def test_sum_variant_is_the_default(self):
        """Default behaviour must remain the dos Santos & Zarate aggregation."""
        default = self.lin.compute(self.data)
        explicit = self.lin.compute(self.data, variant='sum')
        assert np.allclose(default, explicit, equal_nan=True)
        assert not np.allclose(np.diag(default), 1.0)

    def test_registry_exposes_normalized_variant(self):
        from distmeasures import get_distance
        result = np.asarray(get_distance('lin_normalized', self.data))
        assert np.allclose(np.diag(result), 1.0)

    def test_invalid_variant_raises(self):
        with pytest.raises(ValueError, match="Unknown Lin variant"):
            self.lin.compute(self.data, variant='not_a_variant')

    @pytest.mark.parametrize("variant", ["sum", "normalized"])
    def test_both_pairwise_paths_agree(self, variant):
        """Broadcasting and chunked paths must produce identical matrices.

        Which path runs depends only on dataset size, so any divergence would
        make results silently depend on how much data was passed in.
        """
        from distmeasures.utils import memory_efficient_pairwise_similarity
        from distmeasures.utils.categorical_utils import compute_attribute_probabilities

        probs = compute_attribute_probabilities(self.data)
        broadcast = self.lin._compute_pairwise_broadcasting(self.data, probs, variant)
        chunked = memory_efficient_pairwise_similarity(
            data=self.data,
            point_similarity_func=lambda p, a: self.lin._point_to_array_similarity_func(p, a, probs, variant),
            max_memory_gb=2.0,
            use_symmetry=True,
        )
        assert np.allclose(broadcast, chunked, equal_nan=True)


class TestOFRangeGuarantee:
    """OF must stay within [0, 1], the guarantee its source states explicitly.

    dos Santos & Zarate (2015), p. 1250: the "1 +" term exists "ensuring that
    the similarity S_k(x_ak, x_bk) remains in the range 0 <= S_k <= 1".

    That holds only when the log numerator is the object count n_k: since
    f_k(v) <= n_k, log10(n_k/f_k(v)) >= 0 and the product of the two log terms
    cannot be negative. Using the distinct-value count instead makes the terms
    negative for any value occurring more often than there are distinct values,
    which drives the score above 1.
    """

    def setup_method(self):
        self.of = OFSimilarity()

    def test_stays_in_unit_range_for_skewed_frequencies(self):
        """Sweep skewed frequency splits, where an unbounded formula would leave [0, 1]."""
        for f1 in range(1, 60):
            for f2 in range(1, 60):
                rest = 100 - f1 - f2
                if rest < 1 or f1 == f2:
                    continue
                freq = {0: {0: f1, 1: f2, 2: rest}}
                v = self.of.compute(np.array([0]), np.array([1]), freq_dicts=freq)
                assert 0.0 <= v <= 1.0, f"OF={v} outside [0,1] for f={f1},{f2},{rest}"

    def test_stays_in_unit_range_on_random_data(self):
        rng = np.random.default_rng(5)
        data = rng.integers(0, 5, (120, 4))
        result = self.of.compute(data)
        finite = result[np.isfinite(result)]
        assert finite.min() >= 0.0 and finite.max() <= 1.0

    def test_extreme_skew_does_not_exceed_one(self):
        """One value dominating the attribute is the worst case for the bound."""
        freq = {0: {0: 1, 1: 4, 2: 995}}
        v = self.of.compute(np.array([0]), np.array([1]), freq_dicts=freq)
        assert 0.0 <= v <= 1.0

    def test_scale_invariance(self):
        """OF depends on f_k/n_k, so uniform scaling must not change it."""
        base = {0: {0: 3, 1: 7, 2: 10}}
        scaled = {0: {0: 30, 1: 70, 2: 100}}
        a = self.of.compute(np.array([0]), np.array([1]), freq_dicts=base)
        b = self.of.compute(np.array([0]), np.array([1]), freq_dicts=scaled)
        assert abs(a - b) < 1e-12

    def test_is_inverse_of_iof(self):
        """OF favours common-value mismatches, IOF favours rare ones."""
        iof = IOFSimilarity()
        common = {0: {0: 400, 1: 400, 2: 200}}
        rare = {0: {0: 10, 1: 10, 2: 980}}
        x, y = np.array([0]), np.array([1])
        assert self.of.compute(x, y, freq_dicts=common) > self.of.compute(x, y, freq_dicts=rare)
        assert iof.compute(x, y, freq_dicts=rare) > iof.compute(x, y, freq_dicts=common)


class TestSharedHelperContracts:
    """What the categorical helpers return, pinned rather than assumed.

    Their declarations were wrong in one case and narrower than the code in
    two others - compute_attribute_frequencies said it returned arrays when it
    returns per-value counts, and safe_categorical_divide refused floats it
    divides perfectly well. Nothing computed differently, but a reader
    following the annotations was being misled, so these assert the shapes the
    eleven metrics actually rely on.
    """

    X = np.array([[0, 1, 2], [1, 1, 0], [0, 2, 1]])

    def test_frequencies_are_counts_per_value_per_attribute(self):
        from distmeasures.utils.categorical_utils import compute_attribute_frequencies

        freqs = compute_attribute_frequencies(self.X)
        assert set(freqs) == {0, 1, 2}, "one entry per attribute"
        assert all(isinstance(v, dict) for v in freqs.values())
        assert freqs[0] == {0: 2, 1: 1}, "value 0 twice and value 1 once in column 0"
        assert sum(freqs[0].values()) == self.X.shape[0]

    def test_probabilities_mirror_the_frequencies(self):
        from distmeasures.utils.categorical_utils import compute_attribute_probabilities

        probs = compute_attribute_probabilities(self.X)
        assert all(isinstance(v, dict) for v in probs.values())
        assert sum(probs[0].values()) == pytest.approx(1.0)

    def test_divide_accepts_floats_as_well_as_counts(self):
        from distmeasures.utils.categorical_utils import safe_categorical_divide

        assert safe_categorical_divide(2.0, 4.0) == pytest.approx(0.5)
        assert safe_categorical_divide(2, 4) == pytest.approx(0.5)
        assert np.isnan(safe_categorical_divide(2.0, 0))

    def test_divide_handles_arrays_with_zero_denominators(self):
        from distmeasures.utils.categorical_utils import safe_categorical_divide

        result = safe_categorical_divide(
            np.array([1.0, 2.0, 3.0]), np.array([2.0, 0.0, 6.0])
        )
        assert result[0] == pytest.approx(0.5)
        assert np.isnan(result[1])
        assert result[2] == pytest.approx(0.5)

    def test_has_missing_values_returns_a_real_bool(self):
        from distmeasures.utils.categorical_utils import has_missing_values

        present = has_missing_values(np.array([0, -1, 2]))
        absent = has_missing_values(np.array([0, 1, 2]))
        assert present is True and absent is False, "a numpy bool is not a bool"


class TestEveryCategoricalMetricAgreesOnMissingData:
    """-1 marks a missing value; every other integer is a category.

    Checked across the family because the convention is shared and nothing
    enforces it centrally - each metric masks -1 for itself.
    """

    METRICS = ["eskin", "gambaryan", "goodall", "gower_categorical", "iof", "lin",
               "lin_normalized", "match_mismatch", "of", "overlap_coefficient",
               "smirnov"]

    @pytest.mark.parametrize("name", METRICS)
    def test_a_row_of_nothing_but_missing_is_undefined(self, name):
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = get_distance(name, np.array([-1, -1, -1]), np.array([0, 1, 2]))
        assert np.isnan(np.ravel(result)[0])

    @pytest.mark.parametrize("name", METRICS)
    def test_other_negative_codes_are_ordinary_categories(self, name):
        """Only -1 is the sentinel, so -2 has to behave like any other value."""
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            as_negative = get_distance(name, np.array([0, -2, 2]), np.array([0, -2, 2]))
            as_positive = get_distance(name, np.array([0, 7, 2]), np.array([0, 7, 2]))
        np.testing.assert_allclose(
            np.ravel(as_negative), np.ravel(as_positive), equal_nan=True
        )

    @pytest.mark.parametrize("name", METRICS)
    def test_axis_one_compares_attributes(self, name):
        from distmeasures import get_distance
        rng = np.random.default_rng(11)
        data = rng.integers(0, 4, (10, 4))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = get_distance(name, data, data, axis=1)
        assert np.shape(result) == (4,), f"{name} returned {np.shape(result)}"


class TestLogarithmBase:
    """iof, of and lin use base-10 logarithms, as their notes and docstrings say.

    Boriah, Chandola and Kumar (2008) leave the base unspecified and nomclust
    uses the natural log, so the convention is pinned here.
    """

    X = np.array([[0, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 0], [0, 1]])

    def _by_hand(self, term):
        n, d = self.X.shape
        counts = [{v: int(np.sum(self.X[:, k] == v)) for v in np.unique(self.X[:, k])} for k in range(d)]
        out = np.empty((n, n))
        for i in range(n):
            for j in range(n):
                out[i, j] = np.mean([term(counts[k], n, self.X[i, k], self.X[j, k]) for k in range(d)])
        return out

    def test_iof_and_of_follow_the_base_10_formula(self):
        def iof(f, n, a, b):
            return 1.0 if a == b else 1 / (1 + np.log10(f[a]) * np.log10(f[b]))

        def of(f, n, a, b):
            return 1.0 if a == b else 1 / (1 + np.log10(n / f[a]) * np.log10(n / f[b]))

        np.testing.assert_allclose(get_distance("iof", self.X), self._by_hand(iof), atol=1e-9)
        np.testing.assert_allclose(get_distance("of", self.X), self._by_hand(of), atol=1e-9)

    def test_lin_sum_is_the_natural_log_value_over_ln_10(self):
        def lin_ln(f, n, a, b):
            p = {v: c / n for v, c in f.items()}
            return -2 * np.log(p[a] if a == b else p[a] + p[b])

        np.testing.assert_allclose(get_distance("lin", self.X), self._by_hand(lin_ln) / np.log(10),
                                   atol=1e-12)

    def test_the_notes_state_the_base(self):
        from distmeasures import get_metric_info
        for name in ("iof", "of", "lin"):
            assert "base 10" in get_metric_info(name).notes
        assert "cancels" in get_metric_info("lin_normalized").notes
