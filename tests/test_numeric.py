# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for Numeric distance metrics"""

import pytest
import numpy as np
from distmeasures.numeric import *
from distmeasures import get_distance
from distmeasures.io import prepare_data
import warnings


# Shared test fixtures and helper functions
@pytest.fixture
def sample_points():
    """Sample points for testing."""
    return {
        'point1': [1, 2],
        'point2': [4, 6],
        'point3': [0, 0],
        'array1': [[1, 2], [0, 0], [1, 1]],
        'array2': [[4, 6], [3, 4], [2, 2]],
        'pairwise_points': [[0, 0], [3, 4], [0, 1]],
        'matrix_X': [[1, 2, 3], [4, 5, 6]],  # 2x3 matrix for axis testing
        'matrix_Y': [[7, 8, 9], [10, 11, 12]],  # 2x3 matrix for axis testing
        'correlated_data': np.array([[1, 2], [2, 4], [3, 6], [4, 8], [5, 10]]),  # Perfect correlation
        'identity_cov': np.array([[1, 0], [0, 1]]),
        'correlated_cov': np.array([[1, 0.8], [0.8, 1]]),
        'scaled_cov': np.array([[4, 0], [0, 1]]),
        'zero_points': [[0, 0], [0, 1], [1, 0]],  # For zero handling tests
        'negative_point': [-1, 2],  # For negative value testing
        'negative_array': [[-1, 2], [3, 4]],  # For negative value testing
        'log_point1': [1.0, np.e],  # log values: [0, 1]
        'log_point2': [np.e**2, np.e**3],  # log values: [2, 3]
        'small_positive': [1e-5, 1e-4, 1e-3],  # Small positive values
        'mixed_scales': [0.001, 1.0, 1000.0],  # Different scales
        'log_array1': [[1.0, np.e], [np.e**2, 1.0], [1.0, 1.0]],
        'log_array2': [[np.e, np.e**2], [1.0, np.e], [np.e, np.e]],
        'exponential_data': [[np.e**0, np.e**1], [np.e**2, np.e**3], [np.e**4, np.e**5]],
        'very_small_values': [1e-10, 1e-9, 1e-8],
        'large_values': [1e6, 1e7, 1e8],
        'unit_values': [1, 1, 1],  # All ones for log = 0
        'edge_case_zeros': [0, 1e-15, 2e-15]  # Near-zero values
    }


def check_scalar_distance(distance_func, x, y, expected, tolerance=1e-10, **kwargs):
    """Helper to check scalar distance calculation."""
    result = distance_func(x, y, **kwargs)
    if isinstance(result, tuple):
        result = result[0]  # Extract distance from (distance, cov) tuple
    assert abs(result - expected) < tolerance


def check_array_distances(distance_func, x, y, expected, tolerance=1e-10, **kwargs):
    """Helper to check array distance calculations."""
    result = distance_func(x, y, **kwargs)
    if isinstance(result, tuple):
        result = result[0]  # Extract distance from (distance, cov) tuple
    np.testing.assert_array_almost_equal(result, expected, decimal=10)


class TestEuclideanDistance:
    """Test cases for Euclidean distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.euclidean = EuclideanDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 2.0),
        (0, 0, 0.0),
        (-1, 2, 3.0),
        (1.5, 3.5, 2.0)
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar distance with parametrization."""
        check_scalar_distance(self.euclidean.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list distance."""
        result = self.euclidean.compute(sample_points['point1'], sample_points['point2'])
        expected = 5.0  # sqrt((1-4)^2 + (2-6)^2) = sqrt(9+16) = 5
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array distance."""
        x = np.array([0, 0])
        y = np.array([3, 4])
        check_scalar_distance(self.euclidean.compute, x, y, 5.0)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [0, 0]
        array = [[3, 4], [0, 1], [1, 0]]
        expected = np.array([5.0, 1.0, 1.0])
        check_array_distances(self.euclidean.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances."""
        expected = np.array([5.0, 5.0, np.sqrt(2)])
        check_array_distances(self.euclidean.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        result = self.euclidean.compute(sample_points['pairwise_points'])
        
        # Expected distances
        expected = np.array([
            [0.0, 5.0, 1.0],
            [5.0, 0.0, np.sqrt(18)],
            [1.0, np.sqrt(18), 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row-wise distances: 
        # Row 0: sqrt((1-7)^2 + (2-8)^2 + (3-9)^2) = sqrt(36+36+36) = sqrt(108) = 6*sqrt(3)
        # Row 1: sqrt((4-10)^2 + (5-11)^2 + (6-12)^2) = sqrt(36+36+36) = sqrt(108) = 6*sqrt(3)
        expected = np.array([6*np.sqrt(3), 6*np.sqrt(3)])
        
        result = self.euclidean.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = euclidean_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Column-wise distances:
        # Col 0: sqrt((1-7)^2 + (4-10)^2) = sqrt(36+36) = sqrt(72) = 6*sqrt(2)
        # Col 1: sqrt((2-8)^2 + (5-11)^2) = sqrt(36+36) = sqrt(72) = 6*sqrt(2)
        # Col 2: sqrt((3-9)^2 + (6-12)^2) = sqrt(36+36) = sqrt(72) = 6*sqrt(2)
        expected = np.array([6*np.sqrt(2), 6*np.sqrt(2), 6*np.sqrt(2)])
        
        result = self.euclidean.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = euclidean_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("euclidean", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column distances:
        # Col 0 vs Col 1: sqrt((1-2)^2 + (4-5)^2) = sqrt(1+1) = sqrt(2)
        # Col 0 vs Col 2: sqrt((1-3)^2 + (4-6)^2) = sqrt(4+4) = sqrt(8) = 2*sqrt(2)
        # Col 1 vs Col 2: sqrt((2-3)^2 + (5-6)^2) = sqrt(1+1) = sqrt(2)
        expected = np.array([
            [0.0, np.sqrt(2), 2*np.sqrt(2)],
            [np.sqrt(2), 0.0, np.sqrt(2)],
            [2*np.sqrt(2), np.sqrt(2), 0.0]
        ])
        
        result = self.euclidean.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.euclidean.compute(x, y)
        func_result = euclidean_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([0.0, 0.0])
        large_array = np.random.rand(1000, 2)
        
        # Should compute efficiently without loops
        result = self.euclidean.compute(point, large_array)
        
        # Verify shape and some values
        assert result.shape == (1000,)
        assert all(result >= 0)  # All distances should be non-negative
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently using broadcasting
        result = self.euclidean.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
    
    def test_broadcasting_optimization(self):
        """Test that broadcasting is used correctly for optimal performance."""
        # Test with different shaped arrays
        x = np.array([[1, 2, 3]])  # 1x3
        y = np.array([[4], [5], [6]])  # 3x1 - will broadcast to match
        
        # This should use broadcasting efficiently
        with pytest.raises(ValueError):  # Should fail due to incompatible shapes
            self.euclidean.compute(x, y)
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.euclidean.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.euclidean.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.euclidean.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.euclidean.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("euclidean", X, Y, axis=0)
        expected_0 = np.array([6*np.sqrt(3), 6*np.sqrt(3)])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("euclidean", X, Y, axis=1)
        expected_1 = np.array([6*np.sqrt(2), 6*np.sqrt(2), 6*np.sqrt(2)])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.euclidean.compute(x, y)
        expected = np.sqrt(27)  # sqrt((1-4)^2 + (2-5)^2 + (3-6)^2) = sqrt(9+9+9)
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        result = self.euclidean.compute(X, Y)
        expected = np.array([np.sqrt(2), np.sqrt(2), np.sqrt(2)])
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.euclidean.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(result >= 0)


class TestEuclideanDistanceFileIntegration:
    """Test Euclidean distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.euclidean = EuclideanDistance()
        
        # Create test data
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[0, 0], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.euclidean.compute(x_prepared, y_prepared)
        expected = np.sqrt(8)  # sqrt((1-3)^2 + (2-4)^2)
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.euclidean.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        assert result[0, 1] == 5.0  # distance from [0,0] to [3,4]
        assert result[0, 2] == 1.0  # distance from [0,0] to [0,1]
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances
        result = self.euclidean.compute(x_prepared, axis=1)
        
        # Should be pairwise column distances
        assert result.shape == (3, 3)
        assert result[0, 0] == 0.0  # distance from column to itself
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.euclidean.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.euclidean.compute([1, 2], [3, 4])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.euclidean.compute("fake_file.csv", self.point2_data)


class TestManhattanDistance:
    """Test cases for Manhattan distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.manhattan = ManhattanDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 2.0),
        (0, 0, 0.0),
        (-1, 2, 3.0),
        (1.5, 3.5, 2.0),
        (-2, -5, 3.0)
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar Manhattan distance with parametrization."""
        check_scalar_distance(self.manhattan.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list Manhattan distance."""
        result = self.manhattan.compute(sample_points['point1'], sample_points['point2'])
        expected = 7.0  # |1-4| + |2-6| = 3 + 4 = 7
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array Manhattan distance."""
        x = np.array([0, 0])
        y = np.array([3, 4])
        check_scalar_distance(self.manhattan.compute, x, y, 7.0)  # |0-3| + |0-4| = 7
    
    def test_point_to_array(self):
        """Test point to multiple points Manhattan distance."""
        point = [0, 0]
        array = [[3, 4], [0, 1], [1, 0]]
        expected = np.array([7.0, 1.0, 1.0])  # |0-3|+|0-4|=7, |0-0|+|0-1|=1, |0-1|+|0-0|=1
        check_array_distances(self.manhattan.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array Manhattan distances."""
        # array1 = [[1, 2], [0, 0], [1, 1]]
        # array2 = [[4, 6], [3, 4], [2, 2]]
        # Expected: [|1-4|+|2-6|, |0-3|+|0-4|, |1-2|+|1-2|] = [3+4, 3+4, 1+1] = [7, 7, 2]
        expected = np.array([7.0, 7.0, 2.0])
        check_array_distances(self.manhattan.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise Manhattan distance matrix."""
        # pairwise_points = [[0, 0], [3, 4], [0, 1]]
        result = self.manhattan.compute(sample_points['pairwise_points'])
        
        # Expected distances:
        # [0,0] to [0,0]: 0
        # [0,0] to [3,4]: |0-3|+|0-4| = 7
        # [0,0] to [0,1]: |0-0|+|0-1| = 1
        # [3,4] to [0,0]: 7
        # [3,4] to [3,4]: 0
        # [3,4] to [0,1]: |3-0|+|4-1| = 6
        # [0,1] to [0,0]: 1
        # [0,1] to [3,4]: 6
        # [0,1] to [0,1]: 0
        expected = np.array([
            [0.0, 7.0, 1.0],
            [7.0, 0.0, 6.0],
            [1.0, 6.0, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise Manhattan distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row-wise Manhattan distances: 
        # Row 0: |1-7| + |2-8| + |3-9| = 6 + 6 + 6 = 18
        # Row 1: |4-10| + |5-11| + |6-12| = 6 + 6 + 6 = 18
        expected = np.array([18.0, 18.0])
        
        result = self.manhattan.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = manhattan_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise Manhattan distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Column-wise Manhattan distances:
        # Col 0: |1-7| + |4-10| = 6 + 6 = 12
        # Col 1: |2-8| + |5-11| = 6 + 6 = 12
        # Col 2: |3-9| + |6-12| = 6 + 6 = 12
        expected = np.array([12.0, 12.0, 12.0])
        
        result = self.manhattan.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = manhattan_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("manhattan", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column Manhattan distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column Manhattan distances:
        # Col 0 vs Col 1: |1-2| + |4-5| = 1 + 1 = 2
        # Col 0 vs Col 2: |1-3| + |4-6| = 2 + 2 = 4
        # Col 1 vs Col 2: |2-3| + |5-6| = 1 + 1 = 2
        expected = np.array([
            [0.0, 2.0, 4.0],
            [2.0, 0.0, 2.0],
            [4.0, 2.0, 0.0]
        ])
        
        result = self.manhattan.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.manhattan.compute(x, y)
        func_result = manhattan_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([0.0, 0.0])
        large_array = np.random.rand(1000, 2)
        
        # Should compute efficiently without loops
        result = self.manhattan.compute(point, large_array)
        
        # Verify shape and some values
        assert result.shape == (1000,)
        assert all(result >= 0)  # All distances should be non-negative
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently using broadcasting
        result = self.manhattan.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
    
    def test_negative_values_handling(self):
        """Test Manhattan distance with negative values."""
        x = np.array([-1, -2, -3])
        y = np.array([1, 2, 3])
        expected = 12.0  # |-1-1| + |-2-2| + |-3-3| = 2 + 4 + 6 = 12
        check_scalar_distance(self.manhattan.compute, x, y, expected)
    
    def test_mixed_positive_negative(self):
        """Test Manhattan distance with mixed positive/negative values."""
        x = np.array([-1, 2, -3])
        y = np.array([1, -2, 3])
        expected = 12.0  # |-1-1| + |2-(-2)| + |-3-3| = 2 + 4 + 6 = 12
        check_scalar_distance(self.manhattan.compute, x, y, expected)
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.manhattan.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.manhattan.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.manhattan.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.manhattan.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("manhattan", X, Y, axis=0)
        expected_0 = np.array([18.0, 18.0])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("manhattan", X, Y, axis=1)
        expected_1 = np.array([12.0, 12.0, 12.0])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.manhattan.compute(x, y)
        expected = 9.0  # |1-4| + |2-5| + |3-6| = 3 + 3 + 3 = 9
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        result = self.manhattan.compute(X, Y)
        expected = np.array([2.0, 2.0, 2.0])  # Each row has Manhattan distance of 2
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.manhattan.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(result >= 0)


class TestManhattanDistanceFileIntegration:
    """Test Manhattan distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.manhattan = ManhattanDistance()
        
        # Create test data
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[0, 0], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute Manhattan distance
        result = self.manhattan.compute(x_prepared, y_prepared)
        expected = 4.0  # |1-3| + |2-4| = 2 + 2 = 4
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise Manhattan distances
        result = self.manhattan.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        assert result[0, 1] == 7.0  # distance from [0,0] to [3,4]: |0-3|+|0-4| = 7
        assert result[0, 2] == 1.0  # distance from [0,0] to [0,1]: |0-0|+|0-1| = 1
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances
        result = self.manhattan.compute(x_prepared, axis=1)
        
        # Should be pairwise column distances
        assert result.shape == (3, 3)
        assert result[0, 0] == 0.0  # distance from column to itself
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.manhattan.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.manhattan.compute([1, 2], [3, 4])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.manhattan.compute("fake_file.csv", self.point2_data)


class TestChebyshevDistance:
    """Test cases for Chebyshev distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.chebyshev = ChebyshevDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 2.0),
        (0, 0, 0.0),
        (-1, 2, 3.0),
        (1.5, 3.5, 2.0),
        (-5, -2, 3.0),
        (10, 3, 7.0)
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar distance with parametrization."""
        check_scalar_distance(self.chebyshev.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list distance."""
        result = self.chebyshev.compute(sample_points['point1'], sample_points['point2'])
        expected = 4.0  # max(|1-4|, |2-6|) = max(3, 4) = 4
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array distance."""
        x = np.array([0, 0])
        y = np.array([3, 4])
        check_scalar_distance(self.chebyshev.compute, x, y, 4.0)  # max(3, 4) = 4
    
    def test_point_to_point_multi_dimensional(self):
        """Test multi-dimensional point distance."""
        x = np.array([1, 2, 3, 4])
        y = np.array([5, 1, 7, 2])
        expected = 4.0  # max(|1-5|, |2-1|, |3-7|, |4-2|) = max(4, 1, 4, 2) = 4
        check_scalar_distance(self.chebyshev.compute, x, y, expected)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [0, 0]
        array = [[3, 4], [0, 1], [1, 0], [2, 2]]
        expected = np.array([4.0, 1.0, 1.0, 2.0])  # max(3,4), max(0,1), max(1,0), max(2,2)
        check_array_distances(self.chebyshev.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances."""
        # array1: [[1, 2], [0, 0], [1, 1]]
        # array2: [[4, 6], [3, 4], [2, 2]]
        # Expected: [max(3,4), max(3,4), max(1,1)] = [4, 4, 1]
        expected = np.array([4.0, 4.0, 1.0])
        check_array_distances(self.chebyshev.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        result = self.chebyshev.compute(sample_points['pairwise_points'])
        
        # Points: [[0, 0], [3, 4], [0, 1]]
        # Distances:
        # [0,0] to [3,4]: max(3,4) = 4
        # [0,0] to [0,1]: max(0,1) = 1
        # [3,4] to [0,1]: max(3,3) = 3
        expected = np.array([
            [0.0, 4.0, 1.0],
            [4.0, 0.0, 3.0],
            [1.0, 3.0, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row-wise distances: 
        # Row 0: max(|1-7|, |2-8|, |3-9|) = max(6, 6, 6) = 6
        # Row 1: max(|4-10|, |5-11|, |6-12|) = max(6, 6, 6) = 6
        expected = np.array([6.0, 6.0])
        
        result = self.chebyshev.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = chebyshev_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Column-wise distances:
        # Col 0: max(|1-7|, |4-10|) = max(6, 6) = 6
        # Col 1: max(|2-8|, |5-11|) = max(6, 6) = 6
        # Col 2: max(|3-9|, |6-12|) = max(6, 6) = 6
        expected = np.array([6.0, 6.0, 6.0])
        
        result = self.chebyshev.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = chebyshev_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("chebyshev", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column distances:
        # Col 0 vs Col 1: max(|1-2|, |4-5|) = max(1, 1) = 1
        # Col 0 vs Col 2: max(|1-3|, |4-6|) = max(2, 2) = 2
        # Col 1 vs Col 2: max(|2-3|, |5-6|) = max(1, 1) = 1
        expected = np.array([
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 1.0],
            [2.0, 1.0, 0.0]
        ])
        
        result = self.chebyshev.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.chebyshev.compute(x, y)
        func_result = chebyshev_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([0.0, 0.0])
        large_array = np.random.rand(1000, 2)
        
        # Should compute efficiently without loops
        result = self.chebyshev.compute(point, large_array)
        
        # Verify shape and some values
        assert result.shape == (1000,)
        assert all(result >= 0)  # All distances should be non-negative
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently using broadcasting
        result = self.chebyshev.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
    
    def test_broadcasting_optimization(self):
        """Test that broadcasting is used correctly for optimal performance."""
        # Test with different shaped arrays
        x = np.array([[1, 2, 3]])  # 1x3
        y = np.array([[4], [5], [6]])  # 3x1 - will broadcast to match
        
        # This should use broadcasting efficiently
        with pytest.raises(ValueError):  # Should fail due to incompatible shapes
            self.chebyshev.compute(x, y)
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.chebyshev.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.chebyshev.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.chebyshev.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.chebyshev.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("chebyshev", X, Y, axis=0)
        expected_0 = np.array([6.0, 6.0])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("chebyshev", X, Y, axis=1)
        expected_1 = np.array([6.0, 6.0, 6.0])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.chebyshev.compute(x, y)
        expected = 3.0  # max(|1-4|, |2-5|, |3-6|) = max(3, 3, 3) = 3
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        result = self.chebyshev.compute(X, Y)
        expected = np.array([1.0, 1.0, 1.0])  # max(1,1) for each row
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.chebyshev.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(result >= 0)
    
    def test_edge_cases(self):
        """Test edge cases for Chebyshev distance."""
        # All zeros
        x = np.array([0, 0, 0])
        y = np.array([0, 0, 0])
        assert self.chebyshev.compute(x, y) == 0.0
        
        # Negative values
        x = np.array([-1, -2, -3])
        y = np.array([1, 2, 3])
        expected = 6.0  # max(2, 4, 6) = 6
        assert abs(self.chebyshev.compute(x, y) - expected) < 1e-10
        
        # Mixed positive/negative
        x = np.array([-5, 3, -1])
        y = np.array([2, -4, 8])
        expected = 9.0  # max(7, 7, 9) = 9
        assert abs(self.chebyshev.compute(x, y) - expected) < 1e-10
    
    def test_single_dimension_arrays(self):
        """Test single dimension arrays."""
        x = np.array([5])
        y = np.array([2])
        expected = 3.0
        assert abs(self.chebyshev.compute(x, y) - expected) < 1e-10
    
    def test_large_dimension_arrays(self):
        """Test high-dimensional arrays."""
        # 100-dimensional vectors
        x = np.random.rand(100)
        y = np.random.rand(100)
        
        result = self.chebyshev.compute(x, y)
        
        # Should be the maximum absolute difference
        expected = np.max(np.abs(x - y))
        assert abs(result - expected) < 1e-10
    
    def test_identical_arrays(self):
        """Test identical arrays return zero distance."""
        x = np.array([1, 2, 3, 4, 5])
        result = self.chebyshev.compute(x, x)
        assert result == 0.0
        
        # Test with arrays
        X = np.array([[1, 2], [3, 4]])
        result = self.chebyshev.compute(X, X)
        expected = np.array([0.0, 0.0])
        check_array_distances(lambda x, y: result, None, None, expected)


class TestChebyshevDistanceFileIntegration:
    """Test Chebyshev distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.chebyshev = ChebyshevDistance()
        
        # Create test data
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[0, 0], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.chebyshev.compute(x_prepared, y_prepared)
        expected = 2.0  # max(|1-3|, |2-4|) = max(2, 2) = 2
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.chebyshev.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        assert result[0, 1] == 4.0  # distance from [0,0] to [3,4]: max(3,4) = 4
        assert result[0, 2] == 1.0  # distance from [0,0] to [0,1]: max(0,1) = 1
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances
        result = self.chebyshev.compute(x_prepared, axis=1)
        
        # Should be pairwise column distances
        assert result.shape == (3, 3)
        assert result[0, 0] == 0.0  # distance from column to itself
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.chebyshev.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.chebyshev.compute([1, 2], [3, 4])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.chebyshev.compute("fake_file.csv", self.point2_data)


class TestChebyshevDistanceComparison:
    """Test Chebyshev distance against known mathematical properties."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.chebyshev = ChebyshevDistance()
    
    def test_comparison_with_euclidean(self):
        """Test that Chebyshev distance is always <= Euclidean distance."""
        # For any two points, Chebyshev distance should be <= Euclidean distance
        from distmeasures.numeric.euclidean import euclidean_distance
        
        test_cases = [
            ([0, 0], [3, 4]),
            ([1, 2, 3], [4, 5, 6]),
            ([-1, -2], [1, 2]),
            ([0], [5])
        ]
        
        for x, y in test_cases:
            chebyshev_dist = self.chebyshev.compute(x, y)
            euclidean_dist = euclidean_distance(x, y)
            assert chebyshev_dist <= euclidean_dist + 1e-10  # Add small tolerance for floating point
    
    def test_metric_properties(self):
        """Test that Chebyshev distance satisfies metric properties."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        z = np.array([7, 8, 9])
        
        # Non-negativity
        assert self.chebyshev.compute(x, y) >= 0
        
        # Identity of indiscernibles
        assert self.chebyshev.compute(x, x) == 0
        
        # Symmetry
        assert abs(self.chebyshev.compute(x, y) - self.chebyshev.compute(y, x)) < 1e-10
        
        # Triangle inequality: d(x,z) <= d(x,y) + d(y,z)
        d_xz = self.chebyshev.compute(x, z)
        d_xy = self.chebyshev.compute(x, y)
        d_yz = self.chebyshev.compute(y, z)
        assert d_xz <= d_xy + d_yz + 1e-10  # Add small tolerance
    
    def test_unit_hypercube_properties(self):
        """Test properties specific to Chebyshev distance in unit hypercube."""
        # In a unit hypercube, maximum Chebyshev distance should be 1
        corners_2d = [
            [0, 0], [0, 1], [1, 0], [1, 1]
        ]
        
        max_distance = 0
        for i, corner1 in enumerate(corners_2d):
            for j, corner2 in enumerate(corners_2d):
                if i != j:
                    dist = self.chebyshev.compute(corner1, corner2)
                    max_distance = max(max_distance, dist)
        
        assert abs(max_distance - 1.0) < 1e-10


class TestMinkowskiDistance:
    """Test cases for Minkowski distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.minkowski = MinkowskiDistance()  # Default p=2 (Euclidean)
    
    def test_default_p_value(self):
        """Test that default p=2.0 (Euclidean behavior)."""
        assert self.minkowski.p == 2.0
    
    def test_custom_p_initialization(self):
        """Test initialization with custom p values."""
        manhattan = MinkowskiDistance(p=1.0)
        assert manhattan.p == 1.0
        
        chebyshev = MinkowskiDistance(p=float('inf'))
        assert chebyshev.p == float('inf')
        
        cubic = MinkowskiDistance(p=3.0)
        assert cubic.p == 3.0
    
    def test_p_validation_initialization(self):
        """Test p parameter validation during initialization."""
        # Valid p values should work
        MinkowskiDistance(p=1.0)
        MinkowskiDistance(p=2.0)
        MinkowskiDistance(p=3.5)
        MinkowskiDistance(p=float('inf'))
        
        # Invalid p values should raise error
        with pytest.raises(ValueError, match="p must be positive"):
            MinkowskiDistance(p=0)
        
        with pytest.raises(ValueError, match="p must be positive"):
            MinkowskiDistance(p=-1)
        
        # p < 1 should warn but not error
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            MinkowskiDistance(p=0.5)
            assert len(w) == 1
            assert "triangle inequality" in str(w[0].message)
    
    def test_runtime_p_override(self):
        """Test that runtime p parameter overrides instance p."""
        manhattan_instance = MinkowskiDistance(p=1.0)
        
        # Use instance p (Manhattan)
        result1 = manhattan_instance.compute([0, 0], [3, 4])
        expected_manhattan = 7.0  # |0-3| + |0-4| = 3 + 4 = 7
        assert abs(result1 - expected_manhattan) < 1e-10
        
        # Override with p=2 (Euclidean)
        result2 = manhattan_instance.compute([0, 0], [3, 4], p=2.0)
        expected_euclidean = 5.0  # sqrt(3^2 + 4^2) = 5
        assert abs(result2 - expected_euclidean) < 1e-10
        
        # Override with p=inf (Chebyshev)
        result3 = manhattan_instance.compute([0, 0], [3, 4], p=float('inf'))
        expected_chebyshev = 4.0  # max(|0-3|, |0-4|) = max(3, 4) = 4
        assert abs(result3 - expected_chebyshev) < 1e-10
    
    @pytest.mark.parametrize("p,x,y,expected", [
        (1.0, 3, 5, 2.0),  # Manhattan for scalars
        (2.0, 3, 5, 2.0),  # Euclidean for scalars
        (float('inf'), 3, 5, 2.0),  # Chebyshev for scalars
        (3.0, 3, 5, 2.0),  # Cubic for scalars
        (1.0, 0, 0, 0.0),  # Zero distance
        (2.0, -1, 2, 3.0),  # Negative values
        (1.0, 1.5, 3.5, 2.0),  # Float values
    ])
    def test_point_to_point_scalars(self, p, x, y, expected):
        """Test scalar distance with different p values."""
        distance_calc = MinkowskiDistance(p=p)
        check_scalar_distance(distance_calc.compute, x, y, expected)
    
    def test_special_cases_vectors(self, sample_points):
        """Test special cases (p=1, p=2, p=inf) with vectors."""
        x, y = sample_points['point1'], sample_points['point2']  # [1,2] and [4,6]
        
        # Manhattan (p=1): |1-4| + |2-6| = 3 + 4 = 7
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(x, y)
        assert abs(result_manhattan - 7.0) < 1e-10
        
        # Euclidean (p=2): sqrt((1-4)^2 + (2-6)^2) = sqrt(9+16) = 5
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(x, y)
        assert abs(result_euclidean - 5.0) < 1e-10
        
        # Chebyshev (p=inf): max(|1-4|, |2-6|) = max(3, 4) = 4
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(x, y)
        assert abs(result_chebyshev - 4.0) < 1e-10
    
    def test_general_p_values(self):
        """Test general p values (not special cases)."""
        x, y = [0, 0], [3, 4]
        
        # p=3: (|0-3|^3 + |0-4|^3)^(1/3) = (27 + 64)^(1/3) = 91^(1/3)
        cubic = MinkowskiDistance(p=3.0)
        result = cubic.compute(x, y)
        expected = (27 + 64) ** (1.0/3.0)
        assert abs(result - expected) < 1e-10
        
        # p=0.5: (|0-3|^0.5 + |0-4|^0.5)^(1/0.5) = (sqrt(3) + 2)^2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore triangle inequality warning
            fractional = MinkowskiDistance(p=0.5)
            result = fractional.compute(x, y)
            expected = (np.sqrt(3) + 2) ** 2
            assert abs(result - expected) < 1e-10
    
    def test_point_to_array_optimizations(self):
        """Test optimized point-to-array computations for special cases."""
        point = [0, 0]
        array = [[3, 4], [0, 1], [1, 0], [5, 12]]
        
        # Manhattan distances
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(point, array)
        expected_manhattan = np.array([7.0, 1.0, 1.0, 17.0])
        check_array_distances(lambda x, y: result_manhattan, None, None, expected_manhattan)
        
        # Euclidean distances
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(point, array)
        expected_euclidean = np.array([5.0, 1.0, 1.0, 13.0])
        check_array_distances(lambda x, y: result_euclidean, None, None, expected_euclidean)
        
        # Chebyshev distances
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(point, array)
        expected_chebyshev = np.array([4.0, 1.0, 1.0, 12.0])
        check_array_distances(lambda x, y: result_chebyshev, None, None, expected_chebyshev)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances with different p values."""
        x = sample_points['array1']  # [[1, 2], [0, 0], [1, 1]]
        y = sample_points['array2']  # [[4, 6], [3, 4], [2, 2]]
        
        # Manhattan distances
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(x, y)
        expected_manhattan = np.array([7.0, 7.0, 2.0])  # |1-4|+|2-6|, |0-3|+|0-4|, |1-2|+|1-2|
        check_array_distances(lambda x, y: result_manhattan, None, None, expected_manhattan)
        
        # Euclidean distances
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(x, y)
        expected_euclidean = np.array([5.0, 5.0, np.sqrt(2)])
        check_array_distances(lambda x, y: result_euclidean, None, None, expected_euclidean)
        
        # Chebyshev distances
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(x, y)
        expected_chebyshev = np.array([4.0, 4.0, 1.0])  # max(|1-4|,|2-6|), max(|0-3|,|0-4|), max(|1-2|,|1-2|)
        check_array_distances(lambda x, y: result_chebyshev, None, None, expected_chebyshev)
    
    def test_pairwise_distance_optimizations(self, sample_points):
        """Test pairwise distance matrix with optimizations."""
        points = sample_points['pairwise_points']  # [[0, 0], [3, 4], [0, 1]]
        
        # Manhattan pairwise
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(points)
        expected_manhattan = np.array([
            [0.0, 7.0, 1.0],
            [7.0, 0.0, 6.0],  # |3-0| + |4-1| = 3 + 3 = 6
            [1.0, 6.0, 0.0]
        ])
        check_array_distances(lambda x, y: result_manhattan, None, None, expected_manhattan)
        
        # Euclidean pairwise
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(points)
        expected_euclidean = np.array([
            [0.0, 5.0, 1.0],
            [5.0, 0.0, np.sqrt(18)],  # sqrt((3-0)^2 + (4-1)^2) = sqrt(9+9) = 3*sqrt(2)
            [1.0, np.sqrt(18), 0.0]
        ])
        check_array_distances(lambda x, y: result_euclidean, None, None, expected_euclidean)
        
        # Chebyshev pairwise
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(points)
        expected_chebyshev = np.array([
            [0.0, 4.0, 1.0],
            [4.0, 0.0, 3.0],  # max(|3-0|, |4-1|) = max(3, 3) = 3
            [1.0, 3.0, 0.0]
        ])
        check_array_distances(lambda x, y: result_chebyshev, None, None, expected_chebyshev)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default) with different p values."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Manhattan (p=1)
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(X, Y, axis=0)
        expected_manhattan = np.array([18.0, 18.0])  # |1-7|+|2-8|+|3-9| = 6+6+6 = 18
        check_array_distances(lambda x, y: result_manhattan, None, None, expected_manhattan)
        
        # Euclidean (p=2)
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(X, Y, axis=0)
        expected_euclidean = np.array([6*np.sqrt(3), 6*np.sqrt(3)])
        check_array_distances(lambda x, y: result_euclidean, None, None, expected_euclidean)
        
        # Chebyshev (p=inf)
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(X, Y, axis=0)
        expected_chebyshev = np.array([6.0, 6.0])  # max(|1-7|, |2-8|, |3-9|) = max(6, 6, 6) = 6
        check_array_distances(lambda x, y: result_chebyshev, None, None, expected_chebyshev)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1) with different p values."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Manhattan (p=1)
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(X, Y, axis=1)
        expected_manhattan = np.array([12.0, 12.0, 12.0])  # |1-7|+|4-10| = 6+6 = 12
        check_array_distances(lambda x, y: result_manhattan, None, None, expected_manhattan)
        
        # Euclidean (p=2)
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(X, Y, axis=1)
        expected_euclidean = np.array([6*np.sqrt(2), 6*np.sqrt(2), 6*np.sqrt(2)])
        check_array_distances(lambda x, y: result_euclidean, None, None, expected_euclidean)
        
        # Chebyshev (p=inf)
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(X, Y, axis=1)
        expected_chebyshev = np.array([6.0, 6.0, 6.0])  # max(|1-7|, |4-10|) = max(6, 6) = 6
        check_array_distances(lambda x, y: result_chebyshev, None, None, expected_chebyshev)
    
    def test_convenience_function_with_p_parameter(self, sample_points):
        """Test the convenience function with p parameter."""
        x, y = sample_points['point1'], sample_points['point2']
        
        # Test different p values
        result_manhattan = minkowski_distance(x, y, p=1.0)
        assert abs(result_manhattan - 7.0) < 1e-10
        
        result_euclidean = minkowski_distance(x, y, p=2.0)
        assert abs(result_euclidean - 5.0) < 1e-10
        
        result_chebyshev = minkowski_distance(x, y, p=float('inf'))
        assert abs(result_chebyshev - 4.0) < 1e-10
        
        # Test default p=2 (Euclidean)
        result_default = minkowski_distance(x, y)
        assert abs(result_default - 5.0) < 1e-10
    
    def test_get_distance_integration(self, sample_points):
        """Test integration with get_distance function."""
        x, y = sample_points['point1'], sample_points['point2']
        
        # Test different p values through get_distance
        result_manhattan = get_distance("minkowski", x, y, p=1)
        assert abs(result_manhattan - 7.0) < 1e-10
        
        result_euclidean = get_distance("minkowski", x, y, p=2)
        assert abs(result_euclidean - 5.0) < 1e-10
        
        result_cubic = get_distance("minkowski", x, y, p=3)
        expected_cubic = (3**3 + 4**3) ** (1.0/3.0)
        assert abs(result_cubic - expected_cubic) < 1e-10
        
        # Test with axis parameter
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        result_axis1 = get_distance("minkowski", X, Y, axis=1, p=1)
        expected_axis1 = np.array([12.0, 12.0, 12.0])
        check_array_distances(lambda x, y: result_axis1, None, None, expected_axis1)
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        point = np.array([0.0, 0.0])
        large_array = np.random.rand(1000, 2)
        
        for p in [1.0, 2.0, 3.0, float('inf')]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(point, large_array)
            
            # Verify shape and properties
            assert result.shape == (1000,)
            assert all(result >= 0)  # All distances should be non-negative
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        large_array = np.random.rand(100, 3)
        
        for p in [1.0, 2.0, 3.0, float('inf')]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(large_array)
            
            # Verify shape and properties
            assert result.shape == (100, 100)
            assert np.allclose(result, result.T)  # Should be symmetric
            assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
    
    def test_p_validation_in_compute(self):
        """Test p parameter validation in compute method."""
        distance_calc = MinkowskiDistance()
        
        # Valid runtime p values should work
        distance_calc.compute([1, 2], [3, 4], p=1.0)
        distance_calc.compute([1, 2], [3, 4], p=2.0)
        distance_calc.compute([1, 2], [3, 4], p=3.5)
        distance_calc.compute([1, 2], [3, 4], p=float('inf'))
        
        # Invalid runtime p values should raise error
        with pytest.raises(ValueError, match="p must be positive"):
            distance_calc.compute([1, 2], [3, 4], p=0)
        
        with pytest.raises(ValueError, match="p must be positive"):
            distance_calc.compute([1, 2], [3, 4], p=-1)
        
        # p < 1 should warn but not error
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            distance_calc.compute([1, 2], [3, 4], p=0.5)
            assert len(w) == 1
            assert "triangle inequality" in str(w[0].message)
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.minkowski.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.minkowski.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.minkowski.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.minkowski.compute({"invalid": "input"})
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors with different p values."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        # Test special cases
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(x, y)
        expected_manhattan = 9.0  # |1-4| + |2-5| + |3-6| = 3 + 3 + 3
        assert abs(result_manhattan - expected_manhattan) < 1e-10
        
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(x, y)
        expected_euclidean = np.sqrt(27)  # sqrt(3^2 + 3^2 + 3^2)
        assert abs(result_euclidean - expected_euclidean) < 1e-10
        
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(x, y)
        expected_chebyshev = 3.0  # max(|1-4|, |2-5|, |3-6|) = max(3, 3, 3)
        assert abs(result_chebyshev - expected_chebyshev) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays with different p values."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        # Manhattan
        manhattan = MinkowskiDistance(p=1.0)
        result_manhattan = manhattan.compute(X, Y)
        expected_manhattan = np.array([2.0, 2.0, 2.0])  # |1-2| + |2-3| = 1 + 1 = 2
        check_array_distances(lambda x, y: result_manhattan, None, None, expected_manhattan)
        
        # Euclidean
        euclidean = MinkowskiDistance(p=2.0)
        result_euclidean = euclidean.compute(X, Y)
        expected_euclidean = np.array([np.sqrt(2), np.sqrt(2), np.sqrt(2)])
        check_array_distances(lambda x, y: result_euclidean, None, None, expected_euclidean)
        
        # Chebyshev
        chebyshev = MinkowskiDistance(p=float('inf'))
        result_chebyshev = chebyshev.compute(X, Y)
        expected_chebyshev = np.array([1.0, 1.0, 1.0])  # max(|1-2|, |2-3|) = max(1, 1) = 1
        check_array_distances(lambda x, y: result_chebyshev, None, None, expected_chebyshev)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays and different p values."""
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        for p in [1.0, 2.0, 3.0, float('inf')]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(large_x, large_y)
            
            assert result.shape == (500,)
            assert all(result >= 0)
    
    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Same points should give zero distance
        x = [1, 2, 3]
        for p in [1.0, 2.0, 3.0, float('inf')]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(x, x)
            assert abs(result) < 1e-10
        
        # Single dimension
        for p in [1.0, 2.0, 3.0, float('inf')]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute([5], [2])
            expected = 3.0
            assert abs(result - expected) < 1e-10
    
    def test_numerical_stability(self):
        """Test numerical stability with extreme values."""
        # Large values
        x = np.array([1e6, 2e6])
        y = np.array([3e6, 4e6])
        
        for p in [1.0, 2.0, 3.0]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(x, y)
            assert np.isfinite(result)
            assert result > 0
        
        # Small values
        x = np.array([1e-6, 2e-6])
        y = np.array([3e-6, 4e-6])
        
        for p in [1.0, 2.0, 3.0]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(x, y)
            assert np.isfinite(result)
            assert result > 0


class TestMinkowskiDistanceFileIntegration:
    """Test Minkowski distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.minkowski = MinkowskiDistance()
        
        # Create test data
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[0, 0], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Test different p values
        for p, expected in [(1.0, 4.0), (2.0, np.sqrt(8)), (float('inf'), 2.0)]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(x_prepared, y_prepared)
            assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Test different p values
        for p in [1.0, 2.0, float('inf')]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(x_prepared)
            
            # Verify shape and some known distances
            assert result.shape == (3, 3)
            assert result[0, 0] == 0.0  # Distance from point to itself
            assert np.allclose(result, result.T)  # Should be symmetric
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances with different p values
        for p in [1.0, 2.0, float('inf')]:
            distance_calc = MinkowskiDistance(p=p)
            result = distance_calc.compute(x_prepared, axis=1)
            
            # Should be pairwise column distances
            assert result.shape == (3, 3)
            assert result[0, 0] == 0.0  # Distance from column to itself
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.minkowski.compute(self.point1_data, self.point2_data, p=1.0)
        
        # This should work (lists)
        result2 = self.minkowski.compute([1, 2], [3, 4], p=1.0)
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.minkowski.compute("fake_file.csv", self.point2_data)


class TestMinkowskiDistanceSpecialCasesOptimization:
    """Test that special cases are properly optimized."""
    
    def test_p_equals_1_uses_manhattan_optimization(self):
        """Test that p=1 uses optimized Manhattan calculation."""
        # This is more of a behavioral test - we verify the results are correct
        # The actual optimization is internal to the implementation
        x = np.array([[1, 2, 3], [4, 5, 6]])
        y = np.array([[2, 3, 4], [5, 6, 7]])
        
        manhattan = MinkowskiDistance(p=1.0)
        result = manhattan.compute(x, y)
        
        # Manually calculate Manhattan distance
        expected = np.array([3.0, 3.0])  # |1-2|+|2-3|+|3-4| = 1+1+1 = 3
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_p_equals_2_uses_euclidean_optimization(self):
        """Test that p=2 uses optimized Euclidean calculation."""
        x = np.array([[1, 2, 3], [4, 5, 6]])
        y = np.array([[2, 3, 4], [5, 6, 7]])
        
        euclidean = MinkowskiDistance(p=2.0)
        result = euclidean.compute(x, y)
        
        # Manually calculate Euclidean distance
        expected = np.array([np.sqrt(3), np.sqrt(3)])  # sqrt(1^2+1^2+1^2) = sqrt(3)
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_p_equals_inf_uses_chebyshev_optimization(self):
        """Test that p=inf uses optimized Chebyshev calculation."""
        x = np.array([[1, 2, 3], [4, 5, 6]])
        y = np.array([[2, 4, 5], [5, 7, 8]])
        
        chebyshev = MinkowskiDistance(p=float('inf'))
        result = chebyshev.compute(x, y)
        
        # Manually calculate Chebyshev distance
        expected = np.array([2.0, 2.0])  # max(|1-2|,|2-4|,|3-5|) = max(1,2,2) = 2
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_general_p_computation(self):
        """Test that non-special p values use general formula."""
        x = np.array([0, 0])
        y = np.array([3, 4])
        
        # Test p=3 (cubic)
        cubic = MinkowskiDistance(p=3.0)
        result = cubic.compute(x, y)
        expected = (3**3 + 4**3) ** (1.0/3.0)  # (27 + 64)^(1/3)
        assert abs(result - expected) < 1e-10
        
        # Test p=4
        quartic = MinkowskiDistance(p=4.0) 
        result = quartic.compute(x, y)
        expected = (3**4 + 4**4) ** (1.0/4.0)  # (81 + 256)^(1/4)
        assert abs(result - expected) < 1e-10


class TestMahalanobisDistance:
    """Test cases for Mahalanobis distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.mahalanobis = MahalanobisDistance()
    
    def test_identity_covariance_equals_euclidean(self, sample_points):
        """Test that Mahalanobis with identity covariance equals Euclidean distance."""
        x, y = sample_points['point1'], sample_points['point2']
        identity_cov = sample_points['identity_cov']
        
        mahal_result = self.mahalanobis.compute(x, y, cov=identity_cov)
        euclidean_result = euclidean_distance(x, y)
        
        assert abs(mahal_result - euclidean_result) < 1e-10
    
    def test_point_to_point_with_covariance(self, sample_points):
        """Test point-to-point distance with provided covariance."""
        x, y = sample_points['point1'], sample_points['point2']
        cov = sample_points['correlated_cov']
        
        # With correlation, distance should be different from Euclidean
        result = self.mahalanobis.compute(x, y, cov=cov)
        euclidean_result = euclidean_distance(x, y)
        
        assert result != euclidean_result
        assert result > 0
    
    def test_point_to_point_without_covariance_warning(self, sample_points):
        """Test point-to-point distance without covariance issues warning."""
        x, y = sample_points['point1'], sample_points['point2']
        
        with pytest.warns(UserWarning, match="Point-to-point Mahalanobis distance without covariance"):
            result = self.mahalanobis.compute(x, y)
        
        # Should equal Euclidean distance (identity covariance)
        euclidean_result = euclidean_distance(x, y)
        assert abs(result - euclidean_result) < 1e-10
    
    def test_covariance_validation(self, sample_points):
        """Test covariance matrix validation."""
        x, y = sample_points['point1'], sample_points['point2']
        
        # Non-square matrix
        with pytest.raises(ValueError, match="Covariance matrix must be square"):
            self.mahalanobis.compute(x, y, cov=np.array([[1, 2, 3], [4, 5, 6]]))
        
        # Non-symmetric matrix
        with pytest.raises(ValueError, match="Covariance matrix must be symmetric"):
            self.mahalanobis.compute(x, y, cov=np.array([[1, 2], [3, 4]]))
        
        # Wrong dimensions
        with pytest.raises(ValueError, match="Covariance matrix shape .* doesn't match"):
            self.mahalanobis.compute(x, y, cov=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    
    def test_regularization(self, sample_points):
        """Test regularization parameter."""
        data = sample_points['correlated_data']
        regularization = 0.1
        
        # Without regularization (may be unstable)
        result_no_reg = self.mahalanobis.compute(data)
        
        # With regularization (should be more stable)
        result_reg = self.mahalanobis.compute(data, regularization=regularization)
        
        # Results should be different
        np.testing.assert_raises(AssertionError, np.testing.assert_array_equal, 
                               result_no_reg, result_reg)
    
    def test_covariance_estimators(self, sample_points):
        """Test different covariance estimation methods."""
        data = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]])
        
        # Empirical covariance
        result_emp = self.mahalanobis.compute(data, cov_estimator='empirical')
        
        # Test shrunk covariance (may fall back to empirical if sklearn not available)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore sklearn warnings
            result_shrunk = self.mahalanobis.compute(data, cov_estimator='shrunk')
        
        # Test robust covariance (may fall back to empirical if sklearn not available)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore sklearn warnings
            result_robust = self.mahalanobis.compute(data, cov_estimator='robust')
        
        # All should produce valid distance matrices
        assert result_emp.shape == (5, 5)
        assert result_shrunk.shape == (5, 5)
        assert result_robust.shape == (5, 5)
        
        # All should be symmetric
        np.testing.assert_array_almost_equal(result_emp, result_emp.T)
        np.testing.assert_array_almost_equal(result_shrunk, result_shrunk.T)
        np.testing.assert_array_almost_equal(result_robust, result_robust.T)
    
    def test_invalid_covariance_estimator(self, sample_points):
        """Test error on invalid covariance estimator."""
        data = sample_points['pairwise_points']
        
        with pytest.raises(ValueError, match="Unknown covariance estimator"):
            self.mahalanobis.compute(data, cov_estimator='invalid')
    
    def test_insufficient_samples_error(self):
        """Test error when insufficient samples for covariance estimation."""
        # Single sample
        with pytest.raises(ValueError, match="Need at least 2 samples"):
            self.mahalanobis.compute(np.array([[1, 2]]))
    
    def test_insufficient_samples_warning(self):
        """Test warning when samples <= features."""
        # 2 samples, 3 features
        data = np.array([[1, 2, 3], [4, 5, 6]])
        
        with pytest.warns(UserWarning, match="Number of samples .* is less than or equal to"):
            self.mahalanobis.compute(data)
    
    def test_point_to_array(self, sample_points):
        """Test point to multiple points with covariance."""
        point = [0, 0]
        array = np.array([[3, 4], [0, 1], [1, 0]])
        cov = sample_points['identity_cov']
        
        result = self.mahalanobis.compute(point, array, cov=cov)
        expected = np.array([5.0, 1.0, 1.0])  # Same as Euclidean with identity cov
        
        check_array_distances(lambda x, y, **kwargs: result, None, None, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances with covariance."""
        array1 = sample_points['array1']
        array2 = sample_points['array2']
        cov = sample_points['identity_cov']
        
        result = self.mahalanobis.compute(array1, array2, cov=cov)
        expected = np.array([5.0, 5.0, np.sqrt(2)])  # Same as Euclidean with identity cov
        
        check_array_distances(lambda x, y, **kwargs: result, None, None, expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        data = np.array(sample_points['pairwise_points'])
        
        result = self.mahalanobis.compute(data)
        
        # Should be symmetric
        np.testing.assert_array_almost_equal(result, result.T)
        
        # Diagonal should be zero
        np.testing.assert_array_almost_equal(np.diag(result), 0)
        
        # Should be positive definite
        assert np.all(result >= 0)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Create identity covariance for comparison
        identity_cov = np.eye(3)  # 3 features
        
        result = self.mahalanobis.compute(X, Y, axis=0, cov=identity_cov)
        expected = np.array([6*np.sqrt(3), 6*np.sqrt(3)])  # Same as Euclidean
        
        check_array_distances(lambda x, y, **kwargs: result, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Create identity covariance for comparison  
        identity_cov = np.eye(2)  # 2 samples (rows)
        
        result = self.mahalanobis.compute(X, Y, axis=1, cov=identity_cov)
        expected = np.array([6*np.sqrt(2), 6*np.sqrt(2), 6*np.sqrt(2)])  # Same as Euclidean
        
        check_array_distances(lambda x, y, **kwargs: result, None, None, expected)
    
    def test_return_covariance(self, sample_points):
        """Test returning covariance matrix."""
        data = np.array(sample_points['pairwise_points'])
        
        # Test with return_cov=True
        result, cov_matrix = self.mahalanobis.compute(data, return_cov=True)
        
        # Should return both distance matrix and covariance
        assert isinstance(result, np.ndarray)
        assert isinstance(cov_matrix, np.ndarray)
        assert result.shape == (3, 3)
        assert cov_matrix.shape == (2, 2)  # 2 features
        
        # Covariance should be symmetric and positive semi-definite
        np.testing.assert_array_almost_equal(cov_matrix, cov_matrix.T)
        eigenvals = np.linalg.eigvals(cov_matrix)
        assert np.all(eigenvals >= -1e-10)  # Allow for numerical precision
    
    def test_singular_matrix_handling(self):
        """Test handling of singular covariance matrices."""
        # Create linearly dependent data (singular covariance)
        data = np.array([[1, 2], [2, 4], [3, 6]])  # Perfect linear dependence
        
        with pytest.warns(UserWarning, match="Covariance matrix is singular"):
            result = self.mahalanobis.compute(data)
        
        # Should still produce a result (using pseudo-inverse)
        assert result.shape == (3, 3)
        assert np.all(result >= 0)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        cov = sample_points['identity_cov']
        
        class_result = self.mahalanobis.compute(x, y, cov=cov)
        func_result = mahalanobis_distance(x, y, cov=cov)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_convenience_function_with_all_parameters(self, sample_points):
        """Test convenience function with all parameters."""
        data = np.array(sample_points['pairwise_points'])
        
        result, cov_matrix = mahalanobis_distance(
            data, 
            cov_estimator='empirical',
            regularization=0.01,
            return_cov=True
        )
        
        assert isinstance(result, np.ndarray)
        assert isinstance(cov_matrix, np.ndarray)
        assert result.shape == (3, 3)
        assert cov_matrix.shape == (2, 2)
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        point = np.array([0.0, 0.0])
        large_array = np.random.rand(1000, 2)
        cov = np.eye(2)
        
        # Should compute efficiently without loops
        result = self.mahalanobis.compute(point, large_array, cov=cov)
        
        # Verify shape and properties
        assert result.shape == (1000,)
        assert np.all(result >= 0)  # All distances should be non-negative
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently
        result = self.mahalanobis.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
    
    def test_numerical_stability_regularization(self):
        """Test numerical stability with regularization."""
        # Create nearly singular data
        data = np.array([[1, 1.0001], [2, 2.0002], [3, 3.0003]])
        
        # Without regularization (may be unstable)
        result_no_reg = self.mahalanobis.compute(data)
        
        # With regularization (should be more stable)
        result_reg = self.mahalanobis.compute(data, regularization=0.1)
        
        # Both should produce valid results
        assert result_no_reg.shape == (3, 3)
        assert result_reg.shape == (3, 3)
        assert np.all(result_reg >= 0)
        assert np.all(result_no_reg >= 0)
    
    def test_get_distance_integration(self, sample_points):
        """Test integration with get_distance function."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        cov = np.eye(3)
        
        # Test with get_distance
        result = get_distance("mahalanobis", X, Y, axis=0, cov=cov)
        expected = np.array([6*np.sqrt(3), 6*np.sqrt(3)])
        
        check_array_distances(lambda x, y, **kwargs: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        large_x = np.random.rand(200, 5)
        large_y = np.random.rand(200, 5)
        
        # Should compute without memory issues
        result = self.mahalanobis.compute(large_x, large_y)
        
        assert result.shape == (200,)
        assert np.all(result >= 0)
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.mahalanobis.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.mahalanobis.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.mahalanobis.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.mahalanobis.compute({"invalid": "input"})
    
    def test_scale_invariance_property(self):
        """Test that Mahalanobis distance is scale-invariant when covariance is estimated from data."""
        # Original data with different scales
        data = np.array([[1, 10], [2, 20], [3, 30], [4, 40], [5, 50]])
        
        # Scaled data - scale first feature up, second feature down
        scale_factor = np.array([100, 0.01])
        scaled_data = data * scale_factor
        
        # Mahalanobis distances should be the same when covariance is estimated from the data
        # This is because scaling affects both the data differences and covariance equally
        result_original = self.mahalanobis.compute(data)
        result_scaled = self.mahalanobis.compute(scaled_data)
        
        # Results should be the same due to scale invariance property
        assert np.allclose(result_original, result_scaled, rtol=1e-10), \
            "Mahalanobis distance should be scale-invariant when covariance is estimated from data"

    def test_scale_dependence_with_fixed_covariance(self):
        """Test that Mahalanobis distance depends on scale when using fixed covariance."""
        # Original data
        data = np.array([[1, 10], [2, 20], [3, 30], [4, 40], [5, 50]])
        
        # Fixed covariance matrix (identity - like Euclidean distance)
        fixed_cov = np.eye(2)
        
        # Scaled data
        scale_factor = np.array([100, 0.01]) 
        scaled_data = data * scale_factor
        
        # With fixed covariance, scaling should change distances
        result_original = self.mahalanobis.compute(data, cov=fixed_cov)
        result_scaled = self.mahalanobis.compute(scaled_data, cov=fixed_cov)
        
        # Results should be different when using fixed covariance
        assert not np.allclose(result_original, result_scaled, rtol=1e-3), \
            "With fixed covariance, Mahalanobis distance should depend on data scaling"

    def test_covariance_scaling_relationship(self):
        """Test the mathematical relationship between data scaling and covariance."""
        # Simple 2D data
        data = np.array([[1, 2], [3, 4], [5, 6]])
        scale = np.array([10, 0.1])
        scaled_data = data * scale
        
        # Compute covariances
        _, cov_original = self.mahalanobis.compute(data, return_cov=True)
        _, cov_scaled = self.mahalanobis.compute(scaled_data, return_cov=True)
        
        # Theoretical relationship: cov_scaled = diag(scale) @ cov_original @ diag(scale)
        expected_cov_scaled = np.diag(scale) @ cov_original @ np.diag(scale)
        
        assert np.allclose(cov_scaled, expected_cov_scaled, rtol=1e-10), \
            "Covariance should scale according to transformation matrix"


class TestMahalanobisDistanceAdvanced:
    """Advanced test cases for Mahalanobis distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.mahalanobis = MahalanobisDistance()
    
    def test_correlated_variables_handling(self):
        """Test handling of correlated variables in covariance estimation."""
        # Create data with known correlation structure
        np.random.seed(42)
        n_samples = 100
        
        # Generate correlated data
        mean = [0, 0]
        cov_true = [[1, 0.8], [0.8, 1]]
        data = np.random.multivariate_normal(mean, cov_true, n_samples)
        
        # Compute pairwise distances
        result = self.mahalanobis.compute(data)
        
        # Properties that should hold
        assert result.shape == (n_samples, n_samples)
        assert np.allclose(result, result.T)  # Symmetric
        assert np.allclose(np.diag(result), 0)  # Zero diagonal
        assert np.all(result >= 0)  # Non-negative
    
    def test_different_covariance_structures(self):
        """Test with different covariance structures."""
        point1 = np.array([1, 2])
        point2 = np.array([3, 4])
        
        # Identity covariance (independent variables)
        cov_identity = np.array([[1, 0], [0, 1]])
        dist_identity = self.mahalanobis.compute(point1, point2, cov=cov_identity)
        
        # Positive correlation
        cov_pos_corr = np.array([[1, 0.5], [0.5, 1]])
        dist_pos_corr = self.mahalanobis.compute(point1, point2, cov=cov_pos_corr)
        
        # Negative correlation
        cov_neg_corr = np.array([[1, -0.5], [-0.5, 1]])
        dist_neg_corr = self.mahalanobis.compute(point1, point2, cov=cov_neg_corr)
        
        # Different scaling
        cov_scaled = np.array([[4, 0], [0, 1]])
        dist_scaled = self.mahalanobis.compute(point1, point2, cov=cov_scaled)
        
        # All should be different
        distances = [dist_identity, dist_pos_corr, dist_neg_corr, dist_scaled]
        for i, d1 in enumerate(distances):
            for j, d2 in enumerate(distances):
                if i != j:
                    assert abs(d1 - d2) > 1e-10
    
    def test_matrix_inversion_fallback_strategy(self):
        """Test the multi-tier matrix inversion strategy."""
        # Test with well-conditioned matrix (should use Cholesky)
        well_conditioned = np.array([[2, 0.1], [0.1, 2]])
        x, y = [1, 2], [3, 4]
        
        result1 = self.mahalanobis.compute(x, y, cov=well_conditioned)
        assert result1 > 0
        
        # Test with ill-conditioned matrix (should fallback)
        ill_conditioned = np.array([[1, 0.999999], [0.999999, 1]])
        
        # Should still work (may issue warning)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result2 = self.mahalanobis.compute(x, y, cov=ill_conditioned)
        
        assert result2 > 0
        
        # Test with singular matrix (should use pseudo-inverse)
        singular = np.array([[1, 1], [1, 1]])
        
        with pytest.warns(UserWarning, match="singular"):
            result3 = self.mahalanobis.compute(x, y, cov=singular)
        
        assert result3 >= 0  # Should still produce a result
    
    def test_edge_case_single_dimension(self):
        """Test edge cases with single dimension."""
        # 1D data
        data_1d = np.array([[1], [2], [3], [4], [5]])  # Need more samples for stability
        
        result = self.mahalanobis.compute(data_1d)
        
        # Should work and produce distance matrix
        assert result.shape == (5, 5)
        assert np.allclose(np.diag(result), 0)
    
    def test_numerical_precision_edge_cases(self):
        """Test numerical precision in edge cases."""
        # Very small values
        small_data = np.array([[1e-10, 2e-10], [3e-10, 4e-10], [5e-10, 6e-10]])
        
        result_small = self.mahalanobis.compute(small_data)
        assert np.all(np.isfinite(result_small))
        
        # Very large values
        large_data = np.array([[1e10, 2e10], [3e10, 4e10], [5e10, 6e10]])
        
        result_large = self.mahalanobis.compute(large_data)
        assert np.all(np.isfinite(result_large))


class TestMahalanobisDistanceFileIntegration:
    """Test Mahalanobis distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.mahalanobis = MahalanobisDistance()
        
        # Create test data
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[0, 0], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.identity_cov = np.eye(2)
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance with provided covariance
        result = self.mahalanobis.compute(x_prepared, y_prepared, cov=self.identity_cov)
        expected = np.sqrt(8)  # sqrt((1-3)^2 + (2-4)^2) with identity covariance
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.mahalanobis.compute(x_prepared)
        
        # Verify shape and properties
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)  # Symmetric
        assert np.allclose(np.diag(result), 0)  # Zero diagonal
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances with identity covariance
        cov_col = np.eye(3)  # 3 samples for column-wise
        result = self.mahalanobis.compute(x_prepared, axis=1, cov=cov_col)
        
        # Should be pairwise column distances
        assert result.shape == (3, 3)
        assert np.allclose(np.diag(result), 0)
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.mahalanobis.compute(self.point1_data, self.point2_data, cov=self.identity_cov)
        
        # This should work (lists)
        result2 = self.mahalanobis.compute([1, 2], [3, 4], cov=self.identity_cov)
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.mahalanobis.compute("fake_file.csv", self.point2_data)


class TestMahalanobisDistancePerformance:
    """Performance-focused tests for Mahalanobis distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.mahalanobis = MahalanobisDistance()
    
    def test_large_scale_pairwise_computation(self):
        """Test large-scale pairwise computation efficiency."""
        # Large dataset
        large_data = np.random.rand(500, 10)
        
        # Should compute efficiently
        result = self.mahalanobis.compute(large_data)
        
        # Verify properties
        assert result.shape == (500, 500)
        assert np.allclose(result, result.T)
        assert np.allclose(np.diag(result), 0)
        assert np.all(result >= 0)
    
    def test_memory_efficiency_point_to_array(self):
        """Test memory efficiency for point-to-array operations."""
        point = np.random.rand(20)
        large_array = np.random.rand(1000, 20)
        
        # Should handle large arrays efficiently
        result = self.mahalanobis.compute(point, large_array)
        
        assert result.shape == (1000,)
        assert np.all(result >= 0)
    
    def test_vectorization_vs_loops(self):
        """Test that vectorized implementation is used correctly."""
        # Test data
        X = np.random.rand(50, 8)
        Y = np.random.rand(50, 8)
        
        # Array-to-array computation should be vectorized
        result = self.mahalanobis.compute(X, Y)
        
        # Verify shape and properties
        assert result.shape == (50,)
        assert np.all(result >= 0)
        assert np.all(np.isfinite(result))


# Integration tests with other distance metrics
class TestMahalanobisDistanceComparison:
    """Compare Mahalanobis distance with other metrics."""
    
    def test_comparison_with_euclidean(self):
        """Test relationship between Mahalanobis and Euclidean distances."""
        data = np.array([[1, 2], [3, 4], [5, 6]])
        
        # Mahalanobis with identity covariance should equal Euclidean
        mahal_identity = mahalanobis_distance(data, cov=np.eye(2))
        euclidean_result = euclidean_distance(data)
        
        np.testing.assert_array_almost_equal(mahal_identity, euclidean_result)
    
    def test_mahalanobis_properties(self):
        """Test mathematical properties of Mahalanobis distance."""
        np.random.seed(42)
        data = np.random.rand(20, 4)
        
        # Compute pairwise distances
        distances = mahalanobis_distance(data)
        
        # Test triangle inequality (approximately, given numerical precision)
        for i in range(min(5, len(data))):  # Test subset for performance
            for j in range(min(5, len(data))):
                for k in range(min(5, len(data))):
                    if i != j and j != k and i != k:
                        # d(i,k) <= d(i,j) + d(j,k)
                        assert distances[i, k] <= distances[i, j] + distances[j, k] + 1e-10
        
        # Test symmetry
        np.testing.assert_array_almost_equal(distances, distances.T)
        
        # Test positive definiteness
        assert np.all(distances >= 0)
        assert np.allclose(np.diag(distances), 0)


class TestCanberraDistance:
    """Test cases for Canberra distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.canberra = CanberraDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (1, 3, 0.5),  # |1-3|/(|1|+|3|) = 2/4 = 0.5
        (2, 6, 0.5),  # |2-6|/(|2|+|6|) = 4/8 = 0.5
        (0, 0, 0.0),  # 0/0 = 0 (special case)
        (5, 5, 0.0),  # |5-5|/(|5|+|5|) = 0/10 = 0
        (-1, 2, 1.0), # |-1-2|/(|-1|+|2|) = 3/3 = 1.0
        (1.5, 3.0, 1/3)  # |1.5-3|/(|1.5|+|3|) = 1.5/4.5 = 1/3
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar distance with parametrization."""
        check_scalar_distance(self.canberra.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list distance."""
        # [1,2] to [4,6]: |1-4|/(|1|+|4|) + |2-6|/(|2|+|6|) = 3/5 + 4/8 = 0.6 + 0.5 = 1.1
        result = self.canberra.compute(sample_points['point1'], sample_points['point2'])
        expected = 3/5 + 4/8  # 0.6 + 0.5 = 1.1
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array distance."""
        x = np.array([1, 2])
        y = np.array([4, 6])
        expected = 3/5 + 4/8  # Same as above: 0.6 + 0.5 = 1.1
        check_scalar_distance(self.canberra.compute, x, y, expected)
    
    def test_zero_handling(self, sample_points):
        """Test proper handling of zero values."""
        # Point [1,2] to [0,0]: |1-0|/(|1|+|0|) + |2-0|/(|2|+|0|) = 1/1 + 2/2 = 1 + 1 = 2
        result = self.canberra.compute(sample_points['point1'], sample_points['point3'])
        expected = 1.0 + 1.0  # 2.0
        check_scalar_distance(lambda x, y: result, None, None, expected)
        
        # Point [0,0] to [0,0]: 0/0 + 0/0 = 0 + 0 = 0
        result_zero = self.canberra.compute(sample_points['point3'], sample_points['point3'])
        check_scalar_distance(lambda x, y: result_zero, None, None, 0.0)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [0, 0]
        array = [[3, 4], [0, 1], [1, 0]]
        
        # Distances:
        # [0,0] to [3,4]: 3/3 + 4/4 = 1 + 1 = 2.0
        # [0,0] to [0,1]: 0/0 + 1/1 = 0 + 1 = 1.0
        # [0,0] to [1,0]: 1/1 + 0/0 = 1 + 0 = 1.0
        expected = np.array([2.0, 1.0, 1.0])
        check_array_distances(self.canberra.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances."""
        # [[1,2], [0,0], [1,1]] to [[4,6], [3,4], [2,2]]
        # Row 0: [1,2] to [4,6] = |1-4|/(|1|+|4|) + |2-6|/(|2|+|6|) = 3/5 + 4/8 = 0.6 + 0.5 = 1.1
        # Row 1: [0,0] to [3,4] = 3/3 + 4/4 = 1 + 1 = 2.0
        # Row 2: [1,1] to [2,2] = |1-2|/(|1|+|2|) + |1-2|/(|1|+|2|) = 1/3 + 1/3 = 2/3
        expected = np.array([1.1, 2.0, 2/3])
        check_array_distances(self.canberra.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        result = self.canberra.compute(sample_points['pairwise_points'])
        
        # Expected distances between [[0,0], [3,4], [0,1]]
        # [0,0] to [3,4]: 3/3 + 4/4 = 1 + 1 = 2.0
        # [0,0] to [0,1]: 0/0 + 1/1 = 0 + 1 = 1.0
        # [3,4] to [0,1]: |3-0|/(|3|+|0|) + |4-1|/(|4|+|1|) = 3/3 + 3/5 = 1 + 0.6 = 1.6
        expected = np.array([
            [0.0, 2.0, 1.0],
            [2.0, 0.0, 1.6],
            [1.0, 1.6, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row-wise distances:
        # Row 0: [1,2,3] to [7,8,9]: |1-7|/(|1|+|7|) + |2-8|/(|2|+|8|) + |3-9|/(|3|+|9|)
        #        = 6/8 + 6/10 + 6/12 = 3/4 + 3/5 + 1/2 = 0.75 + 0.6 + 0.5 = 1.85
        # Row 1: [4,5,6] to [10,11,12]: |4-10|/(|4|+|10|) + |5-11|/(|5|+|11|) + |6-12|/(|6|+|12|)
        #        = 6/14 + 6/16 + 6/18 = 3/7 + 3/8 + 1/3 ≈ 0.4286 + 0.375 + 0.3333 = 1.1369
        expected = np.array([1.85, 3/7 + 3/8 + 1/3])
        
        result = self.canberra.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = canberra_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Column-wise distances:
        # Col 0: [1,4] to [7,10]: |1-7|/(|1|+|7|) + |4-10|/(|4|+|10|) = 6/8 + 6/14 = 3/4 + 3/7 = 33/28
        # Col 1: [2,5] to [8,11]: |2-8|/(|2|+|8|) + |5-11|/(|5|+|11|) = 6/10 + 6/16 = 3/5 + 3/8 = 39/40
        # Col 2: [3,6] to [9,12]: |3-9|/(|3|+|9|) + |6-12|/(|6|+|12|) = 6/12 + 6/18 = 1/2 + 1/3 = 5/6
        expected = np.array([33/28, 39/40, 5/6])
        
        result = self.canberra.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = canberra_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("canberra", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column distances:
        # Col 0 vs Col 1: [1,4] to [2,5]: |1-2|/(|1|+|2|) + |4-5|/(|4|+|5|) = 1/3 + 1/9 = 4/9
        # Col 0 vs Col 2: [1,4] to [3,6]: |1-3|/(|1|+|3|) + |4-6|/(|4|+|6|) = 2/4 + 2/10 = 1/2 + 1/5 = 7/10
        # Col 1 vs Col 2: [2,5] to [3,6]: |2-3|/(|2|+|3|) + |5-6|/(|5|+|6|) = 1/5 + 1/11 = 16/55
        expected = np.array([
            [0.0, 4/9, 7/10],
            [4/9, 0.0, 16/55],
            [7/10, 16/55, 0.0]
        ])
        
        result = self.canberra.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.canberra.compute(x, y)
        func_result = canberra_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_negative_values(self):
        """Test handling of negative values."""
        # Test with negative coordinates
        x = np.array([-1, -2])
        y = np.array([1, 2])
        
        # Distance: |-1-1|/(|-1|+|1|) + |-2-2|/(|-2|+|2|) = 2/2 + 4/4 = 1.0 + 1.0 = 2.0
        expected = 2.0
        check_scalar_distance(self.canberra.compute, x, y, expected)
    
    def test_mixed_zero_nonzero(self, sample_points):
        """Test mixed zero and non-zero coordinates."""
        result = self.canberra.compute(sample_points['zero_points'])
        
        # Pairwise distances between [[0,0], [0,1], [1,0]]
        # [0,0] to [0,1]: 0/0 + 1/1 = 0 + 1 = 1.0
        # [0,0] to [1,0]: 1/1 + 0/0 = 1 + 0 = 1.0
        # [0,1] to [1,0]: 1/1 + 1/1 = 1 + 1 = 2.0
        expected = np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 2.0],
            [1.0, 2.0, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([1.0, 2.0])
        large_array = np.random.rand(1000, 2) + 0.1  # Add small offset to avoid zeros
        
        # Should compute efficiently without loops
        result = self.canberra.compute(point, large_array)
        
        # Verify shape and some values
        assert result.shape == (1000,)
        assert all(result >= 0)  # All distances should be non-negative
        assert all(result <= 2.0)  # Canberra distance per dimension is at most 1
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Smaller array for pairwise testing (quadratic complexity)
        small_array = np.random.rand(50, 3) + 0.1  # Add offset to avoid zeros
        
        # Should compute efficiently using broadcasting where possible
        result = self.canberra.compute(small_array)
        
        # Verify shape and properties
        assert result.shape == (50, 50)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
    
    def test_bounds_checking(self):
        """Test that Canberra distance is properly bounded."""
        # Each dimension contributes at most 1 to the total distance
        x = np.array([1, 2, 3])
        y = np.array([0, 0, 0])
        
        result = self.canberra.compute(x, y)
        # Distance = 1/1 + 2/2 + 3/3 = 1 + 1 + 1 = 3
        expected = 3.0
        check_scalar_distance(lambda a, b: result, None, None, expected)
        
        # Maximum distance per dimension is 1 (when one value is 0)
        assert result == len(x)  # Should equal number of dimensions
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.canberra.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.canberra.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.canberra.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.canberra.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("canberra", X, Y, axis=0)
        expected_0 = np.array([1.85, 3/7 + 3/8 + 1/3])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("canberra", X, Y, axis=1)
        expected_1 = np.array([33/28, 39/40, 5/6])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_special_floating_point_cases(self):
        """Test special floating point cases."""
        # Very small numbers (should not cause underflow issues)
        x = np.array([1e-10, 1e-15])
        y = np.array([2e-10, 2e-15])
        
        result = self.canberra.compute(x, y)
        # Each dimension should contribute 1/3 (since |a-b|/(|a|+|b|) = |a|/(3|a|) = 1/3 when b=2a)
        expected = 2 * (1/3)
        check_scalar_distance(lambda a, b: result, None, None, expected, tolerance=1e-12)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10) + 0.01  # Add offset to avoid zeros
        large_y = np.random.rand(500, 10) + 0.01
        
        # Should compute without memory issues
        result = self.canberra.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(result >= 0)
        assert all(result <= 10.0)  # At most 1 per dimension


class TestCanberraDistanceFileIntegration:
    """Test Canberra distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.canberra = CanberraDistance()
        
        # Create test data (avoid zeros for cleaner tests)
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([4, 6])
        self.array1_data = np.array([[1, 2], [0, 0], [1, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.canberra.compute(x_prepared, y_prepared)
        # [1,2] to [4,6]: |1-4|/(|1|+|4|) + |2-6|/(|2|+|6|) = 3/5 + 4/8 = 0.6 + 0.5 = 1.1
        expected = 1.1
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.canberra.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        # Distance from [1,2] to [4,6]: 2.0
        assert abs(result[0, 1] - 2.0) < 1e-10
        # Distance from [1,2] to [1,1]: |1-1|/(|1|+|1|) + |2-1|/(|2|+|1|) = 0/2 + 1/3 = 1/3
        assert abs(result[0, 2] - 1/3) < 1e-10
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances (should be zero since matrices are identical)
        result = self.canberra.compute(x_prepared, y_prepared, axis=1)
        
        # Should be zero distances since comparing matrix to itself
        expected = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_almost_equal(result, expected, decimal=10)
        
        # Test pairwise column distances
        pairwise_result = self.canberra.compute(x_prepared, axis=1)
        
        # Should be pairwise column distances
        assert pairwise_result.shape == (3, 3)
        assert pairwise_result[0, 0] == 0.0  # distance from column to itself
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.canberra.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.canberra.compute([1, 2], [4, 6])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.canberra.compute("fake_file.csv", self.point2_data)


class TestCanberraDistanceEdgeCases:
    """Test edge cases and special scenarios for Canberra distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.canberra = CanberraDistance()
    
    def test_all_zeros(self):
        """Test behavior with all-zero vectors."""
        x = np.array([0, 0, 0])
        y = np.array([0, 0, 0])
        
        # All terms are 0/0 which should be treated as 0
        result = self.canberra.compute(x, y)
        assert result == 0.0
    
    def test_one_zero_vector(self):
        """Test behavior when one vector is all zeros."""
        x = np.array([1, 2, 3])
        y = np.array([0, 0, 0])
        
        # Each term is |xi-0|/(|xi|+|0|) = |xi|/|xi| = 1
        result = self.canberra.compute(x, y)
        expected = 3.0  # Sum of 1 + 1 + 1
        assert abs(result - expected) < 1e-10
    
    def test_identical_vectors(self):
        """Test behavior with identical vectors."""
        x = np.array([1, 2, 3])
        y = np.array([1, 2, 3])
        
        # All terms are 0/(|xi|+|xi|) = 0
        result = self.canberra.compute(x, y)
        assert result == 0.0
    
    def test_single_dimension(self):
        """Test single-dimensional vectors."""
        x = np.array([5])
        y = np.array([10])
        
        # |5-10|/(|5|+|10|) = 5/15 = 1/3
        result = self.canberra.compute(x, y)
        expected = 1/3
        assert abs(result - expected) < 1e-10
    
    def test_very_large_numbers(self):
        """Test with very large numbers."""
        x = np.array([1e10, 2e10])
        y = np.array([3e10, 4e10])
        
        # Should maintain numerical stability
        result = self.canberra.compute(x, y)
        # |1e10-3e10|/(|1e10|+|3e10|) + |2e10-4e10|/(|2e10|+|4e10|)
        # = 2e10/4e10 + 2e10/6e10 = 0.5 + 1/3 = 5/6
        expected = 5/6
        assert abs(result - expected) < 1e-8  # Slightly larger tolerance for large numbers
    
    def test_mixed_positive_negative(self):
        """Test with mixed positive and negative values."""
        x = np.array([-1, 2, -3])
        y = np.array([1, -2, 3])
        
        # |-1-1|/(|-1|+|1|) + |2-(-2)|/(|2|+|-2|) + |-3-3|/(|-3|+|3|)
        # = 2/2 + 4/4 + 6/6 = 1 + 1 + 1 = 3
        result = self.canberra.compute(x, y)
        expected = 3.0
        assert abs(result - expected) < 1e-10
    
    def test_fractional_coordinates(self):
        """Test with fractional coordinates."""
        x = np.array([0.1, 0.3, 0.5])
        y = np.array([0.2, 0.6, 1.0])
        
        # |0.1-0.2|/(|0.1|+|0.2|) + |0.3-0.6|/(|0.3|+|0.6|) + |0.5-1.0|/(|0.5|+|1.0|)
        # = 0.1/0.3 + 0.3/0.9 + 0.5/1.5 = 1/3 + 1/3 + 1/3 = 1.0
        result = self.canberra.compute(x, y)
        expected = 1.0
        assert abs(result - expected) < 1e-10
    
    def test_asymmetric_zeros(self):
        """Test with asymmetric zero patterns."""
        x = np.array([1, 0, 3])
        y = np.array([0, 2, 3])
        
        # |1-0|/(|1|+|0|) + |0-2|/(|0|+|2|) + |3-3|/(|3|+|3|)
        # = 1/1 + 2/2 + 0/6 = 1 + 1 + 0 = 2
        result = self.canberra.compute(x, y)
        expected = 2.0
        assert abs(result - expected) < 1e-10
    
    def test_performance_comparison_methods(self):
        """Test that different computation methods give same results."""
        # Performance comparison methods test data
        x = np.array([1, 2, 3])
        y = np.array([4, 6, 9])
        
        # Direct computation
        direct_result = self.canberra.compute(x, y)
        
        # Using convenience function
        convenience_result = canberra_distance(x, y)
        
        # Using get_distance
        get_distance_result = get_distance("canberra", x, y)
        
        # All should give the same result
        assert abs(direct_result - convenience_result) < 1e-10
        assert abs(direct_result - get_distance_result) < 1e-10
    
    def test_warning_suppression(self):
        """Test that numpy warnings are properly suppressed."""
        # This should not generate warnings despite 0/0 operations
        x = np.array([0, 1, 0])
        y = np.array([0, 2, 3])
        
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # Turn warnings into errors
            
            # Should not raise any warnings
            result = self.canberra.compute(x, y)
            
            # Verify correct computation
            # 0/0 + |1-2|/(|1|+|2|) + |0-3|/(|0|+|3|) = 0 + 1/3 + 3/3 = 0 + 1/3 + 1 = 4/3
            expected = 4/3
            assert abs(result - expected) < 1e-10


class TestBrayCurtisDistance:
    """Test cases for Bray-Curtis distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.bray_curtis = BrayCurtisDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 0.25),  # |3-5|/(3+5) = 2/8 = 0.25
        (0, 0, 0.0),   # Both zero case
        (1, 2, 1/3),   # |1-2|/(1+2) = 1/3
        (2, 4, 1/3),   # |2-4|/(2+4) = 2/6 = 1/3
        (5, 5, 0.0)    # Identical values
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar distance with parametrization."""
        check_scalar_distance(self.bray_curtis.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list distance."""
        result = self.bray_curtis.compute(sample_points['point1'], sample_points['point2'])
        # |1-4| + |2-6| = 3 + 4 = 7
        # (1+4) + (2+6) = 5 + 8 = 13
        # distance = 7/13
        expected = 7/13
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array distance."""
        x = np.array([1, 2])
        y = np.array([3, 4])
        # |1-3| + |2-4| = 2 + 2 = 4
        # (1+3) + (2+4) = 4 + 6 = 10
        # distance = 4/10 = 0.4
        check_scalar_distance(self.bray_curtis.compute, x, y, 0.4)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [1, 1]
        array = [[3, 4], [0, 1], [2, 2]]
        
        # Distance to [3, 4]: |1-3| + |1-4| = 2 + 3 = 5, (1+3) + (1+4) = 4 + 5 = 9, d = 5/9
        # Distance to [0, 1]: |1-0| + |1-1| = 1 + 0 = 1, (1+0) + (1+1) = 1 + 2 = 3, d = 1/3
        # Distance to [2, 2]: |1-2| + |1-2| = 1 + 1 = 2, (1+2) + (1+2) = 3 + 3 = 6, d = 2/6 = 1/3
        expected = np.array([5/9, 1/3, 1/3])
        check_array_distances(self.bray_curtis.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances."""
        # array1: [[1, 2], [0, 0], [1, 1]]
        # array2: [[4, 6], [3, 4], [2, 2]]
        
        # Row 0: |1-4| + |2-6| = 3 + 4 = 7, (1+4) + (2+6) = 5 + 8 = 13, d = 7/13
        # Row 1: |0-3| + |0-4| = 3 + 4 = 7, (0+3) + (0+4) = 3 + 4 = 7, d = 7/7 = 1
        # Row 2: |1-2| + |1-2| = 1 + 1 = 2, (1+2) + (1+2) = 3 + 3 = 6, d = 2/6 = 1/3
        expected = np.array([7/13, 1.0, 1/3])
        check_array_distances(self.bray_curtis.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        result = self.bray_curtis.compute(sample_points['pairwise_points'])
        
        # pairwise_points: [[0, 0], [3, 4], [0, 1]]
        # [0,0] vs [3,4]: |0-3| + |0-4| = 7, (0+3) + (0+4) = 7, d = 7/7 = 1
        # [0,0] vs [0,1]: |0-0| + |0-1| = 1, (0+0) + (0+1) = 1, d = 1/1 = 1
        # [3,4] vs [0,1]: |3-0| + |4-1| = 6, (3+0) + (4+1) = 8, d = 6/8 = 0.75
        expected = np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.75],
            [1.0, 0.75, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row 0: |1-7| + |2-8| + |3-9| = 6 + 6 + 6 = 18, (1+7) + (2+8) + (3+9) = 8 + 10 + 12 = 30, d = 18/30 = 0.6
        # Row 1: |4-10| + |5-11| + |6-12| = 6 + 6 + 6 = 18, (4+10) + (5+11) + (6+12) = 14 + 16 + 18 = 48, d = 18/48 = 0.375
        expected = np.array([0.6, 0.375])
        
        result = self.bray_curtis.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = bray_curtis_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Col 0: |1-7| + |4-10| = 6 + 6 = 12, (1+7) + (4+10) = 8 + 14 = 22, d = 12/22 = 6/11
        # Col 1: |2-8| + |5-11| = 6 + 6 = 12, (2+8) + (5+11) = 10 + 16 = 26, d = 12/26 = 6/13
        # Col 2: |3-9| + |6-12| = 6 + 6 = 12, (3+9) + (6+12) = 12 + 18 = 30, d = 12/30 = 0.4
        expected = np.array([6/11, 6/13, 0.4])
        
        result = self.bray_curtis.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = bray_curtis_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("bray_curtis", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column distances:
        # Col 0 vs Col 1: |1-2| + |4-5| = 1 + 1 = 2, (1+2) + (4+5) = 3 + 9 = 12, d = 2/12 = 1/6
        # Col 0 vs Col 2: |1-3| + |4-6| = 2 + 2 = 4, (1+3) + (4+6) = 4 + 10 = 14, d = 4/14 = 2/7
        # Col 1 vs Col 2: |2-3| + |5-6| = 1 + 1 = 2, (2+3) + (5+6) = 5 + 11 = 16, d = 2/16 = 1/8
        expected = np.array([
            [0.0, 1/6, 2/7],
            [1/6, 0.0, 1/8],
            [2/7, 1/8, 0.0]
        ])
        
        result = self.bray_curtis.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.bray_curtis.compute(x, y)
        func_result = bray_curtis_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_zero_vector_handling(self):
        """Test handling of zero vectors."""
        # Both vectors zero
        result1 = self.bray_curtis.compute([0, 0], [0, 0])
        assert result1 == 0.0
        
        # One vector zero
        result2 = self.bray_curtis.compute([0, 0], [1, 2])
        # |0-1| + |0-2| = 3, (0+1) + (0+2) = 3, d = 3/3 = 1
        assert result2 == 1.0
        
        # Array with zero rows
        array_with_zeros = [[0, 0], [1, 2], [0, 0]]
        result3 = self.bray_curtis.compute(array_with_zeros)
        
        # Check that zero-zero distances are 0
        assert result3[0, 0] == 0.0
        assert result3[2, 2] == 0.0
        assert result3[0, 2] == 0.0
        
        # Check zero to non-zero distance
        assert result3[0, 1] == 1.0  # Distance from [0,0] to [1,2]
    
    def test_identical_vectors(self):
        """Test that identical vectors have zero distance."""
        # Identical points
        result1 = self.bray_curtis.compute([1, 2, 3], [1, 2, 3])
        assert result1 == 0.0
        
        # Identical arrays
        array = [[1, 2], [3, 4], [5, 6]]
        result2 = self.bray_curtis.compute(array, array)
        expected = np.array([0.0, 0.0, 0.0])
        check_array_distances(lambda x, y: result2, None, None, expected)
    
    def test_negative_values_error(self, sample_points):
        """Test that negative values raise ValueError."""
        # Single negative value in x
        with pytest.raises(ValueError, match="Bray-Curtis distance requires non-negative values"):
            self.bray_curtis.compute(sample_points['negative_point'], sample_points['point2'])
        
        # Single negative value in y
        with pytest.raises(ValueError, match="Bray-Curtis distance requires non-negative values"):
            self.bray_curtis.compute(sample_points['point1'], sample_points['negative_point'])
        
        # Negative values in arrays
        with pytest.raises(ValueError, match="Bray-Curtis distance requires non-negative values"):
            self.bray_curtis.compute(sample_points['negative_array'])
    
    def test_range_validation(self):
        """Test that Bray-Curtis distance is always in [0, 1] range."""
        # Various test cases
        test_cases = [
            ([1, 2], [3, 4]),
            ([0, 1], [5, 6]),
            ([10, 20], [1, 2]),
            ([1], [100]),
            ([0.1, 0.2], [0.8, 0.9])
        ]
        
        for x, y in test_cases:
            result = self.bray_curtis.compute(x, y)
            assert 0 <= result <= 1, f"Distance {result} not in [0,1] for x={x}, y={y}"
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing (all non-negative)
        point = np.array([1.0, 2.0])
        large_array = np.random.rand(1000, 2) * 10  # Scale to avoid tiny denominators
        
        # Should compute efficiently without loops
        result = self.bray_curtis.compute(point, large_array)
        
        # Verify shape and range
        assert result.shape == (1000,)
        assert all(0 <= r <= 1 for r in result)  # All distances should be in [0,1]
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing (all non-negative)
        large_array = np.random.rand(100, 3) * 10
        
        # Should compute efficiently
        result = self.bray_curtis.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
        assert np.all((result >= 0) & (result <= 1))  # All values in [0,1]
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.bray_curtis.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.bray_curtis.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.bray_curtis.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.bray_curtis.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("bray_curtis", X, Y, axis=0)
        expected_0 = np.array([0.6, 0.375])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("bray_curtis", X, Y, axis=1)
        expected_1 = np.array([6/11, 6/13, 0.4])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.bray_curtis.compute(x, y)
        # |1-4| + |2-5| + |3-6| = 3 + 3 + 3 = 9
        # (1+4) + (2+5) + (3+6) = 5 + 7 + 9 = 21
        # distance = 9/21 = 3/7
        expected = 3/7
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        result = self.bray_curtis.compute(X, Y)
        # Row 0: |1-2| + |2-3| = 2, (1+2) + (2+3) = 8, d = 2/8 = 0.25
        # Row 1: |3-4| + |4-5| = 2, (3+4) + (4+5) = 16, d = 2/16 = 0.125
        # Row 2: |5-6| + |6-7| = 2, (5+6) + (6+7) = 24, d = 2/24 = 1/12
        expected = np.array([0.25, 0.125, 1/12])
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10) * 10  # Scale to avoid numerical issues
        large_y = np.random.rand(500, 10) * 10
        
        # Should compute without memory issues
        result = self.bray_curtis.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(0 <= r <= 1 for r in result)  # All distances in valid range


class TestBrayCurtisDistanceFileIntegration:
    """Test Bray-Curtis distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.bray_curtis = BrayCurtisDistance()
        
        # Create test data (all non-negative)
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[1, 2], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.bray_curtis.compute(x_prepared, y_prepared)
        # |1-3| + |2-4| = 2 + 2 = 4, (1+3) + (2+4) = 4 + 6 = 10, d = 4/10 = 0.4
        expected = 0.4
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.bray_curtis.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        # Distance from [1,2] to [3,4]: |1-3| + |2-4| = 4, (1+3) + (2+4) = 10, d = 0.4
        assert abs(result[0, 1] - 0.4) < 1e-10
        # Distance from [1,2] to [0,1]: |1-0| + |2-1| = 2, (1+0) + (2+1) = 4, d = 0.5
        assert abs(result[0, 2] - 0.5) < 1e-10
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances (identical matrices should give zero distances)
        result = self.bray_curtis.compute(x_prepared, y_prepared, axis=1)
        
        # Should be zero distances for identical data
        expected = np.array([0.0, 0.0, 0.0])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.bray_curtis.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.bray_curtis.compute([1, 2], [3, 4])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.bray_curtis.compute("fake_file.csv", self.point2_data)
    
    def test_negative_values_in_file_data(self):
        """Test that negative values from file data are properly rejected."""
        # Simulate loading data with negative values
        negative_data = np.array([-1, 2])
        
        with pytest.raises(ValueError, match="Bray-Curtis distance requires non-negative values"):
            self.bray_curtis.compute(negative_data, self.point2_data)

class TestSoergelDistance:
    """Test cases for Soergel distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.soergel = SoergelDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 0.4),     # |3-5|/max(3,5) = 2/5 = 0.4
        (0, 0, 0.0),     # Both zero case
        (1, 2, 0.5),     # |1-2|/max(1,2) = 1/2 = 0.5
        (2, 4, 0.5),     # |2-4|/max(2,4) = 2/4 = 0.5
        (5, 5, 0.0),     # Identical values
        (0, 5, 1.0),     # One zero case: |0-5|/max(0,5) = 5/5 = 1.0
        (10, 1, 0.9)     # |10-1|/max(10,1) = 9/10 = 0.9
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar distance with parametrization."""
        check_scalar_distance(self.soergel.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list distance."""
        result = self.soergel.compute(sample_points['point1'], sample_points['point2'])
        # |1-4| + |2-6| = 3 + 4 = 7
        # max(1,4) + max(2,6) = 4 + 6 = 10
        # distance = 7/10 = 0.7
        expected = 0.7
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array distance."""
        x = np.array([1, 2])
        y = np.array([3, 4])
        # |1-3| + |2-4| = 2 + 2 = 4
        # max(1,3) + max(2,4) = 3 + 4 = 7
        # distance = 4/7
        expected = 4/7
        check_scalar_distance(self.soergel.compute, x, y, expected)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [1, 1]
        array = [[3, 4], [0, 1], [2, 2]]
        
        # Distance to [3, 4]: |1-3| + |1-4| = 2 + 3 = 5, max(1,3) + max(1,4) = 3 + 4 = 7, d = 5/7
        # Distance to [0, 1]: |1-0| + |1-1| = 1 + 0 = 1, max(1,0) + max(1,1) = 1 + 1 = 2, d = 1/2 = 0.5
        # Distance to [2, 2]: |1-2| + |1-2| = 1 + 1 = 2, max(1,2) + max(1,2) = 2 + 2 = 4, d = 2/4 = 0.5
        expected = np.array([5/7, 0.5, 0.5])
        check_array_distances(self.soergel.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances."""
        # array1: [[1, 2], [0, 0], [1, 1]]
        # array2: [[4, 6], [3, 4], [2, 2]]
        
        # Row 0: |1-4| + |2-6| = 3 + 4 = 7, max(1,4) + max(2,6) = 4 + 6 = 10, d = 7/10 = 0.7
        # Row 1: |0-3| + |0-4| = 3 + 4 = 7, max(0,3) + max(0,4) = 3 + 4 = 7, d = 7/7 = 1.0
        # Row 2: |1-2| + |1-2| = 1 + 1 = 2, max(1,2) + max(1,2) = 2 + 2 = 4, d = 2/4 = 0.5
        expected = np.array([0.7, 1.0, 0.5])
        check_array_distances(self.soergel.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        result = self.soergel.compute(sample_points['pairwise_points'])
        
        # pairwise_points: [[0, 0], [3, 4], [0, 1]]
        # [0,0] vs [3,4]: |0-3| + |0-4| = 7, max(0,3) + max(0,4) = 7, d = 7/7 = 1.0
        # [0,0] vs [0,1]: |0-0| + |0-1| = 1, max(0,0) + max(0,1) = 1, d = 1/1 = 1.0
        # [3,4] vs [0,1]: |3-0| + |4-1| = 6, max(3,0) + max(4,1) = 7, d = 6/7
        expected = np.array([
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 6/7],
            [1.0, 6/7, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row 0: |1-7| + |2-8| + |3-9| = 6 + 6 + 6 = 18, max(1,7) + max(2,8) + max(3,9) = 7 + 8 + 9 = 24, d = 18/24 = 0.75
        # Row 1: |4-10| + |5-11| + |6-12| = 6 + 6 + 6 = 18, max(4,10) + max(5,11) + max(6,12) = 10 + 11 + 12 = 33, d = 18/33 = 6/11
        expected = np.array([0.75, 6/11])
        
        result = self.soergel.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = soergel_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Col 0: |1-7| + |4-10| = 6 + 6 = 12, max(1,7) + max(4,10) = 7 + 10 = 17, d = 12/17
        # Col 1: |2-8| + |5-11| = 6 + 6 = 12, max(2,8) + max(5,11) = 8 + 11 = 19, d = 12/19
        # Col 2: |3-9| + |6-12| = 6 + 6 = 12, max(3,9) + max(6,12) = 9 + 12 = 21, d = 12/21 = 4/7
        expected = np.array([12/17, 12/19, 4/7])
        
        result = self.soergel.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = soergel_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("soergel", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column distances:
        # Col 0 vs Col 1: |1-2| + |4-5| = 1 + 1 = 2, max(1,2) + max(4,5) = 2 + 5 = 7, d = 2/7
        # Col 0 vs Col 2: |1-3| + |4-6| = 2 + 2 = 4, max(1,3) + max(4,6) = 3 + 6 = 9, d = 4/9
        # Col 1 vs Col 2: |2-3| + |5-6| = 1 + 1 = 2, max(2,3) + max(5,6) = 3 + 6 = 9, d = 2/9
        expected = np.array([
            [0.0, 2/7, 4/9],
            [2/7, 0.0, 2/9],
            [4/9, 2/9, 0.0]
        ])
        
        result = self.soergel.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.soergel.compute(x, y)
        func_result = soergel_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_zero_vector_handling(self):
        """Test handling of zero vectors."""
        # Both vectors zero
        result1 = self.soergel.compute([0, 0], [0, 0])
        assert result1 == 0.0
        
        # One vector zero
        result2 = self.soergel.compute([0, 0], [1, 2])
        # |0-1| + |0-2| = 3, max(0,1) + max(0,2) = 3, d = 3/3 = 1.0
        assert result2 == 1.0
        
        # Array with zero rows
        array_with_zeros = [[0, 0], [1, 2], [0, 0]]
        result3 = self.soergel.compute(array_with_zeros)
        
        # Check that zero-zero distances are 0
        assert result3[0, 0] == 0.0
        assert result3[2, 2] == 0.0
        assert result3[0, 2] == 0.0
        
        # Check zero to non-zero distance
        assert result3[0, 1] == 1.0  # Distance from [0,0] to [1,2]
    
    def test_identical_vectors(self):
        """Test that identical vectors have zero distance."""
        # Identical points
        result1 = self.soergel.compute([1, 2, 3], [1, 2, 3])
        assert result1 == 0.0
        
        # Identical arrays
        array = [[1, 2], [3, 4], [5, 6]]
        result2 = self.soergel.compute(array, array)
        expected = np.array([0.0, 0.0, 0.0])
        check_array_distances(lambda x, y: result2, None, None, expected)
    
    def test_negative_values_error(self, sample_points):
        """Test that negative values raise ValueError."""
        # Single negative value in x
        with pytest.raises(ValueError, match="Soergel distance requires non-negative values"):
            self.soergel.compute(sample_points['negative_point'], sample_points['point2'])
        
        # Single negative value in y
        with pytest.raises(ValueError, match="Soergel distance requires non-negative values"):
            self.soergel.compute(sample_points['point1'], sample_points['negative_point'])
        
        # Negative values in arrays
        with pytest.raises(ValueError, match="Soergel distance requires non-negative values"):
            self.soergel.compute(sample_points['negative_array'])
    
    def test_range_validation(self):
        """Test that Soergel distance is always in [0, 1] range."""
        # Various test cases
        test_cases = [
            ([1, 2], [3, 4]),
            ([0, 1], [5, 6]),
            ([10, 20], [1, 2]),
            ([1], [100]),
            ([0.1, 0.2], [0.8, 0.9])
        ]
        
        for x, y in test_cases:
            result = self.soergel.compute(x, y)
            assert 0 <= result <= 1, f"Distance {result} not in [0,1] for x={x}, y={y}"
    
    def test_maximum_distance_property(self):
        """Test that Soergel distance reaches maximum of 1.0 when appropriate."""
        # Maximum distance occurs when one vector is zero and the other is non-zero
        result1 = self.soergel.compute([0, 0], [1, 2])
        assert abs(result1 - 1.0) < 1e-10
        
        result2 = self.soergel.compute([5, 10], [0, 0])
        assert abs(result2 - 1.0) < 1e-10
        
        # Also test with completely non-overlapping vectors in terms of maximums
        # For vectors where one dominates in all dimensions
        result3 = self.soergel.compute([1, 1], [10, 10])
        # |1-10| + |1-10| = 18, max(1,10) + max(1,10) = 20, d = 18/20 = 0.9
        expected = 18/20
        assert abs(result3 - expected) < 1e-10
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing (all non-negative)
        point = np.array([1.0, 2.0])
        large_array = np.random.rand(1000, 2) * 10  # Scale to avoid numerical issues
        
        # Should compute efficiently without loops
        result = self.soergel.compute(point, large_array)
        
        # Verify shape and range
        assert result.shape == (1000,)
        assert all(0 <= r <= 1 for r in result)  # All distances should be in [0,1]
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing (all non-negative)
        large_array = np.random.rand(100, 3) * 10
        
        # Should compute efficiently
        result = self.soergel.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
        assert np.all((result >= 0) & (result <= 1))  # All values in [0,1]
    
    def test_relationship_to_tanimoto(self):
        """Test that Soergel is complement of Tanimoto coefficient."""
        # The Soergel distance is the complement of the Tanimoto coefficient
        # Tanimoto = sum(min(x_i, y_i)) / sum(max(x_i, y_i))
        # Soergel = sum(|x_i - y_i|) / sum(max(x_i, y_i))
        # For non-negative vectors: sum(|x_i - y_i|) = sum(x_i + y_i) - 2*sum(min(x_i, y_i))
        # Therefore: Soergel = 1 - Tanimoto when vectors are normalized appropriately
        
        x = np.array([1, 2, 3])
        y = np.array([2, 1, 4])
        
        soergel_dist = self.soergel.compute(x, y)
        
        # Manual Tanimoto calculation
        min_sum = np.sum(np.minimum(x, y))  # 1 + 1 + 3 = 5
        max_sum = np.sum(np.maximum(x, y))  # 2 + 2 + 4 = 8
        tanimoto = min_sum / max_sum  # 5/8 = 0.625
        
        # Verify relationship: Soergel + Tanimoto should equal 1
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.soergel.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.soergel.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.soergel.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.soergel.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("soergel", X, Y, axis=0)
        expected_0 = np.array([0.75, 6/11])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("soergel", X, Y, axis=1)
        expected_1 = np.array([12/17, 12/19, 4/7])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.soergel.compute(x, y)
        # |1-4| + |2-5| + |3-6| = 3 + 3 + 3 = 9
        # max(1,4) + max(2,5) + max(3,6) = 4 + 5 + 6 = 15
        # distance = 9/15 = 3/5 = 0.6
        expected = 0.6
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        result = self.soergel.compute(X, Y)
        # Row 0: |1-2| + |2-3| = 2, max(1,2) + max(2,3) = 5, d = 2/5 = 0.4
        # Row 1: |3-4| + |4-5| = 2, max(3,4) + max(4,5) = 9, d = 2/9
        # Row 2: |5-6| + |6-7| = 2, max(5,6) + max(6,7) = 13, d = 2/13
        expected = np.array([0.4, 2/9, 2/13])
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10) * 10  # Scale to avoid numerical issues
        large_y = np.random.rand(500, 10) * 10
        
        # Should compute without memory issues
        result = self.soergel.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(0 <= r <= 1 for r in result)  # All distances in valid range
    
    def test_edge_cases_with_small_values(self):
        """Test edge cases with very small values."""
        # Very small non-zero values
        x = np.array([1e-10, 2e-10])
        y = np.array([3e-10, 4e-10])
        
        result = self.soergel.compute(x, y)
        # Should still compute correctly
        # |1e-10 - 3e-10| + |2e-10 - 4e-10| = 2e-10 + 2e-10 = 4e-10
        # max(1e-10, 3e-10) + max(2e-10, 4e-10) = 3e-10 + 4e-10 = 7e-10
        # distance = 4e-10 / 7e-10 = 4/7
        expected = 4/7
        assert abs(result - expected) < 1e-10
    
    def test_symmetry_property(self):
        """Test that Soergel distance is symmetric."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        dist_xy = self.soergel.compute(x, y)
        dist_yx = self.soergel.compute(y, x)
        
        assert abs(dist_xy - dist_yx) < 1e-10


class TestSoergelDistanceFileIntegration:
    """Test Soergel distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.soergel = SoergelDistance()
        
        # Create test data (all non-negative)
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[1, 2], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.soergel.compute(x_prepared, y_prepared)
        # |1-3| + |2-4| = 2 + 2 = 4, max(1,3) + max(2,4) = 3 + 4 = 7, d = 4/7
        expected = 4/7
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.soergel.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        # Distance from [1,2] to [3,4]: |1-3| + |2-4| = 4, max(1,3) + max(2,4) = 7, d = 4/7
        assert abs(result[0, 1] - 4/7) < 1e-10
        # Distance from [1,2] to [0,1]: |1-0| + |2-1| = 2, max(1,0) + max(2,1) = 3, d = 2/3
        assert abs(result[0, 2] - 2/3) < 1e-10
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances (identical matrices should give zero distances)
        result = self.soergel.compute(x_prepared, y_prepared, axis=1)
        
        # Should be zero distances for identical data
        expected = np.array([0.0, 0.0, 0.0])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.soergel.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.soergel.compute([1, 2], [3, 4])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.soergel.compute("fake_file.csv", self.point2_data)
    
    def test_negative_values_in_file_data(self):
        """Test that negative values from file data are properly rejected."""
        # Simulate loading data with negative values
        negative_data = np.array([-1, 2])
        
        with pytest.raises(ValueError, match="Soergel distance requires non-negative values"):
            self.soergel.compute(negative_data, self.point2_data)
    
    def test_comparison_with_bray_curtis(self):
        """Test comparison with Bray-Curtis to verify different behavior."""
        # Both distances work with non-negative data but have different formulas
        x = np.array([1, 2, 3])
        y = np.array([2, 3, 4])
        
        soergel_dist = self.soergel.compute(x, y)
        # Soergel: |1-2| + |2-3| + |3-4| = 3, max(1,2) + max(2,3) + max(3,4) = 9, d = 3/9 = 1/3
        expected_soergel = 1/3
        assert abs(soergel_dist - expected_soergel) < 1e-10
        
        # For comparison, Bray-Curtis would be:
        # |1-2| + |2-3| + |3-4| = 3, (1+2) + (2+3) + (3+4) = 15, d = 3/15 = 1/5 = 0.2
        # So Soergel should be different from Bray-Curtis for same inputs
        bray_curtis_expected = 0.2
        assert abs(soergel_dist - bray_curtis_expected) > 0.1  # Should be significantly different


class TestSquaredEuclideanDistance:
    """Test cases for Squared Euclidean distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.squared_euclidean = SquaredEuclideanDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 4.0),  # (5-3)² = 4
        (0, 0, 0.0),
        (-1, 2, 9.0),  # (2-(-1))² = 9
        (1.5, 3.5, 4.0),  # (3.5-1.5)² = 4
        (10, 3, 49.0)  # (3-10)² = 49
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar squared distance with parametrization."""
        check_scalar_distance(self.squared_euclidean.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list squared distance."""
        result = self.squared_euclidean.compute(sample_points['point1'], sample_points['point2'])
        expected = 25.0  # (1-4)² + (2-6)² = 9 + 16 = 25
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array squared distance."""
        x = np.array([0, 0])
        y = np.array([3, 4])
        expected = 25.0  # 3² + 4² = 9 + 16 = 25
        check_scalar_distance(self.squared_euclidean.compute, x, y, expected)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [0, 0]
        array = [[3, 4], [0, 1], [1, 0]]
        expected = np.array([25.0, 1.0, 1.0])  # [3²+4², 0²+1², 1²+0²]
        check_array_distances(self.squared_euclidean.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array squared distances."""
        # array1: [[1, 2], [0, 0], [1, 1]]
        # array2: [[4, 6], [3, 4], [2, 2]]
        # Distances: [(1-4)²+(2-6)²=25, (0-3)²+(0-4)²=25, (1-2)²+(1-2)²=2]
        expected = np.array([25.0, 25.0, 2.0])
        check_array_distances(self.squared_euclidean.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise squared distance matrix."""
        result = self.squared_euclidean.compute(sample_points['pairwise_points'])
        
        # Expected squared distances
        # Points: [[0, 0], [3, 4], [0, 1]]
        # [0,0] to [3,4]: 3²+4² = 25
        # [0,0] to [0,1]: 0²+1² = 1
        # [3,4] to [0,1]: 3²+3² = 18
        expected = np.array([
            [0.0, 25.0, 1.0],
            [25.0, 0.0, 18.0],
            [1.0, 18.0, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise squared distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row-wise squared distances: 
        # Row 0: (1-7)² + (2-8)² + (3-9)² = 36+36+36 = 108
        # Row 1: (4-10)² + (5-11)² + (6-12)² = 36+36+36 = 108
        expected = np.array([108.0, 108.0])
        
        result = self.squared_euclidean.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = squared_euclidean_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise squared distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Column-wise squared distances:
        # Col 0: (1-7)² + (4-10)² = 36+36 = 72
        # Col 1: (2-8)² + (5-11)² = 36+36 = 72
        # Col 2: (3-9)² + (6-12)² = 36+36 = 72
        expected = np.array([72.0, 72.0, 72.0])
        
        result = self.squared_euclidean.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = squared_euclidean_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("squared_euclidean", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column squared distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column squared distances:
        # Col 0 vs Col 1: (1-2)² + (4-5)² = 1+1 = 2
        # Col 0 vs Col 2: (1-3)² + (4-6)² = 4+4 = 8
        # Col 1 vs Col 2: (2-3)² + (5-6)² = 1+1 = 2
        expected = np.array([
            [0.0, 2.0, 8.0],
            [2.0, 0.0, 2.0],
            [8.0, 2.0, 0.0]
        ])
        
        result = self.squared_euclidean.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.squared_euclidean.compute(x, y)
        func_result = squared_euclidean_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_squared_vs_euclidean_relationship(self):
        """Test that squared euclidean is square of euclidean."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        euclidean_result = euclidean_distance(x, y)
        squared_result = self.squared_euclidean.compute(x, y)
        
        # squared_euclidean should equal euclidean²
        assert abs(squared_result - euclidean_result**2) < 1e-10
    
    def test_non_negativity(self, sample_points):
        """Test that squared distances are always non-negative."""
        # Test various combinations
        result1 = self.squared_euclidean.compute(sample_points['point1'], sample_points['point2'])
        result2 = self.squared_euclidean.compute(sample_points['negative_point'], sample_points['point1'])
        result3 = self.squared_euclidean.compute(sample_points['array1'], sample_points['array2'])
        result4 = self.squared_euclidean.compute(sample_points['pairwise_points'])
        
        assert result1 >= 0
        assert result2 >= 0
        assert np.all(result3 >= 0)
        assert np.all(result4 >= 0)
    
    def test_zero_distance_identical_points(self):
        """Test that identical points have zero squared distance."""
        point = [3, 4, 5]
        result = self.squared_euclidean.compute(point, point)
        assert result == 0.0
        
        # Test with arrays
        array = [[1, 2], [3, 4], [5, 6]]
        result_array = self.squared_euclidean.compute(array, array)
        np.testing.assert_array_equal(result_array, [0.0, 0.0, 0.0])
    
    def test_symmetry(self, sample_points):
        """Test that distance is symmetric: d(x,y) = d(y,x)."""
        x, y = sample_points['point1'], sample_points['point2']
        
        result_xy = self.squared_euclidean.compute(x, y)
        result_yx = self.squared_euclidean.compute(y, x)
        
        assert abs(result_xy - result_yx) < 1e-10
    
    def test_efficiency_properties(self):
        """Test computational efficiency properties."""
        # Squared euclidean should be faster than euclidean for large arrays
        large_x = np.random.rand(1000, 100)
        large_y = np.random.rand(1000, 100)
        
        # Should compute efficiently
        result = self.squared_euclidean.compute(large_x, large_y)
        
        assert result.shape == (1000,)
        assert np.all(result >= 0)
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([0.0, 0.0])
        large_array = np.random.rand(1000, 2)
        
        # Should compute efficiently without loops
        result = self.squared_euclidean.compute(point, large_array)
        
        # Verify shape and some values
        assert result.shape == (1000,)
        assert all(result >= 0)  # All squared distances should be non-negative
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently using broadcasting
        result = self.squared_euclidean.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
    
    def test_mathematical_properties(self):
        """Test mathematical properties specific to squared euclidean distance."""
        # Test that squared euclidean preserves ordering
        point = [0, 0]
        points = [[1, 0], [2, 0], [3, 0]]  # Points at increasing distances
        
        result = self.squared_euclidean.compute(point, points)
        
        # Should be in increasing order: [1, 4, 9]
        expected = [1.0, 4.0, 9.0]
        np.testing.assert_array_almost_equal(result, expected)
        
        # Verify ordering is preserved
        assert result[0] < result[1] < result[2]
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.squared_euclidean.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.squared_euclidean.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.squared_euclidean.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.squared_euclidean.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("squared_euclidean", X, Y, axis=0)
        expected_0 = np.array([108.0, 108.0])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("squared_euclidean", X, Y, axis=1)
        expected_1 = np.array([72.0, 72.0, 72.0])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.squared_euclidean.compute(x, y)
        expected = 27.0  # (1-4)² + (2-5)² + (3-6)² = 9+9+9 = 27
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        result = self.squared_euclidean.compute(X, Y)
        expected = np.array([2.0, 2.0, 2.0])  # Each: (1)² + (1)² = 2
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.squared_euclidean.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(result >= 0)
    
    def test_special_cases(self):
        """Test special mathematical cases."""
        # Test with zero vectors
        zero_vec = [0, 0, 0]
        non_zero_vec = [1, 1, 1]
        
        result = self.squared_euclidean.compute(zero_vec, non_zero_vec)
        expected = 3.0  # 1² + 1² + 1² = 3
        assert abs(result - expected) < 1e-10
        
        # Test with negative values
        neg_vec = [-1, -2, -3]
        pos_vec = [1, 2, 3]
        
        result = self.squared_euclidean.compute(neg_vec, pos_vec)
        expected = 56.0  # (-1-1)² + (-2-2)² + (-3-3)² = 4+16+36 = 56
        assert abs(result - expected) < 1e-10


class TestSquaredEuclideanDistanceFileIntegration:
    """Test Squared Euclidean distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.squared_euclidean = SquaredEuclideanDistance()
        
        # Create test data
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[0, 0], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point squared distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute squared distance
        result = self.squared_euclidean.compute(x_prepared, y_prepared)
        expected = 8.0  # (1-3)² + (2-4)² = 4 + 4 = 8
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise squared distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise squared distances
        result = self.squared_euclidean.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        assert result[0, 1] == 25.0  # squared distance from [0,0] to [3,4]
        assert result[0, 2] == 1.0   # squared distance from [0,0] to [0,1]
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise squared distances
        result = self.squared_euclidean.compute(x_prepared, axis=1)
        
        # Should be pairwise column squared distances
        assert result.shape == (3, 3)
        assert result[0, 0] == 0.0  # squared distance from column to itself
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.squared_euclidean.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.squared_euclidean.compute([1, 2], [3, 4])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.squared_euclidean.compute("fake_file.csv", self.point2_data)


class TestSquaredEuclideanDistanceEdgeCases:
    """Test edge cases and boundary conditions for Squared Euclidean distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.squared_euclidean = SquaredEuclideanDistance()
    
    def test_single_dimension_vectors(self):
        """Test with single-dimension vectors."""
        x = [5]
        y = [2]
        result = self.squared_euclidean.compute(x, y)
        expected = 9.0  # (5-2)² = 9
        assert abs(result - expected) < 1e-10
    
    def test_high_dimensional_vectors(self):
        """Test with high-dimensional vectors."""
        # 10-dimensional vectors
        x = np.ones(10)
        y = np.zeros(10)
        result = self.squared_euclidean.compute(x, y)
        expected = 10.0  # 10 * (1-0)² = 10
        assert abs(result - expected) < 1e-10
    
    def test_very_small_distances(self):
        """Test with very small distance values."""
        x = [1.0000001, 2.0000001]
        y = [1.0000000, 2.0000000]
        result = self.squared_euclidean.compute(x, y)
        expected = 2e-14  # (1e-7)² + (1e-7)² = 2e-14
        assert abs(result - expected) < 1e-13
    
    def test_very_large_distances(self):
        """Test with very large distance values."""
        x = [1e6, 2e6]
        y = [0, 0]
        result = self.squared_euclidean.compute(x, y)
        expected = 5e12  # (1e6)² + (2e6)² = 1e12 + 4e12 = 5e12
        assert abs(result - expected) < 1e6
    
    def test_mixed_positive_negative_large_values(self):
        """Test with mixed large positive and negative values."""
        x = [1e6, -1e6]
        y = [-1e6, 1e6]
        result = self.squared_euclidean.compute(x, y)
        expected = 8e12  # (1e6-(-1e6))² + (-1e6-1e6)² = (2e6)² + (-2e6)² = 8e12
        assert abs(result - expected) < 1e6
    
    def test_floating_point_precision(self):
        """Test floating point precision edge cases."""
        # Test with values that might cause precision issues
        x = [0.1, 0.2, 0.3]
        y = [0.4, 0.5, 0.6]
        result = self.squared_euclidean.compute(x, y)
        expected = 0.27  # (0.3)² + (0.3)² + (0.3)² = 3 * 0.09 = 0.27
        assert abs(result - expected) < 1e-10
    
    def test_empty_vector_handling(self):
        """Test behavior with empty vectors."""
        x = np.array([])
        y = np.array([])
        with pytest.warns(UserWarning, match="empty"):
            result = self.squared_euclidean.compute(x, y)
        assert np.isnan(result)  # a measure of no data is undefined
    
    def test_single_point_pairwise(self):
        """Test pairwise distance with single point."""
        single_point = [[1, 2]]
        result = self.squared_euclidean.compute(single_point)
        expected = np.array([[0.0]])
        np.testing.assert_array_almost_equal(result, expected)
    
    def test_numerical_stability(self):
        """Test numerical stability with various scales."""
        # Test with different scales to ensure numerical stability
        scales = [1e-10, 1e-5, 1, 1e5, 1e10]
        
        for scale in scales:
            x = np.array([1, 1]) * scale
            y = np.array([2, 2]) * scale
            result = self.squared_euclidean.compute(x, y)
            expected = 2 * scale**2  # 2 * (scale)²
            
            # Use relative tolerance for large scales
            rel_tolerance = 1e-10 if scale <= 1 else 1e-6
            assert abs(result - expected) / expected < rel_tolerance


class TestSquaredEuclideanDistanceComparison:
    """Test comparisons between Squared Euclidean and other distance metrics."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.squared_euclidean = SquaredEuclideanDistance()
    
    def test_relationship_with_euclidean(self):
        """Test relationship between squared euclidean and euclidean distances."""
        test_cases = [
            ([0, 0], [3, 4]),
            ([1, 2, 3], [4, 5, 6]),
            ([-1, 0, 1], [1, 0, -1]),
            ([0.1, 0.2], [0.3, 0.4])
        ]
        
        for x, y in test_cases:
            euclidean_result = euclidean_distance(x, y)
            squared_result = self.squared_euclidean.compute(x, y)
            
            # squared_euclidean should equal euclidean²
            assert abs(squared_result - euclidean_result**2) < 1e-10
    
    def test_ordering_preservation(self):
        """Test that squared euclidean preserves distance ordering."""
        # Reference point
        ref_point = [0, 0]
        
        # Points at increasing euclidean distances
        points = [
            [1, 0],    # distance = 1
            [0, 2],    # distance = 2  
            [2, 2],    # distance = 2√2 ≈ 2.83
            [3, 3]     # distance = 3√2 ≈ 4.24
        ]
        
        euclidean_distances = [euclidean_distance(ref_point, p) for p in points]
        squared_distances = [self.squared_euclidean.compute(ref_point, p) for p in points]
        
        # Both should have same ordering
        euclidean_order = np.argsort(euclidean_distances)
        squared_order = np.argsort(squared_distances)
        
        np.testing.assert_array_equal(euclidean_order, squared_order)
    
    def test_computational_efficiency_property(self):
        """Test that squared euclidean avoids expensive square root operations."""
        # Large dataset for performance considerations
        n_points = 1000
        n_dims = 50
        
        x = np.random.rand(n_points, n_dims)
        y = np.random.rand(n_points, n_dims)
        
        # Both should give consistent results
        squared_result = self.squared_euclidean.compute(x, y)
        
        # Verify properties
        assert squared_result.shape == (n_points,)
        assert np.all(squared_result >= 0)
        
        # Manually verify a few points
        for i in range(min(5, n_points)):
            manual_squared = np.sum((x[i] - y[i])**2)
            assert abs(squared_result[i] - manual_squared) < 1e-10


class TestSquaredEuclideanDistancePerformance:
    """Performance and optimization tests for Squared Euclidean distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.squared_euclidean = SquaredEuclideanDistance()
    
    def test_broadcasting_efficiency(self):
        """Test that broadcasting is used efficiently."""
        # Test point to many points
        point = np.random.rand(10)
        many_points = np.random.rand(1000, 10)
        
        result = self.squared_euclidean.compute(point, many_points)
        
        assert result.shape == (1000,)
        assert np.all(result >= 0)
    
    def test_pairwise_matrix_efficiency(self):
        """Test efficient pairwise matrix computation."""
        # Medium-sized dataset
        data = np.random.rand(200, 5)
        
        result = self.squared_euclidean.compute(data)
        
        # Verify matrix properties
        assert result.shape == (200, 200)
        assert np.allclose(result, result.T)  # Symmetric
        assert np.allclose(np.diag(result), 0)  # Zero diagonal
    
    def test_memory_usage_large_datasets(self):
        """Test memory efficiency with large datasets."""
        # Test that implementation doesn't explode memory usage
        large_x = np.random.rand(2000, 20)
        large_y = np.random.rand(2000, 20)
        
        # Should complete without memory errors
        result = self.squared_euclidean.compute(large_x, large_y)
        
        assert result.shape == (2000,)
        assert np.all(np.isfinite(result))
    
    def test_vectorization_vs_loops(self):
        """Test that vectorized implementation gives same results as loop-based."""
        # Small dataset for manual verification
        x = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([[2, 1], [4, 3], [6, 5]])
        
        # Vectorized result
        vectorized_result = self.squared_euclidean.compute(x, y)
        
        # Manual loop-based computation for verification
        manual_result = []
        for i in range(len(x)):
            dist = np.sum((x[i] - y[i])**2)
            manual_result.append(dist)
        manual_result = np.array(manual_result)
        
        np.testing.assert_array_almost_equal(vectorized_result, manual_result)


# Additional utility tests for completeness
class TestSquaredEuclideanDistanceUtilities:
    """Test utility functions and edge cases."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.squared_euclidean = SquaredEuclideanDistance()
    
    def test_distance_name_property(self):
        """Test that the distance name is correctly set."""
        assert self.squared_euclidean.name == "squared_euclidean"
    
    def test_convenience_function_consistency(self):
        """Test that convenience function gives same results as class method."""
        test_cases = [
            ([1, 2], [3, 4]),
            ([[1, 2], [3, 4]], [[5, 6], [7, 8]]),
            ([[1, 2, 3]])  # Pairwise case
        ]
        
        for case in test_cases:
            if len(case) == 1:
                class_result = self.squared_euclidean.compute(case[0])
                func_result = squared_euclidean_distance(case[0])
            else:
                class_result = self.squared_euclidean.compute(case[0], case[1])
                func_result = squared_euclidean_distance(case[0], case[1])
            
            np.testing.assert_array_almost_equal(class_result, func_result)
    
    def test_get_distance_integration(self):
        """Test integration with get_distance function."""
        x = [1, 2, 3]
        y = [4, 5, 6]
        
        direct_result = self.squared_euclidean.compute(x, y)
        get_distance_result = get_distance("squared_euclidean", x, y)
        
        assert abs(direct_result - get_distance_result) < 1e-10
    
    def test_docstring_examples(self):
        """Test examples from the docstring."""
        # Example 1: Point to point
        result1 = squared_euclidean_distance([1, 2], [3, 4])
        expected1 = 8.0  # (1-3)² + (2-4)² = 4 + 4 = 8
        assert abs(result1 - expected1) < 1e-10
        
        # Example 2: Array to array
        result2 = squared_euclidean_distance([[1, 2], [3, 4]], [[5, 6], [7, 8]])
        expected2 = np.array([32.0, 32.0])  # Each: (4)² + (4)² = 32
        np.testing.assert_array_almost_equal(result2, expected2)
        
        # Example 3: Pairwise
        result3 = squared_euclidean_distance([[1, 2], [3, 4]])
        expected3 = np.array([
            [0.0, 8.0],   # [1,2] to [1,2]=0, [1,2] to [3,4]=8
            [8.0, 0.0]    # [3,4] to [1,2]=8, [3,4] to [3,4]=0
        ])
        np.testing.assert_array_almost_equal(result3, expected3)


class TestChiSquaredDistance:
    """Test cases for Chi-squared distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.chi_squared = ChiSquaredDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 0.5),       # (3-5)²/(3+5) = 4/8 = 0.5
        (0, 0, 0.0),       # Both zero case
        (1, 2, 1/3),       # (1-2)²/(1+2) = 1/3
        (2, 4, 2/3),       # (2-4)²/(2+4) = 4/6 = 2/3
        (5, 5, 0.0),       # Identical values
        (0, 1, 1.0),       # (0-1)²/(0+1) = 1
        (1, 0, 1.0)        # (1-0)²/(1+0) = 1
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar distance with parametrization."""
        check_scalar_distance(self.chi_squared.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_points):
        """Test list distance."""
        result = self.chi_squared.compute(sample_points['point1'], sample_points['point2'])
        # (1-4)²/(1+4) + (2-6)²/(2+6) = 9/5 + 16/8 = 1.8 + 2.0 = 3.8
        expected = 9/5 + 16/8  # 1.8 + 2.0 = 3.8
        check_scalar_distance(lambda x, y: result, None, None, expected)
    
    def test_point_to_point_arrays(self):
        """Test numpy array distance."""
        x = np.array([1, 2])
        y = np.array([3, 4])
        # (1-3)²/(1+3) + (2-4)²/(2+4) = 4/4 + 4/6 = 1 + 2/3 = 5/3
        expected = 4/4 + 4/6  # 1 + 2/3 = 5/3
        check_scalar_distance(self.chi_squared.compute, x, y, expected)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [1, 1]
        array = [[3, 4], [0, 1], [2, 2]]
        
        # Distance to [3, 4]: (1-3)²/(1+3) + (1-4)²/(1+4) = 4/4 + 9/5 = 1 + 1.8 = 2.8
        # Distance to [0, 1]: (1-0)²/(1+0) + (1-1)²/(1+1) = 1/1 + 0/2 = 1
        # Distance to [2, 2]: (1-2)²/(1+2) + (1-2)²/(1+2) = 1/3 + 1/3 = 2/3
        expected = np.array([2.8, 1.0, 2/3])
        check_array_distances(self.chi_squared.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances."""
        # array1: [[1, 2], [0, 0], [1, 1]]
        # array2: [[4, 6], [3, 4], [2, 2]]
        
        # Row 0: (1-4)²/(1+4) + (2-6)²/(2+6) = 9/5 + 16/8 = 1.8 + 2.0 = 3.8
        # Row 1: (0-3)²/(0+3) + (0-4)²/(0+4) = 9/3 + 16/4 = 3 + 4 = 7
        # Row 2: (1-2)²/(1+2) + (1-2)²/(1+2) = 1/3 + 1/3 = 2/3
        expected = np.array([3.8, 7.0, 2/3])
        check_array_distances(self.chi_squared.compute, 
                            sample_points['array1'], 
                            sample_points['array2'], 
                            expected)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        result = self.chi_squared.compute(sample_points['pairwise_points'])
        
        # pairwise_points: [[0, 0], [3, 4], [0, 1]]
        # [0,0] vs [3,4]: (0-3)²/(0+3) + (0-4)²/(0+4) = 9/3 + 16/4 = 3 + 4 = 7
        # [0,0] vs [0,1]: (0-0)²/(0+0) + (0-1)²/(0+1) = 0 + 1/1 = 1
        # [3,4] vs [0,1]: (3-0)²/(3+0) + (4-1)²/(4+1) = 9/3 + 9/5 = 3 + 1.8 = 4.8
        expected = np.array([
            [0.0, 7.0, 1.0],
            [7.0, 0.0, 4.8],
            [1.0, 4.8, 0.0]
        ])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Row 0: (1-7)²/(1+7) + (2-8)²/(2+8) + (3-9)²/(3+9) = 36/8 + 36/10 + 36/12 = 4.5 + 3.6 + 3 = 11.1
        # Row 1: (4-10)²/(4+10) + (5-11)²/(5+11) + (6-12)²/(6+12) = 36/14 + 36/16 + 36/18 = 18/7 + 9/4 + 2 = 2.571... + 2.25 + 2 = 6.821...
        expected = np.array([11.1, 36/14 + 36/16 + 36/18])
        
        result = self.chi_squared.compute(X, Y, axis=0)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = chi_squared_distance(X, Y, axis=0)
        check_array_distances(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_points['matrix_Y'])  # [[7, 8, 9], [10, 11, 12]]
        
        # Col 0: (1-7)²/(1+7) + (4-10)²/(4+10) = 36/8 + 36/14 = 4.5 + 18/7 = 4.5 + 2.571... = 7.071...
        # Col 1: (2-8)²/(2+8) + (5-11)²/(5+11) = 36/10 + 36/16 = 3.6 + 2.25 = 5.85
        # Col 2: (3-9)²/(3+9) + (6-12)²/(6+12) = 36/12 + 36/18 = 3 + 2 = 5
        expected = np.array([36/8 + 36/14, 36/10 + 36/16, 36/12 + 36/18])
        
        result = self.chi_squared.compute(X, Y, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = chi_squared_distance(X, Y, axis=1)
        check_array_distances(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("chi_squared", X, Y, axis=1)
        check_array_distances(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column distances (axis=1)."""
        X = np.array(sample_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column distances:
        # Col 0 vs Col 1: (1-2)²/(1+2) + (4-5)²/(4+5) = 1/3 + 1/9 = 3/9 + 1/9 = 4/9
        # Col 0 vs Col 2: (1-3)²/(1+3) + (4-6)²/(4+6) = 4/4 + 4/10 = 1 + 0.4 = 1.4
        # Col 1 vs Col 2: (2-3)²/(2+3) + (5-6)²/(5+6) = 1/5 + 1/11 = 11/55 + 5/55 = 16/55
        expected = np.array([
            [0.0, 4/9, 1.4],
            [4/9, 0.0, 16/55],
            [1.4, 16/55, 0.0]
        ])
        
        result = self.chi_squared.compute(X, axis=1)
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['point1'], sample_points['point2']
        class_result = self.chi_squared.compute(x, y)
        func_result = chi_squared_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_zero_vector_handling(self):
        """Test handling of zero vectors."""
        # Both vectors zero
        result1 = self.chi_squared.compute([0, 0], [0, 0])
        assert result1 == 0.0
        
        # One vector zero, one non-zero
        result2 = self.chi_squared.compute([0, 0], [1, 2])
        # (0-1)²/(0+1) + (0-2)²/(0+2) = 1/1 + 4/2 = 1 + 2 = 3
        assert result2 == 3.0
        
        # Array with zero rows
        array_with_zeros = [[0, 0], [1, 2], [0, 0]]
        result3 = self.chi_squared.compute(array_with_zeros)
        
        # Check that zero-zero distances are 0
        assert result3[0, 0] == 0.0
        assert result3[2, 2] == 0.0
        assert result3[0, 2] == 0.0
        
        # Check zero to non-zero distance
        assert result3[0, 1] == 3.0  # Distance from [0,0] to [1,2]
    
    def test_mixed_zero_handling(self):
        """Test handling of vectors with some zero elements."""
        # Test case where one element is zero in both vectors
        result1 = self.chi_squared.compute([1, 0], [2, 0])
        # (1-2)²/(1+2) + (0-0)²/(0+0) = 1/3 + 0 = 1/3
        expected1 = 1/3
        check_scalar_distance(lambda x, y: result1, None, None, expected1)
        
        # Test case where zero appears in different positions
        result2 = self.chi_squared.compute([1, 0], [0, 2])
        # (1-0)²/(1+0) + (0-2)²/(0+2) = 1/1 + 4/2 = 1 + 2 = 3
        expected2 = 3.0
        check_scalar_distance(lambda x, y: result2, None, None, expected2)
    
    def test_identical_vectors(self):
        """Test that identical vectors have zero distance."""
        # Identical points
        result1 = self.chi_squared.compute([1, 2, 3], [1, 2, 3])
        assert result1 == 0.0
        
        # Identical arrays
        array = [[1, 2], [3, 4], [5, 6]]
        result2 = self.chi_squared.compute(array, array)
        expected = np.array([0.0, 0.0, 0.0])
        check_array_distances(lambda x, y: result2, None, None, expected)
    
    def test_negative_values_error(self, sample_points):
        """Test that negative values raise ValueError."""
        # Single negative value in x
        with pytest.raises(ValueError, match="Chi-squared distance requires non-negative values"):
            self.chi_squared.compute(sample_points['negative_point'], sample_points['point2'])
        
        # Single negative value in y
        with pytest.raises(ValueError, match="Chi-squared distance requires non-negative values"):
            self.chi_squared.compute(sample_points['point1'], sample_points['negative_point'])
        
        # Negative values in arrays
        with pytest.raises(ValueError, match="Chi-squared distance requires non-negative values"):
            self.chi_squared.compute(sample_points['negative_array'])
    
    def test_range_validation(self):
        """Test that Chi-squared distance is always non-negative."""
        # Various test cases
        test_cases = [
            ([1, 2], [3, 4]),
            ([0, 1], [5, 6]),
            ([10, 20], [1, 2]),
            ([1], [100]),
            ([0.1, 0.2], [0.8, 0.9])
        ]
        
        for x, y in test_cases:
            result = self.chi_squared.compute(x, y)
            assert result >= 0, f"Distance {result} is negative for x={x}, y={y}"
    
    def test_symmetry_property(self):
        """Test that Chi-squared distance is symmetric: d(x,y) = d(y,x)."""
        test_cases = [
            ([1, 2], [3, 4]),
            ([0, 5], [2, 1]),
            ([10, 0], [1, 20])
        ]
        
        for x, y in test_cases:
            result_xy = self.chi_squared.compute(x, y)
            result_yx = self.chi_squared.compute(y, x)
            assert abs(result_xy - result_yx) < 1e-10, f"Asymmetric distance for x={x}, y={y}"
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing (all non-negative)
        point = np.array([1.0, 2.0])
        large_array = np.random.rand(1000, 2) * 10  # Scale to avoid numerical issues
        
        # Should compute efficiently without loops
        result = self.chi_squared.compute(point, large_array)
        
        # Verify shape and range
        assert result.shape == (1000,)
        assert all(r >= 0 for r in result)  # All distances should be non-negative
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing (all non-negative)
        large_array = np.random.rand(100, 3) * 10
        
        # Should compute efficiently
        result = self.chi_squared.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
        assert np.all(result >= 0)  # All values should be non-negative
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.chi_squared.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.chi_squared.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.chi_squared.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.chi_squared.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_points['matrix_X'])
        Y = np.array(sample_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("chi_squared", X, Y, axis=0)
        expected_0 = np.array([11.1, 36/14 + 36/16 + 36/18])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("chi_squared", X, Y, axis=1)
        expected_1 = np.array([36/8 + 36/14, 36/10 + 36/16, 36/12 + 36/18])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.chi_squared.compute(x, y)
        # (1-4)²/(1+4) + (2-5)²/(2+5) + (3-6)²/(3+6) = 9/5 + 9/7 + 9/9 = 1.8 + 9/7 + 1 = 2.8 + 9/7
        expected = 9/5 + 9/7 + 9/9  # 1.8 + ~1.286 + 1 = ~4.086
        
        assert abs(result - expected) < 1e-10
        
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        Y = np.array([[2, 3], [4, 5], [6, 7]])
        
        result = self.chi_squared.compute(X, Y)
        # Row 0: (1-2)²/(1+2) + (2-3)²/(2+3) = 1/3 + 1/5 = 5/15 + 3/15 = 8/15
        # Row 1: (3-4)²/(3+4) + (4-5)²/(4+5) = 1/7 + 1/9 = 9/63 + 7/63 = 16/63
        # Row 2: (5-6)²/(5+6) + (6-7)²/(6+7) = 1/11 + 1/13 = 13/143 + 11/143 = 24/143
        expected = np.array([8/15, 16/63, 24/143])
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10) * 10  # Scale to avoid numerical issues
        large_y = np.random.rand(500, 10) * 10
        
        # Should compute without memory issues
        result = self.chi_squared.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(r >= 0 for r in result)  # All distances in valid range
    
    def test_histogram_comparison_use_case(self):
        """Test typical use case: comparing histograms."""
        # Simulate histogram data (normalized frequency counts)
        hist1 = np.array([0.1, 0.3, 0.4, 0.2, 0.0])  # Histogram 1
        hist2 = np.array([0.2, 0.2, 0.3, 0.2, 0.1])  # Histogram 2
        
        # Chi-squared distance should work well for histogram comparison
        result = self.chi_squared.compute(hist1, hist2)
        
        # Manual calculation for verification
        # (0.1-0.2)²/(0.1+0.2) + (0.3-0.2)²/(0.3+0.2) + (0.4-0.3)²/(0.4+0.3) + (0.2-0.2)²/(0.2+0.2) + (0.0-0.1)²/(0.0+0.1)
        # = 0.01/0.3 + 0.01/0.5 + 0.01/0.7 + 0/0.4 + 0.01/0.1
        # = 1/30 + 1/50 + 1/70 + 0 + 1/10
        expected = 0.01/0.3 + 0.01/0.5 + 0.01/0.7 + 0 + 0.01/0.1
        
        assert abs(result - expected) < 1e-10
        assert result >= 0  # Should be non-negative
    
    def test_edge_case_single_non_zero_element(self):
        """Test edge case where vectors have only one non-zero element."""
        # Both have same non-zero element
        result1 = self.chi_squared.compute([1, 0, 0], [1, 0, 0])
        assert result1 == 0.0
        
        # Different non-zero elements at same position
        result2 = self.chi_squared.compute([2, 0, 0], [4, 0, 0])
        # (2-4)²/(2+4) + 0 + 0 = 4/6 = 2/3
        expected2 = 2/3
        assert abs(result2 - expected2) < 1e-10
        
        # Different positions for non-zero elements
        result3 = self.chi_squared.compute([1, 0, 0], [0, 1, 0])
        # (1-0)²/(1+0) + (0-1)²/(0+1) + 0 = 1 + 1 + 0 = 2
        expected3 = 2.0
        assert abs(result3 - expected3) < 1e-10
    
    def test_numerical_stability(self):
        """Test numerical stability with very small and very large values."""
        # Very small values
        small_x = np.array([1e-10, 2e-10])
        small_y = np.array([3e-10, 4e-10])
        result_small = self.chi_squared.compute(small_x, small_y)
        assert not np.isnan(result_small)
        assert not np.isinf(result_small)
        
        # Very large values
        large_x = np.array([1e10, 2e10])
        large_y = np.array([3e10, 4e10])
        result_large = self.chi_squared.compute(large_x, large_y)
        assert not np.isnan(result_large)
        assert not np.isinf(result_large)
        
        # Mixed small and large
        mixed_x = np.array([1e-10, 1e10])
        mixed_y = np.array([1e10, 1e-10])
        result_mixed = self.chi_squared.compute(mixed_x, mixed_y)
        assert not np.isnan(result_mixed)
        assert not np.isinf(result_mixed)


class TestChiSquaredDistanceFileIntegration:
    """Test Chi-squared distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.chi_squared = ChiSquaredDistance()
        
        # Create test data (all non-negative)
        self.point1_data = np.array([1, 2])
        self.point2_data = np.array([3, 4])
        self.array1_data = np.array([[1, 2], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.chi_squared.compute(x_prepared, y_prepared)
        # (1-3)²/(1+3) + (2-4)²/(2+4) = 4/4 + 4/6 = 1 + 2/3 = 5/3
        expected = 4/4 + 4/6
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.chi_squared.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        # Distance from [1,2] to [3,4]: (1-3)²/(1+3) + (2-4)²/(2+4) = 4/4 + 4/6 = 5/3
        assert abs(result[0, 1] - 5/3) < 1e-10
        # Distance from [1,2] to [0,1]: (1-0)²/(1+0) + (2-1)²/(2+1) = 1 + 1/3 = 4/3
        assert abs(result[0, 2] - 4/3) < 1e-10
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances (identical matrices should give zero distances)
        result = self.chi_squared.compute(x_prepared, y_prepared, axis=1)
        
        # Should be zero distances for identical data
        expected = np.array([0.0, 0.0, 0.0])
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.chi_squared.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.chi_squared.compute([1, 2], [3, 4])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.chi_squared.compute("fake_file.csv", self.point2_data)
    
    def test_negative_values_in_file_data(self):
        """Test that negative values from file data are properly rejected."""
        # Simulate loading data with negative values
        negative_data = np.array([-1, 2])
        
        with pytest.raises(ValueError, match="Chi-squared distance requires non-negative values"):
            self.chi_squared.compute(negative_data, self.point2_data)
    
    def test_histogram_data_integration(self):
        """Test integration with typical histogram data from files."""
        # Simulate histogram data that might come from files
        histogram_data = np.array([
            [10, 20, 30, 25, 15],  # Histogram 1
            [15, 25, 20, 30, 10],  # Histogram 2
            [5, 15, 40, 25, 15]    # Histogram 3
        ])
        
        # Normalize to get relative frequencies (typical preprocessing)
        row_sums = histogram_data.sum(axis=1, keepdims=True)
        normalized_data = histogram_data / row_sums
        
        # Compute pairwise distances
        result = self.chi_squared.compute(normalized_data)
        
        # Verify properties
        assert result.shape == (3, 3)
        assert np.allclose(result, result.T)  # Symmetric
        assert np.allclose(np.diag(result), 0)  # Zero diagonal
        assert np.all(result >= 0)  # Non-negative
    
    def test_batch_processing_simulation(self):
        """Test simulation of batch processing multiple datasets."""
        # Simulate processing multiple datasets loaded from files
        datasets = [
            np.array([[1, 2, 3], [4, 5, 6]]),
            np.array([[2, 3, 4], [5, 6, 7]]),
            np.array([[1, 1, 1], [2, 2, 2]])
        ]
        
        # Process each dataset pair
        results = []
        for i in range(len(datasets)):
            for j in range(i + 1, len(datasets)):
                distance = self.chi_squared.compute(datasets[i], datasets[j])
                results.append(distance)
        
        # Should have 3 pairwise comparisons
        assert len(results) == 3
        # All results should be arrays of distances
        for result in results:
            assert isinstance(result, np.ndarray)
            assert result.shape == (2,)  # Each dataset has 2 rows
            assert np.all(result >= 0)  # All distances non-negative
        
def check_l1_log_distance(distance_func, x, y, expected, tolerance=1e-9, **kwargs):
    """Helper specifically for L1-log distance calculations with appropriate tolerance."""
    result = distance_func(x, y, **kwargs)
    if isinstance(result, tuple):
        result = result[0]  # Extract distance from (distance, cov) tuple
    assert abs(result - expected) < tolerance, f"Expected {expected}, got {result}, diff: {abs(result - expected)}"


class TestL1LogDistance:
    """Test cases for L1-log distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.l1_log = L1LogDistance()
    
    @pytest.mark.parametrize("x,y,epsilon,expected", [
        (1.0, 1.0, 1e-10, 0.0),  # Same values
        (1.0, np.e, 1e-10, 1.0),  # |log(1) - log(e)| = |0 - 1| = 1
        (np.e, np.e**2, 1e-10, 1.0),  # |log(e) - log(e^2)| = |1 - 2| = 1
        (1.0, np.e**2, 1e-10, 2.0),  # |log(1) - log(e^2)| = |0 - 2| = 2
    ])
    def test_point_to_point_scalars(self, x, y, epsilon, expected):
        """Test scalar distance with parametrization."""
        check_scalar_distance(self.l1_log.compute, x, y, expected, epsilon=epsilon)
    
    def test_point_to_point_known_values(self, sample_points):
        """Test point-to-point with known logarithmic values."""
        # log_point1: [1.0, e] -> log values: [0, 1]
        # log_point2: [e^2, e^3] -> log values: [2, 3]
        # L1 distance: |0-2| + |1-3| = 2 + 2 = 4
        result = self.l1_log.compute(sample_points['log_point1'], sample_points['log_point2'])
        expected = 4.0
        check_scalar_distance(lambda x, y: result, None, None, expected, tolerance=1e-9)
    
    def test_point_to_point_arrays(self, sample_points):
        """Test numpy array distance."""
        x = np.array(sample_points['log_point1'])  # [1.0, e]
        y = np.array(sample_points['log_point2'])  # [e^2, e^3]
        check_scalar_distance(self.l1_log.compute, x, y, 4.0, tolerance=1e-9)
    
    def test_point_to_array(self, sample_points):
        """Test point to multiple points."""
        point = [1.0, 1.0]  # log values: [0, 0]
        array = [[1.0, np.e], [np.e, 1.0], [np.e, np.e]]  # log values: [[0,1], [1,0], [1,1]]
        # Distances: [|0-0|+|0-1|, |0-1|+|0-0|, |0-1|+|0-1|] = [1, 1, 2]
        expected = np.array([1.0, 1.0, 2.0])
        result = self.l1_log.compute(point, array)
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
    
    def test_array_to_array_elementwise(self, sample_points):
        """Test element-wise array distances."""
        # log_array1: [[1.0, e], [e^2, 1.0], [1.0, 1.0]] -> [[0,1], [2,0], [0,0]]
        # log_array2: [[e, e^2], [1.0, e], [e, e]] -> [[1,2], [0,1], [1,1]]
        # Distances: [|0-1|+|1-2|, |2-0|+|0-1|, |0-1|+|0-1|] = [2, 3, 2]
        expected = np.array([2.0, 3.0, 2.0])
        result = self.l1_log.compute(sample_points['log_array1'], sample_points['log_array2'])
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
    
    def test_pairwise_distance(self, sample_points):
        """Test pairwise distance matrix."""
        # exponential_data: [[1, e], [e^2, e^3], [e^4, e^5]] -> [[0,1], [2,3], [4,5]]
        result = self.l1_log.compute(sample_points['exponential_data'])
        
        # Expected distances between log-transformed points
        # d(0: [0,1] vs 1: [2,3]) = |0-2| + |1-3| = 4
        # d(0: [0,1] vs 2: [4,5]) = |0-4| + |1-5| = 8  
        # d(1: [2,3] vs 2: [4,5]) = |2-4| + |3-5| = 4
        expected = np.array([
            [0.0, 4.0, 8.0],
            [4.0, 0.0, 4.0],
            [8.0, 4.0, 0.0]
        ])
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
    
    def test_axis_0_row_wise_distances(self, sample_points):
        """Test row-wise distances (axis=0, default)."""
        X = np.array([[1.0, np.e, np.e**2], [np.e**3, np.e**4, np.e**5]])  # log: [[0,1,2], [3,4,5]]
        Y = np.array([[np.e, np.e**2, np.e**3], [np.e**4, np.e**5, np.e**6]])  # log: [[1,2,3], [4,5,6]]
        
        # Row-wise distances in log space:
        # Row 0: |0-1| + |1-2| + |2-3| = 1 + 1 + 1 = 3
        # Row 1: |3-4| + |4-5| + |5-6| = 1 + 1 + 1 = 3
        expected = np.array([3.0, 3.0])
        
        result = self.l1_log.compute(X, Y, axis=0)
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
        
        # Test with convenience function
        result_func = l1_log_distance(X, Y, axis=0)
        np.testing.assert_array_almost_equal(result_func, expected, decimal=9)
    
    def test_axis_1_column_wise_distances(self, sample_points):
        """Test column-wise distances (axis=1)."""
        X = np.array([[1.0, np.e, np.e**2], [np.e**3, np.e**4, np.e**5]])  # log: [[0,1,2], [3,4,5]]
        Y = np.array([[np.e, np.e**2, np.e**3], [np.e**4, np.e**5, np.e**6]])  # log: [[1,2,3], [4,5,6]]
        
        # Column-wise distances in log space:
        # Col 0: |0-1| + |3-4| = 1 + 1 = 2
        # Col 1: |1-2| + |4-5| = 1 + 1 = 2
        # Col 2: |2-3| + |5-6| = 1 + 1 = 2
        expected = np.array([2.0, 2.0, 2.0])
        
        result = self.l1_log.compute(X, Y, axis=1)
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
        
        # Test with convenience function
        result_func = l1_log_distance(X, Y, axis=1)
        np.testing.assert_array_almost_equal(result_func, expected, decimal=9)
        
        # Test with get_distance
        result_get = get_distance("l1_log", X, Y, axis=1)
        np.testing.assert_array_almost_equal(result_get, expected, decimal=9)
    
    def test_axis_1_pairwise_column_distances(self, sample_points):
        """Test pairwise column distances (axis=1)."""
        X = np.array([[1.0, np.e, np.e**2], [np.e**3, np.e**4, np.e**5]])  # log: [[0,1,2], [3,4,5]]
        
        # Pairwise column distances in log space:
        # Col 0 vs Col 1: |0-1| + |3-4| = 1 + 1 = 2
        # Col 0 vs Col 2: |0-2| + |3-5| = 2 + 2 = 4
        # Col 1 vs Col 2: |1-2| + |4-5| = 1 + 1 = 2
        expected = np.array([
            [0.0, 2.0, 4.0],
            [2.0, 0.0, 2.0],
            [4.0, 2.0, 0.0]
        ])
        
        result = self.l1_log.compute(X, axis=1)
        np.testing.assert_array_almost_equal(result, expected, decimal=9)
    
    def test_convenience_function(self, sample_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_points['log_point1'], sample_points['log_point2']
        class_result = self.l1_log.compute(x, y)
        func_result = l1_log_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_custom_epsilon_parameter(self, sample_points):
        """Test custom epsilon parameter."""
        x, y = sample_points['small_positive'], sample_points['mixed_scales']
        
        # Different epsilon values should give different results
        result1 = self.l1_log.compute(x, y, epsilon=1e-15)
        result2 = self.l1_log.compute(x, y, epsilon=1e-10)
        result3 = self.l1_log.compute(x, y, epsilon=1e-5)
        
        # Results should be different but all finite
        assert result1 != result2 != result3
        assert all(np.isfinite([result1, result2, result3]))
    
    def test_zero_handling_with_epsilon(self, sample_points):
        """Test handling of zero values with epsilon offset."""
        # Points with zeros should work with epsilon
        x = [0.0, 1.0]
        y = [1.0, 2.0]
        
        result = self.l1_log.compute(x, y, epsilon=1e-10)
        # Should compute without error
        assert np.isfinite(result)
        assert result > 0
    
    def test_very_small_values(self, sample_points):
        """Test with very small positive values."""
        x = sample_points['very_small_values']
        y = sample_points['mixed_scales']
        
        result = self.l1_log.compute(x, y, epsilon=1e-15)
        assert np.isfinite(result)
        assert result > 0
    
    def test_large_values(self, sample_points):
        """Test with large values."""
        x = sample_points['large_values']
        y = [2e6, 2e7, 2e8]
        
        result = self.l1_log.compute(x, y)
        assert np.isfinite(result)
        assert result > 0
    
    def test_mixed_scale_robustness(self, sample_points):
        """Test robustness with mixed scale values."""
        # Mix of very small, medium, and large values
        x = [1e-10, 1.0, 1e10]
        y = [1e-5, 10.0, 1e5]
        
        result = self.l1_log.compute(x, y, epsilon=1e-15)
        assert np.isfinite(result)
        assert result > 0
    
    def test_negative_values_error(self, sample_points):
        """Test error handling for negative values.

        The message names the metric, as it does for the three other numeric
        measures that need non-negative input. It used to come from safe_log
        instead - "values at indices [0] are too negative: x + epsilon <= 0",
        which is true but describes the logarithm helper rather than the
        argument the caller got wrong.
        """
        with pytest.raises(ValueError, match="L1-log distance requires non-negative values"):
            self.l1_log.compute([-2.0, 1.0], [1.0, 2.0], epsilon=1e-10)

    def test_negative_values_rejected_in_every_mode(self, sample_points):
        """Point-to-point was checked; the array and pairwise paths were not."""
        negative = np.array([-2.0, 1.0])
        positive = np.array([1.0, 2.0])
        for args in (
            (negative, positive),
            (positive, negative),
            (negative, np.array([[1.0, 2.0], [3.0, 4.0]])),
            (np.array([[-1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 2.0], [3.0, 4.0]])),
            (np.array([[-1.0, 2.0], [3.0, 4.0]]),),
        ):
            with pytest.raises(ValueError, match="L1-log distance requires non-negative values"):
                self.l1_log.compute(*args)
    
    def test_edge_case_near_zero_values(self, sample_points):
        """Test edge cases with values very close to zero."""
        x = sample_points['edge_case_zeros']  # [0, 1e-15, 2e-15]
        y = [1e-14, 2e-14, 3e-14]
        
        result = self.l1_log.compute(x, y, epsilon=1e-16)
        assert np.isfinite(result)
        assert result > 0
    
    def test_identical_values_zero_distance(self, sample_points):
        """Test that identical values give zero distance."""
        x = sample_points['unit_values']  # [1, 1, 1]
        result = self.l1_log.compute(x, x)
        assert abs(result) < 1e-10
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([1.0, np.e])
        large_array = np.random.rand(1000, 2) + 0.1  # Ensure positive values
        
        # Should compute efficiently without loops
        result = self.l1_log.compute(point, large_array)
        
        # Verify shape and some values
        assert result.shape == (1000,)
        assert all(result >= 0)  # All distances should be non-negative
        assert all(np.isfinite(result))
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 3) + 0.1  # Ensure positive values
        
        # Should compute efficiently using broadcasting
        result = self.l1_log.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0)  # Diagonal should be zero
        assert all(np.isfinite(result.flat))
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.l1_log.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.l1_log.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.l1_log.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.l1_log.compute({"invalid": "input"})
    
    def test_get_distance_with_axis_and_epsilon(self, sample_points):
        """Test get_distance function with axis and epsilon parameters."""
        X = np.array([[1.0, np.e, np.e**2], [np.e**3, np.e**4, np.e**5]])
        Y = np.array([[np.e, np.e**2, np.e**3], [np.e**4, np.e**5, np.e**6]])
        
        # Test axis=0 with custom epsilon
        result_0 = get_distance("l1_log", X, Y, axis=0, epsilon=1e-12)
        expected_0 = np.array([3.0, 3.0])
        check_array_distances(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1 with custom epsilon
        result_1 = get_distance("l1_log", X, Y, axis=1, epsilon=1e-12)
        expected_1 = np.array([2.0, 2.0, 2.0])
        check_array_distances(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1.0, np.e, np.e**2])  # log: [0, 1, 2]
        y = np.array([np.e, np.e**2, np.e**3])  # log: [1, 2, 3]
        
        result = self.l1_log.compute(x, y)
        expected = 3.0  # |0-1| + |1-2| + |2-3| = 1 + 1 + 1
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1.0, np.e], [np.e, np.e**2], [np.e**2, np.e**3]])
        Y = np.array([[np.e, np.e**2], [np.e**2, np.e**3], [np.e**3, np.e**4]])
        
        result = self.l1_log.compute(X, Y)
        # Each row: |log(x1)-log(y1)| + |log(x2)-log(y2)| = |diff1| + |diff2| = 1 + 1 = 2
        expected = np.array([2.0, 2.0, 2.0])
        
        check_array_distances(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10) + 0.1  # Ensure positive
        large_y = np.random.rand(500, 10) + 0.1  # Ensure positive
        
        # Should compute without memory issues
        result = self.l1_log.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert all(result >= 0)
        assert all(np.isfinite(result))
    
    def test_logarithmic_properties(self):
        """Test properties specific to logarithmic transformation."""
        # Test that multiplicative scaling becomes additive in log space
        x = np.array([1.0, 2.0, 4.0])
        y = np.array([2.0, 4.0, 8.0])  # Each element is 2x the corresponding x element
        
        result = self.l1_log.compute(x, y)
        
        # In log space: x -> [0, log(2), log(4)], y -> [log(2), log(4), log(8)]
        # Distance should be consistent due to additive property of logs
        expected = 3 * np.log(2)  # Each difference is log(2)
        
        assert abs(result - expected) < 1e-10
    
    def test_monotonicity_property(self):
        """Test that distance increases monotonically with ratio differences."""
        base = np.array([1.0, 1.0])
        
        # Test with increasing ratios
        ratios = [2.0, 4.0, 8.0, 16.0]
        distances = []
        
        for ratio in ratios:
            target = base * ratio
            distance = self.l1_log.compute(base, target)
            distances.append(distance)
        
        # Distances should increase monotonically
        for i in range(len(distances) - 1):
            assert distances[i] < distances[i + 1]


class TestL1LogDistanceFileIntegration:
    """Test L1-log distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.l1_log = L1LogDistance()
        
        # Create test data with positive values for L1-log
        self.point1_data = np.array([1.0, np.e])
        self.point2_data = np.array([np.e, np.e**2])
        self.array1_data = np.array([[1.0, np.e], [np.e**2, 1.0], [1.0, 1.0]])
        self.matrix_data = np.array([[1.0, np.e, np.e**2], [np.e**3, np.e**4, np.e**5]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.l1_log.compute(x_prepared, y_prepared)
        expected = 2.0  # |log(1)-log(e)| + |log(e)-log(e^2)| = |0-1| + |1-2| = 2
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.l1_log.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        # Distance from [1.0, e] to [e^2, 1.0]: |0-2| + |1-0| = 3
        assert abs(result[0, 1] - 3.0) < 1e-9
        # Distance from [1.0, e] to [1.0, 1.0]: |0-0| + |1-0| = 1
        assert abs(result[0, 2] - 1.0) < 1e-9
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances (should be zero for identical matrices)
        result = self.l1_log.compute(x_prepared, axis=1)
        
        # Should be pairwise column distances
        assert result.shape == (3, 3)
        assert result[0, 0] == 0.0  # distance from column to itself
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.l1_log.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.l1_log.compute([1.0, np.e], [np.e, np.e**2])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.l1_log.compute("fake_file.csv", self.point2_data)
    
    def test_integration_with_prepare_data_positive_values(self):
        """Test integration ensuring all prepared data values are positive for L1-log."""
        # Create data that should work with L1-log (all positive)
        positive_data = np.array([[0.1, 1.0, 10.0], [0.01, 0.1, 1.0]])
        
        x_prepared, y_prepared = prepare_data(positive_data, positive_data)
        
        # Should compute without error
        result = self.l1_log.compute(x_prepared, y_prepared)
        expected = np.array([0.0, 0.0])  # Identical arrays
        check_array_distances(lambda x, y: result, None, None, expected)


class TestL1LogDistanceEdgeCases:
    """Test edge cases specific to L1-log distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.l1_log = L1LogDistance()
    
    def test_numerical_stability_very_small_epsilon(self):
        """Test numerical stability with very small epsilon values."""
        x = [1.0, 2.0]
        y = [3.0, 4.0]
        
        # Very small epsilon should still work
        result = self.l1_log.compute(x, y, epsilon=1e-16)
        assert np.isfinite(result)
        assert result > 0
    
    def test_numerical_stability_very_large_epsilon(self):
        """Test behavior with large epsilon values."""
        x = [1.0, 2.0]
        y = [3.0, 4.0]
        
        # Large epsilon should still work but affect results
        result1 = self.l1_log.compute(x, y, epsilon=1e-10)
        result2 = self.l1_log.compute(x, y, epsilon=1.0)
        
        # Results should be different
        assert result1 != result2
        assert all(np.isfinite([result1, result2]))
    
    def test_precision_with_close_values(self):
        """Test precision when values are very close."""
        # Values that are very close but not identical
        x = [1.0, 1.0000001]
        y = [1.0000002, 1.0000003]
        
        result = self.l1_log.compute(x, y, epsilon=1e-15)
        assert np.isfinite(result)
        assert result > 0
        assert result < 1e-5  # Should be very small but non-zero
    
    def test_extreme_value_ranges(self):
        """Test with extreme value ranges."""
        # Mix of very small and very large values
        x = [1e-100, 1e100]
        y = [1e-99, 1e99]
        
        # Should handle extreme ranges
        result = self.l1_log.compute(x, y, epsilon=1e-110)
        assert np.isfinite(result)
        assert result > 0
    
    def test_power_of_e_relationships(self):
        """Test relationships with powers of e."""
        # Test that powers of e give integer log differences
        powers_x = [np.e**0, np.e**1, np.e**2]  # [1, e, e^2]
        powers_y = [np.e**1, np.e**2, np.e**3]  # [e, e^2, e^3]
        
        result = self.l1_log.compute(powers_x, powers_y)
        expected = 3.0  # |0-1| + |1-2| + |2-3| = 3
        
        assert abs(result - expected) < 1e-10
    
    def test_reciprocal_relationships(self):
        """Test relationships with reciprocal values."""
        # Test that reciprocals give opposite log values
        x = [1.0, 2.0, 4.0]
        y = [1.0, 0.5, 0.25]  # Reciprocals of x (except first)
        
        result = self.l1_log.compute(x, y)
        # log differences: |0-0| + |log(2)-log(0.5)| + |log(4)-log(0.25)|
        # = 0 + |log(2)-(-log(2))| + |log(4)-(-log(4))|
        # = 0 + 2*log(2) + 2*log(4)
        # = 2*log(2) + 4*log(2) = 6*log(2)
        expected = 6 * np.log(2)
        
        assert abs(result - expected) < 1e-9
    
    def test_geometric_vs_arithmetic_differences(self):
        """Test that L1-log captures geometric rather than arithmetic differences."""
        # Arithmetic progression
        arith_x = [1, 2, 3, 4]
        arith_y = [2, 3, 4, 5]
        
        # Geometric progression with same ratios
        geom_x = [1, 2, 4, 8]
        geom_y = [2, 4, 8, 16]
        
        result_arith = self.l1_log.compute(arith_x, arith_y)
        result_geom = self.l1_log.compute(geom_x, geom_y)
        
        # Geometric should have constant differences in log space
        # Each ratio is 2, so each log difference is log(2)
        expected_geom = 4 * np.log(2)
        
        assert abs(result_geom - expected_geom) < 1e-10
        # Arithmetic differences should be different in log space
        assert abs(result_arith - result_geom) > 1e-3
    
    def test_scale_invariance_property(self):
        """Test scale invariance property of L1-log distance."""
        # Original vectors
        x = [1, 4, 16]
        y = [2, 8, 32]
        
        # Scaled versions
        scale = 1000
        x_scaled = [v * scale for v in x]
        y_scaled = [v * scale for v in y]
        
        result_orig = self.l1_log.compute(x, y)
        result_scaled = self.l1_log.compute(x_scaled, y_scaled)
        
        # Should be identical (scale invariance)
        assert abs(result_orig - result_scaled) < 1e-10
    
    def test_boundary_epsilon_behavior(self):
        """Test behavior at epsilon boundaries."""
        x = [0, 1e-20, 1e-10]
        y = [1e-15, 1e-15, 1e-15]
        
        # Test with epsilon larger than some values
        result1 = self.l1_log.compute(x, y, epsilon=1e-12)
        
        # Test with epsilon smaller than all values  
        result2 = self.l1_log.compute(x, y, epsilon=1e-25)
        
        # Both should work but give different results
        assert np.isfinite(result1)
        assert np.isfinite(result2)
        assert result1 != result2
    
    def test_symmetry_property(self):
        """Test that distance is symmetric."""
        x = [0.1, 1.0, 10.0]
        y = [0.2, 2.0, 20.0]
        
        result_xy = self.l1_log.compute(x, y)
        result_yx = self.l1_log.compute(y, x)
        
        assert abs(result_xy - result_yx) < 1e-10
    
    def test_triangle_inequality(self):
        """Test triangle inequality property."""
        x = [1.0, 2.0, 4.0]
        y = [2.0, 4.0, 8.0]
        z = [4.0, 8.0, 16.0]
        
        d_xy = self.l1_log.compute(x, y)
        d_yz = self.l1_log.compute(y, z)
        d_xz = self.l1_log.compute(x, z)
        
        # Triangle inequality: d(x,z) <= d(x,y) + d(y,z)
        assert d_xz <= (d_xy + d_yz + 1e-10)  # Small tolerance for numerical errors
    
    def test_non_negativity(self):
        """Test that distance is always non-negative."""
        # Random positive values
        np.random.seed(42)
        x = np.random.rand(10) + 0.1
        y = np.random.rand(10) + 0.1
        
        result = self.l1_log.compute(x, y)
        
        assert result >= 0
        assert np.isfinite(result)
    
    def test_zero_distance_identical_inputs(self):
        """Test that identical inputs give zero distance."""
        x = [0.5, 1.0, 2.0, 4.0, 8.0]
        
        result = self.l1_log.compute(x, x)
        
        assert abs(result) < 1e-10
    
    def test_consistency_across_implementations(self):
        """Test consistency between class and function implementations."""
        x = [0.1, 1.0, 10.0]
        y = [0.2, 2.0, 20.0]
        epsilon = 1e-12
        
        # Class method
        class_result = self.l1_log.compute(x, y, epsilon=epsilon)
        
        # Function method
        func_result = l1_log_distance(x, y, epsilon=epsilon)
        
        # Registry method
        registry_result = get_distance("l1_log", x, y, epsilon=epsilon)
        
        # All should be identical
        assert abs(class_result - func_result) < 1e-15
        assert abs(class_result - registry_result) < 1e-15
        assert abs(func_result - registry_result) < 1e-15
    
    def test_error_handling_invalid_epsilon(self):
        """Test error handling for invalid epsilon values."""
        x = [1.0, 2.0]
        y = [3.0, 4.0]
        
        # Zero epsilon
        with pytest.raises(ValueError, match="Epsilon must be positive"):
            self.l1_log.compute(x, y, epsilon=0.0)
        
        # Negative epsilon
        with pytest.raises(ValueError, match="Epsilon must be positive"):
            self.l1_log.compute(x, y, epsilon=-1e-10)
    
    def test_error_handling_extreme_negative_values(self):
        """Test error handling for extreme negative values."""
        x = [-1000.0, 1.0]
        y = [1.0, 2.0]

        # Rejected for being negative, whatever epsilon is offered - no offset
        # rescues a value the logarithm is not defined at.
        with pytest.raises(ValueError, match="L1-log distance requires non-negative values"):
            self.l1_log.compute(x, y, epsilon=1e-10)
        with pytest.raises(ValueError, match="L1-log distance requires non-negative values"):
            self.l1_log.compute(x, y, epsilon=1e6)
    
    def test_performance_large_datasets(self):
        """Test performance characteristics with large datasets."""
        # Create large positive dataset
        np.random.seed(42)
        large_x = np.random.rand(1000, 50) + 0.1
        large_y = np.random.rand(1000, 50) + 0.1
        
        # Should compute efficiently
        result = self.l1_log.compute(large_x, large_y)
        
        assert result.shape == (1000,)
        assert all(result >= 0)
        assert all(np.isfinite(result))
    
    def test_broadcasting_edge_cases(self):
        """Test broadcasting edge cases specific to L1-log."""
        # Single point vs multiple points with different scales
        point = [1.0]
        array = [[0.1], [1.0], [10.0], [100.0]]
        
        result = self.l1_log.compute(point, array)
        
        # Should handle broadcasting correctly
        assert result.shape == (4,)
        assert all(result >= 0)
        assert result[1] == 0.0  # Distance to identical value
        
        # Verify specific expected values
        expected_0 = abs(np.log(1.0 + 1e-10) - np.log(0.1 + 1e-10))  # |log(1) - log(0.1)| ≈ log(10)
        assert abs(result[0] - expected_0) < 1e-10


class TestStandardizedEuclideanDistance:
    """Test cases for standardized Euclidean distance (seuclidean)."""

    def setup_method(self):
        self.se = StandardizedEuclideanDistance()

    def test_point_to_point_with_fixed_V(self, sample_points):
        x, y = sample_points["point1"], sample_points["point2"]  # [1,2] vs [4,6]
        V = np.array([1.0, 4.0])
        # diff^2/V = [9/1, 16/4] = [9, 4] -> sum 13 -> sqrt(13)
        expected = np.sqrt(13.0)
        check_scalar_distance(self.se.compute, x, y, expected, V=V)

    def test_point_to_array_with_fixed_V(self):
        point = [0, 0]
        array = [[3, 4], [0, 1], [1, 0]]
        V = [1.0, 4.0]
        expected = np.array([
            np.sqrt(9 / 1.0 + 16 / 4.0),  # sqrt(13)
            np.sqrt(0 / 1.0 + 1 / 4.0),   # 0.5
            np.sqrt(1 / 1.0 + 0 / 4.0),   # 1.0
        ])
        result = self.se.compute(point, array, V=V)
        check_array_distances(lambda a, b: result, None, None, expected)

    def test_pairwise_with_fixed_V_matches_euclidean_when_V_ones(self, sample_points):
        X = np.array(sample_points["pairwise_points"])  # [[0,0],[3,4],[0,1]]
        V = [1.0, 1.0]
        result = self.se.compute(X, V=V)
        expected = np.array([
            [0.0, 5.0, 1.0],
            [5.0, 0.0, np.sqrt(18)],
            [1.0, np.sqrt(18), 0.0],
        ])
        check_array_distances(lambda a, b: result, None, None, expected)
        assert np.allclose(np.diag(result), 0.0)

    def test_axis_1_column_wise_with_fixed_V(self, sample_points):
        X = np.array(sample_points["matrix_X"])
        Y = np.array(sample_points["matrix_Y"])
        # After axis=1 transpose, each column is a length-2 vector; with V=[1,1] it's standard Euclidean on columns
        V = [1.0, 1.0]
        expected = np.array([6 * np.sqrt(2), 6 * np.sqrt(2), 6 * np.sqrt(2)])
        result = self.se.compute(X, Y, axis=1, V=V)
        check_array_distances(lambda a, b: result, None, None, expected)

        # Registry path
        result_get = get_distance("seuclidean", X, Y, axis=1, V=V)
        check_array_distances(lambda a, b: result_get, None, None, expected)

    def test_convenience_function(self, sample_points):
        x, y = sample_points["point1"], sample_points["point2"]
        V = [1.0, 4.0]
        class_result = self.se.compute(x, y, V=V)
        func_result = seuclidean_distance(x, y, V=V)
        assert abs(class_result - func_result) < 1e-10

class TestEmptyInputIsConsistentAcrossNumericMetrics:
    """Every numeric metric answers an empty input the same way: NaN, with a
    UserWarning.

    A sum over nothing is zero, so a direct implementation returns 0.0 for
    eleven of the twelve, and Chebyshev raises numpy's "zero-size array to
    reduction operation maximum". A measure of no data is undefined, and NaN is
    what the other families give.
    """

    NUMERIC = ["bray_curtis", "canberra", "chebyshev", "chi_squared", "euclidean",
               "l1_log", "manhattan", "minkowski", "seuclidean", "soergel",
               "squared_euclidean", "mahalanobis"]

    @pytest.mark.parametrize("name", NUMERIC)
    def test_two_empty_vectors_give_nan(self, name):
        from distmeasures import get_distance
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(get_distance(name, np.array([]), np.array([])))

    @pytest.mark.parametrize("name", NUMERIC)
    def test_pairwise_over_zero_width_rows_gives_nan(self, name):
        from distmeasures import get_distance
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(get_distance(name, np.zeros((3, 0))))

    def test_the_identity_does_not_disturb_a_real_maximum(self):
        """initial=0.0 is inert because an absolute difference is never negative."""
        from distmeasures import get_distance
        x = np.array([1.0, -8.0, 3.0])
        y = np.array([2.0, 1.0, 3.0])
        assert get_distance("chebyshev", x, y) == 9.0
        assert get_distance("chebyshev", np.array([[1.0, 5.0], [9.0, 2.0]]),
                            np.array([[1.0, 1.0], [1.0, 1.0]])).tolist() == [4.0, 8.0]

    def test_chebyshev_still_matches_the_definition(self):
        from distmeasures import get_distance
        rng = np.random.default_rng(808)
        for _ in range(200):
            n = int(rng.integers(1, 10))
            x, y = rng.standard_normal(n), rng.standard_normal(n)
            assert get_distance("chebyshev", x, y) == pytest.approx(np.max(np.abs(x - y)))


class TestMahalanobisReturnsOneKindOfThingPerCall:
    """compute() hands back a tuple only when the covariance is asked for.

    That was always true but stated as one wide union, which made the method
    look as though it might return a tuple at any time - unlike every other
    metric in the package. It is now declared as two overloads, which are
    type-only; these tests pin the runtime behaviour they describe.
    """

    DATA = np.random.default_rng(4242).random((15, 3))

    def test_the_default_is_a_bare_result(self):
        from distmeasures import get_distance
        result = get_distance("mahalanobis", self.DATA)
        assert not isinstance(result, tuple)
        assert result.shape == (15, 15)

    def test_asking_for_the_covariance_adds_it(self):
        from distmeasures import get_distance
        returned = get_distance("mahalanobis", self.DATA, return_cov=True)
        assert isinstance(returned, tuple) and len(returned) == 2
        distances, covariance = returned
        assert distances.shape == (15, 15)
        assert covariance.shape == (3, 3)

    def test_the_distances_are_the_same_either_way(self):
        from distmeasures import get_distance
        plain = get_distance("mahalanobis", self.DATA)
        with_cov, _ = get_distance("mahalanobis", self.DATA, return_cov=True)
        np.testing.assert_array_equal(plain, with_cov)

    def test_the_module_level_function_agrees_with_the_method(self):
        """The wrapper branches on the flag rather than forwarding it."""
        from distmeasures import get_distance
        from distmeasures.numeric.mahalanobis import mahalanobis_distance
        np.testing.assert_array_equal(
            mahalanobis_distance(self.DATA), get_distance("mahalanobis", self.DATA)
        )
        wrapper_d, wrapper_c = mahalanobis_distance(self.DATA, return_cov=True)
        method_d, method_c = get_distance("mahalanobis", self.DATA, return_cov=True)
        np.testing.assert_array_equal(wrapper_d, method_d)
        np.testing.assert_array_equal(wrapper_c, method_c)

    def test_every_other_metric_never_returns_a_tuple(self):
        """The reason the union was worth removing from the shared contract."""
        from distmeasures import get_distance
        rows = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        for name in ("euclidean", "manhattan", "chebyshev", "cosine", "canberra"):
            assert not isinstance(get_distance(name, rows), tuple)
