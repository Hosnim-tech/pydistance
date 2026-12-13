# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for Angular distance metrics and similarities"""

import pytest
import numpy as np
from distmeasures.angular import *
from distmeasures import get_distance
from distmeasures.io import prepare_data


# Shared test fixtures and helper functions
@pytest.fixture
def sample_angular_points():
    """Sample points for testing angular metrics."""
    return {
        # Basic directional vectors
        'point1': [1, 0],
        'point2': [0, 1],
        'point3': [1, 1],
        'point4': [0, 0],  # Zero vector
        'point5': [-1, 0],  # Opposite direction to point1
        'identical': [3, 4],
        'identical_normalized': [0.6, 0.8],  # Same direction as identical, unit length
        
        # Arrays for batch testing
        'array1': [[1, 0], [0, 1], [1, 1]],
        'array2': [[0, 1], [1, 0], [-1, -1]],
        'pairwise_points': [[1, 0], [0, 1], [1, 1]],
        
        # Matrices for axis testing
        'matrix_X': [[1, 2, 3], [4, 5, 6]],  # 2x3 matrix for axis testing
        'matrix_Y': [[7, 8, 9], [1, 1, 1]],  # 2x3 matrix for axis testing
        
        # Special geometric relationships
        'orthogonal_vectors': [[1, 0], [0, 1]],  # 90 degrees apart
        'parallel_vectors': [[1, 2], [2, 4]],  # Same direction, different magnitude
        'antiparallel_vectors': [[1, 2], [-1, -2]],  # Opposite directions
        'acute_angle_vectors': [[1, 0], [1, 1]],  # 45 degrees apart
        'obtuse_angle_vectors': [[1, 1], [-1, 0]],  # 135 degrees apart
        
        # Edge cases
        'zero_points': [[0, 0], [0, 1], [1, 0]],  # For zero vector handling
        'negative_point': [-1, 2],
        'negative_array': [[-1, 2], [3, -4]],
        'all_negative': [[-1, -2], [-3, -4]],  # All negative components
        
        # Different magnitudes (should not affect angular metrics)
        'large_magnitude': [[1000, 2000], [3000, 4000]],
        'small_magnitude': [[0.001, 0.002], [0.003, 0.004]],
        'mixed_magnitudes': [[1, 1], [1000, 1000]],  # Same angle, very different magnitudes
        
        # Pre-normalized vectors
        'normalized_vectors': [[0.6, 0.8], [0.8, 0.6]],  # Unit vectors
        'unit_vectors_2d': [[1, 0], [0, 1], [-1, 0], [0, -1]],  # Cardinal directions
        'unit_vectors_3d': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],  # 3D unit vectors
        
        # High dimensional data
        'high_dimensional': np.random.rand(10, 50),
        'high_dim_normalized': np.random.rand(5, 100),
        
        # Mixed signs and special patterns
        'mixed_signs': [[1, -1], [-1, 1]],
        'diagonal_pattern': [[1, 1, 1], [2, 2, 2], [-1, -1, -1]],
        
        # Perfect correlations (for testing relationships)
        'perfect_positive_corr': [[1, 2], [2, 4], [3, 6]],  # All same direction
        'perfect_negative_corr': [[1, 2], [-1, -2], [2, 4]],  # Mixed directions
        
        # Numerical edge cases
        'very_small_values': [[1e-10, 1e-9], [1e-8, 1e-7]],
        'very_large_values': [[1e8, 1e9], [1e10, 1e11]],
        'mixed_scales': [[1e-5, 1], [1000, 1e-3]],
        
        # Common geometric angles (in 2D for easy verification)
        'angle_30_deg': [np.sqrt(3), 1],  # 30 degrees from x-axis
        'angle_45_deg': [1, 1],           # 45 degrees from x-axis
        'angle_60_deg': [1, np.sqrt(3)],  # 60 degrees from x-axis
        'angle_90_deg': [0, 1],           # 90 degrees from x-axis
        'angle_120_deg': [-1, np.sqrt(3)], # 120 degrees from x-axis
        'angle_180_deg': [-1, 0],         # 180 degrees from x-axis
    }


def check_scalar_metric(metric_func, x, y, expected, tolerance=1e-10, **kwargs):
    """Helper to check scalar metric calculation."""
    result = metric_func(x, y, **kwargs)
    if isinstance(result, tuple):
        result = result[0]  # Extract metric from (metric, extra) tuple
    if np.isnan(expected):
        assert np.isnan(result), f"Expected NaN, got {result}"
        return
    assert abs(result - expected) < tolerance, f"Expected {expected}, got {result}"


def check_array_metrics(metric_func, x, y, expected, tolerance=1e-10, **kwargs):
    """Helper to check array metric calculations."""
    result = metric_func(x, y, **kwargs)
    if isinstance(result, tuple):
        result = result[0]  # Extract metric from (metric, extra) tuple
    np.testing.assert_array_almost_equal(result, expected, decimal=10)


class TestCosineSimilarity:
    """Test cases for Cosine Similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.cosine = CosineSimilarity()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 1.0),  # Positive scalars (same sign)
        (0, 0, np.nan),  # A zero has no direction: undefined, NaN as in scipy
        (-1, 2, -1.0),  # Different signs: (-1*2)/(1*2) = -1.0
        (-1, -2, 1.0), # Both negative scalars: ((-1)*(-2))/(1*2) = 1.0
        (1.5, 3.5, 1.0),  # Positive scalars
        (-3, -5, 1.0),  # Both negative (same direction)
        (4, -2, -1.0)   # Different signs: (4*(-2))/(4*2) = -1.0
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar similarity with parametrization."""
        check_scalar_metric(self.cosine.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_angular_points):
        """Test list similarity."""
        # Orthogonal vectors should have cosine similarity = 0
        result = self.cosine.compute(sample_angular_points['point1'], sample_angular_points['point2'])
        check_scalar_metric(lambda x, y: result, None, None, 0.0)
        
        # Parallel vectors should have cosine similarity = 1
        result = self.cosine.compute(sample_angular_points['identical'], [6, 8])  # Same direction as [3, 4]
        check_scalar_metric(lambda x, y: result, None, None, 1.0)
        
        # Antiparallel vectors should have cosine similarity = -1
        result = self.cosine.compute(sample_angular_points['identical'], [-3, -4])  # Opposite direction
        check_scalar_metric(lambda x, y: result, None, None, -1.0)
    
    def test_point_to_point_arrays(self):
        """Test numpy array similarity."""
        # Test orthogonal vectors
        x = np.array([1, 0])
        y = np.array([0, 1])
        check_scalar_metric(self.cosine.compute, x, y, 0.0)
        
        # Test parallel vectors
        x = np.array([3, 4])
        y = np.array([6, 8])
        check_scalar_metric(self.cosine.compute, x, y, 1.0)
        
        # Test antiparallel vectors
        x = np.array([1, 1])
        y = np.array([-1, -1])
        check_scalar_metric(self.cosine.compute, x, y, -1.0)
    
    def test_zero_vector_handling(self, sample_angular_points):
        """Test proper handling of zero vectors."""
        zero_vec = sample_angular_points['point4']  # [0, 0]
        normal_vec = sample_angular_points['point1']  # [1, 0]
        
        # A zero vector has no direction, so its cosine is undefined: NaN
        result = self.cosine.compute(zero_vec, normal_vec)
        check_scalar_metric(lambda x, y: result, None, None, np.nan)
        
        # Two zero vectors: still undefined
        result = self.cosine.compute(zero_vec, zero_vec)
        check_scalar_metric(lambda x, y: result, None, None, np.nan)
    
    def test_point_to_array(self, sample_angular_points):
        """Test point to multiple points."""
        point = [1, 0]  # Unit vector along x-axis
        array = [[1, 0], [0, 1], [-1, 0], [0, -1]]  # Unit vectors in cardinal directions
        expected = np.array([1.0, 0.0, -1.0, 0.0])  # cos(0°, 90°, 180°, 270°)
        check_array_metrics(self.cosine.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_angular_points):
        """Test element-wise array similarities."""
        array1 = [[1, 0], [0, 1], [1, 1]]
        array2 = [[0, 1], [1, 0], [-1, -1]]
        expected = np.array([0.0, 0.0, -1.0])  # cos(90°), cos(90°), cos(180°)
        check_array_metrics(self.cosine.compute, array1, array2, expected)
    
    def test_pairwise_similarity(self, sample_angular_points):
        """Test pairwise similarity matrix."""
        points = [[1, 0], [0, 1], [1, 1]]  # x-axis, y-axis, diagonal
        result = self.cosine.compute(points)
        
        # Expected similarities
        expected = np.array([
            [1.0, 0.0, 1/np.sqrt(2)],           # [1,0] with each
            [0.0, 1.0, 1/np.sqrt(2)],           # [0,1] with each  
            [1/np.sqrt(2), 1/np.sqrt(2), 1.0]   # [1,1] with each
        ])
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_similarities(self, sample_angular_points):
        """Test row-wise similarities (axis=0, default)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_angular_points['matrix_Y'])  # [[7, 8, 9], [1, 1, 1]]
        
        # Row-wise similarities:
        # Row 0: cos_sim([1,2,3], [7,8,9]) = (1*7 + 2*8 + 3*9) / (||[1,2,3]|| * ||[7,8,9]||)
        # = (7 + 16 + 27) / (sqrt(14) * sqrt(194)) = 50 / sqrt(2716)
        # Row 1: cos_sim([4,5,6], [1,1,1]) = (4*1 + 5*1 + 6*1) / (||[4,5,6]|| * ||[1,1,1]||)
        # = 15 / (sqrt(77) * sqrt(3)) = 15 / sqrt(231)
        
        expected = np.array([
            50 / np.sqrt(2716),  # Row 0 similarity
            15 / np.sqrt(231)    # Row 1 similarity
        ])
        
        result = self.cosine.compute(X, Y, axis=0)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = cosine_similarity(X, Y, axis=0)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_similarities(self, sample_angular_points):
        """Test column-wise similarities (axis=1)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_angular_points['matrix_Y'])  # [[7, 8, 9], [1, 1, 1]]
        
        # Column-wise similarities:
        # Col 0: cos_sim([1,4], [7,1]) = (1*7 + 4*1) / (sqrt(17) * sqrt(50)) = 11 / sqrt(850)
        # Col 1: cos_sim([2,5], [8,1]) = (2*8 + 5*1) / (sqrt(29) * sqrt(65)) = 21 / sqrt(1885)
        # Col 2: cos_sim([3,6], [9,1]) = (3*9 + 6*1) / (sqrt(45) * sqrt(82)) = 33 / sqrt(3690)
        
        expected = np.array([
            11 / np.sqrt(850),   # Col 0 similarity
            21 / np.sqrt(1885),  # Col 1 similarity 
            33 / np.sqrt(3690)   # Col 2 similarity
        ])
        
        result = self.cosine.compute(X, Y, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = cosine_similarity(X, Y, axis=1)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("cosine", X, Y, axis=1)
        check_array_metrics(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_similarities(self, sample_angular_points):
        """Test pairwise column similarities (axis=1)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column similarities:
        # Col 0 vs Col 1: cos_sim([1,4], [2,5]) = (1*2 + 4*5) / (sqrt(17) * sqrt(29)) = 22 / sqrt(493)
        # Col 0 vs Col 2: cos_sim([1,4], [3,6]) = (1*3 + 4*6) / (sqrt(17) * sqrt(45)) = 27 / sqrt(765)
        # Col 1 vs Col 2: cos_sim([2,5], [3,6]) = (2*3 + 5*6) / (sqrt(29) * sqrt(45)) = 36 / sqrt(1305)
        
        expected = np.array([
            [1.0, 22/np.sqrt(493), 27/np.sqrt(765)],
            [22/np.sqrt(493), 1.0, 36/np.sqrt(1305)],
            [27/np.sqrt(765), 36/np.sqrt(1305), 1.0]
        ])
        
        result = self.cosine.compute(X, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_angular_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_angular_points['point1'], sample_angular_points['point2']
        class_result = self.cosine.compute(x, y)
        func_result = cosine_similarity(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_magnitude_invariance(self, sample_angular_points):
        """Test that cosine similarity is invariant to vector magnitude."""
        # Same direction, different magnitudes
        vec1 = [3, 4]
        vec2 = [300, 400]  # 100x larger
        vec3 = [0.03, 0.04]  # 100x smaller
        
        # All should have similarity = 1.0 (same direction)
        result1 = self.cosine.compute(vec1, vec1)
        result2 = self.cosine.compute(vec1, vec2)
        result3 = self.cosine.compute(vec1, vec3)
        
        check_scalar_metric(lambda x, y: result1, None, None, 1.0)
        check_scalar_metric(lambda x, y: result2, None, None, 1.0)
        check_scalar_metric(lambda x, y: result3, None, None, 1.0)
    
    def test_known_angles(self, sample_angular_points):
        """Test cosine similarity for known geometric angles."""
        # Unit vector along x-axis
        x_axis = [1, 0]
        
        # Test known angles
        angle_0 = [1, 0]      # 0 degrees: cos(0) = 1
        angle_45 = [1, 1]     # 45 degrees: cos(45) = 1/√2
        angle_90 = [0, 1]     # 90 degrees: cos(90) = 0
        angle_135 = [-1, 1]   # 135 degrees: cos(135) = -1/√2
        angle_180 = [-1, 0]   # 180 degrees: cos(180) = -1
        
        check_scalar_metric(self.cosine.compute, x_axis, angle_0, 1.0)
        check_scalar_metric(self.cosine.compute, x_axis, angle_45, 1.0/np.sqrt(2))
        check_scalar_metric(self.cosine.compute, x_axis, angle_90, 0.0)
        check_scalar_metric(self.cosine.compute, x_axis, angle_135, -1.0/np.sqrt(2))
        check_scalar_metric(self.cosine.compute, x_axis, angle_180, -1.0)
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([1.0, 0.0])
        large_array = np.random.rand(1000, 2)
        
        # Should compute efficiently without loops
        result = self.cosine.compute(point, large_array)
        
        # Verify shape and range
        assert result.shape == (1000,)
        assert np.all(result >= -1.0) and np.all(result <= 1.0)  # Cosine similarity range
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently using broadcasting or chunking
        result = self.cosine.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 1.0)  # Diagonal should be 1.0 (self-similarity)
        assert np.all(result >= -1.0) and np.all(result <= 1.0)  # Valid range
    
    def test_numerical_stability(self, sample_angular_points):
        """Test numerical stability with edge cases."""
        # Very small values
        tiny1 = [1e-10, 1e-10]
        tiny2 = [2e-10, 2e-10]
        result = self.cosine.compute(tiny1, tiny2)
        check_scalar_metric(lambda x, y: result, None, None, 1.0)  # Same direction
        
        # Very large values
        huge1 = [1e10, 1e10]
        huge2 = [2e10, 2e10]
        result = self.cosine.compute(huge1, huge2)
        check_scalar_metric(lambda x, y: result, None, None, 1.0)  # Same direction
        
        # Mixed scales
        small = [1e-5, 1e-5]
        large = [1e5, 1e5]
        result = self.cosine.compute(small, large)
        check_scalar_metric(lambda x, y: result, None, None, 1.0)  # Same direction
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.cosine.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.cosine.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.cosine.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.cosine.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_angular_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_angular_points['matrix_X'])
        Y = np.array(sample_angular_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("cosine", X, Y, axis=0)
        expected_0 = np.array([50/np.sqrt(2716), 15/np.sqrt(231)])
        check_array_metrics(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("cosine", X, Y, axis=1)
        expected_1 = np.array([11/np.sqrt(850), 21/np.sqrt(1885), 33/np.sqrt(3690)])
        check_array_metrics(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.cosine.compute(x, y)
        # Expected: (1*4 + 2*5 + 3*6) / (sqrt(14) * sqrt(77)) = 32 / sqrt(1078)
        expected = 32 / np.sqrt(1078)
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 0], [0, 1], [1, 1]])
        Y = np.array([[0, 1], [1, 0], [-1, -1]])
        
        result = self.cosine.compute(X, Y)
        expected = np.array([0.0, 0.0, -1.0])  # cos(90°), cos(90°), cos(180°)
        
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.cosine.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert np.all(result >= -1.0) and np.all(result <= 1.0)


class TestCosineSimilarityFileIntegration:
    """Test Cosine Similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.cosine = CosineSimilarity()
        
        # Create test data
        self.point1_data = np.array([1, 0])
        self.point2_data = np.array([0, 1])
        self.array1_data = np.array([[1, 0], [0, 1], [1, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point similarities."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute similarity
        result = self.cosine.compute(x_prepared, y_prepared)
        expected = 0.0  # Orthogonal vectors
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise similarities."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise similarities
        result = self.cosine.compute(x_prepared)
        
        # Verify shape and some known similarities
        assert result.shape == (3, 3)
        assert abs(result[0, 1] - 0.0) < 1e-10  # [1,0] vs [0,1] = orthogonal
        assert abs(result[0, 2] - 1.0/np.sqrt(2)) < 1e-10  # [1,0] vs [1,1] = 45°
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise similarities (should be 1.0 for identical columns)
        result = self.cosine.compute(x_prepared, y_prepared, axis=1)
        
        # Should be column-wise similarities
        assert result.shape == (3,)
        assert np.allclose(result, 1.0)  # Identical matrices should have perfect similarity
    
    def test_no_file_support_in_similarity_function(self):
        """Test that similarity functions don't accept file paths directly."""
        # The similarity function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.cosine.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.cosine.compute([1, 0], [0, 1])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.cosine.compute("fake_file.csv", self.point2_data)


class TestAngularDistance:
    """Test cases for Angular Distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.angular = AngularDistance()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 0.0),  # Positive scalars (same direction) - angle = 0
        (0, 0, np.nan),  # A zero has no direction: the angle is undefined
        (-1, 2, np.pi),  # Different signs: angle = π (opposite directions)
        (-1, -2, 0.0), # Both negative scalars (same direction) - angle = 0
        (1.5, 3.5, 0.0),  # Positive scalars (same direction)
        (-3, -5, 0.0),  # Both negative (same direction) - angle = 0
        (4, -2, np.pi)   # Different signs: angle = π (opposite directions)
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar angular distance with parametrization."""
        check_scalar_metric(self.angular.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_angular_points):
        """Test list angular distance."""
        # Orthogonal vectors should have angular distance = π/2
        result = self.angular.compute(sample_angular_points['point1'], sample_angular_points['point2'])
        check_scalar_metric(lambda x, y: result, None, None, np.pi/2)
        
        # Parallel vectors should have angular distance = 0
        result = self.angular.compute(sample_angular_points['identical'], [6, 8])  # Same direction as [3, 4]
        check_scalar_metric(lambda x, y: result, None, None, 0.0)
        
        # Antiparallel vectors should have angular distance = π
        result = self.angular.compute(sample_angular_points['identical'], [-3, -4])  # Opposite direction
        check_scalar_metric(lambda x, y: result, None, None, np.pi)
    
    def test_point_to_point_arrays(self):
        """Test numpy array angular distance."""
        # Test orthogonal vectors
        x = np.array([1, 0])
        y = np.array([0, 1])
        check_scalar_metric(self.angular.compute, x, y, np.pi/2)
        
        # Test parallel vectors
        x = np.array([3, 4])
        y = np.array([6, 8])
        check_scalar_metric(self.angular.compute, x, y, 0.0)
        
        # Test antiparallel vectors
        x = np.array([1, 1])
        y = np.array([-1, -1])
        check_scalar_metric(self.angular.compute, x, y, np.pi)
    
    def test_zero_vector_handling(self, sample_angular_points):
        """Test proper handling of zero vectors."""
        zero_vec = sample_angular_points['point4']  # [0, 0]
        normal_vec = sample_angular_points['point1']  # [1, 0]
        
        # A zero vector has no direction, so its angle is undefined: NaN
        result = self.angular.compute(zero_vec, normal_vec)
        check_scalar_metric(lambda x, y: result, None, None, np.nan)
        
        # Two zero vectors: still undefined
        result = self.angular.compute(zero_vec, zero_vec)
        check_scalar_metric(lambda x, y: result, None, None, np.nan)
    
    def test_point_to_array(self, sample_angular_points):
        """Test point to multiple points."""
        point = [1, 0]  # Unit vector along x-axis
        array = [[1, 0], [0, 1], [-1, 0], [0, -1]]  # Unit vectors in cardinal directions
        expected = np.array([0.0, np.pi/2, np.pi, np.pi/2])  # 0°, 90°, 180°, 270°
        check_array_metrics(self.angular.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_angular_points):
        """Test element-wise array angular distances."""
        array1 = [[1, 0], [0, 1], [1, 1]]
        array2 = [[0, 1], [1, 0], [-1, -1]]
        expected = np.array([np.pi/2, np.pi/2, np.pi])  # 90°, 90°, 180°
        check_array_metrics(self.angular.compute, array1, array2, expected)
    
    def test_pairwise_distance(self, sample_angular_points):
        """Test pairwise angular distance matrix."""
        points = [[1, 0], [0, 1], [1, 1]]  # x-axis, y-axis, diagonal
        result = self.angular.compute(points)
        
        # Expected distances
        expected = np.array([
            [0.0, np.pi/2, np.pi/4],           # [1,0] with each (0°, 90°, 45°)
            [np.pi/2, 0.0, np.pi/4],           # [0,1] with each (90°, 0°, 45°)
            [np.pi/4, np.pi/4, 0.0]            # [1,1] with each (45°, 45°, 0°)
        ])
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_distances(self, sample_angular_points):
        """Test row-wise angular distances (axis=0, default)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_angular_points['matrix_Y'])  # [[7, 8, 9], [1, 1, 1]]
        
        # Row-wise distances are arccos of the cosine similarities
        # Row 0: arccos(50 / sqrt(2716))
        # Row 1: arccos(15 / sqrt(231))
        
        expected = np.array([
            np.arccos(50 / np.sqrt(2716)),  # Row 0 distance
            np.arccos(15 / np.sqrt(231))    # Row 1 distance
        ])
        
        result = self.angular.compute(X, Y, axis=0)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = angular_distance(X, Y, axis=0)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_distances(self, sample_angular_points):
        """Test column-wise angular distances (axis=1)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_angular_points['matrix_Y'])  # [[7, 8, 9], [1, 1, 1]]
        
        # Column-wise distances are arccos of the cosine similarities
        expected = np.array([
            np.arccos(11 / np.sqrt(850)),   # Col 0 distance
            np.arccos(21 / np.sqrt(1885)),  # Col 1 distance 
            np.arccos(33 / np.sqrt(3690))   # Col 2 distance
        ])
        
        result = self.angular.compute(X, Y, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = angular_distance(X, Y, axis=1)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("angular_distance", X, Y, axis=1)
        check_array_metrics(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_distances(self, sample_angular_points):
        """Test pairwise column angular distances (axis=1)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column distances are arccos of cosine similarities
        expected = np.array([
            [0.0, np.arccos(22/np.sqrt(493)), np.arccos(27/np.sqrt(765))],
            [np.arccos(22/np.sqrt(493)), 0.0, np.arccos(36/np.sqrt(1305))],
            [np.arccos(27/np.sqrt(765)), np.arccos(36/np.sqrt(1305)), 0.0]
        ])
        
        result = self.angular.compute(X, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_angular_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_angular_points['point1'], sample_angular_points['point2']
        class_result = self.angular.compute(x, y)
        func_result = angular_distance(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_magnitude_invariance(self, sample_angular_points):
        """Test that angular distance is invariant to vector magnitude."""
        # Same direction, different magnitudes
        vec1 = [3, 4]
        vec2 = [300, 400]  # 100x larger
        vec3 = [0.03, 0.04]  # 100x smaller
        
        # All should have distance = 0.0 (same direction)
        result1 = self.angular.compute(vec1, vec1)
        result2 = self.angular.compute(vec1, vec2)
        result3 = self.angular.compute(vec1, vec3)
        
        check_scalar_metric(lambda x, y: result1, None, None, 0.0)
        check_scalar_metric(lambda x, y: result2, None, None, 0.0)
        check_scalar_metric(lambda x, y: result3, None, None, 0.0)
    
    def test_known_angles(self, sample_angular_points):
        """Test angular distance for known geometric angles."""
        # Unit vector along x-axis
        x_axis = [1, 0]
        
        # Test known angles
        angle_0 = [1, 0]      # 0 degrees: distance = 0
        angle_45 = [1, 1]     # 45 degrees: distance = π/4
        angle_90 = [0, 1]     # 90 degrees: distance = π/2
        angle_135 = [-1, 1]   # 135 degrees: distance = 3π/4
        angle_180 = [-1, 0]   # 180 degrees: distance = π
        
        check_scalar_metric(self.angular.compute, x_axis, angle_0, 0.0)
        check_scalar_metric(self.angular.compute, x_axis, angle_45, np.pi/4)
        check_scalar_metric(self.angular.compute, x_axis, angle_90, np.pi/2)
        check_scalar_metric(self.angular.compute, x_axis, angle_135, 3*np.pi/4)
        check_scalar_metric(self.angular.compute, x_axis, angle_180, np.pi)
    
    def test_angular_distance_range(self):
        """Test that angular distance is always in range [0, π]."""
        # Random vectors
        np.random.seed(42)
        for _ in range(100):
            x = np.random.randn(5)
            y = np.random.randn(5)
            
            distance = self.angular.compute(x, y)
            
            # Check range
            assert 0.0 <= distance <= np.pi, f"Distance {distance} not in [0, π]"
    
    def test_relationship_to_cosine_similarity(self):
        """Test that angular distance equals arccos(cosine_similarity)."""
        # Test vectors
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        # Compute both metrics
        cosine_sim = cosine_similarity(x, y)
        angular_dist = self.angular.compute(x, y)
        
        # Should satisfy: angular_distance = arccos(cosine_similarity)
        expected_angular = np.arccos(cosine_sim)
        
        assert abs(angular_dist - expected_angular) < 1e-10
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([1.0, 0.0])
        large_array = np.random.rand(1000, 2)
        
        # Should compute efficiently without loops
        result = self.angular.compute(point, large_array)
        
        # Verify shape and range
        assert result.shape == (1000,)
        assert np.all(result >= 0.0) and np.all(result <= np.pi)  # Angular distance range
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently using broadcasting or chunking
        result = self.angular.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 0.0)  # Diagonal should be 0.0 (self-distance)
        assert np.all(result >= 0.0) and np.all(result <= np.pi)  # Valid range
    
    def test_numerical_stability(self, sample_angular_points):
        """Test numerical stability with edge cases."""
        # Very small values (same direction)
        tiny1 = [1e-10, 1e-10]
        tiny2 = [2e-10, 2e-10]
        result = self.angular.compute(tiny1, tiny2)
        check_scalar_metric(lambda x, y: result, None, None, 0.0)  # Same direction
        
        # Very large values (same direction)
        huge1 = [1e10, 1e10]
        huge2 = [2e10, 2e10]
        result = self.angular.compute(huge1, huge2)
        check_scalar_metric(lambda x, y: result, None, None, 0.0)  # Same direction
        
        # Mixed scales (same direction)
        small = [1e-5, 1e-5]
        large = [1e5, 1e5]
        result = self.angular.compute(small, large)
        check_scalar_metric(lambda x, y: result, None, None, 0.0)  # Same direction
        
        # Test near-boundary cosine similarity values
        # Values very close to 1 (should give distance near 0)
        almost_parallel = [[1, 0], [0.9999999, 0.0000001]]
        result = self.angular.compute(almost_parallel[0], almost_parallel[1])
        assert result < 0.01  # Should be very small angle
        
        # Values very close to -1 (should give distance near π)
        almost_antiparallel = [[1, 0], [-0.9999999, 0.0000001]]
        result = self.angular.compute(almost_antiparallel[0], almost_antiparallel[1])
        assert result > np.pi - 0.01  # Should be very close to π
    
    def test_symmetry(self):
        """Test that angular distance is symmetric: d(x,y) = d(y,x)."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        dist_xy = self.angular.compute(x, y)
        dist_yx = self.angular.compute(y, x)
        
        assert abs(dist_xy - dist_yx) < 1e-10
    
    def test_triangle_inequality(self):
        """Test triangle inequality: d(x,z) <= d(x,y) + d(y,z)."""
        # Note: Angular distance on the sphere satisfies triangle inequality
        x = np.array([1, 0])
        y = np.array([1, 1])  # 45° from x
        z = np.array([0, 1])  # 90° from x, 45° from y
        
        dist_xz = self.angular.compute(x, z)  # Should be π/2
        dist_xy = self.angular.compute(x, y)  # Should be π/4
        dist_yz = self.angular.compute(y, z)  # Should be π/4
        
        # Triangle inequality: d(x,z) <= d(x,y) + d(y,z)
        assert dist_xz <= dist_xy + dist_yz + 1e-10  # Add small tolerance for floating point
        
        # Verify the actual values
        assert abs(dist_xz - np.pi/2) < 1e-10
        assert abs(dist_xy - np.pi/4) < 1e-10
        assert abs(dist_yz - np.pi/4) < 1e-10
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.angular.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.angular.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.angular.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.angular.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_angular_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_angular_points['matrix_X'])
        Y = np.array(sample_angular_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("angular_distance", X, Y, axis=0)
        expected_0 = np.array([np.arccos(50/np.sqrt(2716)), np.arccos(15/np.sqrt(231))])
        check_array_metrics(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("angular_distance", X, Y, axis=1)
        expected_1 = np.array([
            np.arccos(11/np.sqrt(850)), 
            np.arccos(21/np.sqrt(1885)), 
            np.arccos(33/np.sqrt(3690))
        ])
        check_array_metrics(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.angular.compute(x, y)
        # Expected: arccos(32 / sqrt(1078))
        expected = np.arccos(32 / np.sqrt(1078))
        
        assert abs(result - expected) < 1e-10
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 0], [0, 1], [1, 1]])
        Y = np.array([[0, 1], [1, 0], [-1, -1]])
        
        result = self.angular.compute(X, Y)
        expected = np.array([np.pi/2, np.pi/2, np.pi])  # 90°, 90°, 180°
        
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.angular.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert np.all(result >= 0.0) and np.all(result <= np.pi)
    
    def test_degrees_conversion_examples(self):
        """Test examples that demonstrate degree conversion."""
        # Common angles in radians that convert to nice degrees
        x_axis = [1, 0]
        
        # Test and document common angles
        test_cases = [
            ([1, 0], 0, 0.0),           # 0 degrees
            ([1, 1], 45, np.pi/4),      # 45 degrees  
            ([0, 1], 90, np.pi/2),      # 90 degrees
            ([-1, 1], 135, 3*np.pi/4),  # 135 degrees
            ([-1, 0], 180, np.pi),      # 180 degrees
        ]
        
        for vector, degrees, expected_radians in test_cases:
            result_radians = self.angular.compute(x_axis, vector)
            result_degrees = np.degrees(result_radians)
            
            assert abs(result_radians - expected_radians) < 1e-10
            assert abs(result_degrees - degrees) < 1e-8
    
    def test_unit_sphere_interpretation(self):
        """Test angular distance as great circle distance on unit sphere."""
        # For unit vectors, angular distance equals great circle distance
        # Test with some unit vectors
        u1 = np.array([1, 0, 0])    # North pole equivalent
        u2 = np.array([0, 1, 0])    # Point on equator
        u3 = np.array([0, 0, 1])    # Another point on equator
        
        # All should be unit vectors
        assert abs(np.linalg.norm(u1) - 1.0) < 1e-10
        assert abs(np.linalg.norm(u2) - 1.0) < 1e-10
        assert abs(np.linalg.norm(u3) - 1.0) < 1e-10
        
        # Angular distances should equal π/2 (90 degrees on sphere)
        dist_12 = self.angular.compute(u1, u2)
        dist_13 = self.angular.compute(u1, u3)
        dist_23 = self.angular.compute(u2, u3)
        
        assert abs(dist_12 - np.pi/2) < 1e-10
        assert abs(dist_13 - np.pi/2) < 1e-10
        assert abs(dist_23 - np.pi/2) < 1e-10


class TestAngularDistanceFileIntegration:
    """Test Angular Distance with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.angular = AngularDistance()
        
        # Create test data
        self.point1_data = np.array([1, 0])
        self.point2_data = np.array([0, 1])
        self.array1_data = np.array([[1, 0], [0, 1], [1, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point distances."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute distance
        result = self.angular.compute(x_prepared, y_prepared)
        expected = np.pi/2  # Orthogonal vectors
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise distances."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise distances
        result = self.angular.compute(x_prepared)
        
        # Verify shape and some known distances
        assert result.shape == (3, 3)
        assert abs(result[0, 1] - np.pi/2) < 1e-10  # [1,0] vs [0,1] = orthogonal (π/2)
        assert abs(result[0, 2] - np.pi/4) < 1e-10  # [1,0] vs [1,1] = 45° (π/4)
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test column-wise distances (should be 0.0 for identical columns)
        result = self.angular.compute(x_prepared, y_prepared, axis=1)
        
        # Should be column-wise distances
        assert result.shape == (3,)
        assert np.allclose(result, 0.0)  # Identical matrices should have zero distance
    
    def test_no_file_support_in_distance_function(self):
        """Test that distance functions don't accept file paths directly."""
        # The distance function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.angular.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.angular.compute([1, 0], [0, 1])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.angular.compute("fake_file.csv", self.point2_data)


class TestInnerProductSimilarity:
    """Test cases for Inner Product Similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.inner_product = InnerProductSimilarity()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, 15.0),  # Simple multiplication: 3 * 5 = 15
        (0, 0, 0.0),   # Zero scalars should return 0.0
        (-1, 2, -2.0), # Different signs: (-1) * 2 = -2
        (-1, -2, 2.0), # Both negative: (-1) * (-2) = 2
        (1.5, 3.5, 5.25),  # Floating point: 1.5 * 3.5 = 5.25
        (-3, -5, 15.0),    # Both negative: (-3) * (-5) = 15
        (4, -2, -8.0),     # Different signs: 4 * (-2) = -8
        (0, 100, 0.0),     # Zero with non-zero: 0 * 100 = 0
        (100, 0, 0.0),     # Non-zero with zero: 100 * 0 = 0
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar inner product with parametrization."""
        check_scalar_metric(self.inner_product.compute, x, y, expected)
    
    def test_point_to_point_lists(self, sample_angular_points):
        """Test list inner product."""
        # Orthogonal vectors should have inner product = 0
        result = self.inner_product.compute(sample_angular_points['point1'], sample_angular_points['point2'])
        check_scalar_metric(lambda x, y: result, None, None, 0.0)
        
        # Test known inner product: [3,4] · [6,8] = 3*6 + 4*8 = 18 + 32 = 50
        result = self.inner_product.compute(sample_angular_points['identical'], [6, 8])
        check_scalar_metric(lambda x, y: result, None, None, 50.0)
        
        # Test antiparallel vectors: [3,4] · [-3,-4] = 3*(-3) + 4*(-4) = -9 - 16 = -25
        result = self.inner_product.compute(sample_angular_points['identical'], [-3, -4])
        check_scalar_metric(lambda x, y: result, None, None, -25.0)
    
    def test_point_to_point_arrays(self):
        """Test numpy array inner product."""
        # Test orthogonal vectors: [1,0] · [0,1] = 0
        x = np.array([1, 0])
        y = np.array([0, 1])
        check_scalar_metric(self.inner_product.compute, x, y, 0.0)
        
        # Test parallel vectors: [3,4] · [6,8] = 50
        x = np.array([3, 4])
        y = np.array([6, 8])
        check_scalar_metric(self.inner_product.compute, x, y, 50.0)
        
        # Test antiparallel vectors: [1,1] · [-1,-1] = -2
        x = np.array([1, 1])
        y = np.array([-1, -1])
        check_scalar_metric(self.inner_product.compute, x, y, -2.0)
        
        # Test 3D vectors: [1,2,3] · [4,5,6] = 4 + 10 + 18 = 32
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        check_scalar_metric(self.inner_product.compute, x, y, 32.0)
    
    def test_zero_vector_handling(self, sample_angular_points):
        """Test proper handling of zero vectors."""
        zero_vec = sample_angular_points['point4']  # [0, 0]
        normal_vec = sample_angular_points['point1']  # [1, 0]
        
        # Zero vector with normal vector should return 0.0
        result = self.inner_product.compute(zero_vec, normal_vec)
        check_scalar_metric(lambda x, y: result, None, None, 0.0)
        
        # Zero vector with zero vector should return 0.0
        result = self.inner_product.compute(zero_vec, zero_vec)
        check_scalar_metric(lambda x, y: result, None, None, 0.0)
        
        # Normal vector with zero vector should return 0.0
        result = self.inner_product.compute(normal_vec, zero_vec)
        check_scalar_metric(lambda x, y: result, None, None, 0.0)
    
    def test_point_to_array(self, sample_angular_points):
        """Test point to multiple points."""
        # Test [2,3] with multiple vectors
        point = [2, 3]
        array = [[1, 0], [0, 1], [1, 1], [-1, -1]]
        # [2,3] · [1,0] = 2, [2,3] · [0,1] = 3, [2,3] · [1,1] = 5, [2,3] · [-1,-1] = -5
        expected = np.array([2.0, 3.0, 5.0, -5.0])
        check_array_metrics(self.inner_product.compute, point, array, expected)
    
    def test_array_to_array_elementwise(self, sample_angular_points):
        """Test element-wise array inner products."""
        array1 = [[1, 2], [3, 4], [0, 1]]
        array2 = [[5, 6], [7, 8], [9, 0]]
        # [1,2]·[5,6] = 17, [3,4]·[7,8] = 53, [0,1]·[9,0] = 0
        expected = np.array([17.0, 53.0, 0.0])
        check_array_metrics(self.inner_product.compute, array1, array2, expected)
    
    def test_pairwise_similarity(self, sample_angular_points):
        """Test pairwise similarity matrix."""
        # Test with simple vectors for easy verification
        points = [[1, 0], [0, 2], [1, 1]]
        result = self.inner_product.compute(points)
        
        # Expected inner products:
        # [1,0] · [1,0] = 1, [1,0] · [0,2] = 0, [1,0] · [1,1] = 1
        # [0,2] · [1,0] = 0, [0,2] · [0,2] = 4, [0,2] · [1,1] = 2
        # [1,1] · [1,0] = 1, [1,1] · [0,2] = 2, [1,1] · [1,1] = 2
        expected = np.array([
            [1.0, 0.0, 1.0],
            [0.0, 4.0, 2.0],
            [1.0, 2.0, 2.0]
        ])
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_similarities(self, sample_angular_points):
        """Test row-wise similarities (axis=0, default)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_angular_points['matrix_Y'])  # [[7, 8, 9], [1, 1, 1]]
        
        # Row-wise inner products:
        # Row 0: [1,2,3] · [7,8,9] = 1*7 + 2*8 + 3*9 = 7 + 16 + 27 = 50
        # Row 1: [4,5,6] · [1,1,1] = 4*1 + 5*1 + 6*1 = 15
        expected = np.array([50.0, 15.0])
        
        result = self.inner_product.compute(X, Y, axis=0)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = inner_product_similarity(X, Y, axis=0)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_similarities(self, sample_angular_points):
        """Test column-wise similarities (axis=1)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        Y = np.array(sample_angular_points['matrix_Y'])  # [[7, 8, 9], [1, 1, 1]]
        
        # Column-wise inner products:
        # Col 0: [1,4] · [7,1] = 1*7 + 4*1 = 7 + 4 = 11
        # Col 1: [2,5] · [8,1] = 2*8 + 5*1 = 16 + 5 = 21
        # Col 2: [3,6] · [9,1] = 3*9 + 6*1 = 27 + 6 = 33
        expected = np.array([11.0, 21.0, 33.0])
        
        result = self.inner_product.compute(X, Y, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = inner_product_similarity(X, Y, axis=1)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("inner_product", X, Y, axis=1)
        check_array_metrics(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_similarities(self, sample_angular_points):
        """Test pairwise column similarities (axis=1)."""
        X = np.array(sample_angular_points['matrix_X'])  # [[1, 2, 3], [4, 5, 6]]
        
        # Pairwise column inner products:
        # Col 0 vs Col 0: [1,4] · [1,4] = 1 + 16 = 17
        # Col 0 vs Col 1: [1,4] · [2,5] = 2 + 20 = 22
        # Col 0 vs Col 2: [1,4] · [3,6] = 3 + 24 = 27
        # Col 1 vs Col 1: [2,5] · [2,5] = 4 + 25 = 29
        # Col 1 vs Col 2: [2,5] · [3,6] = 6 + 30 = 36
        # Col 2 vs Col 2: [3,6] · [3,6] = 9 + 36 = 45
        expected = np.array([
            [17.0, 22.0, 27.0],
            [22.0, 29.0, 36.0],
            [27.0, 36.0, 45.0]
        ])
        
        result = self.inner_product.compute(X, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self, sample_angular_points):
        """Test the convenience function matches class behavior."""
        x, y = sample_angular_points['point1'], sample_angular_points['point2']
        class_result = self.inner_product.compute(x, y)
        func_result = inner_product_similarity(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_magnitude_dependence(self, sample_angular_points):
        """Test that inner product similarity depends on vector magnitude (unlike cosine)."""
        # Same direction, different magnitudes
        vec1 = [3, 4]
        vec2 = [6, 8]    # 2x larger, same direction
        vec3 = [30, 40]  # 10x larger, same direction
        
        # Inner products should scale with magnitude
        result1 = self.inner_product.compute(vec1, vec1)  # 3² + 4² = 25
        result2 = self.inner_product.compute(vec1, vec2)  # 3*6 + 4*8 = 50
        result3 = self.inner_product.compute(vec1, vec3)  # 3*30 + 4*40 = 250
        
        check_scalar_metric(lambda x, y: result1, None, None, 25.0)
        check_scalar_metric(lambda x, y: result2, None, None, 50.0)
        check_scalar_metric(lambda x, y: result3, None, None, 250.0)
        
        # Verify scaling relationship
        assert abs(result2 - 2 * result1) < 1e-10  # 2x vector → 2x inner product
        assert abs(result3 - 10 * result1) < 1e-10  # 10x vector → 10x inner product
    
    def test_known_geometric_relationships(self, sample_angular_points):
        """Test inner product for known geometric relationships."""
        # Unit vector along x-axis
        x_axis = [1, 0]
        
        # Test with various vectors
        same_direction = [2, 0]      # Same direction: inner product = 2
        orthogonal = [0, 3]          # Orthogonal: inner product = 0
        opposite_direction = [-1, 0] # Opposite: inner product = -1
        diagonal = [1, 1]            # 45 degrees: inner product = 1
        
        check_scalar_metric(self.inner_product.compute, x_axis, same_direction, 2.0)
        check_scalar_metric(self.inner_product.compute, x_axis, orthogonal, 0.0)
        check_scalar_metric(self.inner_product.compute, x_axis, opposite_direction, -1.0)
        check_scalar_metric(self.inner_product.compute, x_axis, diagonal, 1.0)
    
    def test_bilinearity_property(self):
        """Test bilinearity property of inner product."""
        # Test: <ax + by, z> = a<x, z> + b<y, z>
        x = np.array([1, 2])
        y = np.array([3, 4])
        z = np.array([5, 6])
        a, b = 2.5, 3.7
        
        # Left side: <ax + by, z>
        left_side = self.inner_product.compute(a*x + b*y, z)
        
        # Right side: a<x, z> + b<y, z>
        right_side = a * self.inner_product.compute(x, z) + b * self.inner_product.compute(y, z)
        
        assert abs(left_side - right_side) < 1e-10
    
    def test_positive_definite_property(self):
        """Test positive definite property: <x, x> ≥ 0 with equality iff x = 0."""
        # Non-zero vector should have positive self inner product
        vec = [3, 4]
        self_product = self.inner_product.compute(vec, vec)
        assert self_product > 0
        check_scalar_metric(lambda x, y: self_product, None, None, 25.0)  # 3² + 4² = 25
        
        # Zero vector should have zero self inner product
        zero_vec = [0, 0]
        zero_product = self.inner_product.compute(zero_vec, zero_vec)
        check_scalar_metric(lambda x, y: zero_product, None, None, 0.0)
        
        # Negative components still give positive self inner product
        neg_vec = [-3, -4]
        neg_product = self.inner_product.compute(neg_vec, neg_vec)
        check_scalar_metric(lambda x, y: neg_product, None, None, 25.0)  # (-3)² + (-4)² = 25
    
    def test_cauchy_schwarz_inequality(self):
        """Test Cauchy-Schwarz inequality: |<x, y>| ≤ ||x|| × ||y||."""
        # Test with various vector pairs
        test_pairs = [
            ([1, 2], [3, 4]),
            ([1, 0], [0, 1]),
            ([-1, 2], [3, -4]),
            ([1, 1, 1], [2, 2, 2]),
            ([5, 0, 3], [0, 7, 1])
        ]
        
        for x, y in test_pairs:
            inner_prod = abs(self.inner_product.compute(x, y))
            norm_x = np.linalg.norm(x)
            norm_y = np.linalg.norm(y)
            product_of_norms = norm_x * norm_y
            
            # |<x, y>| should be ≤ ||x|| × ||y||
            assert inner_prod <= product_of_norms + 1e-10  # Small tolerance for numerical errors
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([1.0, 2.0])
        large_array = np.random.rand(1000, 2)
        
        # Should compute efficiently without loops
        result = self.inner_product.compute(point, large_array)
        
        # Verify shape
        assert result.shape == (1000,)
        
        # Verify a few values manually
        expected_0 = np.dot(point, large_array[0])
        assert abs(result[0] - expected_0) < 1e-10
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Medium array for performance testing
        large_array = np.random.rand(100, 3)
        
        # Should compute efficiently using matrix multiplication
        result = self.inner_product.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        
        # Verify diagonal elements (self inner products)
        expected_diagonal = np.sum(large_array * large_array, axis=1)
        assert np.allclose(np.diag(result), expected_diagonal)
    
    def test_numerical_stability(self, sample_angular_points):
        """Test numerical stability with edge cases."""
        # Very small values
        tiny1 = [1e-10, 2e-10]
        tiny2 = [3e-10, 4e-10]
        result = self.inner_product.compute(tiny1, tiny2)
        expected = 1e-10 * 3e-10 + 2e-10 * 4e-10  # = 11e-20
        check_scalar_metric(lambda x, y: result, None, None, expected, tolerance=1e-25)
        
        # Very large values
        huge1 = [1e5, 2e5]
        huge2 = [3e5, 4e5]
        result = self.inner_product.compute(huge1, huge2)
        expected = 1e5 * 3e5 + 2e5 * 4e5  # = 11e10
        check_scalar_metric(lambda x, y: result, None, None, expected, tolerance=1e5)
        
        # Mixed scales
        small = [1e-5, 2e-5]
        large = [3e5, 4e5]
        result = self.inner_product.compute(small, large)
        expected = 1e-5 * 3e5 + 2e-5 * 4e5  # = 3 + 8 = 11
        check_scalar_metric(lambda x, y: result, None, None, expected)
    
    def test_relationship_to_cosine_similarity(self):
        """Test relationship between inner product and cosine similarity."""
        # For any two vectors: inner_product(x, y) = cosine_similarity(x, y) × ||x|| × ||y||
        test_vectors = [
            ([3, 4], [1, 0]),
            ([1, 1], [1, -1]),
            ([2, 3, 4], [1, 2, 3]),
            ([-1, 2], [3, -1])
        ]
        
        cosine_calc = CosineSimilarity()
        
        for x, y in test_vectors:
            inner_prod = self.inner_product.compute(x, y)
            cosine_sim = cosine_calc.compute(x, y)
            norm_x = np.linalg.norm(x)
            norm_y = np.linalg.norm(y)
            
            # Verify relationship: inner_product = cosine × ||x|| × ||y||
            expected = cosine_sim * norm_x * norm_y
            assert abs(inner_prod - expected) < 1e-10
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.inner_product.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.inner_product.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.inner_product.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.inner_product.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self, sample_angular_points):
        """Test get_distance function with axis parameter."""
        X = np.array(sample_angular_points['matrix_X'])
        Y = np.array(sample_angular_points['matrix_Y'])
        
        # Test axis=0 (default)
        result_0 = get_distance("inner_product", X, Y, axis=0)
        expected_0 = np.array([50.0, 15.0])  # Row-wise inner products
        check_array_metrics(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1
        result_1 = get_distance("inner_product", X, Y, axis=1)
        expected_1 = np.array([11.0, 21.0, 33.0])  # Column-wise inner products
        check_array_metrics(lambda x, y: result_1, None, None, expected_1)
    
    def test_optimized_single_vector_computation(self):
        """Test optimized computation for single vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        result = self.inner_product.compute(x, y)
        expected = 1*4 + 2*5 + 3*6  # = 4 + 10 + 18 = 32
        
        check_scalar_metric(lambda x, y: result, None, None, expected)
    
    def test_optimized_array_computation(self):
        """Test optimized computation for arrays."""
        X = np.array([[1, 2], [3, 4], [0, 1]])
        Y = np.array([[5, 0], [1, 1], [2, 3]])
        
        result = self.inner_product.compute(X, Y)
        # [1,2]·[5,0] = 5, [3,4]·[1,1] = 7, [0,1]·[2,3] = 3
        expected = np.array([5.0, 7.0, 3.0])
        
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.inner_product.compute(large_x, large_y)
        
        assert result.shape == (500,)
    
    def test_broadcasting_optimization_pairwise(self):
        """Test that pairwise computation uses matrix multiplication optimization."""
        # Small enough for broadcasting strategy
        test_data = np.array([[1, 0], [0, 1], [1, 1]])
        
        result = self.inner_product.compute(test_data)
        
        # Verify it matches manual computation
        expected = test_data @ test_data.T
        check_array_metrics(lambda x, y: result, None, None, expected)


class TestInnerProductSimilarityFileIntegration:
    """Test Inner Product Similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.inner_product = InnerProductSimilarity()
        
        # Create test data
        self.point1_data = np.array([2, 3])
        self.point2_data = np.array([4, 1])
        self.array1_data = np.array([[1, 2], [3, 4], [0, 1]])
        self.matrix_data = np.array([[1, 2, 3], [4, 5, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point similarities."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.point1_data, self.point2_data)
        
        # Compute similarity: [2,3] · [4,1] = 2*4 + 3*1 = 11
        result = self.inner_product.compute(x_prepared, y_prepared)
        expected = 11.0
        
        check_scalar_metric(lambda x, y: result, None, None, expected)
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise similarities."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array1_data, None)
        
        # Compute pairwise similarities
        result = self.inner_product.compute(x_prepared)
        
        # Verify shape and some known similarities
        assert result.shape == (3, 3)
        
        # Check some specific values
        # [1,2] · [1,2] = 5, [1,2] · [3,4] = 11, [1,2] · [0,1] = 2
        expected = np.array([
            [5.0, 11.0, 2.0],
            [11.0, 25.0, 4.0],  # [3,4] · [3,4] = 25, [3,4] · [0,1] = 4
            [2.0, 4.0, 1.0]     # [0,1] · [0,1] = 1
        ])
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test row-wise similarities (should be squared norms for identical matrices)
        result = self.inner_product.compute(x_prepared, y_prepared, axis=0)
        
        # Row 0: [1,2,3] · [1,2,3] = 14, Row 1: [4,5,6] · [4,5,6] = 77
        expected = np.array([14.0, 77.0])
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_no_file_support_in_similarity_function(self):
        """Test that similarity functions don't accept file paths directly."""
        # The similarity function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.inner_product.compute(self.point1_data, self.point2_data)
        
        # This should work (lists)
        result2 = self.inner_product.compute([2, 3], [4, 1])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.inner_product.compute("fake_file.csv", self.point2_data)


class TestPearsonSimilarity:
    """Test cases for Pearson Correlation Similarity."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.pearson = PearsonSimilarity()
    
    @pytest.mark.parametrize("x,y,expected", [
        (3, 5, np.nan),    # A single value has no variance: correlation undefined
        (0, 0, np.nan),
        (-1, 2, np.nan),
        (-1, -2, np.nan),
        (1.5, 3.5, np.nan),
        (-3, -5, np.nan),
        (4, -2, np.nan)
    ])
    def test_point_to_point_scalars(self, x, y, expected):
        """Test scalar correlation with parametrization."""
        check_scalar_metric(self.pearson.compute, x, y, expected)
    
    def test_point_to_point_perfect_correlation(self):
        """Test perfect positive and negative correlations."""
        # Perfect positive correlation (linearly increasing)
        x = [1, 2, 3, 4, 5]
        y = [2, 4, 6, 8, 10]  # y = 2x
        check_scalar_metric(self.pearson.compute, x, y, 1.0)
        
        # Perfect negative correlation (linearly decreasing)
        x = [1, 2, 3, 4, 5]
        y = [10, 8, 6, 4, 2]  # y = 12 - 2x
        check_scalar_metric(self.pearson.compute, x, y, -1.0)
        
        # Perfect positive with different slope
        x = [1, 2, 3]
        y = [5, 10, 15]  # y = 5x
        check_scalar_metric(self.pearson.compute, x, y, 1.0)
    
    def test_point_to_point_zero_correlation(self):
        """Test zero correlation cases."""
        # Orthogonal after centering
        x = [1, 2, 3]
        y = [3, 2, 3]  # No linear relationship
        result = self.pearson.compute(x, y)
        check_scalar_metric(lambda a, b: result, None, None, 0.0)
        
        # A constant y has no variance: undefined, not zero
        x = [1, 2, 3, 4, 5]
        y = [3, 3, 3, 3, 3]
        check_scalar_metric(self.pearson.compute, x, y, np.nan)
    
    def test_point_to_point_arrays(self):
        """Test numpy array correlation."""
        # Perfect positive correlation
        x = np.array([1, 2, 3, 4])
        y = np.array([3, 5, 7, 9])  # y = 2x + 1
        check_scalar_metric(self.pearson.compute, x, y, 1.0)
        
        # Perfect negative correlation
        x = np.array([1, 2, 3, 4])
        y = np.array([4, 3, 2, 1])  # y = 5 - x
        check_scalar_metric(self.pearson.compute, x, y, -1.0)
        
        # Zero correlation (orthogonal after centering)
        x = np.array([1, 2, 3])
        y = np.array([2, 1, 3])
        result = self.pearson.compute(x, y)
        # Manually verify: x_centered = [-1, 0, 1], y_centered = [0, -1, 1]
        # Correlation = dot([-1,0,1], [0,-1,1]) / (norm([-1,0,1]) * norm([0,-1,1])) = 1 / (sqrt(2) * sqrt(2)) = 0.5
        expected = 1 / np.sqrt(2 * 2)  # = 0.5
        check_scalar_metric(lambda a, b: result, None, None, expected, tolerance=1e-10)
    
    def test_constant_vector_handling(self):
        """Test proper handling of constant vectors (zero variance)."""
        constant_vec = [3, 3, 3, 3]  # Zero variance
        normal_vec = [1, 2, 3, 4]    # Non-zero variance
        
        # A constant vector has no variance, so r is undefined: NaN, as in
        # scipy.stats.pearsonr
        result = self.pearson.compute(constant_vec, normal_vec)
        check_scalar_metric(lambda x, y: result, None, None, np.nan)
        
        result = self.pearson.compute(constant_vec, constant_vec)
        check_scalar_metric(lambda x, y: result, None, None, np.nan)
        
        result = self.pearson.compute([2, 2, 2], [5, 5, 5])
        check_scalar_metric(lambda x, y: result, None, None, np.nan)
    
    def test_point_to_array(self):
        """Test point to multiple points."""
        point = [1, 2, 3, 4]  # Linear sequence
        array = [
            [1, 2, 3, 4],    # Perfect positive correlation
            [4, 3, 2, 1],    # Perfect negative correlation  
            [2, 2, 2, 2],    # Zero variance (constant)
            [1, 3, 2, 4]     # Some correlation
        ]
        
        # Calculate expected correlation for [1,3,2,4] with [1,2,3,4]
        # x_centered = [-1.5, -0.5, 0.5, 1.5]
        # y_centered = [-1.5, 0.5, -0.5, 1.5]  
        # dot_product = (-1.5)*(-1.5) + (-0.5)*(0.5) + (0.5)*(-0.5) + (1.5)*(1.5) = 2.25 - 0.25 - 0.25 + 2.25 = 4
        # norm_x = sqrt(1.5^2 + 0.5^2 + 0.5^2 + 1.5^2) = sqrt(5)
        # norm_y = sqrt(1.5^2 + 0.5^2 + 0.5^2 + 1.5^2) = sqrt(5)
        # correlation = 4 / (sqrt(5) * sqrt(5)) = 4/5 = 0.8
        
        expected = np.array([1.0, -1.0, np.nan, 0.8])
        result = self.pearson.compute(point, array)
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_array_to_array_elementwise(self):
        """Test element-wise array correlations."""
        array1 = [
            [1, 2, 3, 4],    # Linear increasing
            [1, 1, 1, 1],    # Constant (zero variance)
            [1, 3, 2, 4]     # Mixed pattern
        ]
        array2 = [
            [2, 4, 6, 8],    # Perfect positive correlation with array1[0]
            [5, 6, 7, 8],    # Any pattern vs constant is undefined
            [4, 2, 3, 1]     # Some correlation with array1[2]
        ]
        
        # For array1[2] = [1,3,2,4] vs array2[2] = [4,2,3,1]:
        # array1[2]_centered = [-1.5, 0.5, -0.5, 1.5] (mean = 2.5)
        # array2[2]_centered = [1.5, -0.5, 0.5, -1.5] (mean = 2.5)
        # dot = (-1.5)*(1.5) + (0.5)*(-0.5) + (-0.5)*(0.5) + (1.5)*(-1.5) = -2.25 - 0.25 - 0.25 - 2.25 = -5
        # norms = sqrt(5) each, so correlation = -5/5 = -1.0
        
        expected = np.array([1.0, np.nan, -1.0])
        result = self.pearson.compute(array1, array2)
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_pairwise_correlation(self):
        """Test pairwise correlation matrix."""
        points = [
            [1, 2, 3, 4],    # Linear increasing
            [4, 3, 2, 1],    # Linear decreasing (perfect negative correlation with first)
            [2, 2, 2, 2],    # Constant: undefined against everything
            [1, 3, 2, 4]     # Mixed pattern
        ]
        result = self.pearson.compute(points)
        
        # Expected correlations
        expected = np.array([
            [1.0, -1.0, np.nan, 0.8],   # Row 0 correlations
            [-1.0, 1.0, np.nan, -0.8],  # Row 1 correlations (opposite of row 0)
            [np.nan, np.nan, np.nan, np.nan],  # Row 2: the constant vector
            [0.8, -0.8, np.nan, 1.0]    # Row 3 correlations
        ])
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_axis_0_row_wise_correlations(self):
        """Test row-wise correlations (axis=0, default)."""
        X = np.array([[1, 2, 3], [2, 4, 6]])  # Second row = 2 * first row
        Y = np.array([[2, 3, 4], [3, 6, 9]])  # Second row = 3 * first row
        
        # Row-wise correlations:
        # Row 0: corr([1,2,3], [2,3,4]) = perfect positive = 1.0
        # Row 1: corr([2,4,6], [3,6,9]) = perfect positive = 1.0
        expected = np.array([1.0, 1.0])
        
        result = self.pearson.compute(X, Y, axis=0)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = pearson_similarity(X, Y, axis=0)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
    
    def test_axis_1_column_wise_correlations(self):
        """Test column-wise correlations (axis=1)."""
        X = np.array([[1, 2, 3], [4, 5, 6]])  # Rows: [1,2,3] and [4,5,6]
        Y = np.array([[7, 8, 9], [10, 11, 12]])  # Rows: [7,8,9] and [10,11,12]
        
        # Column-wise correlations:
        # Col 0: corr([1,4], [7,10]) = perfect positive = 1.0
        # Col 1: corr([2,5], [8,11]) = perfect positive = 1.0  
        # Col 2: corr([3,6], [9,12]) = perfect positive = 1.0
        expected = np.array([1.0, 1.0, 1.0])
        
        result = self.pearson.compute(X, Y, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
        
        # Test with convenience function
        result_func = pearson_similarity(X, Y, axis=1)
        check_array_metrics(lambda x, y: result_func, None, None, expected)
        
        # Test with get_distance
        result_get = get_distance("pearson", X, Y, axis=1)
        check_array_metrics(lambda x, y: result_get, None, None, expected)
    
    def test_axis_1_pairwise_column_correlations(self):
        """Test pairwise column correlations (axis=1)."""
        X = np.array([[1, 2, 4], [2, 4, 8]])  # Col patterns: [1,2], [2,4], [4,8] - all perfect positive
        
        # Pairwise column correlations - all should be 1.0 since all columns are perfectly correlated
        expected = np.array([
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0], 
            [1.0, 1.0, 1.0]
        ])
        
        result = self.pearson.compute(X, axis=1)
        check_array_metrics(lambda x, y: result, None, None, expected)
    
    def test_convenience_function(self):
        """Test the convenience function matches class behavior."""
        x = [1, 2, 3, 4, 5]
        y = [2, 4, 6, 8, 10]  # Perfect positive correlation
        class_result = self.pearson.compute(x, y)
        func_result = pearson_similarity(x, y)
        assert abs(class_result - func_result) < 1e-10
    
    def test_scale_and_offset_invariance(self):
        """Test that Pearson correlation is invariant to linear transformations."""
        # Original vectors
        x = [1, 2, 3, 4, 5]
        y = [2, 4, 6, 8, 10]
        
        # Scaled and offset versions
        x_scaled = [10*xi + 100 for xi in x]  # Scale by 10, offset by 100
        y_scaled = [5*yi - 50 for yi in y]    # Scale by 5, offset by -50
        
        # All should have same correlation (perfect positive = 1.0)
        result_original = self.pearson.compute(x, y)
        result_scaled = self.pearson.compute(x_scaled, y_scaled)
        result_mixed = self.pearson.compute(x, y_scaled)
        
        check_scalar_metric(lambda a, b: result_original, None, None, 1.0)
        check_scalar_metric(lambda a, b: result_scaled, None, None, 1.0)  
        check_scalar_metric(lambda a, b: result_mixed, None, None, 1.0)
    
    def test_vs_cosine_similarity_difference(self):
        """Test difference between Pearson correlation and cosine similarity."""
        # Vectors where cosine != correlation due to mean effects
        x = [1, 2, 3]  # Mean = 2
        y = [4, 5, 6]  # Mean = 5
        
        # Pearson correlation (after centering)
        pearson_result = self.pearson.compute(x, y)
        # x_centered = [-1, 0, 1], y_centered = [-1, 0, 1] -> correlation = 1.0
        check_scalar_metric(lambda a, b: pearson_result, None, None, 1.0)
        
        # Cosine similarity (without centering) 
        cosine_result = cosine_similarity(x, y)
        # Expected: (1*4 + 2*5 + 3*6) / (sqrt(14) * sqrt(77)) = 32 / sqrt(1078) ≈ 0.974
        expected_cosine = 32 / np.sqrt(1078)
        check_scalar_metric(lambda a, b: cosine_result, None, None, expected_cosine, tolerance=1e-3)
        
        # They should be different
        assert abs(pearson_result - cosine_result) > 0.01
    
    def test_known_statistical_relationships(self):
        """Test Pearson correlation for known statistical relationships."""
        # Perfect positive linear relationship
        x = np.array([1, 2, 3, 4, 5])
        y = 2 * x + 3  # y = 2x + 3
        check_scalar_metric(self.pearson.compute, x, y, 1.0)
        
        # Perfect negative linear relationship  
        y_neg = -0.5 * x + 10  # y = -0.5x + 10
        check_scalar_metric(self.pearson.compute, x, y_neg, -1.0)
        
        # Quadratic relationship (not linear) should have correlation < 1
        x_quad = np.array([1, 2, 3, 4, 5])
        y_quad = x_quad ** 2  # y = x^2
        result_quad = self.pearson.compute(x_quad, y_quad)
        # Should be positive but less than 1.0
        assert 0.5 < result_quad < 1.0
    
    def test_vectorization_performance_point_to_array(self):
        """Test vectorization performance for point to array operations."""
        # Large array for performance testing
        point = np.array([1, 2, 3, 4, 5])
        large_array = np.random.rand(1000, 5)
        
        # Should compute efficiently without loops
        result = self.pearson.compute(point, large_array)
        
        # Verify shape and range
        assert result.shape == (1000,)
        assert np.all(result >= -1.0) and np.all(result <= 1.0)  # Correlation range
    
    def test_vectorization_performance_pairwise(self):
        """Test vectorization performance for pairwise operations."""
        # Large array for performance testing
        large_array = np.random.rand(100, 5)
        
        # Should compute efficiently using broadcasting or chunking
        result = self.pearson.compute(large_array)
        
        # Verify shape and properties
        assert result.shape == (100, 100)
        assert np.allclose(result, result.T)  # Should be symmetric
        assert np.allclose(np.diag(result), 1.0)  # Diagonal should be 1.0 (self-correlation)
        assert np.all(result >= -1.0) and np.all(result <= 1.0)  # Valid range
    
    def test_numerical_stability(self):
        """Test numerical stability with edge cases."""
        # Very small values that might cause precision issues
        x = np.array([1e-10, 2e-10, 3e-10])
        y = np.array([4e-10, 5e-10, 6e-10])
        result = self.pearson.compute(x, y)
        check_scalar_metric(lambda a, b: result, None, None, 1.0)  # Perfect correlation
        
        # Very large values
        x_large = np.array([1e10, 2e10, 3e10])
        y_large = np.array([4e10, 5e10, 6e10])
        result_large = self.pearson.compute(x_large, y_large)
        check_scalar_metric(lambda a, b: result_large, None, None, 1.0)  # Perfect correlation
        
        # Mixed scales
        x_mixed = np.array([1e-5, 1, 1e5])
        y_mixed = np.array([2e-5, 2, 2e5])  # Same relationship
        result_mixed = self.pearson.compute(x_mixed, y_mixed)
        check_scalar_metric(lambda a, b: result_mixed, None, None, 1.0)  # Perfect correlation
    
    def test_center_vectors_utility(self):
        """Test the center_vectors utility function directly."""
        from distmeasures.utils import center_vectors
        
        # Test single vector centering
        x = np.array([1, 2, 3, 4, 5])
        x_centered = center_vectors(x)
        expected_x = np.array([-2, -1, 0, 1, 2])  # mean = 3
        np.testing.assert_array_almost_equal(x_centered, expected_x)
        
        # Test two vector centering
        y = np.array([10, 20, 30])
        x_centered, y_centered = center_vectors(x, y)
        expected_y = np.array([-10, 0, 10])  # mean = 20
        np.testing.assert_array_almost_equal(y_centered, expected_y)
    
    def test_center_pairwise_vectors_utility(self):
        """Test the center_pairwise_vectors utility function directly."""
        from distmeasures.utils import center_pairwise_vectors
        
        # Test matrix centering (row-wise)
        X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        X_centered = center_pairwise_vectors(X)
        
        # Each row should have mean 0
        row_means = np.mean(X_centered, axis=1)
        np.testing.assert_array_almost_equal(row_means, [0, 0, 0])
        
        # Check specific values
        expected = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        np.testing.assert_array_almost_equal(X_centered, expected)
    
    @pytest.mark.parametrize("x,y,error_match", [
        ([1, 2], [1, 2, 3], "Vector length mismatch"),
        ([1, 2], [[1, 2, 3]], "Feature dimension mismatch"),
    ])
    def test_dimension_errors(self, x, y, error_match):
        """Test error on dimension mismatches."""
        with pytest.raises(ValueError, match=error_match):
            self.pearson.compute(x, y)
    
    def test_axis_dimension_errors(self):
        """Test axis-specific dimension errors."""
        X = np.array([[1, 2], [3, 4]])  # 2x2
        Y = np.array([[1, 2, 3]])       # 1x3
        
        # axis=0: should fail due to feature dimension mismatch
        with pytest.raises(ValueError, match="Feature dimension mismatch"):
            self.pearson.compute(X, Y, axis=0)
        
        # axis=1: should fail due to sample dimension mismatch
        with pytest.raises(ValueError, match="Sample dimension mismatch"):
            self.pearson.compute(X, Y, axis=1)
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.pearson.compute({"invalid": "input"})
    
    def test_get_distance_with_axis(self):
        """Test get_distance function with axis parameter."""
        X = np.array([[1, 2, 3], [2, 4, 6]])
        Y = np.array([[2, 3, 4], [3, 6, 9]])
        
        # Test axis=0 (default) - perfect correlations
        result_0 = get_distance("pearson", X, Y, axis=0)
        expected_0 = np.array([1.0, 1.0])
        check_array_metrics(lambda x, y: result_0, None, None, expected_0)
        
        # Test axis=1 - perfect correlations  
        result_1 = get_distance("pearson", X, Y, axis=1)
        expected_1 = np.array([1.0, 1.0, 1.0])
        check_array_metrics(lambda x, y: result_1, None, None, expected_1)
    
    def test_memory_efficiency_large_arrays(self):
        """Test memory efficiency with large arrays."""
        # Test that the implementation doesn't create unnecessary copies
        large_x = np.random.rand(500, 10)
        large_y = np.random.rand(500, 10)
        
        # Should compute without memory issues
        result = self.pearson.compute(large_x, large_y)
        
        assert result.shape == (500,)
        assert np.all(result >= -1.0) and np.all(result <= 1.0)
    
    def test_short_vectors_edge_case(self):
        """Test edge cases with very short vectors."""
        # Two-element vectors (minimum for meaningful correlation)
        x = [1, 3]
        y = [2, 6]  # Perfect positive correlation
        check_scalar_metric(self.pearson.compute, x, y, 1.0)
        
        x = [1, 3] 
        y = [6, 2]  # Perfect negative correlation
        check_scalar_metric(self.pearson.compute, x, y, -1.0)
        
        # A single element has no variance: undefined
        x_single = [5]
        y_single = [10]
        check_scalar_metric(self.pearson.compute, x_single, y_single, np.nan)


class TestPearsonSimilarityFileIntegration:
    """Test Pearson Correlation Similarity with file I/O integration."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.pearson = PearsonSimilarity()
        
        # Create test data with known correlations
        self.perfect_pos_x = np.array([1, 2, 3, 4, 5])
        self.perfect_pos_y = np.array([2, 4, 6, 8, 10])  # Perfect positive correlation
        self.perfect_neg_y = np.array([10, 8, 6, 4, 2])  # Perfect negative correlation
        self.array_data = np.array([
            [1, 2, 3, 4],     # Linear increasing
            [4, 3, 2, 1],     # Linear decreasing  
            [2, 2, 2, 2],     # Constant (zero variance)
            [1, 3, 2, 4]      # Mixed pattern
        ])
        self.matrix_data = np.array([[1, 2, 3], [2, 4, 6]])
    
    def test_integration_with_io_point_to_point(self):
        """Test integration with I/O for point-to-point correlations."""
        # Simulate loading data from files using prepare_data
        x_prepared, y_prepared = prepare_data(self.perfect_pos_x, self.perfect_pos_y)
        
        # Compute correlation
        result = self.pearson.compute(x_prepared, y_prepared)
        expected = 1.0  # Perfect positive correlation
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_negative_correlation(self):
        """Test negative correlation with file I/O integration."""
        x_prepared, y_prepared = prepare_data(self.perfect_pos_x, self.perfect_neg_y)
        
        result = self.pearson.compute(x_prepared, y_prepared)
        expected = -1.0  # Perfect negative correlation
        
        assert abs(result - expected) < 1e-10
    
    def test_integration_with_io_pairwise(self):
        """Test integration with I/O for pairwise correlations."""
        # Simulate loading data from file
        x_prepared, _ = prepare_data(self.array_data, None)
        
        # Compute pairwise correlations
        result = self.pearson.compute(x_prepared)
        
        # Verify shape and some known correlations
        assert result.shape == (4, 4)
        assert abs(result[0, 1] - (-1.0)) < 1e-10  # Perfect negative correlation
        assert np.isnan(result[0, 2])              # Undefined: constant vector
        assert np.isnan(result[2, 3])              # Undefined: constant with any
    
    def test_integration_with_io_axis_operations(self):
        """Test integration with I/O for axis operations."""
        # Simulate loading matrix data
        x_prepared, y_prepared = prepare_data(self.matrix_data, self.matrix_data)
        
        # Test row-wise correlations (should be 1.0 for identical matrices)
        result = self.pearson.compute(x_prepared, y_prepared, axis=0)
        
        # Should be row-wise correlations
        assert result.shape == (2,)
        assert np.allclose(result, 1.0)  # Identical matrices should have perfect correlation
        
        # Test column-wise correlations 
        result_cols = self.pearson.compute(x_prepared, y_prepared, axis=1)
        assert result_cols.shape == (3,)
        assert np.allclose(result_cols, 1.0)  # Identical matrices should have perfect correlation
    
    def test_no_file_support_in_similarity_function(self):
        """Test that similarity functions don't accept file paths directly."""
        # The similarity function should only accept numpy arrays, lists, or scalars
        # File handling should be done separately through prepare_data
        
        # This should work (numpy array)
        result1 = self.pearson.compute(self.perfect_pos_x, self.perfect_pos_y)
        
        # This should work (lists)
        result2 = self.pearson.compute([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
        
        # Results should be the same
        assert abs(result1 - result2) < 1e-10
        
        # String inputs (file paths) should raise TypeError through normalize_input
        with pytest.raises(TypeError):
            self.pearson.compute("fake_file.csv", self.perfect_pos_y)
    
    def test_integration_with_real_world_patterns(self):
        """Test with patterns that might occur in real data files."""
        # Simulate time series data (common in data files)
        time_series_1 = np.array([1, 1.5, 2.1, 2.8, 3.2, 4.1, 4.9, 5.5])  # Roughly increasing
        time_series_2 = np.array([5.2, 4.8, 4.1, 3.7, 3.0, 2.2, 1.8, 1.1])  # Roughly decreasing
        
        # Should have strong negative correlation
        x_prepared, y_prepared = prepare_data(time_series_1, time_series_2)
        result = self.pearson.compute(x_prepared, y_prepared)
        
        # Should be strongly negative (close to -1)
        assert result < -0.9
        assert result >= -1.0
        
        # Test with noisy linear relationship (common in real data)
        np.random.seed(42)  # For reproducible results
        x_noisy = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y_noisy = 2 * x_noisy + np.random.normal(0, 0.5, len(x_noisy))  # Linear + noise
        
        x_prep, y_prep = prepare_data(x_noisy, y_noisy)
        result_noisy = self.pearson.compute(x_prep, y_prep)
        
        # Should have strong positive correlation despite noise
        assert result_noisy > 0.8
        assert result_noisy <= 1.0
    
    def test_integration_with_missing_value_simulation(self):
        """Test behavior with data that might simulate missing values."""
        # Create data with potential "missing" value patterns
        # (In real scenarios, missing values would be handled in data preprocessing)
        
        # Data with outliers (common in real datasets)
        x_outliers = np.array([1, 2, 3, 4, 100, 6, 7, 8, 9, 10])  # One outlier
        y_outliers = np.array([2, 4, 6, 8, 10, 12, 14, 16, 18, 20])  # Clean linear pattern
        
        x_prep, y_prep = prepare_data(x_outliers, y_outliers)
        result = self.pearson.compute(x_prep, y_prep)
        
        # Outlier should reduce correlation but not make it negative
        assert 0.0 < result < 1.0
        
        # Test that correlation is sensitive to outliers (as expected)
        x_clean = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        y_clean = np.array([2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
        
        x_clean_prep, y_clean_prep = prepare_data(x_clean, y_clean)
        result_clean = self.pearson.compute(x_clean_prep, y_clean_prep)
        
        # Clean data should have perfect correlation
        assert abs(result_clean - 1.0) < 1e-10
        
        # Outlier data should have lower correlation
        assert result < result_clean


class TestCorrelationDistance:
    """Test cases for Correlation Distance (SciPy convention: 1 - Pearson correlation)."""

    def setup_method(self):
        self.corr = CorrelationDistance()

    def test_perfect_positive_and_negative(self):
        x = [1, 2, 3, 4, 5]
        y_pos = [2, 4, 6, 8, 10]   # r=1 -> d=0
        y_neg = [10, 8, 6, 4, 2]   # r=-1 -> d=2
        check_scalar_metric(self.corr.compute, x, y_pos, 0.0)
        check_scalar_metric(self.corr.compute, x, y_neg, 2.0)

    def test_constant_vector_handling(self):
        constant_vec = [3, 3, 3, 3]
        normal_vec = [1, 2, 3, 4]
        # r is undefined for a constant vector, so 1 - r is too: NaN, as in
        # scipy.spatial.distance.correlation
        check_scalar_metric(self.corr.compute, constant_vec, normal_vec, np.nan)
        check_scalar_metric(self.corr.compute, constant_vec, constant_vec, np.nan)

    def test_axis_1_column_wise_distances(self, sample_angular_points):
        X = np.array(sample_angular_points["matrix_X"])
        Y = np.array(sample_angular_points["matrix_Y"])
        # With two samples, correlation is ±1 when both columns have variance.
        # Here each X column is increasing, each Y column is decreasing -> r=-1 -> d=2.
        expected = np.array([2.0, 2.0, 2.0])
        result = self.corr.compute(X, Y, axis=1)
        check_array_metrics(lambda a, b: result, None, None, expected)
        # Registry
        result_get = get_distance("correlation", X, Y, axis=1)
        check_array_metrics(lambda a, b: result_get, None, None, expected)

    def test_pairwise_distance_diagonal_is_zero(self):
        X = np.array([
            [1, 2, 3, 4],
            [2, 4, 6, 8],
            [4, 3, 2, 1],
            [2, 2, 2, 2],  # constant
        ])
        result = self.corr.compute(X)
        assert result.shape == (4, 4)
        assert np.allclose(result, result.T, equal_nan=True)
        # Exactly 0 for every row whose correlation is defined; the constant
        # row is undefined against everything, itself included.
        assert np.all(np.diag(result)[:3] == 0.0)
        assert np.isnan(result[3]).all() and np.isnan(result[:, 3]).all()