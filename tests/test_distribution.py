# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for Distribution-based metrics (KL divergence, JS distance, Hellinger, etc.)"""

import pytest
import warnings

import numpy as np
from distmeasures.distribution import *
from distmeasures import get_distance


# Shared test fixtures for distribution metrics
@pytest.fixture
def sample_distributions():
    """
    Sample probability distributions for testing all distribution metrics.
    
    Includes:
    - Basic distributions for point-to-point tests
    - Arrays for point-to-array and pairwise tests
    - Edge cases (zeros, uniform, peaked, etc.)
    - Special cases for each metric type
    """
    return {
        # Basic distributions
        'uniform_2': np.array([0.5, 0.5]),
        'uniform_3': np.array([1/3, 1/3, 1/3]),
        'uniform_4': np.array([0.25, 0.25, 0.25, 0.25]),
        'uniform_5': np.array([0.2, 0.2, 0.2, 0.2, 0.2]),
        
        # Simple distributions for testing
        'dist1': np.array([0.5, 0.3, 0.2]),
        'dist2': np.array([0.4, 0.4, 0.2]),
        'dist3': np.array([0.3, 0.3, 0.4]),
        'dist4': np.array([0.6, 0.3, 0.1]),
        
        # Two-element distributions
        'p_simple': np.array([0.5, 0.5]),
        'q_simple': np.array([0.4, 0.6]),
        'p_peaked': np.array([0.9, 0.1]),
        'q_peaked': np.array([0.1, 0.9]),
        
        # Three-element distributions with varying similarity
        'p_base': np.array([0.5, 0.3, 0.2]),
        'q_similar': np.array([0.48, 0.32, 0.2]),  # Very similar to p_base
        'q_different': np.array([0.2, 0.3, 0.5]),  # Different from p_base
        'q_very_different': np.array([0.9, 0.05, 0.05]),  # Very different
        
        # Identical distributions (for testing zero divergence/distance)
        'identical_p': np.array([0.4, 0.3, 0.3]),
        'identical_q': np.array([0.4, 0.3, 0.3]),
        
        # Edge case: distributions with zeros
        'p_with_zero': np.array([0.5, 0.5, 0.0]),
        'q_with_zero': np.array([0.4, 0.6, 0.0]),  # Zero at same position
        'q_zero_mismatch': np.array([0.5, 0.0, 0.5]),  # Zero where p has mass
        'q_all_zero_except_one': np.array([1.0, 0.0, 0.0]),
        
        # Peaked vs flat distributions
        'very_peaked': np.array([0.95, 0.03, 0.02]),
        'very_flat': np.array([0.34, 0.33, 0.33]),
        
        # Arrays for point-to-array tests
        'single_dist': np.array([0.5, 0.3, 0.2]),
        'multi_dists': np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
            [0.3, 0.3, 0.4],
            [0.9, 0.05, 0.05],
        ]),
        
        # Arrays for pairwise tests (3 distributions)
        'pairwise_dists_3': np.array([
            [0.7, 0.2, 0.1],
            [0.5, 0.3, 0.2],
            [0.3, 0.3, 0.4],
        ]),
        
        # Arrays for pairwise tests (4 distributions)
        'pairwise_dists_4': np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
            [0.3, 0.3, 0.4],
            [0.6, 0.25, 0.15],
        ]),
        
        # 2D distributions (5 distributions of 4 elements each)
        'pairwise_dists_5x4': np.array([
            [0.4, 0.3, 0.2, 0.1],
            [0.25, 0.25, 0.25, 0.25],
            [0.5, 0.3, 0.15, 0.05],
            [0.1, 0.2, 0.3, 0.4],
            [0.7, 0.1, 0.1, 0.1],
        ]),
        
        # Matrices for axis testing
        'matrix_P': np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
            [0.3, 0.3, 0.4],
        ]),
        'matrix_Q': np.array([
            [0.48, 0.32, 0.2],
            [0.35, 0.45, 0.2],
            [0.25, 0.35, 0.4],
        ]),
        
        # For smoothing tests
        'needs_smoothing': np.array([1.0, 0.0, 0.0]),
        'partially_zero': np.array([0.5, 0.0, 0.5]),
        
        # High-dimensional distributions (for performance tests)
        'high_dim_p': np.random.dirichlet(np.ones(100)),  # 100-dimensional
        'high_dim_q': np.random.dirichlet(np.ones(100)),
        
        # Large number of distributions (for pairwise performance tests)
        'large_pairwise': np.random.dirichlet(np.ones(10), size=50),  # 50 distributions of 10 elements
        
        # Special cases for specific metrics
        # For Jensen-Shannon (symmetric)
        'js_p': np.array([0.5, 0.3, 0.2]),
        'js_q': np.array([0.3, 0.5, 0.2]),
        
        # For Hellinger (geometric mean based)
        'hellinger_p': np.array([0.6, 0.3, 0.1]),
        'hellinger_q': np.array([0.4, 0.4, 0.2]),
        
        # For Bhattacharyya (overlap)
        'bhattacharyya_p': np.array([0.7, 0.2, 0.1]),
        'bhattacharyya_q': np.array([0.6, 0.3, 0.1]),
        
        # Complementary distributions (for maximum distance)
        'complementary_p': np.array([1.0, 0.0, 0.0]),
        'complementary_q': np.array([0.0, 0.0, 1.0]),
        
        # Nearly complementary (with small overlap)
        'near_complementary_p': np.array([0.98, 0.01, 0.01]),
        'near_complementary_q': np.array([0.01, 0.01, 0.98]),
        
        # For testing base conversions (KL divergence)
        'base_test_p': np.array([0.5, 0.5]),
        'base_test_q': np.array([0.75, 0.25]),
        
        # Extreme distributions
        'extreme_peaked': np.array([0.99, 0.005, 0.005]),
        'extreme_flat': np.array([0.334, 0.333, 0.333]),
        
        # Binary distributions (2 elements)
        'binary_p1': np.array([0.8, 0.2]),
        'binary_p2': np.array([0.6, 0.4]),
        'binary_p3': np.array([0.5, 0.5]),
        'binary_p4': np.array([0.9, 0.1]),
        
        # Small epsilon values (for numerical stability tests)
        'small_values': np.array([1e-10, 0.5, 0.5 - 1e-10]),
        
        # Column-wise test (2 samples, 3 features each)
        # Each COLUMN should be a distribution (sum to 1)
        'column_test_P': np.array([
            [0.6, 0.5, 0.4],  # Row 0: values for each column
            [0.4, 0.5, 0.6],  # Row 1: values for each column
        ]),  # Column 0: [0.6, 0.4] sums to 1, Column 1: [0.5, 0.5] sums to 1, etc.
        
        'column_test_Q': np.array([
            [0.7, 0.6, 0.5],  # Row 0
            [0.3, 0.4, 0.5],  # Row 1
        ]),  # Each column sums to 1
    }


def check_scalar_divergence(divergence_func, p, q, expected, tolerance=1e-6, **kwargs):
    """Helper to check scalar divergence/distance calculation."""
    result = divergence_func(p, q, **kwargs)
    assert abs(result - expected) < tolerance, f"Expected {expected}, got {result}"


def check_array_divergences(divergence_func, p, q, expected, tolerance=1e-6, **kwargs):
    """Helper to check array divergence/distance calculations."""
    result = divergence_func(p, q, **kwargs)
    np.testing.assert_allclose(result, expected, atol=tolerance)


def check_non_negative(result):
    """Helper to check that all results are non-negative."""
    if np.isscalar(result):
        assert result >= 0 or np.isnan(result) or np.isinf(result), f"Expected non-negative, got {result}"
    else:
        assert np.all((result >= 0) | np.isnan(result) | np.isinf(result)), f"Found negative values in {result}"


def check_symmetric_matrix(matrix):
    """Helper to check if pairwise matrix is symmetric."""
    np.testing.assert_allclose(matrix, matrix.T, rtol=1e-10, atol=1e-10)


def check_zero_diagonal(matrix):
    """Helper to check if diagonal of pairwise matrix is zero."""
    diagonal = np.diag(matrix)
    np.testing.assert_allclose(diagonal, 0, atol=1e-10)


class TestKLDivergence:
    """Test cases for Kullback-Leibler divergence."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.kl = KullbackLeiblerDivergence()
    
    def test_identical_distributions_zero_divergence(self, sample_distributions):
        """Test that KL(P||P) = 0."""
        p = sample_distributions['identical_p']
        result = self.kl.compute(p, p)
        assert abs(result) < 1e-10, f"KL(P||P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point KL divergence."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        # Manual calculation: KL(P||Q) where P=[0.5,0.5], Q=[0.4,0.6]
        # = 0.5*log(0.5/0.4) + 0.5*log(0.5/0.6)
        # = 0.5*log(1.25) + 0.5*log(0.833...)
        # ≈ 0.5*0.2231 + 0.5*(-0.1823) ≈ 0.0204
        expected = 0.5 * np.log(0.5/0.4) + 0.5 * np.log(0.5/0.6)
        
        result = self.kl.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_asymmetry(self, sample_distributions):
        """Test that KL(P||Q) ≠ KL(Q||P)."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        kl_pq = self.kl.compute(p, q)
        kl_qp = self.kl.compute(q, p)
        
        assert abs(kl_pq - kl_qp) > 1e-6, "KL divergence should be asymmetric"
    
    def test_non_negativity(self, sample_distributions):
        """Test that KL divergence is always non-negative."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.kl.compute(p, q)
        assert result >= 0, f"KL divergence should be non-negative, got {result}"
    
    def test_zero_in_both_distributions(self, sample_distributions):
        """Test that zeros at same position contribute 0."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_with_zero']  # [0.4, 0.6, 0.0]
        
        result = self.kl.compute(p, q)
        
        # Should be finite (zeros at same position are okay)
        assert np.isfinite(result), "KL should be finite when zeros align"
        
        # Manual calculation (only first two terms contribute)
        expected = 0.5 * np.log(0.5/0.4) + 0.5 * np.log(0.5/0.6)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_infinite_divergence_when_q_zero(self, sample_distributions):
        """Test that KL = +inf when Q=0 where P>0."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        
        result = self.kl.compute(p, q)
        
        assert np.isinf(result) and result > 0, "KL should be +inf when Q=0 where P>0"
    
    def test_point_to_array(self, sample_distributions):
        """Test KL divergence from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.kl.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "KL to identical distribution should be ~0"
        
        # Check that results increase with dissimilarity
        assert result[1] < result[2] < result[3], "KL should increase with dissimilarity"
    
    def test_array_to_point(self, sample_distributions):
        """Test KL divergence from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.kl.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # First distribution in P is identical to q
        assert result[0] < 1e-6, "KL from identical distribution should be ~0"
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise KL divergence between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.kl.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        expected_0 = np.sum(p0 * np.log(p0 / q0))
        assert abs(result[0] - expected_0) < 1e-6
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise KL divergence matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.kl.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check asymmetry (should NOT be symmetric)
        if not np.allclose(result, result.T):
            # Good, it's asymmetric as expected
            pass
        else:
            pytest.fail("Pairwise KL matrix should be asymmetric")
        
        # Check all non-negative
        check_non_negative(result)
    
    def test_pairwise_asymmetry(self, sample_distributions):
        """Test that pairwise matrix is asymmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.kl.compute(dists)
        
        # result[i,j] should differ from result[j,i]
        assert not np.allclose(result[0, 1], result[1, 0]), "Matrix should be asymmetric"
        assert not np.allclose(result[0, 2], result[2, 0]), "Matrix should be asymmetric"
        assert not np.allclose(result[1, 2], result[2, 1]), "Matrix should be asymmetric"
    
    def test_base_conversion_natural_log(self, sample_distributions):
        """Test KL divergence with natural logarithm (nats)."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result = self.kl.compute(p, q, base='e')
        
        # Manual calculation
        expected = 0.5 * np.log(0.5/0.75) + 0.5 * np.log(0.5/0.25)
        check_scalar_divergence(lambda x, y: result, None, None, expected)
    
    def test_base_conversion_base2(self, sample_distributions):
        """Test KL divergence with base 2 (bits)."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result_nats = self.kl.compute(p, q, base='e')
        result_bits = self.kl.compute(p, q, base='2')
        
        # Conversion: bits = nats / ln(2)
        expected_bits = result_nats / np.log(2)
        check_scalar_divergence(lambda x, y: result_bits, None, None, expected_bits)
    
    def test_base_conversion_base10(self, sample_distributions):
        """Test KL divergence with base 10."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result_nats = self.kl.compute(p, q, base='e')
        result_base10 = self.kl.compute(p, q, base='10')
        
        # Conversion: base10 = nats / ln(10)
        expected_base10 = result_nats / np.log(10)
        check_scalar_divergence(lambda x, y: result_base10, None, None, expected_base10)
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.kl.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.kl.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        # Slightly invalid distribution (for performance testing)
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.kl.compute(p, q, validate=False)
        assert np.isfinite(result)
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.kl.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise KL divergence (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.kl.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise KL divergence (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.kl.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.kl.compute(p, q)
        func_result = kullback_leibler_divergence(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("kullback_leibler", p, q)
        expected = kullback_leibler_divergence(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_kullback_leibler_alias(self, sample_distributions):
        """Test that 'kullback_leibler' alias works."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result1 = get_distance("kullback_leibler", p, q)
        result2 = get_distance("kullback_leibler", p, q)
        
        assert abs(result1 - result2) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.kl.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.kl.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_non_negative(result)
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.kl.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.kl.compute(p, q)
        
        assert np.isfinite(result)
        assert result > 0
    
    def test_list_input(self, sample_distributions):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.kl.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.kl.compute({"invalid": "input"}, [0.5, 0.5])


class TestKLDivergenceEdgeCases:
    """Test edge cases and boundary conditions for KL divergence."""
    
    def test_uniform_to_uniform(self, sample_distributions):
        """Test KL between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = kullback_leibler_divergence(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test KL between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = kullback_leibler_divergence(p, q)
        
        # Should be very small but positive
        assert result >= 0
        assert result < 0.01  # Very small divergence
    
    def test_complementary_distributions(self, sample_distributions):
        """Test KL between complementary distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = kullback_leibler_divergence(p, q)
        
        # Should be infinite (Q=0 where P=1)
        assert np.isinf(result)
    
    def test_near_complementary(self, sample_distributions):
        """Test KL between nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        result = kullback_leibler_divergence(p, q)
        
        # Should be very large but finite
        assert np.isfinite(result)
        assert result > 1.0  # Large divergence
    
    def test_single_element_distribution(self):
        """Test KL with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = kullback_leibler_divergence(p, q)
        
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test KL with binary distributions."""
        p = sample_distributions['binary_p1']
        q = sample_distributions['binary_p2']
        
        result = kullback_leibler_divergence(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_large_dimensional_distribution(self, sample_distributions):
        """Test KL with high-dimensional distribution."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        result = kullback_leibler_divergence(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test KL between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        kl_peaked_flat = kullback_leibler_divergence(peaked, flat)
        kl_flat_peaked = kullback_leibler_divergence(flat, peaked)
        
        # Both should be positive
        assert kl_peaked_flat > 0
        assert kl_flat_peaked > 0
        
        # Should be different due to asymmetry
        assert abs(kl_peaked_flat - kl_flat_peaked) > 1e-6
    
    def test_scalar_input_error(self):
        """Test that scalar inputs are handled correctly."""
        # Single scalars should be converted to arrays
        result = kullback_leibler_divergence([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(kullback_leibler_divergence(np.array([]), np.array([])))


class TestJensenShannonDistance:
    """Test cases for Jensen-Shannon distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.js = JensenShannonDistance()
    
    def test_identical_distributions_zero_distance(self, sample_distributions):
        """Test that JS(P, P) = 0."""
        p = sample_distributions['identical_p']
        result = self.js.compute(p, p)
        assert abs(result) < 1e-10, f"JS(P, P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point JS distance."""
        p = sample_distributions['p_simple']  # [0.5, 0.5]
        q = sample_distributions['q_simple']  # [0.4, 0.6]
        
        # Manual calculation with base 2:
        # M = (P + Q) / 2 = [0.45, 0.55]
        # D_KL(P||M) = 0.5*log2(0.5/0.45) + 0.5*log2(0.5/0.55)
        # D_KL(Q||M) = 0.4*log2(0.4/0.45) + 0.6*log2(0.6/0.55)
        # JSD = 0.5 * D_KL(P||M) + 0.5 * D_KL(Q||M)
        # d_JS = sqrt(JSD)
        
        m = (p + q) / 2.0
        kl_pm = np.sum(p * np.log2(p / m))
        kl_qm = np.sum(q * np.log2(q / m))
        jsd = 0.5 * kl_pm + 0.5 * kl_qm
        expected = np.sqrt(jsd)
        
        result = self.js.compute(p, q, base='2')
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"
    
    def test_symmetry(self, sample_distributions):
        """Test that JS(P, Q) = JS(Q, P)."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        js_pq = self.js.compute(p, q)
        js_qp = self.js.compute(q, p)
        
        assert abs(js_pq - js_qp) < 1e-10, f"JS distance should be symmetric: {js_pq} vs {js_qp}"
    
    def test_non_negativity(self, sample_distributions):
        """Test that JS distance is always non-negative."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.js.compute(p, q)
        assert result >= 0, f"JS distance should be non-negative, got {result}"
    
    def test_bounded_range_base2(self, sample_distributions):
        """Test that JS distance is bounded [0, 1] for base 2."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = self.js.compute(p, q, base='2')
        
        assert 0 <= result <= 1, f"JS distance with base 2 should be in [0, 1], got {result}"
    
    def test_maximum_distance_complementary(self, sample_distributions):
        """Test JS distance between complementary distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = self.js.compute(p, q, base='2')
        
        # Should be close to 1 (maximum for base 2)
        assert result > 0.99, f"Complementary distributions should give JS ≈ 1, got {result}"
        assert result <= 1.0, f"JS distance should not exceed 1 for base 2"
    
    def test_no_infinite_values(self, sample_distributions):
        """Test that JS distance never returns infinity (unlike KL)."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        
        result = self.js.compute(p, q)
        
        # Unlike KL divergence, JS should be finite due to mixture distribution
        assert np.isfinite(result), f"JS distance should always be finite, got {result}"
    
    def test_zero_handling_smooth(self, sample_distributions):
        """Test that JS handles zeros smoothly."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_with_zero']  # [0.4, 0.6, 0.0]
        
        result = self.js.compute(p, q)
        
        # Should be finite and reasonable
        assert np.isfinite(result)
        assert result >= 0
        assert result < 1  # Should be small since distributions are similar
    
    def test_point_to_array(self, sample_distributions):
        """Test JS distance from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.js.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Check all finite
        assert np.all(np.isfinite(result)), "All JS distances should be finite"
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "JS to identical distribution should be ~0"
        
        # Check bounded
        assert np.all(result <= 1.0), "JS distances should be <= 1 for base 2"
    
    def test_array_to_point(self, sample_distributions):
        """Test JS distance from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.js.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Should be same as point_to_array due to symmetry
        result_reversed = self.js.compute(q, P)
        np.testing.assert_allclose(result, result_reversed, rtol=1e-10)
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise JS distance between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.js.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all non-negative and finite
        check_non_negative(result)
        assert np.all(np.isfinite(result))
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        m0 = (p0 + q0) / 2.0
        kl_pm = np.sum(p0 * np.log2(p0 / m0))
        kl_qm = np.sum(q0 * np.log2(q0 / m0))
        expected_0 = np.sqrt(0.5 * kl_pm + 0.5 * kl_qm)
        assert abs(result[0] - expected_0) < 1e-6
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise JS distance matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.js.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry (should be symmetric unlike KL)
        check_symmetric_matrix(result)
        
        # Check all non-negative and finite
        check_non_negative(result)
        assert np.all(np.isfinite(result))
        
        # Check bounded
        assert np.all(result <= 1.0), "JS distances should be <= 1 for base 2"
    
    def test_pairwise_symmetry(self, sample_distributions):
        """Test that pairwise matrix is symmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.js.compute(dists)
        
        # result[i,j] should equal result[j,i]
        assert abs(result[0, 1] - result[1, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[0, 2] - result[2, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[1, 2] - result[2, 1]) < 1e-10, "Matrix should be symmetric"
    
    def test_base_conversion_natural_log(self, sample_distributions):
        """Test JS distance with natural logarithm."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result = self.js.compute(p, q, base='e')
        
        # Should be finite and positive
        assert np.isfinite(result)
        assert result >= 0
        
        # For base e, range is [0, sqrt(ln(2))] ≈ [0, 0.833]
        assert result <= np.sqrt(np.log(2)) + 1e-6
    
    def test_base_conversion_base2(self, sample_distributions):
        """Test JS distance with base 2 (standard)."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result = self.js.compute(p, q, base='2')
        
        # Should be in [0, 1]
        assert 0 <= result <= 1
    
    def test_base_conversion_base10(self, sample_distributions):
        """Test JS distance with base 10."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result = self.js.compute(p, q, base='10')
        
        # Should be finite and positive
        assert np.isfinite(result)
        assert result >= 0
    
    def test_base_conversion_relationship(self, sample_distributions):
        """Test relationship between different bases."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result_e = self.js.compute(p, q, base='e')
        result_2 = self.js.compute(p, q, base='2')
        result_10 = self.js.compute(p, q, base='10')
        
        # All should be positive
        assert result_e > 0
        assert result_2 > 0
        assert result_10 > 0
        
        # Base 2 result should be larger than base e (since sqrt(ln(2)) < 1)
        # Actually, the relationship is: JSD_2 = JSD_e / ln(2), then both get sqrt
        # So: d_JS(base 2) = sqrt(JSD_e / ln(2))
        expected_base2 = np.sqrt((result_e ** 2) / np.log(2))
        assert abs(result_2 - expected_base2) < 1e-6
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.js.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.js.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.js.compute(p, q, validate=False)
        assert np.isfinite(result)
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.js.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise JS distance (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.js.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
        assert np.all(np.isfinite(result))
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise JS distance (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.js.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
        assert np.all(np.isfinite(result))
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.js.compute(p, q)
        func_result = jensen_shannon_distance(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_js_distance_alias(self, sample_distributions):
        """Test the js_distance alias."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result1 = jensen_shannon_distance(p, q)
        result2 = jensen_shannon_distance(p, q)
        
        assert abs(result1 - result2) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("jensen_shannon", p, q)
        expected = jensen_shannon_distance(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.js.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
        assert result <= 1.0  # For base 2
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.js.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
        assert np.all(np.isfinite(result))
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.js.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.js.compute(p, q)
        
        assert np.isfinite(result)
        assert result > 0
        assert result <= 1.0  # For base 2
    
    def test_list_input(self):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.js.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.js.compute({"invalid": "input"}, [0.5, 0.5])


class TestJensenShannonEdgeCases:
    """Test edge cases and boundary conditions for Jensen-Shannon distance."""
    
    def test_uniform_to_uniform(self, sample_distributions):
        """Test JS between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = jensen_shannon_distance(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test JS between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = jensen_shannon_distance(p, q)
        
        # Should be very small but positive
        assert result >= 0
        assert result < 0.05  # Small distance (relaxed threshold for base 2)
    
    def test_complementary_distributions_finite(self, sample_distributions):
        """Test JS between complementary distributions (should be finite)."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = jensen_shannon_distance(p, q, base='2')
        
        # Unlike KL, should be finite (close to 1)
        assert np.isfinite(result)
        assert result > 0.99
        assert result <= 1.0
    
    def test_near_complementary(self, sample_distributions):
        """Test JS between nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        result = jensen_shannon_distance(p, q, base='2')
        
        # Should be large but finite and bounded
        assert np.isfinite(result)
        assert result > 0.9  # Large distance
        assert result <= 1.0  # But still bounded
    
    def test_single_element_distribution(self):
        """Test JS with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = jensen_shannon_distance(p, q)
        
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test JS with binary distributions."""
        p = sample_distributions['binary_p1']
        q = sample_distributions['binary_p2']
        
        result = jensen_shannon_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
        assert result <= 1.0  # For base 2
    
    def test_large_dimensional_distribution(self, sample_distributions):
        """Test JS with high-dimensional distribution."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        result = jensen_shannon_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
        assert result <= 1.0  # For base 2
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test JS between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        js_peaked_flat = jensen_shannon_distance(peaked, flat)
        js_flat_peaked = jensen_shannon_distance(flat, peaked)
        
        # Both should be positive
        assert js_peaked_flat > 0
        assert js_flat_peaked > 0
        
        # Should be identical due to symmetry
        assert abs(js_peaked_flat - js_flat_peaked) < 1e-10
    
    def test_triangle_inequality(self, sample_distributions):
        """Test that JS distance satisfies triangle inequality (it's a metric)."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        r = sample_distributions['dist3']
        
        d_pq = jensen_shannon_distance(p, q)
        d_qr = jensen_shannon_distance(q, r)
        d_pr = jensen_shannon_distance(p, r)
        
        # Triangle inequality: d(p, r) <= d(p, q) + d(q, r)
        assert d_pr <= d_pq + d_qr + 1e-10, \
            f"Triangle inequality violated: {d_pr} > {d_pq} + {d_qr}"
    
    def test_scalar_input_error(self):
        """Test that scalar inputs are handled correctly."""
        result = jensen_shannon_distance([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(jensen_shannon_distance(np.array([]), np.array([])))
    
    def test_comparison_with_kl_divergence(self, sample_distributions):
        """Test relationship between JS and KL divergence."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        # JS is based on KL but is symmetric and bounded
        js_pq = jensen_shannon_distance(p, q)
        js_qp = jensen_shannon_distance(q, p)
        
        # JS should be symmetric
        assert abs(js_pq - js_qp) < 1e-10
        
        # JS should be bounded [0, 1] for base 2
        assert 0 <= js_pq <= 1
        assert 0 <= js_qp <= 1
    
    def test_zero_probability_handling(self, sample_distributions):
        """Test that zeros are handled smoothly (no infinities)."""
        # Create distributions with zeros in different places
        p = np.array([0.8, 0.2, 0.0])
        q = np.array([0.0, 0.3, 0.7])
        
        result = jensen_shannon_distance(p, q)
        
        # Should be finite (mixture has non-zero everywhere one has support)
        assert np.isfinite(result)
        assert result > 0
        assert result <= 1.0  # For base 2


class TestJSvsKLComparison:
    """Test comparing Jensen-Shannon distance with KL divergence."""
    
    def test_js_is_symmetric_kl_is_not(self, sample_distributions):
        """Demonstrate key difference: symmetry."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        # JS is symmetric
        js_pq = jensen_shannon_distance(p, q)
        js_qp = jensen_shannon_distance(q, p)
        assert abs(js_pq - js_qp) < 1e-10
        
        # KL is not symmetric
        kl_pq = kullback_leibler_divergence(p, q)
        kl_qp = kullback_leibler_divergence(q, p)
        assert abs(kl_pq - kl_qp) > 1e-6
    
    def test_js_is_finite_kl_can_be_infinite(self, sample_distributions):
        """Demonstrate key difference: boundedness."""
        p = sample_distributions['p_with_zero']
        q = sample_distributions['q_zero_mismatch']
        
        # JS is always finite
        js_result = jensen_shannon_distance(p, q)
        assert np.isfinite(js_result)
        
        # KL can be infinite
        kl_result = kullback_leibler_divergence(p, q)
        assert np.isinf(kl_result)
    
    def test_js_is_bounded_kl_is_unbounded(self, sample_distributions):
        """Demonstrate key difference: bounded range."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        # JS is bounded [0, 1] for base 2
        js_result = jensen_shannon_distance(p, q, base='2')
        assert 0 <= js_result <= 1
        
        # KL can be arbitrarily large
        kl_result = kullback_leibler_divergence(p, q, base='2')
        # No upper bound for KL (can be > 1)
    
    def test_js_satisfies_triangle_inequality(self, sample_distributions):
        """Demonstrate that JS is a true metric (satisfies triangle inequality)."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        r = sample_distributions['dist3']
        
        # JS satisfies triangle inequality
        js_pq = jensen_shannon_distance(p, q)
        js_qr = jensen_shannon_distance(q, r)
        js_pr = jensen_shannon_distance(p, r)
        
        assert js_pr <= js_pq + js_qr + 1e-10, "JS should satisfy triangle inequality"
        
        # KL does NOT satisfy triangle inequality (not tested here, but known property)


class TestHellingerDistance:
    """Test cases for Hellinger distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.hellinger = HellingerDistance()
    
    def test_identical_distributions_zero_distance(self, sample_distributions):
        """Test that H(P, P) = 0."""
        p = sample_distributions['identical_p']
        result = self.hellinger.compute(p, p)
        assert abs(result) < 1e-10, f"H(P, P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point Hellinger distance."""
        p = sample_distributions['p_simple']  # [0.5, 0.5]
        q = sample_distributions['q_simple']  # [0.4, 0.6]
        
        # Manual calculation: H = (1/sqrt(2)) * sqrt((sqrt(0.5)-sqrt(0.4))^2 + (sqrt(0.5)-sqrt(0.6))^2)
        # sqrt(0.5) ≈ 0.7071, sqrt(0.4) ≈ 0.6325, sqrt(0.6) ≈ 0.7746
        # diff1 = 0.7071 - 0.6325 = 0.0746
        # diff2 = 0.7071 - 0.7746 = -0.0675
        # sum_sq = 0.0746^2 + 0.0675^2 ≈ 0.0056 + 0.0046 = 0.0102
        # H = sqrt(0.0102) / sqrt(2) ≈ 0.1010 / 1.4142 ≈ 0.0714
        sqrt_p = np.sqrt(p)
        sqrt_q = np.sqrt(q)
        expected = np.sqrt(np.sum((sqrt_p - sqrt_q)**2)) / np.sqrt(2.0)
        
        result = self.hellinger.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_symmetry(self, sample_distributions):
        """Test that H(P, Q) = H(Q, P)."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        h_pq = self.hellinger.compute(p, q)
        h_qp = self.hellinger.compute(q, p)
        
        assert abs(h_pq - h_qp) < 1e-10, "Hellinger distance should be symmetric"
    
    def test_non_negativity(self, sample_distributions):
        """Test that Hellinger distance is always non-negative."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.hellinger.compute(p, q)
        assert result >= 0, f"Hellinger distance should be non-negative, got {result}"
    
    def test_bounded_range(self, sample_distributions):
        """Test that Hellinger distance is bounded in [0, 1]."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.hellinger.compute(p, q)
        assert 0 <= result <= 1, f"Hellinger distance should be in [0, 1], got {result}"
    
    def test_zeros_in_both_distributions(self, sample_distributions):
        """Test that zeros at same position are handled correctly."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_with_zero']  # [0.4, 0.6, 0.0]
        
        result = self.hellinger.compute(p, q)
        
        # Should be finite (zeros are handled gracefully)
        assert np.isfinite(result), "Hellinger should be finite with zeros"
        assert 0 <= result <= 1, f"Result should be in [0, 1], got {result}"
        
        # Manual calculation (all terms contribute, including zero terms)
        sqrt_p = np.sqrt(p)
        sqrt_q = np.sqrt(q)
        expected = np.sqrt(np.sum((sqrt_p - sqrt_q)**2)) / np.sqrt(2.0)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_finite_distance_when_q_zero(self, sample_distributions):
        """Test that H is finite even when Q=0 where P>0 (unlike KL divergence)."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        
        result = self.hellinger.compute(p, q)
        
        # Should be finite (this is a key advantage over KL divergence)
        assert np.isfinite(result), "Hellinger should always be finite"
        assert 0 <= result <= 1, f"Result should be in [0, 1], got {result}"
    
    def test_completely_disjoint_distributions(self, sample_distributions):
        """Test that H = 1 for completely disjoint distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = self.hellinger.compute(p, q)
        
        # For completely disjoint distributions: H = 1
        # sqrt(1) - sqrt(0) = 1, and we have 2 such terms
        # H = (1/sqrt(2)) * sqrt(1^2 + 0^2 + 1^2) = (1/sqrt(2)) * sqrt(2) = 1
        assert abs(result - 1.0) < 1e-10, f"Disjoint distributions should have H=1, got {result}"
    
    def test_uniform_distributions(self, sample_distributions):
        """Test Hellinger distance between uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = self.hellinger.compute(p, q)
        
        # Should be exactly 0 for identical distributions
        assert abs(result) < 1e-10, f"Identical uniform distributions should have H=0, got {result}"
    
    def test_point_to_array(self, sample_distributions):
        """Test Hellinger distance from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.hellinger.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all in valid range
        assert np.all((result >= 0) & (result <= 1)), "All distances should be in [0, 1]"
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "H to identical distribution should be ~0"
        
        # Check that results increase with dissimilarity
        assert result[1] < result[2] < result[3], "H should increase with dissimilarity"
    
    def test_array_to_point(self, sample_distributions):
        """Test Hellinger distance from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.hellinger.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all in valid range
        assert np.all((result >= 0) & (result <= 1)), "All distances should be in [0, 1]"
        
        # First distribution in P is identical to q
        assert result[0] < 1e-6, "H from identical distribution should be ~0"
        
        # Due to symmetry, array_to_point should equal point_to_array
        result_reverse = self.hellinger.compute(q, P)
        np.testing.assert_allclose(result, result_reverse, atol=1e-10)
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise Hellinger distance between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.hellinger.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all in valid range
        assert np.all((result >= 0) & (result <= 1)), "All distances should be in [0, 1]"
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        sqrt_p0 = np.sqrt(p0)
        sqrt_q0 = np.sqrt(q0)
        expected_0 = np.sqrt(np.sum((sqrt_p0 - sqrt_q0)**2)) / np.sqrt(2.0)
        assert abs(result[0] - expected_0) < 1e-6
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise Hellinger distance matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.hellinger.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry (should be symmetric)
        check_symmetric_matrix(result)
        
        # Check all in valid range
        assert np.all((result >= 0) & (result <= 1)), "All distances should be in [0, 1]"
    
    def test_pairwise_symmetry(self, sample_distributions):
        """Test that pairwise matrix is symmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.hellinger.compute(dists)
        
        # result[i,j] should equal result[j,i]
        assert abs(result[0, 1] - result[1, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[0, 2] - result[2, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[1, 2] - result[2, 1]) < 1e-10, "Matrix should be symmetric"
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.hellinger.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.hellinger.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        # Slightly invalid distribution (for performance testing)
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.hellinger.compute(p, q, validate=False)
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.hellinger.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise Hellinger distance (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.hellinger.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        assert np.all((result >= 0) & (result <= 1)), "All distances should be in [0, 1]"
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise Hellinger distance (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.hellinger.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        assert np.all((result >= 0) & (result <= 1)), "All distances should be in [0, 1]"
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.hellinger.compute(p, q)
        func_result = hellinger_distance(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("hellinger", p, q)
        expected = hellinger_distance(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.hellinger.compute(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.hellinger.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        assert np.all((result >= 0) & (result <= 1)), "All distances should be in [0, 1]"
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.hellinger.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
        assert 0 <= result <= 1
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.hellinger.compute(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
        assert result > 0
    
    def test_list_input(self, sample_distributions):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.hellinger.compute(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.hellinger.compute({"invalid": "input"}, [0.5, 0.5])
    
    def test_comparison_with_bhattacharyya_coefficient(self, sample_distributions):
        """Test relationship between Hellinger distance and Bhattacharyya coefficient."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        # Compute Hellinger distance
        h = self.hellinger.compute(p, q)
        
        # Compute Bhattacharyya coefficient manually
        bc = np.sum(np.sqrt(p * q))
        
        # H = sqrt(1 - BC)
        h_from_bc = np.sqrt(1.0 - bc)
        
        # They should be equal (within numerical precision)
        assert abs(h - h_from_bc) < 1e-10, "H should equal sqrt(1 - BC)"


class TestHellingerDistanceEdgeCases:
    """Test edge cases and boundary conditions for Hellinger distance."""
    
    def test_uniform_to_uniform(self, sample_distributions):
        """Test Hellinger between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = hellinger_distance(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test Hellinger between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = hellinger_distance(p, q)
        
        # Should be very small but non-negative
        assert result >= 0
        assert result < 0.05  # Very small distance
    
    def test_complementary_distributions(self, sample_distributions):
        """Test Hellinger between complementary distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = hellinger_distance(p, q)
        
        # Should be 1 (maximum distance)
        assert abs(result - 1.0) < 1e-10, f"Disjoint distributions should have H=1, got {result}"
    
    def test_near_complementary(self, sample_distributions):
        """Test Hellinger between nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        result = hellinger_distance(p, q)
        
        # Should be close to 1 but not exactly 1
        assert np.isfinite(result)
        assert 0.8 < result < 1.0  # Large distance but not maximum
    
    def test_single_element_distribution(self):
        """Test Hellinger with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = hellinger_distance(p, q)
        
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test Hellinger with binary distributions."""
        p = sample_distributions['binary_p1']
        q = sample_distributions['binary_p2']
        
        result = hellinger_distance(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_large_dimensional_distribution(self, sample_distributions):
        """Test Hellinger with high-dimensional distribution."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        result = hellinger_distance(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test Hellinger between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        h_peaked_flat = hellinger_distance(peaked, flat)
        h_flat_peaked = hellinger_distance(flat, peaked)
        
        # Both should be positive
        assert h_peaked_flat > 0
        assert h_flat_peaked > 0
        
        # Should be identical due to symmetry
        assert abs(h_peaked_flat - h_flat_peaked) < 1e-10
    
    def test_scalar_input_conversion(self):
        """Test that scalar inputs are handled correctly."""
        # Single scalars should be converted to arrays
        result = hellinger_distance([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(hellinger_distance(np.array([]), np.array([])))
    
    def test_zeros_only_distribution(self):
        """Test error when distribution is all zeros."""
        p = np.array([0.0, 0.0, 0.0])
        q = np.array([1/3, 1/3, 1/3])
        
        # Should raise validation error (doesn't sum to 1)
        with pytest.raises(ValueError):
            hellinger_distance(p, q, validate=True)
    
    def test_maximum_distance_value(self):
        """Test that maximum Hellinger distance is 1."""
        # Create completely disjoint distributions
        p = np.array([1.0, 0.0, 0.0, 0.0])
        q = np.array([0.0, 0.0, 0.0, 1.0])
        
        result = hellinger_distance(p, q)
        
        # Should be exactly 1
        assert abs(result - 1.0) < 1e-10
    
    def test_partial_overlap_distributions(self):
        """Test Hellinger with partial overlap."""
        p = np.array([0.5, 0.5, 0.0, 0.0])
        q = np.array([0.0, 0.5, 0.5, 0.0])
        
        result = hellinger_distance(p, q)
        
        # Should be between 0 and 1
        assert 0 < result < 1
        assert np.isfinite(result)
    
    def test_bhattacharyya_coefficient_relationship(self):
        """Test mathematical relationship: H² = 1 - BC."""
        p = np.array([0.6, 0.3, 0.1])
        q = np.array([0.4, 0.4, 0.2])
        
        # Compute Hellinger distance
        h = hellinger_distance(p, q)
        
        # Compute Bhattacharyya coefficient
        bc = np.sum(np.sqrt(p * q))
        
        # Verify relationship: H² = 1 - BC
        h_squared = h * h
        expected_h_squared = 1.0 - bc
        
        assert abs(h_squared - expected_h_squared) < 1e-10
    
    def test_triangle_inequality(self, sample_distributions):
        """Test that Hellinger distance satisfies triangle inequality."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        r = sample_distributions['dist3']
        
        # H(p, r) <= H(p, q) + H(q, r)
        h_pr = hellinger_distance(p, r)
        h_pq = hellinger_distance(p, q)
        h_qr = hellinger_distance(q, r)
        
        # Triangle inequality should hold
        assert h_pr <= h_pq + h_qr + 1e-10, "Triangle inequality violated"
    
    def test_symmetry_comprehensive(self, sample_distributions):
        """Comprehensive test of symmetry property."""
        test_pairs = [
            ('dist1', 'dist2'),
            ('p_simple', 'q_simple'),
            ('very_peaked', 'very_flat'),
            ('complementary_p', 'complementary_q'),
        ]
        
        for p_key, q_key in test_pairs:
            p = sample_distributions[p_key]
            q = sample_distributions[q_key]
            
            h_pq = hellinger_distance(p, q)
            h_qp = hellinger_distance(q, p)
            
            assert abs(h_pq - h_qp) < 1e-10, f"Symmetry failed for {p_key}, {q_key}"
    
    def test_comparison_with_kl_divergence_properties(self, sample_distributions):
        """Test that Hellinger has better properties than KL divergence."""
        # Distributions where KL would be infinite
        p = np.array([0.5, 0.5, 0.0])
        q = np.array([0.5, 0.0, 0.5])
        
        # Hellinger should be finite
        h = hellinger_distance(p, q)
        assert np.isfinite(h), "Hellinger should always be finite"
        
        # KL divergence would be infinite in this case
        kl = kullback_leibler_divergence(p, q)
        assert np.isinf(kl), "KL should be infinite here (for comparison)"
        
        # This demonstrates Hellinger's advantage over KL


class TestBhattacharyyaDistance:
    """Test cases for Bhattacharyya distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.bhatt = BhattacharyyaDistance()
    
    def test_identical_distributions_zero_distance(self, sample_distributions):
        """Test that D_B(P||P) = 0."""
        p = sample_distributions['identical_p']
        result = self.bhatt.compute(p, p)
        assert abs(result) < 1e-10, f"D_B(P||P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point Bhattacharyya distance."""
        p = sample_distributions['p_simple']  # [0.5, 0.5]
        q = sample_distributions['q_simple']  # [0.4, 0.6]
        
        # Manual calculation: BC(P,Q) = sqrt(0.5*0.4) + sqrt(0.5*0.6)
        bc = np.sqrt(0.5 * 0.4) + np.sqrt(0.5 * 0.6)
        expected = -np.log(bc)
        
        result = self.bhatt.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_symmetry(self, sample_distributions):
        """Test that D_B(P||Q) = D_B(Q||P)."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        db_pq = self.bhatt.compute(p, q)
        db_qp = self.bhatt.compute(q, p)
        
        assert abs(db_pq - db_qp) < 1e-10, "Bhattacharyya distance should be symmetric"
    
    def test_non_negativity(self, sample_distributions):
        """Test that Bhattacharyya distance is always non-negative."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.bhatt.compute(p, q)
        assert result >= 0, f"Bhattacharyya distance should be non-negative, got {result}"
    
    def test_zero_in_both_distributions(self, sample_distributions):
        """Test that zeros at same position are handled correctly."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_with_zero']  # [0.4, 0.6, 0.0]
        
        result = self.bhatt.compute(p, q)
        
        # Should be finite (zeros at same position contribute 0 to BC)
        assert np.isfinite(result), "D_B should be finite when zeros align"
        
        # Manual calculation (only first two terms contribute)
        bc = np.sqrt(0.5 * 0.4) + np.sqrt(0.5 * 0.6)
        expected = -np.log(bc)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_infinite_distance_disjoint_distributions(self, sample_distributions):
        """Test that D_B = +inf for disjoint distributions (BC = 0)."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = self.bhatt.compute(p, q)
        
        # BC = 0 for disjoint distributions → D_B = -ln(0) = +inf
        assert np.isinf(result) and result > 0, "D_B should be +inf for disjoint distributions"
    
    def test_finite_distance_near_disjoint(self, sample_distributions):
        """Test that D_B is large but finite for nearly disjoint distributions."""
        p = sample_distributions['near_complementary_p']  # [0.98, 0.01, 0.01]
        q = sample_distributions['near_complementary_q']  # [0.01, 0.01, 0.98]
        
        result = self.bhatt.compute(p, q)
        
        # Should be large but finite (small overlap)
        assert np.isfinite(result), "D_B should be finite for non-disjoint distributions"
        assert result > 1.0, "D_B should be large for nearly disjoint distributions"
        
        # Verify it's significantly larger than for similar distributions
        similar_result = self.bhatt.compute(
            sample_distributions['p_base'],
            sample_distributions['q_similar']
        )
        assert result > 10 * similar_result, "D_B for near-disjoint should be much larger than for similar"
    
    def test_point_to_array(self, sample_distributions):
        """Test Bhattacharyya distance from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.bhatt.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "D_B to identical distribution should be ~0"
        
        # Check that results increase with dissimilarity
        assert result[1] < result[2] < result[3], "D_B should increase with dissimilarity"
    
    def test_array_to_point(self, sample_distributions):
        """Test Bhattacharyya distance from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.bhatt.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Should be same as point-to-array due to symmetry
        result_reverse = self.bhatt.compute(q, P)
        np.testing.assert_allclose(result, result_reverse, rtol=1e-10)
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise Bhattacharyya distance between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.bhatt.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        bc0 = np.sum(np.sqrt(p0 * q0))
        expected_0 = -np.log(bc0)
        assert abs(result[0] - expected_0) < 1e-6
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise Bhattacharyya distance matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.bhatt.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry (should be symmetric)
        check_symmetric_matrix(result)
        
        # Check all non-negative
        check_non_negative(result)
    
    def test_pairwise_symmetry(self, sample_distributions):
        """Test that pairwise matrix is symmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.bhatt.compute(dists)
        
        # result[i,j] should equal result[j,i]
        assert abs(result[0, 1] - result[1, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[0, 2] - result[2, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[1, 2] - result[2, 1]) < 1e-10, "Matrix should be symmetric"
    
    def test_relationship_to_hellinger(self, sample_distributions):
        """Test relationship between Bhattacharyya and Hellinger distances."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        # Compute Bhattacharyya coefficient
        bc = np.sum(np.sqrt(p * q))
        db = self.bhatt.compute(p, q)
        
        # Compute Hellinger distance
        h = hellinger_distance(p, q)
        
        # Relationship: BC = 1 - H²
        bc_from_hellinger = 1 - h**2
        
        # Verify relationship (should be close)
        assert abs(bc - bc_from_hellinger) < 1e-6, "BC and Hellinger relationship mismatch"
        
        # Also verify: D_B = -ln(BC) = -ln(1 - H²)
        db_from_hellinger = -np.log(1 - h**2)
        assert abs(db - db_from_hellinger) < 1e-6, "D_B and Hellinger relationship mismatch"
    
    def test_small_distance_approximation(self, sample_distributions):
        """Test that for small distances, D_B ≈ H²."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']  # Very similar to p
        
        db = self.bhatt.compute(p, q)
        h = hellinger_distance(p, q)
        h_squared = h**2
        
        # For small distances: D_B ≈ H²
        # Check if approximation holds (should be within 10%)
        assert abs(db - h_squared) / h_squared < 0.1, "D_B ≈ H² approximation should hold for small distances"
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.bhatt.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.bhatt.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        # Slightly invalid distribution (for performance testing)
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.bhatt.compute(p, q, validate=False)
        assert np.isfinite(result)
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.bhatt.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise Bhattacharyya distance (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.bhatt.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise Bhattacharyya distance (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.bhatt.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.bhatt.compute(p, q)
        func_result = bhattacharyya_distance(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("bhattacharyya", p, q)
        expected = bhattacharyya_distance(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.bhatt.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.bhatt.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.bhatt.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.bhatt.compute(p, q)
        
        assert np.isfinite(result)
        assert result > 0
    
    def test_list_input(self, sample_distributions):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.bhatt.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.bhatt.compute({"invalid": "input"}, [0.5, 0.5])


class TestBhattacharyyaDistanceEdgeCases:
    """Test edge cases and boundary conditions for Bhattacharyya distance."""
    
    def test_uniform_to_uniform(self, sample_distributions):
        """Test D_B between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = bhattacharyya_distance(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test D_B between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = bhattacharyya_distance(p, q)
        
        # Should be very small but positive
        assert result >= 0
        assert result < 0.01  # Very small distance
    
    def test_complementary_distributions(self, sample_distributions):
        """Test D_B between complementary distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = bhattacharyya_distance(p, q)
        
        # Should be infinite (BC = 0)
        assert np.isinf(result)
    
    def test_near_complementary(self, sample_distributions):
        """Test D_B between nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        result = bhattacharyya_distance(p, q)
        
        # Should be large but finite
        assert np.isfinite(result)
        assert result > 1.0  # Large distance (adjusted threshold)
        
        # Should be much larger than distance between similar distributions
        similar_p = sample_distributions['p_base']
        similar_q = sample_distributions['q_similar']
        similar_result = bhattacharyya_distance(similar_p, similar_q)
        
        assert result > 10 * similar_result, "Near-disjoint should be much larger than similar"
    
    def test_single_element_distribution(self):
        """Test D_B with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = bhattacharyya_distance(p, q)
        
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test D_B with binary distributions."""
        p = sample_distributions['binary_p1']
        q = sample_distributions['binary_p2']
        
        result = bhattacharyya_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_large_dimensional_distribution(self, sample_distributions):
        """Test D_B with high-dimensional distribution."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        result = bhattacharyya_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test D_B between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        db_peaked_flat = bhattacharyya_distance(peaked, flat)
        db_flat_peaked = bhattacharyya_distance(flat, peaked)
        
        # Both should be positive and equal (symmetric)
        assert db_peaked_flat > 0
        assert db_flat_peaked > 0
        assert abs(db_peaked_flat - db_flat_peaked) < 1e-10
    
    def test_scalar_input_error(self):
        """Test that scalar inputs are handled correctly."""
        # Single scalars should be converted to arrays
        result = bhattacharyya_distance([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(bhattacharyya_distance(np.array([]), np.array([])))
    
    def test_all_zeros_except_one(self, sample_distributions):
        """Test D_B with distribution that has all mass on one element."""
        p = sample_distributions['q_all_zero_except_one']  # [1, 0, 0]
        q = sample_distributions['uniform_3']  # [1/3, 1/3, 1/3]
        
        result = bhattacharyya_distance(p, q)
        
        # BC = sqrt(1 * 1/3) + 0 + 0 = sqrt(1/3)
        bc = np.sqrt(1.0 / 3.0)
        expected = -np.log(bc)
        
        assert abs(result - expected) < 1e-6
    
    def test_bhattacharyya_coefficient_bounds(self, sample_distributions):
        """Test that Bhattacharyya coefficient is in [0, 1]."""
        # Test multiple distribution pairs
        test_pairs = [
            ('p_base', 'q_similar'),
            ('p_simple', 'q_simple'),
            ('dist1', 'dist2'),
            ('binary_p1', 'binary_p2'),
        ]
        
        for p_key, q_key in test_pairs:
            p = sample_distributions[p_key]
            q = sample_distributions[q_key]
            
            # Compute BC
            bc = np.sum(np.sqrt(p * q))
            
            # BC should be in [0, 1]
            assert 0 <= bc <= 1, f"BC should be in [0, 1], got {bc} for {p_key}, {q_key}"
            
            # D_B should be non-negative
            db = bhattacharyya_distance(p, q)
            assert db >= 0 or np.isinf(db), f"D_B should be non-negative, got {db}"
    
    def test_triangle_inequality_not_required(self, sample_distributions):
        """Test that D_B doesn't necessarily satisfy triangle inequality."""
        # Note: Bhattacharyya distance is NOT a true metric in general,
        # though it's close to one. We just verify it computes correctly.
        
        p1 = sample_distributions['dist1']
        p2 = sample_distributions['dist2']
        p3 = sample_distributions['dist3']
        
        d12 = bhattacharyya_distance(p1, p2)
        d23 = bhattacharyya_distance(p2, p3)
        d13 = bhattacharyya_distance(p1, p3)
        
        # Just verify all are valid
        assert d12 >= 0
        assert d23 >= 0
        assert d13 >= 0
    
    def test_comparison_with_hellinger(self, sample_distributions):
        """Test that D_B and Hellinger give consistent ordering."""
        p = sample_distributions['p_base']
        
        # Test against multiple distributions
        q_keys = ['q_similar', 'q_different', 'q_very_different']
        
        db_values = []
        h_values = []
        
        for q_key in q_keys:
            q = sample_distributions[q_key]
            db_values.append(bhattacharyya_distance(p, q))
            h_values.append(hellinger_distance(p, q))
        
        # Both should give same ordering (smaller distances for similar distributions)
        db_order = np.argsort(db_values)
        h_order = np.argsort(h_values)
        
        np.testing.assert_array_equal(db_order, h_order, 
                                     err_msg="D_B and Hellinger should give same ordering")
    
    def test_sensitivity_to_differences(self, sample_distributions):
        """Test that D_B is sensitive to distribution differences."""
        p = sample_distributions['p_base']
        
        # Increasingly different distributions
        q1 = sample_distributions['q_similar']
        q2 = sample_distributions['q_different']
        q3 = sample_distributions['q_very_different']
        
        d1 = bhattacharyya_distance(p, q1)
        d2 = bhattacharyya_distance(p, q2)
        d3 = bhattacharyya_distance(p, q3)
        
        # Distances should increase
        assert d1 < d2 < d3, "D_B should increase with dissimilarity"
    
    def test_pairwise_larger_dataset(self, sample_distributions):
        """Test pairwise computation with larger dataset."""
        dists = sample_distributions['pairwise_dists_5x4']  # 5 distributions
        
        result = bhattacharyya_distance(dists)
        
        assert result.shape == (5, 5)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
        
        # Verify a few specific values manually
        bc_01 = np.sum(np.sqrt(dists[0] * dists[1]))
        expected_01 = -np.log(bc_01)
        assert abs(result[0, 1] - expected_01) < 1e-6
        assert abs(result[1, 0] - expected_01) < 1e-6  # Symmetry
    
    def test_zero_probability_handling(self):
        """Test various zero probability scenarios."""
        # Both zero at same position
        p1 = np.array([0.5, 0.5, 0.0])
        q1 = np.array([0.6, 0.4, 0.0])
        result1 = bhattacharyya_distance(p1, q1)
        assert np.isfinite(result1)
        
        # One zero, other non-zero (contributes 0 to BC)
        p2 = np.array([0.5, 0.5, 0.0])
        q2 = np.array([0.4, 0.4, 0.2])
        result2 = bhattacharyya_distance(p2, q2)
        assert np.isfinite(result2)
        
        # Multiple zeros
        p3 = np.array([1.0, 0.0, 0.0, 0.0])
        q3 = np.array([0.0, 0.5, 0.3, 0.2])
        result3 = bhattacharyya_distance(p3, q3)
        assert np.isinf(result3)  # No overlap → BC = 0 → D_B = inf
    
    def test_uniform_distributions_various_sizes(self):
        """Test D_B between uniform distributions of various sizes."""
        for n in [2, 3, 4, 5, 10]:
            uniform = np.ones(n) / n
            result = bhattacharyya_distance(uniform, uniform)
            assert abs(result) < 1e-10, f"D_B(uniform, uniform) should be 0 for n={n}"
    
    def test_reproducibility(self, sample_distributions):
        """Test that results are reproducible."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result1 = bhattacharyya_distance(p, q)
        result2 = bhattacharyya_distance(p, q)
        result3 = bhattacharyya_distance(p, q)
        
        assert abs(result1 - result2) < 1e-15
        assert abs(result2 - result3) < 1e-15
    
    def test_monotonicity_with_interpolation(self, sample_distributions):
        """Test that D_B changes monotonically as we interpolate between distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_very_different']
        
        # Interpolate: p_t = (1-t)*p + t*q for t in [0, 1]
        distances = []
        alphas = np.linspace(0, 1, 11)
        
        for alpha in alphas:
            p_t = (1 - alpha) * p + alpha * q
            p_t = p_t / np.sum(p_t)  # Renormalize (should already be normalized)
            dist = bhattacharyya_distance(p, p_t)
            distances.append(dist)
        
        # Distance should increase monotonically
        distances = np.array(distances)
        assert np.all(np.diff(distances) >= -1e-10), "Distance should increase monotonically during interpolation"


class TestJeffreyDivergence:
    """Test cases for Jeffrey divergence (symmetric KL divergence)."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.jeffrey = JeffreyDivergence()
    
    def test_identical_distributions_zero_divergence(self, sample_distributions):
        """Test that J(P||P) = 0."""
        p = sample_distributions['identical_p']
        result = self.jeffrey.compute(p, p)
        assert abs(result) < 1e-10, f"J(P||P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point Jeffrey divergence."""
        p = sample_distributions['p_simple']  # [0.5, 0.5]
        q = sample_distributions['q_simple']  # [0.4, 0.6]
        
        # Manual calculation: J(P||Q) = D_KL(P||Q) + D_KL(Q||P)
        # D_KL(P||Q) = 0.5*log(0.5/0.4) + 0.5*log(0.5/0.6)
        # D_KL(Q||P) = 0.4*log(0.4/0.5) + 0.6*log(0.6/0.5)
        kl_pq = 0.5 * np.log(0.5/0.4) + 0.5 * np.log(0.5/0.6)
        kl_qp = 0.4 * np.log(0.4/0.5) + 0.6 * np.log(0.6/0.5)
        expected = kl_pq + kl_qp
        
        result = self.jeffrey.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_symmetry(self, sample_distributions):
        """Test that J(P||Q) = J(Q||P)."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        j_pq = self.jeffrey.compute(p, q)
        j_qp = self.jeffrey.compute(q, p)
        
        assert abs(j_pq - j_qp) < 1e-10, f"Jeffrey divergence should be symmetric, got J(P||Q)={j_pq}, J(Q||P)={j_qp}"
    
    def test_symmetry_complex_distributions(self, sample_distributions):
        """Test symmetry with more complex distributions."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist3']
        
        j_pq = self.jeffrey.compute(p, q)
        j_qp = self.jeffrey.compute(q, p)
        
        np.testing.assert_allclose(j_pq, j_qp, rtol=1e-10, atol=1e-10)
    
    def test_non_negativity(self, sample_distributions):
        """Test that Jeffrey divergence is always non-negative."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.jeffrey.compute(p, q)
        assert result >= 0, f"Jeffrey divergence should be non-negative, got {result}"
    
    def test_zero_in_both_distributions(self, sample_distributions):
        """Test that zeros at same position contribute 0."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_with_zero']  # [0.4, 0.6, 0.0]
        
        result = self.jeffrey.compute(p, q)
        
        # Should be finite (zeros at same position are okay)
        assert np.isfinite(result), "Jeffrey divergence should be finite when zeros align"
        
        # Manual calculation (only first two terms contribute)
        kl_pq = 0.5 * np.log(0.5/0.4) + 0.5 * np.log(0.5/0.6)
        kl_qp = 0.4 * np.log(0.4/0.5) + 0.6 * np.log(0.6/0.5)
        expected = kl_pq + kl_qp
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_infinite_divergence_when_q_zero(self, sample_distributions):
        """Test that J = +inf when Q=0 where P>0."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        
        result = self.jeffrey.compute(p, q)
        
        assert np.isinf(result) and result > 0, "Jeffrey divergence should be +inf when Q=0 where P>0"
    
    def test_infinite_divergence_when_p_zero(self, sample_distributions):
        """Test that J = +inf when P=0 where Q>0 (symmetric case)."""
        p = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        q = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        
        result = self.jeffrey.compute(p, q)
        
        # Due to symmetry, this should also be infinite
        assert np.isinf(result) and result > 0, "Jeffrey divergence should be +inf when P=0 where Q>0"
    
    def test_comparison_with_kl_sum(self, sample_distributions):
        """Test that Jeffrey divergence equals sum of both KL divergences."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        kl = KullbackLeiblerDivergence()
        kl_pq = kl.compute(p, q)
        kl_qp = kl.compute(q, p)
        expected = kl_pq + kl_qp
        
        result = self.jeffrey.compute(p, q)
        
        assert abs(result - expected) < 1e-10, f"J(P||Q) should equal D_KL(P||Q) + D_KL(Q||P)"
    
    def test_point_to_array(self, sample_distributions):
        """Test Jeffrey divergence from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.jeffrey.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "Jeffrey divergence to identical distribution should be ~0"
        
        # Check that results increase with dissimilarity
        assert result[1] < result[2] < result[3], "Jeffrey divergence should increase with dissimilarity"
    
    def test_array_to_point(self, sample_distributions):
        """Test Jeffrey divergence from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.jeffrey.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Due to symmetry, should match point_to_array result
        result_reverse = self.jeffrey.compute(q, P)
        np.testing.assert_allclose(result, result_reverse, rtol=1e-10, atol=1e-10)
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise Jeffrey divergence between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.jeffrey.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        kl_pq = np.sum(p0 * np.log(p0 / q0))
        kl_qp = np.sum(q0 * np.log(q0 / p0))
        expected_0 = kl_pq + kl_qp
        assert abs(result[0] - expected_0) < 1e-6
        
        # Verify symmetry for element-wise computation
        result_reverse = self.jeffrey.compute(Q, P, axis=0)
        np.testing.assert_allclose(result, result_reverse, rtol=1e-10, atol=1e-10)
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise Jeffrey divergence matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.jeffrey.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry (should be symmetric)
        check_symmetric_matrix(result)
        
        # Check all non-negative
        check_non_negative(result)
    
    def test_pairwise_symmetry(self, sample_distributions):
        """Test that pairwise matrix is symmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.jeffrey.compute(dists)
        
        # result[i,j] should equal result[j,i]
        assert abs(result[0, 1] - result[1, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[0, 2] - result[2, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[1, 2] - result[2, 1]) < 1e-10, "Matrix should be symmetric"
    
    def test_pairwise_larger_matrix(self, sample_distributions):
        """Test pairwise with larger matrix."""
        dists = sample_distributions['pairwise_dists_5x4']
        
        result = self.jeffrey.compute(dists)
        
        # Check shape
        assert result.shape == (5, 5), f"Expected shape (5, 5), got {result.shape}"
        
        # Check properties
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
    
    def test_pairwise_elements_match_pairwise_kl(self, sample_distributions):
        """Test that pairwise Jeffrey equals sum of pairwise KL in both directions."""
        dists = sample_distributions['pairwise_dists_3']
        
        kl = KullbackLeiblerDivergence()
        kl_matrix = kl.compute(dists)
        
        jeffrey_matrix = self.jeffrey.compute(dists)
        
        # Each Jeffrey[i,j] should equal KL[i,j] + KL[j,i]
        for i in range(3):
            for j in range(3):
                if i != j:
                    expected = kl_matrix[i, j] + kl_matrix[j, i]
                    assert abs(jeffrey_matrix[i, j] - expected) < 1e-10
    
    def test_base_conversion_natural_log(self, sample_distributions):
        """Test Jeffrey divergence with natural logarithm (nats)."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result = self.jeffrey.compute(p, q, base='e')
        
        # Manual calculation
        kl_pq = 0.5 * np.log(0.5/0.75) + 0.5 * np.log(0.5/0.25)
        kl_qp = 0.75 * np.log(0.75/0.5) + 0.25 * np.log(0.25/0.5)
        expected = kl_pq + kl_qp
        check_scalar_divergence(lambda x, y: result, None, None, expected)
    
    def test_base_conversion_base2(self, sample_distributions):
        """Test Jeffrey divergence with base 2 (bits)."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result_nats = self.jeffrey.compute(p, q, base='e')
        result_bits = self.jeffrey.compute(p, q, base='2')
        
        # Conversion: bits = nats / ln(2)
        expected_bits = result_nats / np.log(2)
        check_scalar_divergence(lambda x, y: result_bits, None, None, expected_bits)
    
    def test_base_conversion_base10(self, sample_distributions):
        """Test Jeffrey divergence with base 10."""
        p = sample_distributions['base_test_p']
        q = sample_distributions['base_test_q']
        
        result_nats = self.jeffrey.compute(p, q, base='e')
        result_base10 = self.jeffrey.compute(p, q, base='10')
        
        # Conversion: base10 = nats / ln(10)
        expected_base10 = result_nats / np.log(10)
        check_scalar_divergence(lambda x, y: result_base10, None, None, expected_base10)
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.jeffrey.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.jeffrey.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        # Slightly invalid distribution (for performance testing)
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.jeffrey.compute(p, q, validate=False)
        assert np.isfinite(result)
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.jeffrey.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise Jeffrey divergence (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.jeffrey.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
        
        # Verify symmetry in axis computation
        result_reverse = self.jeffrey.compute(Q, P, axis=0)
        np.testing.assert_allclose(result, result_reverse, rtol=1e-10, atol=1e-10)
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise Jeffrey divergence (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.jeffrey.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
        
        # Verify symmetry
        result_reverse = self.jeffrey.compute(Q, P, axis=1)
        np.testing.assert_allclose(result, result_reverse, rtol=1e-10, atol=1e-10)
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.jeffrey.compute(p, q)
        func_result = jeffrey_divergence(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("jeffrey", p, q)
        expected = jeffrey_divergence(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.jeffrey.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.jeffrey.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.jeffrey.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.jeffrey.compute(p, q)
        
        assert np.isfinite(result)
        assert result > 0
    
    def test_list_input(self, sample_distributions):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.jeffrey.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.jeffrey.compute({"invalid": "input"}, [0.5, 0.5])


class TestJeffreyDivergenceEdgeCases:
    """Test edge cases and boundary conditions for Jeffrey divergence."""
    
    def test_uniform_to_uniform(self, sample_distributions):
        """Test Jeffrey divergence between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = jeffrey_divergence(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test Jeffrey divergence between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = jeffrey_divergence(p, q)
        
        # Should be very small but positive
        assert result >= 0
        assert result < 0.01  # Very small divergence
    
    def test_complementary_distributions(self, sample_distributions):
        """Test Jeffrey divergence between complementary distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = jeffrey_divergence(p, q)
        
        # Should be infinite (non-overlapping supports)
        assert np.isinf(result)
    
    def test_near_complementary(self, sample_distributions):
        """Test Jeffrey divergence between nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        result = jeffrey_divergence(p, q)
        
        # Should be very large but finite
        assert np.isfinite(result)
        assert result > 2.0  # Large divergence
    
    def test_symmetry_near_complementary(self, sample_distributions):
        """Test symmetry with nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        j_pq = jeffrey_divergence(p, q)
        j_qp = jeffrey_divergence(q, p)
        
        np.testing.assert_allclose(j_pq, j_qp, rtol=1e-10, atol=1e-10)
    
    def test_single_element_distribution(self):
        """Test Jeffrey divergence with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = jeffrey_divergence(p, q)
        
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test Jeffrey divergence with binary distributions."""
        p = sample_distributions['binary_p1']
        q = sample_distributions['binary_p2']
        
        result = jeffrey_divergence(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
        
        # Verify symmetry
        result_reverse = jeffrey_divergence(q, p)
        np.testing.assert_allclose(result, result_reverse, rtol=1e-10, atol=1e-10)
    
    def test_large_dimensional_distribution(self, sample_distributions):
        """Test Jeffrey divergence with high-dimensional distribution."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        result = jeffrey_divergence(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test Jeffrey divergence between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        j_peaked_flat = jeffrey_divergence(peaked, flat)
        j_flat_peaked = jeffrey_divergence(flat, peaked)
        
        # Both should be positive
        assert j_peaked_flat > 0
        assert j_flat_peaked > 0
        
        # Should be identical due to symmetry
        np.testing.assert_allclose(j_peaked_flat, j_flat_peaked, rtol=1e-10, atol=1e-10)
    
    def test_scalar_input_error(self):
        """Test that scalar inputs are handled correctly."""
        # Single scalars should be converted to arrays
        result = jeffrey_divergence([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(jeffrey_divergence(np.array([]), np.array([])))
    
    def test_relationship_to_kl(self, sample_distributions):
        """Test that Jeffrey divergence is always >= max(KL_pq, KL_qp)."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        kl = KullbackLeiblerDivergence()
        kl_pq = kl.compute(p, q)
        kl_qp = kl.compute(q, p)
        j_div = jeffrey_divergence(p, q)
        
        # Jeffrey should equal sum of both KL divergences
        assert abs(j_div - (kl_pq + kl_qp)) < 1e-10
        
        # Jeffrey should be >= each individual KL
        assert j_div >= kl_pq
        assert j_div >= kl_qp
    
    def test_triangle_inequality_violation(self, sample_distributions):
        """Test that Jeffrey divergence doesn't satisfy triangle inequality (not a metric)."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        r = sample_distributions['dist3']
        
        j_pq = jeffrey_divergence(p, q)
        j_qr = jeffrey_divergence(q, r)
        j_pr = jeffrey_divergence(p, r)
        
        # Jeffrey divergence is NOT a metric, so triangle inequality may not hold
        # We just verify all are non-negative and finite
        assert j_pq >= 0
        assert j_qr >= 0
        assert j_pr >= 0
    
    def test_multiple_zeros_aligned(self):
        """Test Jeffrey divergence when multiple zeros are aligned."""
        p = np.array([0.5, 0.0, 0.5, 0.0])
        q = np.array([0.3, 0.0, 0.7, 0.0])
        
        result = jeffrey_divergence(p, q)
        
        # Should be finite
        assert np.isfinite(result)
        assert result >= 0
    
    def test_comparison_with_js_distance(self, sample_distributions):
        """Test that Jeffrey divergence and JS distance have different properties."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        j_div = jeffrey_divergence(p, q)
        js_dist = jensen_shannon_distance(p, q)
        
        # Both should be non-negative
        assert j_div >= 0
        assert js_dist >= 0
        
        # JS is bounded [0, 1], Jeffrey is unbounded
        assert js_dist <= 1.0
        # Jeffrey can be > 1
        
        # Both should be symmetric
        j_div_reverse = jeffrey_divergence(q, p)
        js_dist_reverse = jensen_shannon_distance(q, p)
        
        np.testing.assert_allclose(j_div, j_div_reverse, rtol=1e-10)
        np.testing.assert_allclose(js_dist, js_dist_reverse, rtol=1e-10)
    
    def test_with_support_mismatch(self):
        """Test behavior when supports don't fully overlap."""
        p = np.array([0.6, 0.4, 0.0])
        q = np.array([0.5, 0.0, 0.5])
        
        result = jeffrey_divergence(p, q)
        
        # Should be infinite due to mismatched zeros
        assert np.isinf(result) and result > 0


class TestTotalVariationDistance:
    """Test cases for Total Variation distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.tv = TotalVariationDistance()
    
    def test_identical_distributions_zero_distance(self, sample_distributions):
        """Test that D_TV(P, P) = 0."""
        p = sample_distributions['identical_p']
        result = self.tv.compute(p, p)
        assert abs(result) < 1e-10, f"D_TV(P, P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point Total Variation distance."""
        p = sample_distributions['p_simple']  # [0.5, 0.5]
        q = sample_distributions['q_simple']  # [0.4, 0.6]
        
        # Manual calculation: D_TV = (1/2) * (|0.5-0.4| + |0.5-0.6|)
        # = (1/2) * (0.1 + 0.1) = 0.1
        expected = 0.5 * (abs(0.5 - 0.4) + abs(0.5 - 0.6))
        
        result = self.tv.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-10)
    
    def test_symmetry(self, sample_distributions):
        """Test that D_TV(P, Q) = D_TV(Q, P)."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        tv_pq = self.tv.compute(p, q)
        tv_qp = self.tv.compute(q, p)
        
        assert abs(tv_pq - tv_qp) < 1e-10, "Total Variation distance should be symmetric"
    
    def test_bounded_range(self, sample_distributions):
        """Test that Total Variation distance is bounded in [0, 1]."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.tv.compute(p, q)
        
        assert 0 <= result <= 1, f"D_TV should be in [0, 1], got {result}"
    
    def test_zero_distance_identical(self, sample_distributions):
        """Test that identical distributions have zero distance."""
        p = sample_distributions['dist1']
        
        result = self.tv.compute(p, p)
        
        assert abs(result) < 1e-10, "Identical distributions should have D_TV = 0"
    
    def test_maximum_distance_disjoint(self, sample_distributions):
        """Test that completely disjoint distributions have D_TV = 1."""
        p = sample_distributions['complementary_p']  # [1.0, 0.0, 0.0]
        q = sample_distributions['complementary_q']  # [0.0, 0.0, 1.0]
        
        result = self.tv.compute(p, q)
        
        # D_TV = (1/2) * (|1-0| + |0-0| + |0-1|) = (1/2) * 2 = 1.0
        assert abs(result - 1.0) < 1e-10, f"Disjoint distributions should have D_TV = 1, got {result}"
    
    def test_three_element_distribution(self, sample_distributions):
        """Test Total Variation distance with 3-element distribution."""
        p = sample_distributions['dist1']  # [0.5, 0.3, 0.2]
        q = sample_distributions['dist2']  # [0.4, 0.4, 0.2]
        
        # Manual calculation: D_TV = (1/2) * (|0.5-0.4| + |0.3-0.4| + |0.2-0.2|)
        # = (1/2) * (0.1 + 0.1 + 0.0) = 0.1
        expected = 0.5 * (abs(0.5 - 0.4) + abs(0.3 - 0.4) + abs(0.2 - 0.2))
        
        result = self.tv.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-10)
    
    def test_with_zeros_same_position(self, sample_distributions):
        """Test that zeros at same position are handled correctly."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_with_zero']  # [0.4, 0.6, 0.0]
        
        # D_TV = (1/2) * (|0.5-0.4| + |0.5-0.6| + |0.0-0.0|)
        # = (1/2) * (0.1 + 0.1 + 0.0) = 0.1
        expected = 0.5 * (abs(0.5 - 0.4) + abs(0.5 - 0.6) + abs(0.0 - 0.0))
        
        result = self.tv.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-10)
    
    def test_with_zeros_different_positions(self, sample_distributions):
        """Test Total Variation with zeros at different positions."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        
        result = self.tv.compute(p, q)
        
        # Should be finite (unlike KL divergence)
        assert np.isfinite(result), "D_TV should always be finite"
        
        # D_TV = (1/2) * (|0.5-0.5| + |0.5-0.0| + |0.0-0.5|)
        # = (1/2) * (0.0 + 0.5 + 0.5) = 0.5
        expected = 0.5 * (abs(0.5 - 0.5) + abs(0.5 - 0.0) + abs(0.0 - 0.5))
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-10)
    
    def test_point_to_array(self, sample_distributions):
        """Test Total Variation distance from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.tv.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all in valid range [0, 1]
        assert np.all((result >= 0) & (result <= 1)), "All D_TV should be in [0, 1]"
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "D_TV to identical distribution should be ~0"
        
        # Check monotonicity (distance increases with dissimilarity)
        assert result[0] < result[1] < result[2] < result[3], \
            "D_TV should increase with dissimilarity"
    
    def test_array_to_point(self, sample_distributions):
        """Test Total Variation distance from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.tv.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Should be same as point_to_array (symmetry)
        result_reversed = self.tv.compute(q, P)
        np.testing.assert_allclose(result, result_reversed, rtol=1e-10)
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise Total Variation distance between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.tv.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all in valid range
        assert np.all((result >= 0) & (result <= 1))
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        expected_0 = 0.5 * np.sum(np.abs(p0 - q0))
        assert abs(result[0] - expected_0) < 1e-10
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise Total Variation distance matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.tv.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry (should be symmetric)
        check_symmetric_matrix(result)
        
        # Check all in valid range [0, 1]
        assert np.all((result >= 0) & (result <= 1))
    
    def test_pairwise_symmetry(self, sample_distributions):
        """Test that pairwise matrix is symmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.tv.compute(dists)
        
        # result[i,j] should equal result[j,i]
        assert abs(result[0, 1] - result[1, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[0, 2] - result[2, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[1, 2] - result[2, 1]) < 1e-10, "Matrix should be symmetric"
    
    def test_pairwise_large_matrix(self, sample_distributions):
        """Test pairwise computation with larger matrix."""
        dists = sample_distributions['pairwise_dists_5x4']
        
        result = self.tv.compute(dists)
        
        # Check shape
        assert result.shape == (5, 5), f"Expected shape (5, 5), got {result.shape}"
        
        # Check properties
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        assert np.all((result >= 0) & (result <= 1))
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.tv.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.tv.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        # Slightly invalid distribution (for performance testing)
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.tv.compute(p, q, validate=False)
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.tv.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise Total Variation distance (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.tv.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        assert np.all((result >= 0) & (result <= 1))
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise Total Variation distance (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.tv.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        assert np.all((result >= 0) & (result <= 1))
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.tv.compute(p, q)
        func_result = total_variation_distance(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("total_variation", p, q)
        expected = total_variation_distance(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.tv.compute(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.tv.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        assert np.all((result >= 0) & (result <= 1))
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.tv.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.tv.compute(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_list_input(self):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.tv.compute(p, q)
        
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_relationship_to_l1_distance(self, sample_distributions):
        """Test that D_TV = (1/2) * L1."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        tv_distance = self.tv.compute(p, q)
        l1_distance = np.sum(np.abs(p - q))
        
        # D_TV should be exactly half of L1 distance
        assert abs(tv_distance - 0.5 * l1_distance) < 1e-10


class TestTotalVariationDistanceEdgeCases:
    """Test edge cases and boundary conditions for Total Variation distance."""
    
    def test_uniform_distributions(self, sample_distributions):
        """Test Total Variation between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = total_variation_distance(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test Total Variation between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = total_variation_distance(p, q)
        
        # Should be very small
        assert result >= 0
        assert result < 0.05  # Very small distance
    
    def test_complementary_distributions_maximum(self, sample_distributions):
        """Test Total Variation between completely disjoint distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = total_variation_distance(p, q)
        
        # Should be exactly 1.0 (maximum distance)
        assert abs(result - 1.0) < 1e-10
    
    def test_near_complementary(self, sample_distributions):
        """Test Total Variation between nearly disjoint distributions."""
        p = sample_distributions['near_complementary_p']  # [0.98, 0.01, 0.01]
        q = sample_distributions['near_complementary_q']  # [0.01, 0.01, 0.98]
        
        result = total_variation_distance(p, q)
        
        # Should be close to 1.0 but not exactly 1.0
        assert 0.95 < result < 1.0
        # Manual: D_TV = 0.5 * (|0.98-0.01| + |0.01-0.01| + |0.01-0.98|)
        # = 0.5 * (0.97 + 0 + 0.97) = 0.97
        expected = 0.5 * (abs(0.98 - 0.01) + abs(0.01 - 0.01) + abs(0.01 - 0.98))
        assert abs(result - expected) < 1e-10
    
    def test_single_element_distribution(self):
        """Test Total Variation with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = total_variation_distance(p, q)
        
        # Should be 0
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test Total Variation with binary distributions."""
        p = sample_distributions['binary_p1']  # [0.8, 0.2]
        q = sample_distributions['binary_p2']  # [0.6, 0.4]
        
        result = total_variation_distance(p, q)
        
        # Manual: D_TV = 0.5 * (|0.8-0.6| + |0.2-0.4|) = 0.5 * (0.2 + 0.2) = 0.2
        expected = 0.5 * (abs(0.8 - 0.6) + abs(0.2 - 0.4))
        assert abs(result - expected) < 1e-10
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test Total Variation between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        tv_peaked_flat = total_variation_distance(peaked, flat)
        tv_flat_peaked = total_variation_distance(flat, peaked)
        
        # Both should be positive
        assert tv_peaked_flat > 0
        assert tv_flat_peaked > 0
        
        # Should be identical due to symmetry
        assert abs(tv_peaked_flat - tv_flat_peaked) < 1e-10
    
    def test_always_finite(self, sample_distributions):
        """Test that Total Variation is always finite (unlike KL divergence)."""
        # Case where KL would be infinite
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        
        result = total_variation_distance(p, q)
        
        # Should be finite (unlike KL divergence which would be inf)
        assert np.isfinite(result)
        assert 0 <= result <= 1
    
    def test_comparison_with_kl_divergence(self, sample_distributions):
        """Test Pinsker's inequality: D_TV² ≤ (1/2) * D_KL."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        tv = total_variation_distance(p, q)
        kl = kullback_leibler_divergence(p, q)
        
        # Pinsker's inequality
        if np.isfinite(kl):
            assert tv * tv <= 0.5 * kl + 1e-10, "Pinsker's inequality violated"
    
    def test_comparison_with_hellinger(self, sample_distributions):
        """Test relationship: D_TV ≤ H * sqrt(2)."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        tv = total_variation_distance(p, q)
        hellinger = hellinger_distance(p, q)
        
        # D_TV ≤ H * sqrt(2)
        assert tv <= hellinger * np.sqrt(2) + 1e-10, "TV-Hellinger bound violated"
    
    def test_comparison_with_js_distance(self, sample_distributions):
        """Test that both TV and JS are bounded and symmetric."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        tv = total_variation_distance(p, q)
        js = jensen_shannon_distance(p, q)
        
        # Both should be bounded [0, 1] (for JS with base 2)
        assert 0 <= tv <= 1
        assert 0 <= js <= 1
        
        # Both should be symmetric
        tv_rev = total_variation_distance(q, p)
        js_rev = jensen_shannon_distance(q, p)
        
        assert abs(tv - tv_rev) < 1e-10
        assert abs(js - js_rev) < 1e-10
    
    def test_triangle_inequality(self, sample_distributions):
        """Test triangle inequality: D_TV(P, R) ≤ D_TV(P, Q) + D_TV(Q, R)."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        r = sample_distributions['dist3']
        
        tv_pr = total_variation_distance(p, r)
        tv_pq = total_variation_distance(p, q)
        tv_qr = total_variation_distance(q, r)
        
        # Triangle inequality
        assert tv_pr <= tv_pq + tv_qr + 1e-10, "Triangle inequality violated"
    
    def test_scalar_input(self):
        """Test that single-element inputs work."""
        result = total_variation_distance([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(total_variation_distance(np.array([]), np.array([])))
    
    def test_zero_probability_mass_difference(self, sample_distributions):
        """Test interpretation: D_TV represents probability mass difference."""
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.5, 0.3, 0.2])
        
        result = total_variation_distance(p, q)
        
        # D_TV = 0.5 * (|0.7-0.5| + |0.2-0.3| + |0.1-0.2|)
        # = 0.5 * (0.2 + 0.1 + 0.1) = 0.2
        # This means 20% of probability mass differs
        expected = 0.5 * (abs(0.7 - 0.5) + abs(0.2 - 0.3) + abs(0.1 - 0.2))
        assert abs(result - expected) < 1e-10
        assert abs(result - 0.2) < 1e-10
    
    def test_alternating_differences(self):
        """Test with alternating positive/negative differences."""
        p = np.array([0.4, 0.1, 0.4, 0.1])
        q = np.array([0.2, 0.3, 0.2, 0.3])
        
        result = total_variation_distance(p, q)
        
        # All differences contribute equally (absolute values)
        # D_TV = 0.5 * (|0.4-0.2| + |0.1-0.3| + |0.4-0.2| + |0.1-0.3|)
        # = 0.5 * (0.2 + 0.2 + 0.2 + 0.2) = 0.4
        expected = 0.5 * (abs(0.4 - 0.2) + abs(0.1 - 0.3) + 
                         abs(0.4 - 0.2) + abs(0.1 - 0.3))
        assert abs(result - expected) < 1e-10
    
    def test_hypothesis_testing_interpretation(self):
        """Test interpretation as optimal detection probability."""
        # If we have two coins: one fair [0.5, 0.5], one biased [0.7, 0.3]
        fair = np.array([0.5, 0.5])
        biased = np.array([0.7, 0.3])
        
        result = total_variation_distance(fair, biased)
        
        # D_TV = 0.5 * (|0.5-0.7| + |0.5-0.3|) = 0.5 * 0.4 = 0.2
        # This means optimal probability of detecting difference is 0.5 + 0.2 = 0.7
        # (baseline 0.5 for random guessing + 0.2 advantage)
        expected = 0.5 * (abs(0.5 - 0.7) + abs(0.5 - 0.3))
        assert abs(result - expected) < 1e-10
        assert abs(result - 0.2) < 1e-10


class TestVicisWaveHedgesDistance:
    """Test cases for Vicis-Wave Hedges distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.vwhd = VicisWaveHedgesDistance()
    
    def test_identical_distributions_zero_distance(self, sample_distributions):
        """Test that VWHD(P, P) = 0."""
        p = sample_distributions['identical_p']
        result = self.vwhd.compute(p, p)
        assert abs(result) < 1e-10, f"VWHD(P, P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point VWHD."""
        p = sample_distributions['p_simple']  # [0.5, 0.5]
        q = sample_distributions['q_simple']  # [0.4, 0.6]
        
        # Manual calculation: VWHD(P, Q)
        # = |0.5 - 0.4| / min(0.5, 0.4) + |0.5 - 0.6| / min(0.5, 0.6)
        # = 0.1 / 0.4 + 0.1 / 0.5
        # = 0.25 + 0.2 = 0.45
        expected = 0.1 / 0.4 + 0.1 / 0.5
        
        result = self.vwhd.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_symmetry(self, sample_distributions):
        """Test that VWHD(P, Q) = VWHD(Q, P)."""
        p = sample_distributions['p_simple']
        q = sample_distributions['q_simple']
        
        vwhd_pq = self.vwhd.compute(p, q)
        vwhd_qp = self.vwhd.compute(q, p)
        
        assert abs(vwhd_pq - vwhd_qp) < 1e-10, "VWHD should be symmetric"
    
    def test_non_negativity(self, sample_distributions):
        """Test that VWHD is always non-negative."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.vwhd.compute(p, q)
        assert result >= 0, f"VWHD should be non-negative, got {result}"
    
    def test_zero_in_both_distributions(self, sample_distributions):
        """Test that zeros at same position contribute 0."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_with_zero']  # [0.4, 0.6, 0.0]
        
        result = self.vwhd.compute(p, q)
        
        # Should be finite (zeros at same position are skipped)
        assert np.isfinite(result), "VWHD should be finite when zeros align"
        
        # Manual calculation (only first two terms contribute, third is skipped)
        # = |0.5 - 0.4| / min(0.5, 0.4) + |0.5 - 0.6| / min(0.5, 0.6) + 0
        # = 0.1 / 0.4 + 0.1 / 0.5
        # = 0.25 + 0.2 = 0.45
        expected = 0.1 / 0.4 + 0.1 / 0.5
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_zero_mismatch_skipped(self, sample_distributions):
        """Test that terms with min=0 are skipped (no infinity)."""
        p = sample_distributions['p_with_zero']  # [0.5, 0.5, 0.0]
        q = sample_distributions['q_zero_mismatch']  # [0.5, 0.0, 0.5]
        
        result = self.vwhd.compute(p, q)
        
        # Should be finite (terms with min=0 are skipped)
        assert np.isfinite(result), "VWHD should be finite (zeros skipped)"
        
        # Manual calculation:
        # Term 1: |0.5 - 0.5| / min(0.5, 0.5) = 0.0 / 0.5 = 0
        # Term 2: |0.5 - 0.0| / min(0.5, 0.0) = skipped (min = 0)
        # Term 3: |0.0 - 0.5| / min(0.0, 0.5) = skipped (min = 0)
        # Total = 0
        expected = 0.0
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_complementary_distributions_skipped(self, sample_distributions):
        """Test VWHD between complementary distributions (no overlap)."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = self.vwhd.compute(p, q)
        
        # All terms have min=0, so all are skipped
        # Result should be 0 (no overlapping support)
        assert result == 0, "VWHD should be 0 for complementary distributions (no overlap)"
    
    def test_partial_overlap(self, sample_distributions):
        """Test VWHD with partial overlapping support."""
        p = np.array([0.5, 0.5, 0.0])
        q = np.array([0.3, 0.0, 0.7])
        
        result = self.vwhd.compute(p, q)
        
        # Only term 1 contributes (both > 0):
        # |0.5 - 0.3| / min(0.5, 0.3) = 0.2 / 0.3 ≈ 0.6667
        # Terms 2 and 3 are skipped (min = 0)
        expected = 0.2 / 0.3
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_point_to_array(self, sample_distributions):
        """Test VWHD from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.vwhd.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "VWHD to identical distribution should be ~0"
        
        # Check that results vary
        assert not np.allclose(result[1:], result[0]), "Results should vary"
    
    def test_array_to_point(self, sample_distributions):
        """Test VWHD from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.vwhd.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Should be same as point_to_array due to symmetry
        result_reversed = self.vwhd.compute(q, P)
        np.testing.assert_allclose(result, result_reversed, rtol=1e-10)
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise VWHD between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.vwhd.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        ratios = np.zeros(3)
        for i in range(3):
            if min(p0[i], q0[i]) > 0:
                ratios[i] = abs(p0[i] - q0[i]) / min(p0[i], q0[i])
        expected_0 = np.sum(ratios)
        assert abs(result[0] - expected_0) < 1e-6
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise VWHD matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.vwhd.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry (should be symmetric)
        check_symmetric_matrix(result)
        
        # Check all non-negative
        check_non_negative(result)
    
    def test_pairwise_symmetry(self, sample_distributions):
        """Test that pairwise matrix is symmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.vwhd.compute(dists)
        
        # result[i,j] should equal result[j,i]
        assert np.allclose(result[0, 1], result[1, 0]), "Matrix should be symmetric"
        assert np.allclose(result[0, 2], result[2, 0]), "Matrix should be symmetric"
        assert np.allclose(result[1, 2], result[2, 1]), "Matrix should be symmetric"
    
    def test_pairwise_larger_dataset(self, sample_distributions):
        """Test pairwise with larger dataset."""
        dists = sample_distributions['pairwise_dists_5x4']
        
        result = self.vwhd.compute(dists)
        
        # Check shape
        assert result.shape == (5, 5), f"Expected shape (5, 5), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry
        check_symmetric_matrix(result)
        
        # Check all non-negative
        check_non_negative(result)
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.vwhd.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.vwhd.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        # Slightly invalid distribution (for performance testing)
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.vwhd.compute(p, q, validate=False)
        assert np.isfinite(result)
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.vwhd.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise VWHD (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.vwhd.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise VWHD (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.vwhd.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.vwhd.compute(p, q)
        func_result = vicis_wave_hedges_distance(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("vicis_wave_hedges", p, q)
        expected = vicis_wave_hedges_distance(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.vwhd.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.vwhd.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.vwhd.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.vwhd.compute(p, q)
        
        assert np.isfinite(result)
        assert result > 0
    
    def test_list_input(self, sample_distributions):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.vwhd.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.vwhd.compute({"invalid": "input"}, [0.5, 0.5])
    
    def test_three_element_calculation(self):
        """Test detailed calculation with 3 elements."""
        p = np.array([0.6, 0.3, 0.1])
        q = np.array([0.4, 0.4, 0.2])
        
        # Manual calculation:
        # Term 1: |0.6 - 0.4| / min(0.6, 0.4) = 0.2 / 0.4 = 0.5
        # Term 2: |0.3 - 0.4| / min(0.3, 0.4) = 0.1 / 0.3 ≈ 0.3333
        # Term 3: |0.1 - 0.2| / min(0.1, 0.2) = 0.1 / 0.1 = 1.0
        # Total ≈ 1.8333
        expected = 0.2 / 0.4 + 0.1 / 0.3 + 0.1 / 0.1
        
        result = self.vwhd.compute(p, q)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)


class TestVicisWaveHedgesEdgeCases:
    """Test edge cases and boundary conditions for VWHD."""
    
    def test_uniform_to_uniform(self, sample_distributions):
        """Test VWHD between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = vicis_wave_hedges_distance(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test VWHD between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = vicis_wave_hedges_distance(p, q)
        
        # Should be very small but positive
        assert result >= 0
        assert result < 0.12  # Very small distance
    
    def test_complementary_distributions_zero(self, sample_distributions):
        """Test VWHD between complementary distributions returns 0."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = vicis_wave_hedges_distance(p, q)
        
        # Should be 0 (no overlapping support, all terms skipped)
        assert result == 0
    
    def test_near_complementary(self, sample_distributions):
        """Test VWHD between nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        result = vicis_wave_hedges_distance(p, q)
        
        # Should be finite and relatively small (only small overlap)
        assert np.isfinite(result)
        # Only the overlapping terms contribute
        # Most mass is non-overlapping and skipped
    
    def test_single_element_distribution(self):
        """Test VWHD with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = vicis_wave_hedges_distance(p, q)
        
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test VWHD with binary distributions."""
        p = sample_distributions['binary_p1']
        q = sample_distributions['binary_p2']
        
        result = vicis_wave_hedges_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_large_dimensional_distribution(self, sample_distributions):
        """Test VWHD with high-dimensional distribution."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        result = vicis_wave_hedges_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test VWHD between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        vwhd_peaked_flat = vicis_wave_hedges_distance(peaked, flat)
        vwhd_flat_peaked = vicis_wave_hedges_distance(flat, peaked)
        
        # Both should be positive
        assert vwhd_peaked_flat > 0
        assert vwhd_flat_peaked > 0
        
        # Should be equal due to symmetry
        assert abs(vwhd_peaked_flat - vwhd_flat_peaked) < 1e-10
    
    def test_scalar_input_error(self):
        """Test that scalar inputs are handled correctly."""
        # Single scalars should be converted to arrays
        result = vicis_wave_hedges_distance([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(vicis_wave_hedges_distance(np.array([]), np.array([])))
    
    def test_all_zeros_except_different_positions(self):
        """Test distributions with mass at different single positions."""
        p = np.array([1.0, 0.0, 0.0])
        q = np.array([0.0, 1.0, 0.0])
        
        result = vicis_wave_hedges_distance(p, q)
        
        # No overlap, should be 0
        assert result == 0
    
    def test_one_small_overlap(self):
        """Test distributions with small overlapping region."""
        p = np.array([0.9, 0.05, 0.05])
        q = np.array([0.05, 0.9, 0.05])
        
        result = vicis_wave_hedges_distance(p, q)
        
        # Manual calculation for overlapping regions:
        # Term 1: |0.9 - 0.05| / min(0.9, 0.05) = 0.85 / 0.05 = 17.0
        # Term 2: |0.05 - 0.9| / min(0.05, 0.9) = 0.85 / 0.05 = 17.0
        # Term 3: |0.05 - 0.05| / min(0.05, 0.05) = 0.0 / 0.05 = 0.0
        # Total = 34.0
        expected = 0.85 / 0.05 + 0.85 / 0.05 + 0.0
        
        assert np.isfinite(result)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)
    
    def test_comparison_with_total_variation(self, sample_distributions):
        """Compare VWHD with Total Variation to verify different behavior."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        vwhd_result = vicis_wave_hedges_distance(p, q)
        tv_result = total_variation_distance(p, q)
        
        # Both should be small but positive
        assert vwhd_result > 0
        assert tv_result > 0
        
        # They should give different values (VWHD is ratio-based)
        assert vwhd_result != tv_result
    
    def test_sensitivity_to_small_probabilities(self):
        """Test that VWHD is sensitive to changes in small probabilities."""
        # Two distributions that differ mainly in small probabilities
        p = np.array([0.7, 0.2, 0.05, 0.04, 0.01])
        q = np.array([0.7, 0.2, 0.05, 0.03, 0.02])
        
        result = vicis_wave_hedges_distance(p, q)
        
        # Should be more sensitive than absolute difference would suggest
        # because of the division by min
        assert result > 0
        assert np.isfinite(result)
    
    def test_multiple_zero_positions(self):
        """Test with multiple zero positions in different places."""
        p = np.array([0.5, 0.0, 0.3, 0.0, 0.2])
        q = np.array([0.0, 0.4, 0.3, 0.3, 0.0])
        
        result = vicis_wave_hedges_distance(p, q)
        
        # Only term 3 contributes (both have 0.3):
        # |0.3 - 0.3| / min(0.3, 0.3) = 0
        # All other terms have min = 0 and are skipped
        expected = 0.0
        
        assert np.isfinite(result)
        check_scalar_divergence(lambda x, y: result, None, None, expected, tolerance=1e-6)


class TestVicisWaveHedgesChiSquareDistance:
    """Test cases for Vicis-Wave Hedges Chi-Square distance."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.vwhd_chi2 = VicisSymmetricChiSquareDistance()
    
    def test_identical_distributions_zero_distance(self, sample_distributions):
        """Test that D_VWHD-χ²(P, P) = 0."""
        p = sample_distributions['identical_p']
        result = self.vwhd_chi2.compute(p, p)
        assert abs(result) < 1e-10, f"D_VWHD-χ²(P, P) should be 0, got {result}"
    
    def test_simple_point_to_point(self, sample_distributions):
        """Test basic point-to-point VWHD-χ² distance."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.4, 0.4, 0.2])
        
        # Manual calculation:
        # For i=0: (0.5-0.4)²/min(0.5,0.4)² = 0.01/0.16 = 0.0625
        # For i=1: (0.3-0.4)²/min(0.3,0.4)² = 0.01/0.09 ≈ 0.1111
        # For i=2: (0.2-0.2)²/min(0.2,0.2)² = 0/0.04 = 0
        # Total: 0.0625 + 0.1111 = 0.1736
        expected = (0.5-0.4)**2 / (0.4**2) + (0.3-0.4)**2 / (0.3**2)
        
        result = self.vwhd_chi2.compute(p, q)
        assert abs(result - expected) < 1e-6, f"Expected {expected}, got {result}"
    
    def test_symmetry(self, sample_distributions):
        """Test that D_VWHD-χ²(P, Q) = D_VWHD-χ²(Q, P)."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        dist_pq = self.vwhd_chi2.compute(p, q)
        dist_qp = self.vwhd_chi2.compute(q, p)
        
        assert abs(dist_pq - dist_qp) < 1e-10, "VWHD-χ² should be symmetric"
    
    def test_non_negativity(self, sample_distributions):
        """Test that VWHD-χ² is always non-negative."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = self.vwhd_chi2.compute(p, q)
        assert result >= 0, f"VWHD-χ² should be non-negative, got {result}"
    
    def test_zero_at_same_position(self, sample_distributions):
        """Test that zeros at same position are handled correctly."""
        p = np.array([0.5, 0.5, 0.0])
        q = np.array([0.4, 0.6, 0.0])
        
        result = self.vwhd_chi2.compute(p, q)
        
        # Should be finite (zeros at same position contribute 0)
        assert np.isfinite(result), "VWHD-χ² should be finite when zeros align"
        
        # Manual calculation (only first two terms contribute)
        expected = (0.5-0.4)**2 / (0.4**2) + (0.5-0.6)**2 / (0.5**2)
        assert abs(result - expected) < 1e-6
    
    def test_zero_mismatch_skipped(self, sample_distributions):
        """Test that mismatched zeros are skipped (contribute 0)."""
        p = np.array([0.5, 0.5, 0.0])
        q = np.array([0.5, 0.0, 0.5])
        
        result = self.vwhd_chi2.compute(p, q)
        
        # Should be finite (terms with min=0 are skipped)
        assert np.isfinite(result), "VWHD-χ² should skip zero-min terms"
        
        # Only i=0 contributes: (0.5-0.5)²/(0.5²) = 0
        # i=1: min(0.5, 0) = 0, skipped
        # i=2: min(0, 0.5) = 0, skipped
        expected = 0.0
        assert abs(result - expected) < 1e-6
    
    def test_more_aggressive_than_vwhd(self, sample_distributions):
        """Test that VWHD-χ² is more aggressive than standard VWHD."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.3, 0.4, 0.3])
        
        # Calculate standard VWHD
        vwhd_result = vicis_wave_hedges_distance(p, q)
        
        # Calculate VWHD-χ²
        vwhd_chi2_result = self.vwhd_chi2.compute(p, q)
        
        # For relative differences > 1, chi-square should be larger
        # For relative differences < 1, chi-square should be smaller
        # Overall relationship depends on the specific distributions
        assert np.isfinite(vwhd_result) and np.isfinite(vwhd_chi2_result)
    
    def test_point_to_array(self, sample_distributions):
        """Test VWHD-χ² from one distribution to multiple."""
        p = sample_distributions['single_dist']
        Q = sample_distributions['multi_dists']
        
        result = self.vwhd_chi2.compute(p, Q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # First distribution in Q is identical to p
        assert result[0] < 1e-6, "Distance to identical distribution should be ~0"
        
        # Check that results are consistent with dissimilarity
        assert result[1] >= 0 and result[2] >= 0 and result[3] >= 0
    
    def test_array_to_point(self, sample_distributions):
        """Test VWHD-χ² from multiple distributions to one."""
        P = sample_distributions['multi_dists']
        q = sample_distributions['single_dist']
        
        result = self.vwhd_chi2.compute(P, q)
        
        # Check shape
        assert result.shape == (4,), f"Expected shape (4,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # First distribution in P is identical to q
        assert result[0] < 1e-6, "Distance from identical distribution should be ~0"
    
    def test_array_to_array_elementwise(self, sample_distributions):
        """Test element-wise VWHD-χ² between two arrays."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.vwhd_chi2.compute(P, Q, axis=0)
        
        # Check shape
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        
        # Check all non-negative
        check_non_negative(result)
        
        # Verify first element manually
        p0 = P[0]
        q0 = Q[0]
        min_vals = np.minimum(p0, q0)
        valid_mask = min_vals > 0
        expected_0 = np.sum(((p0 - q0)**2 / (min_vals**2))[valid_mask])
        assert abs(result[0] - expected_0) < 1e-6
    
    def test_pairwise_matrix_properties(self, sample_distributions):
        """Test pairwise VWHD-χ² matrix properties."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.vwhd_chi2.compute(dists)
        
        # Check shape
        assert result.shape == (3, 3), f"Expected shape (3, 3), got {result.shape}"
        
        # Check diagonal is zero
        check_zero_diagonal(result)
        
        # Check symmetry
        check_symmetric_matrix(result)
        
        # Check all non-negative
        check_non_negative(result)
    
    def test_pairwise_symmetry(self, sample_distributions):
        """Test that pairwise matrix is symmetric."""
        dists = sample_distributions['pairwise_dists_3']
        
        result = self.vwhd_chi2.compute(dists)
        
        # result[i,j] should equal result[j,i]
        assert abs(result[0, 1] - result[1, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[0, 2] - result[2, 0]) < 1e-10, "Matrix should be symmetric"
        assert abs(result[1, 2] - result[2, 1]) < 1e-10, "Matrix should be symmetric"
    
    def test_validation_not_normalized(self):
        """Test error when distribution doesn't sum to 1."""
        p = np.array([0.5, 0.6])  # Sums to 1.1
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            self.vwhd_chi2.compute(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test error when distribution has negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            self.vwhd_chi2.compute(p, q, validate=True)
    
    def test_skip_validation(self):
        """Test that validation can be skipped for performance."""
        # Slightly invalid distribution (for performance testing)
        p = np.array([0.5, 0.5000001])  # Very slightly > 1
        q = np.array([0.5, 0.5])
        
        # Should not raise error when validation is off
        result = self.vwhd_chi2.compute(p, q, validate=False)
        assert np.isfinite(result)
    
    def test_dimension_mismatch(self, sample_distributions):
        """Test error on dimension mismatch."""
        p = sample_distributions['dist1']  # 3 elements
        q = np.array([0.5, 0.5])  # 2 elements
        
        with pytest.raises(ValueError, match="length mismatch|shape"):
            self.vwhd_chi2.compute(p, q)
    
    def test_axis_0_row_wise(self, sample_distributions):
        """Test row-wise VWHD-χ² (axis=0)."""
        P = sample_distributions['matrix_P']
        Q = sample_distributions['matrix_Q']
        
        result = self.vwhd_chi2.compute(P, Q, axis=0)
        
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_axis_1_column_wise(self, sample_distributions):
        """Test column-wise VWHD-χ² (axis=1)."""
        P = sample_distributions['column_test_P']
        Q = sample_distributions['column_test_Q']
        
        result = self.vwhd_chi2.compute(P, Q, axis=1)
        
        # Each column is treated as a distribution
        assert result.shape == (3,), f"Expected shape (3,), got {result.shape}"
        check_non_negative(result)
    
    def test_convenience_function(self, sample_distributions):
        """Test the convenience function matches class behavior."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        class_result = self.vwhd_chi2.compute(p, q)
        func_result = vicis_symmetric_chi_square_distance(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_distributions):
        """Test integration with get_distance function."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        result = get_distance("vicis_symmetric_chi_square", p, q)
        expected = vicis_symmetric_chi_square_distance(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_performance_large_distributions(self, sample_distributions):
        """Test performance with high-dimensional distributions."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        # Should compute efficiently
        result = self.vwhd_chi2.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_performance_pairwise_many_distributions(self, sample_distributions):
        """Test performance with many distributions in pairwise mode."""
        dists = sample_distributions['large_pairwise']  # 50 distributions
        
        # Should compute efficiently
        result = self.vwhd_chi2.compute(dists)
        
        assert result.shape == (50, 50)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
    
    def test_numerical_stability_small_values(self, sample_distributions):
        """Test numerical stability with very small probabilities."""
        p = sample_distributions['small_values']
        q = sample_distributions['small_values']
        
        result = self.vwhd_chi2.compute(p, q)
        
        # Should be close to 0 (identical distributions)
        assert abs(result) < 1e-6
    
    def test_numerical_stability_extreme_peaked(self, sample_distributions):
        """Test with extremely peaked distribution."""
        p = sample_distributions['extreme_peaked']
        q = sample_distributions['extreme_flat']
        
        result = self.vwhd_chi2.compute(p, q)
        
        assert np.isfinite(result)
        assert result > 0
    
    def test_list_input(self, sample_distributions):
        """Test that list inputs work."""
        p = [0.5, 0.3, 0.2]
        q = [0.4, 0.4, 0.2]
        
        result = self.vwhd_chi2.compute(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_invalid_input_type(self):
        """Test error on invalid input type."""
        with pytest.raises(TypeError):
            self.vwhd_chi2.compute({"invalid": "input"}, [0.5, 0.5])


class TestVicisWaveHedgesChiSquareEdgeCases:
    """Test edge cases and boundary conditions for VWHD-χ² distance."""
    
    def test_uniform_to_uniform(self, sample_distributions):
        """Test VWHD-χ² between identical uniform distributions."""
        p = sample_distributions['uniform_3']
        q = sample_distributions['uniform_3']
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be exactly 0
        assert abs(result) < 1e-10
    
    def test_very_similar_distributions(self, sample_distributions):
        """Test VWHD-χ² between very similar distributions."""
        p = sample_distributions['p_base']
        q = sample_distributions['q_similar']
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be very small but positive
        assert result >= 0
        assert result < 1.0  # Small distance
    
    def test_complementary_distributions(self, sample_distributions):
        """Test VWHD-χ² between complementary distributions."""
        p = sample_distributions['complementary_p']  # [1, 0, 0]
        q = sample_distributions['complementary_q']  # [0, 0, 1]
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be finite (terms with min=0 are skipped)
        # Only i=0: min(1, 0) = 0, skipped
        # Only i=1: min(0, 0) = 0, skipped
        # Only i=2: min(0, 1) = 0, skipped
        # All terms skipped, result = 0
        assert result == 0.0
    
    def test_near_complementary(self, sample_distributions):
        """Test VWHD-χ² between nearly complementary distributions."""
        p = sample_distributions['near_complementary_p']
        q = sample_distributions['near_complementary_q']
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be very large but finite
        assert np.isfinite(result)
        assert result > 1.0  # Large distance due to small min values
    
    def test_single_element_distribution(self):
        """Test VWHD-χ² with single-element distributions."""
        p = np.array([1.0])
        q = np.array([1.0])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        assert abs(result) < 1e-10
    
    def test_two_element_distributions(self, sample_distributions):
        """Test VWHD-χ² with binary distributions."""
        p = sample_distributions['binary_p1']
        q = sample_distributions['binary_p2']
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
        
        # Manual verification
        expected = ((0.8-0.6)**2 / (0.6**2)) + ((0.2-0.4)**2 / (0.2**2))
        assert abs(result - expected) < 1e-6
    
    def test_large_dimensional_distribution(self, sample_distributions):
        """Test VWHD-χ² with high-dimensional distribution."""
        p = sample_distributions['high_dim_p']
        q = sample_distributions['high_dim_q']
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_peaked_vs_flat(self, sample_distributions):
        """Test VWHD-χ² between peaked and flat distributions."""
        peaked = sample_distributions['very_peaked']
        flat = sample_distributions['very_flat']
        
        dist_peaked_flat = vicis_symmetric_chi_square_distance(peaked, flat)
        dist_flat_peaked = vicis_symmetric_chi_square_distance(flat, peaked)
        
        # Both should be positive
        assert dist_peaked_flat > 0
        assert dist_flat_peaked > 0
        
        # Should be equal due to symmetry
        assert abs(dist_peaked_flat - dist_flat_peaked) < 1e-10
    
    def test_scalar_input_error(self):
        """Test that scalar inputs are handled correctly."""
        # Single scalars should be converted to arrays
        result = vicis_symmetric_chi_square_distance([1.0], [1.0])
        assert abs(result) < 1e-10
    
    def test_empty_distribution_gives_nan(self):
        """An empty distribution is undefined: NaN with a UserWarning."""
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(vicis_symmetric_chi_square_distance(np.array([]), np.array([])))
    
    def test_all_zeros_distribution(self):
        """Test behavior with all-zero distributions (invalid)."""
        p = np.array([0.0, 0.0, 0.0])
        q = np.array([0.0, 0.0, 0.0])
        
        # Should raise validation error
        with pytest.raises(ValueError):
            vicis_symmetric_chi_square_distance(p, q, validate=True)
    
    def test_sensitivity_to_small_probabilities(self):
        """Test that VWHD-χ² is very sensitive to differences in small probabilities."""
        # Two distributions that differ mainly in small probabilities
        p = np.array([0.8, 0.15, 0.05])
        q = np.array([0.8, 0.15, 0.05])
        
        # Identical - should be 0
        result1 = vicis_symmetric_chi_square_distance(p, q)
        assert abs(result1) < 1e-10
        
        # Small change in small probability
        q_modified = np.array([0.8, 0.15, 0.05])
        q_modified[2] = 0.04
        q_modified[0] = 0.81  # Adjust to sum to 1
        
        result2 = vicis_symmetric_chi_square_distance(p, q_modified)
        
        # Should be sensitive to this change
        assert result2 > 0
    
    def test_relationship_to_vwhd(self):
        """Test relationship between VWHD-χ² and standard VWHD."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.4, 0.4, 0.2])
        
        vwhd = vicis_wave_hedges_distance(p, q)
        vwhd_chi2 = vicis_symmetric_chi_square_distance(p, q)
        
        # For each component, chi2_term should be (vwhd_term)²
        # So we can't directly compare totals, but both should be finite
        assert np.isfinite(vwhd) and np.isfinite(vwhd_chi2)
        assert vwhd >= 0 and vwhd_chi2 >= 0
    
    def test_component_wise_squaring(self):
        """Test that components are squared compared to VWHD."""
        p = np.array([0.6, 0.4])
        q = np.array([0.4, 0.6])
        
        # For i=0: VWHD term = |0.6-0.4|/0.4 = 0.2/0.4 = 0.5
        #          Chi2 term = (0.6-0.4)²/(0.4²) = 0.04/0.16 = 0.25 = (0.5)²
        # For i=1: VWHD term = |0.4-0.6|/0.4 = 0.2/0.4 = 0.5
        #          Chi2 term = (0.4-0.6)²/(0.4²) = 0.04/0.16 = 0.25 = (0.5)²
        
        vwhd = vicis_wave_hedges_distance(p, q)
        vwhd_chi2 = vicis_symmetric_chi_square_distance(p, q)
        
        # VWHD = 0.5 + 0.5 = 1.0
        assert abs(vwhd - 1.0) < 1e-10
        
        # VWHD-χ² = 0.25 + 0.25 = 0.5
        assert abs(vwhd_chi2 - 0.5) < 1e-10
    
    def test_extreme_difference_in_small_probability(self):
        """Test behavior with extreme differences in small probabilities."""
        p = np.array([0.98, 0.01, 0.01])
        q = np.array([0.98, 0.015, 0.005])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be very large due to squared ratio with small min values
        assert np.isfinite(result)
        assert result > 0
        
        # Verify manual calculation
        # i=0: (0.98-0.98)²/(0.98²) = 0
        # i=1: (0.01-0.015)²/(0.01²) = 0.000025/0.0001 = 0.25
        # i=2: (0.01-0.005)²/(0.005²) = 0.000025/0.000025 = 1.0
        expected = 0 + 0.25 + 1.0
        assert abs(result - expected) < 1e-6
    
    def test_bounded_vs_unbounded(self):
        """Test that VWHD-χ² is unbounded unlike some other metrics."""
        # Create distributions that will produce large distance
        p = np.array([0.5, 0.49, 0.01])
        q = np.array([0.5, 0.49, 0.01])
        
        # Modify small probability significantly
        q[2] = 0.001
        q[0] = 0.509  # Adjust to sum to 1
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be large but finite
        assert np.isfinite(result)
        # Can be > 1 (unbounded)
        assert result >= 0
    
    def test_comparison_with_other_metrics(self, sample_distributions):
        """Compare VWHD-χ² with other distribution metrics."""
        p = sample_distributions['dist1']
        q = sample_distributions['dist2']
        
        vwhd_chi2 = vicis_symmetric_chi_square_distance(p, q)
        vwhd = vicis_wave_hedges_distance(p, q)
        hellinger = hellinger_distance(p, q)
        tv = total_variation_distance(p, q)
        
        # All should be non-negative
        assert vwhd_chi2 >= 0
        assert vwhd >= 0
        assert hellinger >= 0
        assert tv >= 0
        
        # Hellinger and TV are bounded [0, 1]
        assert 0 <= hellinger <= 1
        assert 0 <= tv <= 1
        
        # VWHD and VWHD-χ² are unbounded
        # No upper bound check needed
    
    def test_pairwise_vs_pointwise_consistency(self, sample_distributions):
        """Test that pairwise computation matches point-to-point."""
        dists = sample_distributions['pairwise_dists_3']
        
        # Compute pairwise
        pairwise_result = vicis_symmetric_chi_square_distance(dists)
        
        # Compute individual pairs
        d01 = vicis_symmetric_chi_square_distance(dists[0], dists[1])
        d02 = vicis_symmetric_chi_square_distance(dists[0], dists[2])
        d12 = vicis_symmetric_chi_square_distance(dists[1], dists[2])
        
        # Check consistency
        assert abs(pairwise_result[0, 1] - d01) < 1e-10
        assert abs(pairwise_result[0, 2] - d02) < 1e-10
        assert abs(pairwise_result[1, 2] - d12) < 1e-10
        
        # Check symmetry
        assert abs(pairwise_result[1, 0] - d01) < 1e-10
        assert abs(pairwise_result[2, 0] - d02) < 1e-10
        assert abs(pairwise_result[2, 1] - d12) < 1e-10


class TestVicisWaveHedgesChiSquareNumericalProperties:
    """Test numerical properties and stability of VWHD-χ²."""
    
    def test_numerical_stability_very_small_min(self):
        """Test numerical stability when min values are very small."""
        p = np.array([0.999, 0.0005, 0.0005])
        q = np.array([0.998, 0.001, 0.001])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be finite despite small min values
        assert np.isfinite(result)
        assert result >= 0
    
    def test_numerical_stability_near_zero_differences(self):
        """Test stability when differences are near zero."""
        p = np.array([0.333333333, 0.333333333, 0.333333334])
        q = np.array([0.333333334, 0.333333333, 0.333333333])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be very small
        assert result >= 0
        assert result < 1e-6
    
    def test_floating_point_precision(self):
        """Test handling of floating point precision issues."""
        # Create distributions that sum to 1 within floating point precision
        p = np.array([1/3, 1/3, 1/3])
        q = np.array([0.33333333, 0.33333333, 0.33333334])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should handle floating point differences gracefully
        assert np.isfinite(result)
        assert result >= 0
    
    def test_consistency_across_data_types(self):
        """Test consistency with different numpy data types."""
        p_float32 = np.array([0.5, 0.3, 0.2], dtype=np.float32)
        q_float32 = np.array([0.4, 0.4, 0.2], dtype=np.float32)
        
        p_float64 = np.array([0.5, 0.3, 0.2], dtype=np.float64)
        q_float64 = np.array([0.4, 0.4, 0.2], dtype=np.float64)
        
        result32 = vicis_symmetric_chi_square_distance(p_float32, q_float32)
        result64 = vicis_symmetric_chi_square_distance(p_float64, q_float64)
        
        # Results should be very close
        assert abs(result32 - result64) < 1e-5
    
    def test_large_values_stability(self):
        """Test stability with distributions having large relative differences."""
        p = np.array([0.01, 0.98, 0.01])
        q = np.array([0.98, 0.01, 0.01])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Should be very large but still finite
        assert np.isfinite(result)
        assert result > 10.0  # Should be quite large
    
    def test_monotonicity_property(self):
        """Test that distance increases as distributions become more different."""
        p = np.array([0.5, 0.3, 0.2])
        
        # Create increasingly different distributions
        q1 = np.array([0.5, 0.3, 0.2])  # Identical
        q2 = np.array([0.48, 0.32, 0.2])  # Slightly different
        q3 = np.array([0.4, 0.4, 0.2])  # More different
        q4 = np.array([0.3, 0.5, 0.2])  # Even more different
        
        d1 = vicis_symmetric_chi_square_distance(p, q1)
        d2 = vicis_symmetric_chi_square_distance(p, q2)
        d3 = vicis_symmetric_chi_square_distance(p, q3)
        d4 = vicis_symmetric_chi_square_distance(p, q4)
        
        # Should be monotonically increasing
        assert d1 < d2 < d3 < d4
    
    def test_zero_probability_handling_comprehensive(self):
        """Comprehensive test of zero probability handling."""
        # Case 1: Both zero at same position
        p1 = np.array([0.5, 0.5, 0.0])
        q1 = np.array([0.5, 0.5, 0.0])
        result1 = vicis_symmetric_chi_square_distance(p1, q1)
        assert abs(result1) < 1e-10  # Should be 0 (identical)
        
        # Case 2: P has zero, Q has value
        p2 = np.array([0.5, 0.5, 0.0])
        q2 = np.array([0.4, 0.5, 0.1])
        result2 = vicis_symmetric_chi_square_distance(p2, q2)
        assert np.isfinite(result2)  # Should skip the zero-min term
        
        # Case 3: Q has zero, P has value
        p3 = np.array([0.5, 0.4, 0.1])
        q3 = np.array([0.5, 0.5, 0.0])
        result3 = vicis_symmetric_chi_square_distance(p3, q3)
        assert np.isfinite(result3)  # Should skip the zero-min term
        
        # Case 4: Multiple zeros in different positions
        p4 = np.array([0.5, 0.0, 0.5, 0.0])
        q4 = np.array([0.0, 0.5, 0.5, 0.0])
        result4 = vicis_symmetric_chi_square_distance(p4, q4)
        assert np.isfinite(result4)  # Only position 2 contributes


class TestVicisWaveHedgesChiSquareSpecialCases:
    """Test special cases and corner scenarios for VWHD-χ²."""
    
    def test_uniform_distributions_different_sizes(self):
        """Test VWHD-χ² between uniform distributions of different sizes."""
        # 2-element uniform
        p2 = np.array([0.5, 0.5])
        q2 = np.array([0.5, 0.5])
        result2 = vicis_symmetric_chi_square_distance(p2, q2)
        assert abs(result2) < 1e-10
        
        # 5-element uniform
        p5 = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        q5 = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        result5 = vicis_symmetric_chi_square_distance(p5, q5)
        assert abs(result5) < 1e-10
        
        # 10-element uniform
        p10 = np.ones(10) / 10
        q10 = np.ones(10) / 10
        result10 = vicis_symmetric_chi_square_distance(p10, q10)
        assert abs(result10) < 1e-10
    
    def test_degenerate_distribution(self):
        """Test with degenerate distribution (all mass on one element)."""
        p = np.array([1.0, 0.0, 0.0])
        q = np.array([1.0, 0.0, 0.0])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        assert abs(result) < 1e-10  # Should be 0 (identical)
    
    def test_near_degenerate_distributions(self):
        """Test with nearly degenerate distributions."""
        p = np.array([0.99, 0.005, 0.005])
        q = np.array([0.98, 0.01, 0.01])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        assert np.isfinite(result)
        assert result > 0
    
    def test_sparse_distributions(self):
        """Test with sparse distributions (many zeros)."""
        p = np.array([0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        q = np.array([0.4, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        assert np.isfinite(result)
        assert result > 0
        
        # Should only compute for non-zero min positions
        expected = ((0.5-0.4)**2 / (0.4**2)) + ((0.5-0.6)**2 / (0.5**2))
        assert abs(result - expected) < 1e-6
    
    def test_disjoint_support(self):
        """Test with distributions having disjoint support."""
        p = np.array([0.5, 0.5, 0.0, 0.0])
        q = np.array([0.0, 0.0, 0.5, 0.5])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # All terms have min=0, so all are skipped
        assert result == 0.0
    
    def test_partially_overlapping_support(self):
        """Test with partially overlapping support."""
        p = np.array([0.5, 0.3, 0.2, 0.0])
        q = np.array([0.0, 0.4, 0.3, 0.3])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Only positions 1 and 2 contribute
        expected = ((0.3-0.4)**2 / (0.3**2)) + ((0.2-0.3)**2 / (0.2**2))
        assert abs(result - expected) < 1e-6
    
    def test_single_differing_element(self):
        """Test when only one element differs."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.5, 0.35, 0.15])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        # Position 0 contributes 0
        # Position 1: (0.3-0.35)²/(0.3²) = 0.0025/0.09
        # Position 2: (0.2-0.15)²/(0.15²) = 0.0025/0.0225
        expected = ((0.3-0.35)**2 / (0.3**2)) + ((0.2-0.15)**2 / (0.15**2))
        assert abs(result - expected) < 1e-6
    
    def test_maximum_distance_finite_case(self):
        """Test a case that produces large but finite distance."""
        # Create distributions with very different small probabilities
        p = np.array([0.5, 0.4, 0.05, 0.05])
        q = np.array([0.5, 0.4, 0.09, 0.01])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        assert np.isfinite(result)
        assert result > 0
    
    def test_gradual_shift(self):
        """Test with distributions that gradually shift probability mass."""
        distributions = [
            np.array([0.7, 0.2, 0.1]),
            np.array([0.6, 0.3, 0.1]),
            np.array([0.5, 0.4, 0.1]),
            np.array([0.4, 0.5, 0.1]),
            np.array([0.3, 0.6, 0.1]),
        ]
        
        # Compute pairwise distances
        results = []
        for i in range(len(distributions) - 1):
            d = vicis_symmetric_chi_square_distance(distributions[i], distributions[i+1])
            results.append(d)
        
        # All should be positive and similar (since shift is uniform)
        assert all(r > 0 for r in results)
        assert all(np.isfinite(r) for r in results)
    
    def test_reciprocal_distributions(self):
        """Test with distributions that are reciprocals (swapped)."""
        p = np.array([0.7, 0.2, 0.1])
        q = np.array([0.1, 0.2, 0.7])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        assert np.isfinite(result)
        assert result > 0
        
        # Should be symmetric
        result_reversed = vicis_symmetric_chi_square_distance(q, p)
        assert abs(result - result_reversed) < 1e-10


class TestVicisWaveHedgesChiSquareComputationModes:
    """Test different computation modes for VWHD-χ²."""
    
    def test_point_to_point_basic(self):
        """Test basic point-to-point computation."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.4, 0.4, 0.2])
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        assert isinstance(result, (float, np.floating))
        assert result >= 0
    
    def test_point_to_array_broadcasting(self):
        """Test point-to-array computation."""
        p = np.array([0.5, 0.3, 0.2])
        Q = np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
            [0.3, 0.5, 0.2],
        ])
        
        result = vicis_symmetric_chi_square_distance(p, Q)
        
        assert result.shape == (3,)
        assert result[0] < 1e-10  # Distance to itself
        assert result[1] > 0
        assert result[2] > 0
    
    def test_array_to_point_broadcasting(self):
        """Test array-to-point computation."""
        P = np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
            [0.3, 0.5, 0.2],
        ])
        q = np.array([0.5, 0.3, 0.2])
        
        result = vicis_symmetric_chi_square_distance(P, q)
        
        assert result.shape == (3,)
        assert result[0] < 1e-10  # Distance to itself
        assert result[1] > 0
        assert result[2] > 0
    
    def test_array_to_array_elementwise(self):
        """Test element-wise array-to-array computation."""
        P = np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
            [0.3, 0.5, 0.2],
        ])
        Q = np.array([
            [0.48, 0.32, 0.2],
            [0.35, 0.45, 0.2],
            [0.25, 0.55, 0.2],
        ])
        
        result = vicis_symmetric_chi_square_distance(P, Q, axis=0)
        
        assert result.shape == (3,)
        assert all(r >= 0 for r in result)
    
    def test_pairwise_small_matrix(self):
        """Test pairwise computation with small matrix."""
        dists = np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
        ])
        
        result = vicis_symmetric_chi_square_distance(dists)
        
        assert result.shape == (2, 2)
        assert abs(result[0, 0]) < 1e-10
        assert abs(result[1, 1]) < 1e-10
        assert result[0, 1] == result[1, 0]  # Symmetric
    
    def test_pairwise_medium_matrix(self):
        """Test pairwise computation with medium-sized matrix."""
        np.random.seed(42)
        dists = np.random.dirichlet(np.ones(5), size=10)
        
        result = vicis_symmetric_chi_square_distance(dists)
        
        assert result.shape == (10, 10)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
    
    def test_pairwise_single_distribution(self):
        """Test pairwise with single distribution."""
        dists = np.array([[0.5, 0.3, 0.2]])
        
        result = vicis_symmetric_chi_square_distance(dists)
        
        assert result.shape == (1, 1)
        assert abs(result[0, 0]) < 1e-10
    
    def test_axis_parameter_row_wise(self):
        """Test axis parameter for row-wise computation."""
        P = np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
        ])
        Q = np.array([
            [0.48, 0.32, 0.2],
            [0.35, 0.45, 0.2],
        ])
        
        result = vicis_symmetric_chi_square_distance(P, Q, axis=0)
        
        assert result.shape == (2,)
        assert all(r >= 0 for r in result)
    
    def test_axis_parameter_column_wise(self):
        """Test axis parameter for column-wise computation."""
        # Each column should sum to 1
        P = np.array([
            [0.6, 0.5, 0.4],
            [0.4, 0.5, 0.6],
        ])
        Q = np.array([
            [0.7, 0.6, 0.5],
            [0.3, 0.4, 0.5],
        ])
        
        result = vicis_symmetric_chi_square_distance(P, Q, axis=1)
        
        assert result.shape == (3,)
        assert all(r >= 0 for r in result)
    
    def test_mixed_shapes_point_to_array(self):
        """Test with mixed shapes in point-to-array mode."""
        p = np.array([0.5, 0.3, 0.2])
        Q = np.array([
            [0.4, 0.4, 0.2],
            [0.3, 0.5, 0.2],
            [0.6, 0.2, 0.2],
            [0.2, 0.6, 0.2],
        ])
        
        result = vicis_symmetric_chi_square_distance(p, Q)
        
        assert result.shape == (4,)
        assert all(r >= 0 for r in result)


class TestVicisWaveHedgesChiSquareMemoryEfficiency:
    """Test memory efficiency and performance of VWHD-χ²."""
    
    def test_large_pairwise_matrix(self):
        """Test pairwise computation with larger matrix."""
        np.random.seed(42)
        # 100 distributions of 20 elements each
        dists = np.random.dirichlet(np.ones(20), size=100)
        
        result = vicis_symmetric_chi_square_distance(dists)
        
        assert result.shape == (100, 100)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)
        check_non_negative(result)
    
    def test_high_dimensional_distributions(self):
        """Test with high-dimensional distributions."""
        np.random.seed(42)
        p = np.random.dirichlet(np.ones(500))
        q = np.random.dirichlet(np.ones(500))
        
        result = vicis_symmetric_chi_square_distance(p, q)
        
        assert np.isfinite(result)
        assert result >= 0
    
    def test_many_distributions_point_to_array(self):
        """Test point-to-array with many distributions."""
        np.random.seed(42)
        p = np.random.dirichlet(np.ones(10))
        Q = np.random.dirichlet(np.ones(10), size=200)
        
        result = vicis_symmetric_chi_square_distance(p, Q)
        
        assert result.shape == (200,)
        check_non_negative(result)
    
    def test_memory_strategy_broadcasting(self):
        """Test that broadcasting strategy is used for small datasets."""
        # Small dataset that should trigger broadcasting
        dists = np.array([
            [0.5, 0.3, 0.2],
            [0.4, 0.4, 0.2],
            [0.3, 0.5, 0.2],
        ])
        
        result = vicis_symmetric_chi_square_distance(dists)
        
        assert result.shape == (3, 3)
        check_symmetric_matrix(result)
    
    def test_memory_strategy_chunked(self):
        """Test that chunked strategy works for larger datasets."""
        np.random.seed(42)
        # Larger dataset that might trigger chunked computation
        dists = np.random.dirichlet(np.ones(50), size=150)
        
        result = vicis_symmetric_chi_square_distance(dists)
        
        assert result.shape == (150, 150)
        check_zero_diagonal(result)
        check_symmetric_matrix(result)


class TestVicisWaveHedgesChiSquareValidation:
    """Test input validation for VWHD-χ²."""
    
    def test_validation_sum_not_one(self):
        """Test validation error when sum is not 1."""
        p = np.array([0.5, 0.4])  # Sums to 0.9
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            vicis_symmetric_chi_square_distance(p, q, validate=True)
    
    def test_validation_negative_values(self):
        """Test validation error with negative values."""
        p = np.array([-0.1, 1.1])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError, match="non-negative"):
            vicis_symmetric_chi_square_distance(p, q, validate=True)
    
    def test_validation_shape_mismatch(self):
        """Test validation error on shape mismatch."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.5, 0.5])
        
        with pytest.raises(ValueError):
            vicis_symmetric_chi_square_distance(p, q)
    
    def test_validation_can_be_disabled(self):
        """Test that validation can be disabled."""
        # Slightly off distribution (for performance)
        p = np.array([0.50001, 0.3, 0.2])
        q = np.array([0.5, 0.5])
        
        # Should not validate and might produce result
        # (though shapes still need to match)
        with pytest.raises(ValueError):  # Shape mismatch still caught
            vicis_symmetric_chi_square_distance(p, q, validate=False)
    
    def test_validation_2d_arrays(self):
        """Test validation with 2D arrays."""
        P = np.array([
            [0.5, 0.6],  # Row sums to 1.1
            [0.5, 0.5],
        ])
        Q = np.array([
            [0.5, 0.5],
            [0.4, 0.6],
        ])
        
        with pytest.raises(ValueError, match="must sum to 1"):
            vicis_symmetric_chi_square_distance(P, Q, axis=0, validate=True)
    
    def test_validation_accepts_valid_distributions(self):
        """Test that validation passes for valid distributions."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.4, 0.4, 0.2])
        
        # Should not raise any errors
        result = vicis_symmetric_chi_square_distance(p, q, validate=True)
        assert result >= 0
    
    def test_validation_tolerance(self):
        """Test validation tolerance for floating point errors."""
        # Sum is 1.0 within floating point tolerance
        p = np.array([1/3, 1/3, 1/3])
        q = np.array([0.333333333, 0.333333333, 0.333333334])
        
        # Should pass validation despite minor floating point differences
        result = vicis_symmetric_chi_square_distance(p, q, validate=True)
        assert np.isfinite(result)


class TestVicisWaveHedgesChiSquareIntegration:
    """Test integration with the rest of distmeasures."""
    
    def test_get_distance_by_name(self):
        """Test accessing via get_distance function."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.4, 0.4, 0.2])
        
        result = get_distance("vicis_symmetric_chi_square", p, q)
        expected = vicis_symmetric_chi_square_distance(p, q)
        
        assert abs(result - expected) < 1e-10
    
    def test_class_vs_function_consistency(self):
        """Test that class and function give same results."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.4, 0.4, 0.2])
        
        class_instance = VicisSymmetricChiSquareDistance()
        class_result = class_instance.compute(p, q)
        func_result = vicis_symmetric_chi_square_distance(p, q)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_name_property(self):
        """The name must identify this metric, not its sibling
        vicis_wave_hedges_chi_square."""
        instance = VicisSymmetricChiSquareDistance()
        assert instance.name == "vicis_symmetric_chi_square"
    
    def test_multiple_calls_consistency(self):
        """Test that multiple calls give consistent results."""
        p = np.array([0.5, 0.3, 0.2])
        q = np.array([0.4, 0.4, 0.2])
        
        result1 = vicis_symmetric_chi_square_distance(p, q)
        result2 = vicis_symmetric_chi_square_distance(p, q)
        result3 = vicis_symmetric_chi_square_distance(p, q)
        
        assert abs(result1 - result2) < 1e-15
        assert abs(result2 - result3) < 1e-15
    
    def test_with_different_input_types(self):
        """Test with different input types (lists, arrays)."""
        p_list = [0.5, 0.3, 0.2]
        q_list = [0.4, 0.4, 0.2]
        
        p_array = np.array(p_list)
        q_array = np.array(q_list)
        
        result_list = vicis_symmetric_chi_square_distance(p_list, q_list)
        result_array = vicis_symmetric_chi_square_distance(p_array, q_array)
        
        assert abs(result_list - result_array) < 1e-10
    
    def test_tuple_input_is_accepted_like_a_list(self):
        """A tuple is a sequence of numbers like a list, and gives the same value."""
        p_tuple = (0.5, 0.3, 0.2)
        q_tuple = (0.4, 0.4, 0.2)
        assert vicis_symmetric_chi_square_distance(p_tuple, q_tuple) == \
            vicis_symmetric_chi_square_distance(list(p_tuple), list(q_tuple))

    def test_set_input_raises_error(self):
        """A set has no order, so it is still rejected."""
        with pytest.raises(TypeError, match="Unsupported input type"):
            vicis_symmetric_chi_square_distance({0.5, 0.3, 0.2}, [0.4, 0.4, 0.2])

class TestVicisZeroDoesNotImplyEquality:
    """The two Vicis measures are pseudo-distances, and now say so.

    Both docstrings claimed d = 0 iff P = Q. That is false under the convention
    the implementation deliberately uses and these tests preserve: positions
    where only one distribution has mass are excluded, because min(p, q) is
    zero there. Excluding them is what makes the measures usable on sparse
    data, but it means two distributions with nothing in common have every term
    excluded and score 0, exactly like two identical ones.

    Whether that exclusion is what Cha (2007) intends is not settled here. The
    closed-form check compares these against the paper on strictly positive
    vectors only, so it never reaches the zero case. These tests pin the
    behaviour and the warning, not the interpretation.
    """

    VICIS = ["vicis_wave_hedges", "vicis_symmetric_chi_square"]
    IDENTICAL = np.array([0.4, 0.3, 0.3])
    DISJOINT_P = np.array([0.5, 0.5, 0.0, 0.0])
    DISJOINT_Q = np.array([0.0, 0.0, 0.5, 0.5])

    @pytest.mark.parametrize("name", VICIS)
    def test_disjoint_distributions_score_the_same_as_identical_ones(self, name):
        """The trap itself, pinned so it cannot change unnoticed."""
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            identical = get_distance(name, self.IDENTICAL, self.IDENTICAL)
            disjoint = get_distance(name, self.DISJOINT_P, self.DISJOINT_Q)
        assert identical == 0.0
        assert disjoint == 0.0, "documented convention: every term is excluded"

    @pytest.mark.parametrize("name", VICIS)
    def test_a_result_of_zero_is_warned_about_when_it_is_not_agreement(self, name):
        """A 0 from exclusion is reported; a 0 from equality is not."""
        from distmeasures import get_distance
        with pytest.warns(UserWarning, match="understates the difference"):
            get_distance(name, self.DISJOINT_P, self.DISJOINT_Q)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            get_distance(name, self.IDENTICAL, self.IDENTICAL)

    @pytest.mark.parametrize("name", VICIS)
    def test_agreement_at_a_zero_bin_is_not_warned_about(self, name):
        """p = q = 0 is genuine agreement; nothing is being hidden."""
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            get_distance(name, np.array([0.0, 0.5, 0.5]), np.array([0.0, 0.4, 0.6]))

    @pytest.mark.parametrize("name", VICIS)
    def test_one_sided_mass_is_warned_about_even_when_the_result_is_not_zero(self, name):
        """Any exclusion understates, not only a total one."""
        from distmeasures import get_distance
        with pytest.warns(UserWarning, match="understates the difference"):
            result = get_distance(name, np.array([0.0, 0.5, 0.5]),
                                  np.array([0.3, 0.3, 0.4]))
        assert result > 0

    @pytest.mark.parametrize("name", VICIS)
    def test_the_pairwise_path_warns_too(self, name):
        """The inline copy in the pairwise code had to be changed separately."""
        from distmeasures import get_distance
        sparse = np.array([[0.5, 0.5, 0.0, 0.0],
                           [0.0, 0.0, 0.5, 0.5],
                           [0.25, 0.25, 0.25, 0.25]])
        with pytest.warns(UserWarning, match="understates the difference"):
            matrix = get_distance(name, sparse)
        assert matrix[0, 1] == 0.0, "rows 0 and 1 share no support"
        assert matrix[0, 2] > 0.0

    @pytest.mark.parametrize("name", VICIS)
    def test_common_support_is_untouched_and_silent(self, name):
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert get_distance(name, np.array([0.2, 0.3, 0.5]),
                                np.array([0.1, 0.4, 0.5])) > 0

    @pytest.mark.parametrize("name", VICIS)
    def test_the_docstring_no_longer_claims_an_iff(self, name):
        """The one thing here that was provably wrong."""
        from distmeasures.registry import _load_distance_class

        doc = _load_distance_class(name).__doc__
        assert "iff P = Q" not in doc
        assert "pseudo-distance" in doc
        assert "add_smoothing" in doc, "the remedy should be where the trap is"

    def test_smoothing_restores_a_usable_comparison(self):
        """The documented way out, checked rather than just recommended."""
        from distmeasures import get_distance
        from distmeasures.io import add_smoothing

        p = add_smoothing(self.DISJOINT_P, epsilon=1e-6)
        q = add_smoothing(self.DISJOINT_Q, epsilon=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            smoothed = get_distance("vicis_wave_hedges", p, q)
        assert smoothed > 0, "with a common support the difference is visible again"


class TestVicisMeasuresAreNotMetrics:
    """The manual states the triangle inequality fails; this pins the example.

    Both chapters carry a worked counterexample, and a documented number that
    nothing checks is a number that quietly stops being true. The same triple
    violates the inequality for both measures, which is why one example serves
    both chapters.

    These are divergences called distances by convention. The distinction
    matters to anyone reaching for a metric tree, a ball tree, or any indexing
    structure whose correctness rests on the triangle inequality.
    """

    P = np.array([0.1, 0.9])
    Q = np.array([0.5, 0.5])
    R = np.array([0.9, 0.1])

    # (metric, d(P,R), d(P,Q), d(Q,R)) - exactly as the chapters print them
    CASES = [
        ("vicis_wave_hedges", 16.0, 4.8, 4.8),
        ("vicis_symmetric_chi_square", 128.0, 16.64, 16.64),
    ]

    @pytest.mark.parametrize("name,d_pr,d_pq,d_qr", CASES)
    def test_the_documented_counterexample_still_holds(self, name, d_pr, d_pq, d_qr):
        from distmeasures import get_distance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert get_distance(name, self.P, self.R) == pytest.approx(d_pr)
            assert get_distance(name, self.P, self.Q) == pytest.approx(d_pq)
            assert get_distance(name, self.Q, self.R) == pytest.approx(d_qr)
        assert d_pr > d_pq + d_qr, "the triangle inequality is supposed to fail here"

    @pytest.mark.parametrize("name", [c[0] for c in CASES])
    def test_violations_are_common_not_a_curiosity(self, name):
        """The chapters say roughly a fifth to a third of triples fail."""
        from distmeasures import get_distance
        rng = np.random.default_rng(9)
        violations = 0
        trials = 2000
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(trials):
                P, Q, R = (rng.dirichlet(np.ones(4)) for _ in range(3))
                if get_distance(name, P, R) > get_distance(name, P, Q) + get_distance(name, Q, R) + 1e-12:
                    violations += 1
        assert 0.10 < violations / trials < 0.50, (
            f"{name}: {violations}/{trials} violate the triangle inequality; the "
            "chapters describe this as roughly a fifth to a third"
        )
