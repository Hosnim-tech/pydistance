# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for Information-theoretic metrics (Mutual Information, Entropy, VI, etc.)"""

import pytest
import numpy as np
from distmeasures.information import (
    MutualInformationSimilarity, mutual_information_similarity,
    VariationOfInformationDistance, variation_of_information_distance,
    JointEntropyDistance, joint_entropy_distance
)
from distmeasures import get_distance
from distmeasures.utils.information_utils import (
    compute_entropy,
    compute_joint_entropy,
    compute_contingency_table,
    compute_contingency_table,
    compute_mutual_information,
    compute_entropy_from_samples,
    compute_joint_entropy_from_samples,
    validate_discrete_samples,
    compute_variation_of_information
)


# Shared test fixtures for information metrics
@pytest.fixture
def sample_discrete_data():
    """
    Sample discrete data for testing information metrics.
    
    Includes:
    - Basic binary variables
    - Multi-class variables
    - Identical variables (maximum MI)
    - Independent variables (zero MI)
    - Deterministic relationships
    """
    np.random.seed(42)
    
    return {
        # Basic binary data
        'binary_uniform': np.array([0, 0, 1, 1]),
        'binary_skewed': np.array([0, 0, 0, 1]),
        
        # Multi-class data
        'ternary_uniform': np.array([0, 0, 1, 1, 2, 2]),
        'ternary_skewed': np.array([0, 0, 0, 0, 1, 2]),
        
        # Identical variables (for testing I(X;X) = H(X))
        'x_for_identity': np.array([0, 0, 1, 1, 2, 2]),
        
        # Independent variables (should give MI ≈ 0)
        'x_independent': np.random.choice([0, 1], size=1000),
        'y_independent': np.random.choice([0, 1], size=1000),
        
        # Perfectly dependent (Y = X)
        'x_dependent': np.array([0, 0, 1, 1, 2, 2, 0, 1, 2]),
        'y_dependent_identical': np.array([0, 0, 1, 1, 2, 2, 0, 1, 2]),
        
        # Deterministic but not identity (Y = f(X))
        'x_deterministic': np.array([0, 0, 1, 1, 2, 2]),
        'y_deterministic_mapped': np.array([1, 1, 0, 0, 1, 1]),  # Y = 1 if X != 1 else 0
        
        # Constant variable (zero entropy)
        'constant': np.array([5, 5, 5, 5, 5, 5]),
        'varying': np.array([0, 1, 2, 0, 1, 2]),
        
        # For pairwise tests
        'pairwise_data_3vars': np.column_stack([
            np.array([0, 0, 1, 1, 0, 0, 1, 1]),  # X1
            np.array([0, 0, 1, 1, 0, 0, 1, 1]),  # X2 = X1 (identical)
            np.array([0, 1, 0, 1, 0, 1, 0, 1]),  # X3 (independent of X1)
        ]),
        
        # Large sample for statistical properties
        'large_x': np.random.choice([0, 1, 2], size=10000),
        'large_y': np.random.choice([0, 1, 2], size=10000),
        
        # Edge case: single sample
        'single': np.array([0]),
        
        # Different cardinalities
        'high_cardinality': np.arange(100),
        'low_cardinality': np.array([0, 0, 0, 0, 1]),
    }


class TestComputeEntropy:
    """Test cases for compute_entropy utility function."""
    
    def test_uniform_binary_entropy_bits(self):
        """Test entropy of uniform binary distribution in bits."""
        counts = np.array([50, 50])
        result = compute_entropy(counts, base='2')
        assert abs(result - 1.0) < 1e-10, f"Expected 1.0 bit, got {result}"
    
    def test_uniform_binary_entropy_nats(self):
        """Test entropy of uniform binary distribution in nats."""
        counts = np.array([50, 50])
        result = compute_entropy(counts, base='e')
        expected = np.log(2)  # ln(2) ≈ 0.693
        assert abs(result - expected) < 1e-10, f"Expected {expected}, got {result}"
    
    def test_deterministic_zero_entropy(self):
        """Test that deterministic variable has zero entropy."""
        counts = np.array([100, 0, 0])
        result = compute_entropy(counts, base='2')
        assert result == 0.0, f"Expected 0.0, got {result}"
    
    def test_uniform_ternary_entropy(self):
        """Test entropy of uniform ternary distribution."""
        counts = np.array([100, 100, 100])
        result = compute_entropy(counts, base='2')
        expected = np.log2(3)  # ≈ 1.585 bits
        assert abs(result - expected) < 1e-10
    
    def test_non_negative(self):
        """Test that entropy is always non-negative."""
        for counts in [np.array([1, 2, 3]), np.array([100, 1]), np.array([1])]:
            result = compute_entropy(counts)
            assert result >= 0, f"Entropy should be non-negative, got {result}"
    
    def test_empty_counts_zero_entropy(self):
        """Test that all-zero counts give zero entropy."""
        counts = np.array([0, 0, 0])
        result = compute_entropy(counts)
        assert result == 0.0
    
    def test_invalid_negative_counts(self):
        """Test that negative counts raise an error."""
        counts = np.array([10, -5])
        with pytest.raises(ValueError, match="non-negative"):
            compute_entropy(counts)


class TestComputeJointEntropy:
    """Test cases for compute_joint_entropy utility function."""
    
    def test_independent_variables(self):
        """Test that H(X,Y) = H(X) + H(Y) for independent variables."""
        # Independent: each cell has equal probability
        joint = np.array([[25, 25], [25, 25]])
        
        h_xy = compute_joint_entropy(joint, base='2')
        
        # Marginals are uniform binary
        h_x = compute_entropy(np.array([50, 50]), base='2')  # 1 bit
        h_y = compute_entropy(np.array([50, 50]), base='2')  # 1 bit
        
        expected = h_x + h_y  # 2 bits
        assert abs(h_xy - expected) < 1e-10
    
    def test_perfectly_dependent(self):
        """Test H(X,Y) for perfectly dependent variables (Y=X)."""
        # Y = X: only diagonal has counts
        joint = np.array([[50, 0], [0, 50]])
        
        h_xy = compute_joint_entropy(joint, base='2')
        
        # For Y=X, H(X,Y) = H(X) = 1 bit
        expected = 1.0
        assert abs(h_xy - expected) < 1e-10
    
    def test_deterministic_joint(self):
        """Test that deterministic joint distribution has zero entropy."""
        joint = np.array([[100, 0], [0, 0]])
        result = compute_joint_entropy(joint)
        assert result == 0.0


class TestComputeContingencyTable:
    """Test cases for compute_contingency_table utility function."""
    
    def test_basic_contingency(self):
        """Test basic contingency table computation."""
        x = np.array([0, 0, 1, 1])
        y = np.array([0, 1, 0, 1])
        
        table, x_unique, y_unique = compute_contingency_table(x, y)
        
        expected = np.array([[1, 1], [1, 1]])
        np.testing.assert_array_equal(table, expected)
        np.testing.assert_array_equal(x_unique, [0, 1])
        np.testing.assert_array_equal(y_unique, [0, 1])
    
    def test_identical_variables(self):
        """Test contingency table for identical variables."""
        x = np.array([0, 0, 1, 1, 2])
        y = x.copy()
        
        table, _, _ = compute_contingency_table(x, y)
        
        # Should be diagonal
        expected = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
        np.testing.assert_array_equal(table, expected)
    
    def test_different_cardinalities(self):
        """Test contingency table with different cardinalities."""
        x = np.array([0, 0, 1, 1])  # 2 unique values
        y = np.array([0, 1, 2, 0])  # 3 unique values
        
        table, x_unique, y_unique = compute_contingency_table(x, y)
        
        assert table.shape == (2, 3)
        assert len(x_unique) == 2
        assert len(y_unique) == 3
    
    def test_length_mismatch_error(self):
        """Test that mismatched lengths raise an error."""
        x = np.array([0, 1, 2])
        y = np.array([0, 1])
        
        with pytest.raises(ValueError, match="same length"):
            compute_contingency_table(x, y)


class TestComputeMutualInformation:
    """Test cases for compute_mutual_information utility function."""
    
    def test_identical_variables(self, sample_discrete_data):
        """Test I(X;X) = H(X) for identical variables."""
        x = sample_discrete_data['x_for_identity']
        
        mi = compute_mutual_information(x, x, base='2')
        h_x = compute_entropy_from_samples(x, base='2')
        
        assert abs(mi - h_x) < 1e-10, f"I(X;X)={mi} should equal H(X)={h_x}"
    
    def test_independent_variables_small_mi(self, sample_discrete_data):
        """Test that independent variables have MI close to 0."""
        x = sample_discrete_data['x_independent']
        y = sample_discrete_data['y_independent']
        
        mi = compute_mutual_information(x, y, base='2')
        
        # MI should be small but may not be exactly 0 due to finite sample bias
        assert mi < 0.1, f"MI for independent vars should be small, got {mi}"
    
    def test_symmetry(self, sample_discrete_data):
        """Test I(X;Y) = I(Y;X)."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        mi_xy = compute_mutual_information(x, y)
        mi_yx = compute_mutual_information(y, x)
        
        assert abs(mi_xy - mi_yx) < 1e-10, f"MI should be symmetric: {mi_xy} vs {mi_yx}"
    
    def test_non_negativity(self, sample_discrete_data):
        """Test I(X;Y) >= 0."""
        x = sample_discrete_data['large_x']
        y = sample_discrete_data['large_y']
        
        mi = compute_mutual_information(x, y)
        
        assert mi >= 0, f"MI should be non-negative, got {mi}"
    
    def test_constant_variable_zero_mi(self, sample_discrete_data):
        """Test that constant variable gives zero MI."""
        x = sample_discrete_data['constant']
        y = sample_discrete_data['varying']
        
        mi = compute_mutual_information(x, y)
        
        assert abs(mi) < 1e-10, f"MI with constant var should be 0, got {mi}"
    
    def test_normalization_arithmetic(self, sample_discrete_data):
        """Test arithmetic normalization is bounded [0, 1]."""
        x = sample_discrete_data['x_for_identity']
        y = sample_discrete_data['x_for_identity']
        
        nmi = compute_mutual_information(x, y, normalize='arithmetic')
        
        assert 0 <= nmi <= 1, f"NMI should be in [0, 1], got {nmi}"
        assert abs(nmi - 1.0) < 1e-10, f"NMI for identical should be 1.0, got {nmi}"
    
    def test_normalization_geometric(self, sample_discrete_data):
        """Test geometric normalization is bounded [0, 1]."""
        x = sample_discrete_data['x_for_identity']
        y = sample_discrete_data['x_for_identity']
        
        nmi = compute_mutual_information(x, y, normalize='geometric')
        
        assert 0 <= nmi <= 1
        assert abs(nmi - 1.0) < 1e-10
    
    def test_base_conversion(self, sample_discrete_data):
        """Test MI with different logarithm bases."""
        x = sample_discrete_data['binary_uniform']
        y = sample_discrete_data['binary_uniform']
        
        mi_bits = compute_mutual_information(x, y, base='2')
        mi_nats = compute_mutual_information(x, y, base='e')
        
        # Conversion: bits = nats / ln(2)
        expected_bits = mi_nats / np.log(2)
        assert abs(mi_bits - expected_bits) < 1e-10


class TestMutualInformationSimilarity:
    """Test cases for MutualInformationSimilarity class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.mi = MutualInformationSimilarity()
    
    def test_name_property(self):
        """Test that name property returns correct value."""
        assert self.mi.name == "mutual_information"
    
    def test_point_to_point_basic(self, sample_discrete_data):
        """Test basic point-to-point MI computation."""
        x = sample_discrete_data['binary_uniform']
        y = sample_discrete_data['binary_uniform']
        
        result = self.mi.compute(x, y, base='2')
        
        assert isinstance(result, float)
        assert result >= 0
    
    def test_identical_variables_equals_entropy(self, sample_discrete_data):
        """Test I(X;X) = H(X)."""
        x = sample_discrete_data['x_for_identity']
        
        mi = self.mi.compute(x, x, base='2')
        h_x = compute_entropy_from_samples(x, base='2')
        
        assert abs(mi - h_x) < 1e-10
    
    def test_convenience_function_matches_class(self, sample_discrete_data):
        """Test that convenience function matches class behavior."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        class_result = self.mi.compute(x, y)
        func_result = mutual_information_similarity(x, y)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_discrete_data):
        """Test integration with get_distance registry."""
        x = sample_discrete_data['binary_uniform']
        y = sample_discrete_data['binary_uniform']
        
        result = get_distance("mutual_information", x, y)
        expected = self.mi.compute(x, y)
        
        assert abs(result - expected) < 1e-10
    
    def test_pairwise_mode_shape(self, sample_discrete_data):
        """Test pairwise mode returns correct shape."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.mi.compute(data, axis=1)
        
        assert result.shape == (3, 3), f"Expected (3, 3), got {result.shape}"
    
    def test_pairwise_mode_symmetric(self, sample_discrete_data):
        """Test pairwise mode returns symmetric matrix."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.mi.compute(data, axis=1)
        
        np.testing.assert_allclose(result, result.T, atol=1e-10)
    
    def test_pairwise_mode_diagonal(self, sample_discrete_data):
        """Test pairwise mode diagonal equals individual entropies."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.mi.compute(data, axis=1, base='2')
        
        # Diagonal should be H(X_i)
        for i in range(3):
            h_i = compute_entropy_from_samples(data[:, i], base='2')
            assert abs(result[i, i] - h_i) < 1e-10
    
    def test_pairwise_identical_columns(self, sample_discrete_data):
        """Test pairwise MI between identical columns."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.mi.compute(data, axis=1, base='2')
        
        # Columns 0 and 1 are identical, so MI should equal their entropy
        h_0 = compute_entropy_from_samples(data[:, 0], base='2')
        assert abs(result[0, 1] - h_0) < 1e-10
    
    def test_normalize_parameter(self, sample_discrete_data):
        """Test normalize parameter works correctly."""
        x = sample_discrete_data['x_for_identity']
        
        result_raw = self.mi.compute(x, x, normalize=None)
        result_norm = self.mi.compute(x, x, normalize='arithmetic')
        
        assert result_raw > 0  # Raw MI
        assert abs(result_norm - 1.0) < 1e-10  # NMI for identical = 1
    
    def test_list_input(self):
        """Test that list inputs work."""
        x = [0, 0, 1, 1]
        y = [0, 1, 0, 1]
        
        result = self.mi.compute(x, y)
        
        assert isinstance(result, float)
        assert result >= 0


class TestMutualInformationEdgeCases:
    """Test edge cases for Mutual Information."""
    
    def test_single_sample(self):
        """Test MI with single sample."""
        x = np.array([0])
        y = np.array([0])
        
        mi = mutual_information_similarity(x, y)
        
        # Single sample has zero entropy
        assert mi == 0.0
    
    def test_all_same_values(self):
        """Test MI when all values are the same."""
        x = np.array([5, 5, 5, 5, 5])
        y = np.array([3, 3, 3, 3, 3])
        
        mi = mutual_information_similarity(x, y)
        
        # Both have zero entropy, so MI = 0
        assert mi == 0.0
    
    def test_length_mismatch_error(self):
        """Test error on length mismatch."""
        x = np.array([0, 1, 2])
        y = np.array([0, 1])
        
        with pytest.raises(ValueError, match="length mismatch"):
            mutual_information_similarity(x, y)
    
    def test_empty_arrays_are_undefined(self):
        """No samples, no information: NaN with a warning, as in every family."""
        x = np.array([])
        y = np.array([])
        
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(mutual_information_similarity(x, y))
    
    def test_high_cardinality(self, sample_discrete_data):
        """Test MI with high cardinality variables."""
        x = sample_discrete_data['high_cardinality']
        
        # I(X;X) should work
        mi = mutual_information_similarity(x, x, base='2')
        
        # High cardinality uniform: H(X) = log2(100) ≈ 6.64
        expected_entropy = np.log2(100)
        assert abs(mi - expected_entropy) < 1e-10
    
    def test_deterministic_function(self, sample_discrete_data):
        """Test MI for deterministic relationship Y = f(X)."""
        x = sample_discrete_data['x_deterministic']
        y = sample_discrete_data['y_deterministic_mapped']
        
        mi = mutual_information_similarity(x, y, base='2')
        
        # MI = H(Y) for deterministic function
        h_y = compute_entropy_from_samples(y, base='2')
        
        assert abs(mi - h_y) < 1e-10
    
    def test_pairwise_single_variable(self):
        """Test pairwise mode with 1D input."""
        x = np.array([0, 1, 0, 1])
        
        result = mutual_information_similarity(x)
        
        # Should be 1x1 matrix with H(X)
        assert result.shape == (1, 1)
    
    def test_normalized_mi_bounds(self, sample_discrete_data):
        """Test that all NMI variants are bounded [0, 1]."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        for method in ['arithmetic', 'geometric', 'min', 'max']:
            nmi = mutual_information_similarity(x, y, normalize=method)
            assert 0 <= nmi <= 1, f"NMI ({method}) should be in [0, 1], got {nmi}"


class TestValidateDiscreteSamples:
    """Test cases for validate_discrete_samples utility."""
    
    def test_valid_input(self):
        """Test that valid inputs pass validation."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        
        # Should not raise
        validate_discrete_samples(x, y)
    
    def test_2d_array_error(self):
        """Test that 2D arrays raise an error."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([1, 2])
        
        with pytest.raises(ValueError, match="1D"):
            validate_discrete_samples(x, y)
    
    def test_length_mismatch_error(self):
        """Test that length mismatch raises an error."""
        x = np.array([1, 2, 3])
        y = np.array([1, 2])
        
        with pytest.raises(ValueError, match="same length"):
            validate_discrete_samples(x, y)
    
    def test_empty_array_error(self):
        """Test that empty arrays raise an error."""
        x = np.array([])
        y = np.array([1])
        
        with pytest.raises(ValueError, match="empty"):
            validate_discrete_samples(x, y)


class TestEntropyFromSamples:
    """Test cases for compute_entropy_from_samples utility."""
    
    def test_uniform_binary(self):
        """Test entropy of uniform binary samples."""
        x = np.array([0, 0, 1, 1])
        
        result = compute_entropy_from_samples(x, base='2')
        
        assert abs(result - 1.0) < 1e-10  # 1 bit
    
    def test_deterministic(self):
        """Test entropy of deterministic samples."""
        x = np.array([5, 5, 5, 5, 5])
        
        result = compute_entropy_from_samples(x)
        
        assert result == 0.0
    
    def test_high_entropy(self):
        """Test entropy with many unique values."""
        x = np.arange(8)  # 8 unique values
        
        result = compute_entropy_from_samples(x, base='2')
        
        # Uniform over 8 values: H = log2(8) = 3 bits
        assert abs(result - 3.0) < 1e-10


class TestComputeVariationOfInformation:
    """Test cases for compute_variation_of_information utility function."""
    
    def test_identical_variables_zero_vi(self, sample_discrete_data):
        """Test VI(X;X) = 0 for identical variables."""
        x = sample_discrete_data['x_for_identity']
        
        vi = compute_variation_of_information(x, x, base='2')
        
        assert abs(vi) < 1e-10, f"VI(X;X) should be 0, got {vi}"
    
    def test_symmetry(self, sample_discrete_data):
        """Test VI(X;Y) = VI(Y;X)."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        vi_xy = compute_variation_of_information(x, y)
        vi_yx = compute_variation_of_information(y, x)
        
        assert abs(vi_xy - vi_yx) < 1e-10, f"VI should be symmetric: {vi_xy} vs {vi_yx}"
    
    def test_non_negativity(self, sample_discrete_data):
        """Test VI(X;Y) >= 0."""
        x = sample_discrete_data['large_x']
        y = sample_discrete_data['large_y']
        
        vi = compute_variation_of_information(x, y)
        
        assert vi >= 0, f"VI should be non-negative, got {vi}"
    
    def test_independent_variables_maximum_vi(self):
        """Test VI = H(X) + H(Y) for independent variables."""
        # Create truly independent variables
        x = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        
        vi = compute_variation_of_information(x, y, base='2')
        
        h_x = compute_entropy_from_samples(x, base='2')
        h_y = compute_entropy_from_samples(y, base='2')
        
        # VI should equal H(X) + H(Y) for independent variables
        expected = h_x + h_y
        assert abs(vi - expected) < 1e-10, f"VI for independent: expected {expected}, got {vi}"
    
    def test_relationship_with_mi(self, sample_discrete_data):
        """Test VI = H(X,Y) - I(X;Y)."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        vi = compute_variation_of_information(x, y, base='2')
        mi = compute_mutual_information(x, y, base='2')
        
        # Get joint entropy
        contingency, _, _ = compute_contingency_table(x, y)
        h_xy = compute_joint_entropy(contingency, base='2')
        
        expected = h_xy - mi
        assert abs(vi - expected) < 1e-10
    
    def test_normalized_vi_bounds(self, sample_discrete_data):
        """Test that normalized VI is bounded [0, 1]."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        nvi = compute_variation_of_information(x, y, normalize=True)
        
        assert 0 <= nvi <= 1, f"Normalized VI should be in [0, 1], got {nvi}"
    
    def test_normalized_vi_identical_is_zero(self, sample_discrete_data):
        """Test that normalized VI = 0 for identical variables."""
        x = sample_discrete_data['x_for_identity']
        
        nvi = compute_variation_of_information(x, x, normalize=True)
        
        assert abs(nvi) < 1e-10
    
    def test_base_conversion(self, sample_discrete_data):
        """Test VI with different logarithm bases."""
        x = sample_discrete_data['binary_uniform']
        y = sample_discrete_data['binary_uniform']
        
        vi_bits = compute_variation_of_information(x, y, base='2')
        vi_nats = compute_variation_of_information(x, y, base='e')
        
        # Both should be 0 for identical variables
        assert abs(vi_bits) < 1e-10
        assert abs(vi_nats) < 1e-10


class TestVariationOfInformationDistance:
    """Test cases for VariationOfInformationDistance class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.vi = VariationOfInformationDistance()
    
    def test_name_property(self):
        """Test that name property returns correct value."""
        assert self.vi.name == "variation_of_information"
    
    def test_identical_variables_zero_distance(self, sample_discrete_data):
        """Test VI(X;X) = 0."""
        x = sample_discrete_data['x_for_identity']
        
        result = self.vi.compute(x, x)
        
        assert abs(result) < 1e-10
    
    def test_convenience_function_matches_class(self, sample_discrete_data):
        """Test that convenience function matches class behavior."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        class_result = self.vi.compute(x, y)
        func_result = variation_of_information_distance(x, y)
        
        assert abs(class_result - func_result) < 1e-10
    
    def test_get_distance_integration(self, sample_discrete_data):
        """Test integration with get_distance registry."""
        x = sample_discrete_data['binary_uniform']
        y = sample_discrete_data['binary_uniform']
        
        result = get_distance("variation_of_information", x, y)
        expected = self.vi.compute(x, y)
        
        assert abs(result - expected) < 1e-10
    
    def test_pairwise_mode_shape(self, sample_discrete_data):
        """Test pairwise mode returns correct shape."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.vi.compute(data, axis=1)
        
        assert result.shape == (3, 3), f"Expected (3, 3), got {result.shape}"
    
    def test_pairwise_mode_symmetric(self, sample_discrete_data):
        """Test pairwise mode returns symmetric matrix."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.vi.compute(data, axis=1)
        
        np.testing.assert_allclose(result, result.T, atol=1e-10)
    
    def test_pairwise_mode_zero_diagonal(self, sample_discrete_data):
        """Test pairwise mode has zero diagonal (VI(X,X) = 0)."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.vi.compute(data, axis=1)
        
        np.testing.assert_allclose(np.diag(result), 0, atol=1e-10)
    
    def test_pairwise_identical_columns_zero(self, sample_discrete_data):
        """Test pairwise VI between identical columns is zero."""
        data = sample_discrete_data['pairwise_data_3vars']
        
        result = self.vi.compute(data, axis=1)
        
        # Columns 0 and 1 are identical, so VI should be 0
        assert abs(result[0, 1]) < 1e-10
    
    def test_triangle_inequality(self):
        """Test the triangle inequality: VI(X,Z) <= VI(X,Y) + VI(Y,Z)."""
        # Create three related variables
        x = np.array([0, 0, 1, 1, 2, 2, 0, 1])
        y = np.array([0, 1, 1, 0, 2, 2, 0, 1])
        z = np.array([1, 1, 0, 0, 2, 2, 1, 0])
        
        vi_xz = variation_of_information_distance(x, z, base='2')
        vi_xy = variation_of_information_distance(x, y, base='2')
        vi_yz = variation_of_information_distance(y, z, base='2')
        
        assert vi_xz <= vi_xy + vi_yz + 1e-10, \
            f"Triangle inequality violated: {vi_xz} > {vi_xy} + {vi_yz}"
    
    def test_list_input(self):
        """Test that list inputs work."""
        x = [0, 0, 1, 1]
        y = [0, 1, 0, 1]
        
        result = self.vi.compute(x, y)
        
        assert isinstance(result, float)
        assert result >= 0


class TestVariationOfInformationEdgeCases:
    """Test edge cases for Variation of Information."""
    
    def test_single_sample(self):
        """Test VI with single sample."""
        x = np.array([0])
        y = np.array([0])
        
        vi = variation_of_information_distance(x, y)
        
        assert vi == 0.0
    
    def test_all_same_values(self):
        """Test VI when all values are the same."""
        x = np.array([5, 5, 5, 5, 5])
        y = np.array([3, 3, 3, 3, 3])
        
        vi = variation_of_information_distance(x, y)
        
        # Both have zero entropy, joint has zero entropy → VI = 0
        assert vi == 0.0
    
    def test_length_mismatch_error(self):
        """Test error on length mismatch."""
        x = np.array([0, 1, 2])
        y = np.array([0, 1])
        
        with pytest.raises(ValueError, match="length mismatch"):
            variation_of_information_distance(x, y)
    
    def test_pairwise_single_variable(self):
        """Test pairwise mode with 1D input."""
        x = np.array([0, 1, 0, 1])
        
        result = variation_of_information_distance(x)
        
        # Should be 1x1 matrix with 0 (self-distance)
        assert result.shape == (1, 1)
        assert result[0, 0] == 0.0


class TestComputeJointEntropyFromSamples:
    """Test cases for compute_joint_entropy_from_samples."""
    
    def test_independent_samples(self):
        """Test H(X,Y) = H(X) + H(Y) for independent samples."""
        x = np.array([0, 0, 1, 1])
        y = np.array([0, 1, 0, 1])
        
        je = compute_joint_entropy_from_samples(x, y, base='2')
        h_x = compute_entropy_from_samples(x, base='2')  # 1 bit
        h_y = compute_entropy_from_samples(y, base='2')  # 1 bit
        
        assert abs(je - 2.0) < 1e-10
        assert abs(je - (h_x + h_y)) < 1e-10
        
    def test_identical_samples(self):
        """Test H(X,X) = H(X)."""
        x = np.array([0, 0, 1, 1])
        
        je = compute_joint_entropy_from_samples(x, x, base='2')
        h_x = compute_entropy_from_samples(x, base='2')
        
        assert abs(je - h_x) < 1e-10
        
    def test_joint_entropy_bounds(self, sample_discrete_data):
        """Test H(X,Y) >= max(H(X), H(Y))."""
        x = sample_discrete_data['ternary_uniform']
        y = sample_discrete_data['ternary_skewed']
        
        je = compute_joint_entropy_from_samples(x, y, base='2')
        h_x = compute_entropy_from_samples(x, base='2')
        h_y = compute_entropy_from_samples(y, base='2')
        
        assert je >= h_x
        assert je >= h_y


class TestJointEntropyDistance:
    """Test cases for JointEntropyDistance class."""
    
    def setup_method(self):
        self.je = JointEntropyDistance()
        
    def test_name(self):
        assert self.je.name == "joint_entropy"
        
    def test_basic_computation(self):
        x = np.array([0, 0, 1, 1])
        y = np.array([0, 1, 0, 1])
        result = self.je.compute(x, y, base='2')
        assert abs(result - 2.0) < 1e-10
        
    def test_pairwise_computation(self, sample_discrete_data):
        """Test pairwise matrix computation."""
        data = sample_discrete_data['pairwise_data_3vars']
        result = self.je.compute(data, axis=1, base='2')
        
        assert result.shape == (3, 3)
        np.testing.assert_allclose(result, result.T)
        
        # Diagonal should be H(X_i)
        for i in range(3):
            h_i = compute_entropy_from_samples(data[:, i], base='2')
            assert abs(result[i, i] - h_i) < 1e-10

    def test_convenience_function(self):
        x = np.array([0, 1])
        y = np.array([0, 1])
        res1 = self.je.compute(x, y)
        res2 = joint_entropy_distance(x, y)
        assert res1 == res2


# =============================================================================
# Normalized Compression Distance (NCD) Tests
# =============================================================================

from distmeasures.information import (
    NormalizedCompressionDistance, normalized_compression_distance
)
from distmeasures.utils.information_utils import compute_ncd


class TestNormalizedCompressionDistance:
    """Tests for NormalizedCompressionDistance (Kolmogorov complexity approximation)."""
    
    def setup_method(self):
        self.ncd = NormalizedCompressionDistance()
    
    # --- Identity and basic cases ---
    
    def test_identical_strings_low_ncd(self):
        """Identical strings should have very low NCD."""
        s = "a" * 1000
        result = self.ncd.compute(s, s)
        assert result < 0.3, f"NCD of identical strings should be low, got {result}"
    
    def test_different_strings_higher_ncd(self):
        """Very different strings should have higher NCD."""
        s1 = "a" * 1000
        s2 = "b" * 1000
        result = self.ncd.compute(s1, s2)
        assert result > 0.0, f"NCD of different strings should be > 0, got {result}"
    
    def test_similar_lower_than_dissimilar(self):
        """Similar strings should have lower NCD than dissimilar ones."""
        base = "the quick brown fox jumps over the lazy dog " * 20
        similar = base.replace("fox", "cat")
        dissimilar = "x" * len(base)
        
        ncd_similar = self.ncd.compute(base, similar)
        ncd_dissimilar = self.ncd.compute(base, dissimilar)
        
        assert ncd_similar < ncd_dissimilar, (
            f"Similar NCD ({ncd_similar}) should be < dissimilar NCD ({ncd_dissimilar})"
        )
    
    # --- Input types ---
    
    def test_bytes_input(self):
        """Test with bytes input."""
        b1 = b"hello world " * 100
        b2 = b"hello world " * 100
        result = self.ncd.compute(b1, b2)
        assert result < 0.3  # gzip header overhead on repetitive data
    
    def test_mixed_str_bytes(self):
        """Test with mixed str and bytes input."""
        s = "hello " * 100
        b = b"hello " * 100
        result = self.ncd.compute(s, b)
        assert result < 0.3
    
    # --- Custom compressors ---
    
    def test_bz2_compressor(self):
        """Test with bz2 compressor."""
        import bz2
        s1 = "aaaa" * 200
        s2 = "bbbb" * 200
        result = self.ncd.compute(s1, s2, compressor=bz2.compress)
        assert isinstance(result, float)
        assert result >= 0
    
    def test_lzma_compressor(self):
        """Test with lzma compressor."""
        import lzma
        s1 = "test string " * 100
        s2 = "test string " * 100
        result = self.ncd.compute(s1, s2, compressor=lzma.compress)
        assert result < 0.2
    
    # --- Pairwise mode ---
    
    def test_pairwise_shape(self):
        """Pairwise mode returns correct shape matrix."""
        data = ["cat " * 50, "car " * 50, "bar " * 50]
        result = self.ncd.compute(data)
        assert result.shape == (3, 3)
    
    def test_pairwise_symmetric(self):
        """Pairwise matrix should be symmetric."""
        data = ["alpha " * 50, "beta " * 50, "gamma " * 50]
        result = self.ncd.compute(data)
        np.testing.assert_allclose(result, result.T, atol=1e-10)
    
    def test_pairwise_zero_diagonal(self):
        """Pairwise diagonal should be near zero."""
        data = ["hello " * 100, "world " * 100]
        result = self.ncd.compute(data)
        for i in range(len(data)):
            assert result[i, i] < 0.3  # gzip header overhead causes small self-NCD
    
    def test_pairwise_single_item(self):
        """Single item pairwise returns 1x1 zero matrix."""
        result = self.ncd.compute(["hello"])
        assert result.shape == (1, 1)
        assert result[0, 0] == 0.0
    
    # --- Symmetry ---
    
    def test_symmetry(self):
        """NCD(x, y) == NCD(y, x)."""
        s1 = "the quick brown fox " * 50
        s2 = "jumps over the lazy dog " * 50
        assert self.ncd.compute(s1, s2) == self.ncd.compute(s2, s1)
    
    # --- Non-negativity ---
    
    def test_non_negative(self):
        """NCD should be non-negative."""
        s1 = "abc" * 100
        s2 = "xyz" * 100
        assert self.ncd.compute(s1, s2) >= 0.0
    
    # --- Range ---
    
    def test_range_bounded(self):
        """NCD should typically be in [0, 1+ε]."""
        s1 = "a" * 500
        s2 = "b" * 500
        result = self.ncd.compute(s1, s2)
        assert result <= 1.5, f"NCD should be bounded, got {result}"
    
    # --- Edge cases ---
    
    def test_empty_strings(self):
        """Empty string NCD should be handled."""
        result = self.ncd.compute("", "")
        assert isinstance(result, float)
    
    # --- Validation ---
    
    def test_none_input_raises(self):
        """None input should raise TypeError."""
        with pytest.raises(TypeError, match="cannot be None"):
            self.ncd.compute(None, "hello")
    
    def test_pairwise_non_list_raises(self):
        """Non-list input for pairwise should raise TypeError."""
        with pytest.raises(TypeError, match="must be a list"):
            self.ncd.compute("hello")


class TestNCDIntegration:
    """Integration tests for NCD via the registry."""
    
    def test_registry_access(self):
        """Test access via get_distance."""
        s1 = "hello " * 100
        s2 = "hello " * 100
        result = get_distance("ncd", s1, s2)
        assert result < 0.2
    
    def test_convenience_function(self):
        """Test the normalized_compression_distance convenience function."""
        s1 = "abc " * 200
        s2 = "abc " * 200
        result = normalized_compression_distance(s1, s2)
        assert result < 0.2
    
    def test_convenience_function_pairwise(self):
        """Test pairwise via convenience function."""
        data = ["aaa " * 100, "bbb " * 100]
        result = normalized_compression_distance(data)
        assert result.shape == (2, 2)
    
    def test_compute_ncd_util_directly(self):
        """Test the compute_ncd utility function directly."""
        result = compute_ncd("hello " * 100, "hello " * 100)
        assert isinstance(result, float)
        assert result < 0.2



class TestInformationIdentitiesHold:
    """The three entropy metrics are tied together by identities; check them.

    Each is derived from the same joint distribution, so they cannot drift
    apart independently. These run over random pairs rather than examples,
    because an identity that holds for one input proves nothing.
    """

    @staticmethod
    def _pairs(n=100):
        rng = np.random.default_rng(20250811)
        for _ in range(n):
            size = int(rng.integers(4, 30))
            yield rng.integers(0, 4, size), rng.integers(0, 3, size)

    def test_variation_of_information_is_joint_entropy_less_mutual_information(self):
        from distmeasures import get_distance
        for x, y in self._pairs():
            assert get_distance("variation_of_information", x, y) == pytest.approx(
                get_distance("joint_entropy", x, y) - get_distance("mutual_information", x, y),
                abs=1e-10,
            )

    def test_mutual_information_is_non_negative(self):
        from distmeasures import get_distance
        for x, y in self._pairs():
            assert get_distance("mutual_information", x, y) >= -1e-12

    def test_joint_entropy_is_at_least_either_marginal(self):
        from distmeasures import get_distance
        from distmeasures.utils.information_utils import compute_entropy_from_samples

        for x, y in self._pairs():
            joint = get_distance("joint_entropy", x, y)
            assert joint >= max(compute_entropy_from_samples(x),
                                compute_entropy_from_samples(y)) - 1e-10

    def test_self_information_is_entropy(self):
        from distmeasures import get_distance
        from distmeasures.utils.information_utils import compute_entropy_from_samples

        for x, _ in self._pairs(30):
            assert get_distance("mutual_information", x, x) == pytest.approx(
                compute_entropy_from_samples(x), abs=1e-10
            )

    def test_variation_of_information_is_a_metric(self):
        """Zero on the diagonal, symmetric, and obeys the triangle inequality."""
        from distmeasures import get_distance
        rng = np.random.default_rng(31337)
        for _ in range(100):
            a, b, c = (rng.integers(0, 3, 20) for _ in range(3))
            assert get_distance("variation_of_information", a, a) == pytest.approx(0.0, abs=1e-12)
            assert get_distance("variation_of_information", a, b) == pytest.approx(
                get_distance("variation_of_information", b, a), abs=1e-12)
            assert (get_distance("variation_of_information", a, c)
                    <= get_distance("variation_of_information", a, b)
                    + get_distance("variation_of_information", b, c) + 1e-10)

    @pytest.mark.parametrize("base,factor", [("2", np.log(2)), ("10", np.log(10))])
    def test_the_base_rescales_exactly(self, base, factor):
        from distmeasures import get_distance
        rng = np.random.default_rng(11)
        x, y = rng.integers(0, 4, 50), rng.integers(0, 4, 50)
        for name in ("joint_entropy", "mutual_information", "variation_of_information"):
            in_nats = get_distance(name, x, y, base="e")
            in_base = get_distance(name, x, y, base=base)
            assert in_nats == pytest.approx(in_base * factor, abs=1e-12)


class TestNormalisationIsOfferedOnlyWhereItIsBounded:
    """Mutual information takes four schemes; variation of information takes none.

    The asymmetry is deliberate and worth pinning. VI has a single normaliser
    that stays inside [0, 1] - dividing by H(X) + H(Y). The schemes mutual
    information offers overshoot when applied to VI: measured over 2000 random
    pairs they reach 2.0, 2.4 and 5.5 for the arithmetic, geometric and min
    variants. So they are not offered, and a caller reaching for them by name
    is told rather than quietly given the bool True.
    """

    X = np.array([0, 1, 2, 3] * 10)
    Y = np.array([0, 0, 0, 1] * 10)

    @pytest.mark.parametrize("scheme", ["arithmetic", "geometric", "min", "max"])
    def test_mutual_information_honours_each_scheme(self, scheme):
        from distmeasures import get_distance
        assert 0.0 <= get_distance("mutual_information", self.X, self.Y,
                                   normalize=scheme) <= 1.0

    def test_the_four_schemes_give_four_different_answers(self):
        """They coincide only when the marginals have equal entropy."""
        from distmeasures import get_distance
        values = {get_distance("mutual_information", self.X, self.Y, normalize=s)
                  for s in ("arithmetic", "geometric", "min", "max")}
        assert len(values) == 4

    def test_variation_of_information_normalises_by_the_entropy_sum(self):
        from distmeasures import get_distance
        from distmeasures.utils.information_utils import compute_entropy_from_samples as H

        plain = get_distance("variation_of_information", self.X, self.Y)
        normalised = get_distance("variation_of_information", self.X, self.Y, normalize=True)
        assert normalised == pytest.approx(plain / (H(self.X) + H(self.Y)), abs=1e-12)
        assert 0.0 <= normalised <= 1.0

    @pytest.mark.parametrize("wrong", ["arithmetic", "geometric", "min", "max", 1, 0.0, None])
    def test_a_non_bool_is_refused_rather_than_read_as_truthy(self, wrong):
        """Any non-empty string is truthy; without this it silently meant True."""
        from distmeasures import get_distance
        with pytest.raises(TypeError, match="normalize must be True or False"):
            get_distance("variation_of_information", self.X, self.Y, normalize=wrong)

    def test_the_message_points_at_the_metric_that_does_take_schemes(self):
        from distmeasures import get_distance
        with pytest.raises(TypeError, match="mutual_information"):
            get_distance("variation_of_information", self.X, self.Y, normalize="arithmetic")
