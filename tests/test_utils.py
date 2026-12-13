# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

import pytest
import numpy as np
from distmeasures.utils import (
                    # Numeric utils
                    normalize_input, get_computation_mode, validate_vectors, 
                    prepare_axis_computation, validate_non_negative, safe_log,
                    validate_point_to_array_dimensions, validate_array_shapes,
                    prepare_pairwise_computation, safe_divide,
                    # Binary utils
                    validate_binary_data, check_empty_inputs, to_binary,
                    compute_binary_intersections, compute_binary_unions, compute_binary_differences,
                    compute_binary_matches, compute_binary_cardinalities, binary_contingency_matrix,
                    validate_binary_shapes_for_similarity, to_bool_array,
                    # Memory utils
                    get_available_memory, estimate_memory_usage, estimate_broadcasting_memory,
                    estimate_chunked_memory, should_use_broadcasting, get_optimal_memory_strategy,
                    calculate_optimal_chunk_size_advanced, calculate_optimal_chunk_size,
                    chunked_pairwise_computation, symmetric_chunked_pairwise_computation,
                    adaptive_pairwise_computation, create_pairwise_distance_func,
                    memory_efficient_pairwise, memory_efficient_pairwise_similarity,
                    # Angular utils
                    dot_product, center_vectors, center_pairwise_vectors,
                    safe_cosine_similarity, compute_pairwise_cosine_broadcasting,
                    compute_point_to_array_cosine, normalize_vectors_safe
                    ) 

class TestNormalizeInputUtility:
    """Test cases for the normalize_input utility function."""

    def test_normalize_scalar_int(self):
        """Test normalize_input with integer scalar."""
        result = normalize_input(42)
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, np.array([42]))

    def test_normalize_scalar_float(self):
        """Test normalize_input with float scalar."""
        result = normalize_input(3.14)
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, np.array([3.14]))

    def test_normalize_list_input(self):
        """Test normalize_input with list input."""
        result = normalize_input([1, 2, 3])
        np.testing.assert_array_equal(result, np.array([1, 2, 3]))

    def test_normalize_numpy_array(self):
        """Test normalize_input with existing numpy array."""
        arr = np.array([1, 2, 3])
        result = normalize_input(arr)
        assert result is arr  # Should return same object

    def test_normalize_invalid_type(self):
        """Test normalize_input raises error on unsupported types."""
        with pytest.raises(TypeError, match="Unsupported input type"):
            normalize_input("string input")


class TestValidateVectorsUtility:
    """Test cases for the validate_vectors utility function."""

    def test_valid_point_to_point_axis0(self):
        """Test validate_vectors for 1D vectors with matching length on axis=0."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        x_out, y_out = validate_vectors(x, y, axis=0)
        np.testing.assert_array_equal(x_out, x)
        np.testing.assert_array_equal(y_out, y)

    def test_valid_array_to_array_axis0(self):
        """Test 2D arrays with matching feature dimensions on axis=0."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        validate_vectors(x, y, axis=0)  # should not raise

    def test_valid_mixed_dimensions_axis0(self):
        """Test 1D vs 2D compatibility for axis=0."""
        x = np.array([1, 2])
        y = np.array([[3, 4], [5, 6]])
        validate_vectors(x, y, axis=0)
        validate_vectors(y, x, axis=0)

    def test_invalid_shape_mismatch_axis0(self):
        """Test that incompatible shapes raise ValueError on axis=0."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5])
        with pytest.raises(ValueError, match="mismatch"):
            validate_vectors(x, y, axis=0)

    def test_valid_column_to_column_axis1(self):
        """Test 2D arrays with equal row count on axis=1."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        validate_vectors(x, y, axis=1)  # should not raise

    def test_valid_vector_to_vector_axis1(self):
        """Test validate_vectors for 1D vectors on axis=1 (treated as single sample)."""
        x = np.array([1, 2])
        y = np.array([3, 4])
        validate_vectors(x, y, axis=1)

    def test_invalid_axis1_incompatible_shapes(self):
        """Test mismatched shapes that raise ValueError on axis=1."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([5, 6])
        with pytest.raises(ValueError, match="Incompatible dimensions"):
            validate_vectors(x, y, axis=1)


class TestComputationModeUtility:
    """Test cases for the get_computation_mode utility function."""

    def test_pairwise_mode_when_y_none(self):
        """Test that pairwise mode is returned when y is None."""
        x = np.array([[1, 2], [3, 4]])
        assert get_computation_mode(x, y=None, axis=0) == "pairwise"

    def test_point_to_point_mode_axis0(self):
        """Test mode for 1D vs 1D inputs on axis=0."""
        x = np.array([1, 2])
        y = np.array([3, 4])
        assert get_computation_mode(x, y, axis=0) == "point_to_point"

    def test_point_to_array_mode_axis0(self):
        """Test mode for 1D to 2D input on axis=0."""
        x = np.array([1, 2])
        y = np.array([[3, 4], [5, 6]])
        assert get_computation_mode(x, y, axis=0) == "point_to_array"

    def test_array_to_point_mode_axis0(self):
        """Test mode for 2D to 1D input on axis=0."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([5, 6])
        assert get_computation_mode(x, y, axis=0) == "array_to_point"

    def test_array_to_array_mode_axis0(self):
        """Test mode for 2D vs 2D inputs on axis=0."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        assert get_computation_mode(x, y, axis=0) == "array_to_array"

    def test_vector_to_vector_axis1(self):
        """Test 1D vs 1D mode on axis=1."""
        x = np.array([1, 2])
        y = np.array([3, 4])
        assert get_computation_mode(x, y, axis=1) == "vector_to_vector"

    def test_column_to_column_axis1(self):
        """Test mode for 2D vs 2D input on axis=1."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        assert get_computation_mode(x, y, axis=1) == "column_to_column"

    def test_invalid_dimensions_axis1(self):
        """Test that invalid axis=1 shapes raise ValueError."""
        x = np.array([1, 2])
        y = np.array([[3, 4], [5, 6]])
        with pytest.raises(ValueError, match="Unsupported input dimensions"):
            get_computation_mode(x, y, axis=1)


class TestPrepareAxisComputationUtility:
    """Test cases for the prepare_axis_computation utility function."""

    def test_axis0_no_transpose(self):
        """Test that inputs are returned unchanged for axis=0."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        x_out, y_out = prepare_axis_computation(x.copy(), y.copy(), axis=0)
        np.testing.assert_array_equal(x_out, x)
        np.testing.assert_array_equal(y_out, y)

    def test_axis1_transpose_applied(self):
        """Test that 2D arrays are transposed for axis=1."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        x_out, y_out = prepare_axis_computation(x, y, axis=1)
        np.testing.assert_array_equal(x_out, x.T)
        np.testing.assert_array_equal(y_out, y.T)

    def test_axis1_1d_input_unchanged(self):
        """Test that 1D inputs are returned as-is even on axis=1."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        x_out, y_out = prepare_axis_computation(x, y, axis=1)
        np.testing.assert_array_equal(x_out, x)
        np.testing.assert_array_equal(y_out, y)


class TestSafeLogUtility:
    """Test cases for the safe_log utility function."""
    
    def test_safe_log_positive_scalars(self):
        """Test safe_log with positive scalar values."""
        assert abs(safe_log(1.0) - 0.0) < 1e-9  # log(1) = 0, adjust for epsilon effects
        assert abs(safe_log(np.e) - 1.0) < 1e-9  # log(e) = 1
        assert abs(safe_log(np.e**2) - 2.0) < 1e-9  # log(e^2) = 2
    
    def test_safe_log_positive_arrays(self):
        """Test safe_log with positive array values."""
        x = np.array([1.0, np.e, np.e**2])
        expected = np.array([0.0, 1.0, 2.0])
        result = safe_log(x)
        np.testing.assert_array_almost_equal(result, expected, decimal=10)
    
    def test_safe_log_zero_values(self):
        """Test safe_log with zero values (should work with epsilon)."""
        result = safe_log(0.0, epsilon=1e-10)
        expected = np.log(1e-10)
        assert abs(result - expected) < 1e-10
    
    def test_safe_log_small_positive_values(self):
        """Test safe_log with very small positive values."""
        x = np.array([1e-15, 1e-10, 1e-5])
        result = safe_log(x, epsilon=1e-16)
        # Should handle small values correctly
        assert all(np.isfinite(result))
        assert all(result < 0)  # log of small values should be negative
    
    def test_safe_log_custom_epsilon(self):
        """Test safe_log with custom epsilon values."""
        x = 1.0
        result1 = safe_log(x, epsilon=1e-10)
        result2 = safe_log(x, epsilon=1e-5)
        
        # Different epsilons should give slightly different results
        assert abs(result1 - result2) > 1e-10
    
    def test_safe_log_negative_values_error(self):
        """Test that safe_log raises error for values that become non-positive after epsilon."""
        with pytest.raises(ValueError, match="too negative"):
            safe_log(-1.0, epsilon=0.5)  # -1 + 0.5 = -0.5 <= 0
    
    def test_safe_log_negative_epsilon_error(self):
        """Test that safe_log raises error for negative epsilon."""
        with pytest.raises(ValueError, match="Epsilon must be positive"):
            safe_log(1.0, epsilon=-1e-10)
    
    def test_safe_log_zero_epsilon_error(self):
        """Test that safe_log raises error for zero epsilon."""
        with pytest.raises(ValueError, match="Epsilon must be positive"):
            safe_log(1.0, epsilon=0.0)
    
    def test_safe_log_list_input(self):
        """Test safe_log with list input."""
        x = [1.0, np.e, np.e**2]
        expected = np.array([0.0, 1.0, 2.0])
        result = safe_log(x)
        np.testing.assert_array_almost_equal(result, expected, decimal=10)


class TestValidatePointToArrayDimensionsUtility:
    """Test cases for the validate_point_to_array_dimensions utility function."""

    def test_valid_dimensions(self):
        """Test validation with valid point and array dimensions."""
        point = np.array([1, 2, 3])
        array = np.array([[4, 5, 6], [7, 8, 9]])
        # Should not raise any exception
        validate_point_to_array_dimensions(point, array)

    def test_point_not_1d_error(self):
        """Test that non-1D point raises ValueError."""
        point = np.array([[1, 2]])
        array = np.array([[3, 4], [5, 6]])
        with pytest.raises(ValueError, match="Point must be 1-dimensional"):
            validate_point_to_array_dimensions(point, array)

    def test_array_not_2d_error(self):
        """Test that non-2D array raises ValueError."""
        point = np.array([1, 2])
        array = np.array([3, 4])
        with pytest.raises(ValueError, match="Array must be 2-dimensional"):
            validate_point_to_array_dimensions(point, array)

    def test_dimension_mismatch_error(self):
        """Test that dimension mismatch raises ValueError."""
        point = np.array([1, 2, 3])
        array = np.array([[4, 5], [6, 7]])
        with pytest.raises(ValueError, match="Dimension mismatch: 3 vs 2"):
            validate_point_to_array_dimensions(point, array)

    def test_scalar_point_error(self):
        """Test that scalar point raises ValueError."""
        point = np.array(42)  # 0-dimensional
        array = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError, match="Point must be 1-dimensional"):
            validate_point_to_array_dimensions(point, array)


class TestValidateArrayShapesUtility:
    """Test cases for the validate_array_shapes utility function."""

    def test_matching_shapes(self):
        """Test validation with matching array shapes."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        # Should not raise any exception
        validate_array_shapes(x, y)

    def test_matching_1d_shapes(self):
        """Test validation with matching 1D array shapes."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        # Should not raise any exception
        validate_array_shapes(x, y)

    def test_shape_mismatch_error(self):
        """Test that shape mismatch raises ValueError."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6, 7], [8, 9, 10]])
        with pytest.raises(ValueError, match="Shape mismatch: \\(2, 2\\) vs \\(2, 3\\)"):
            validate_array_shapes(x, y)

    def test_dimension_mismatch_error(self):
        """Test that dimension mismatch raises ValueError."""
        x = np.array([1, 2, 3])
        y = np.array([[4, 5, 6]])
        with pytest.raises(ValueError, match="Shape mismatch: \\(3,\\) vs \\(1, 3\\)"):
            validate_array_shapes(x, y)

    def test_different_length_1d_arrays(self):
        """Test that different length 1D arrays raise ValueError."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5])
        with pytest.raises(ValueError, match="Shape mismatch: \\(3,\\) vs \\(2,\\)"):
            validate_array_shapes(x, y)


class TestPreparePairwiseComputationUtility:
    """Test cases for the prepare_pairwise_computation utility function."""

    def test_axis0_2d_array(self):
        """Test pairwise computation preparation for 2D array on axis=0."""
        x = np.array([[1, 2], [3, 4], [5, 6]])
        result, is_trivial = prepare_pairwise_computation(x, axis=0)
        np.testing.assert_array_equal(result, x)
        assert is_trivial is False

    def test_axis1_2d_array(self):
        """Test pairwise computation preparation for 2D array on axis=1."""
        x = np.array([[1, 2, 3], [4, 5, 6]])
        result, is_trivial = prepare_pairwise_computation(x, axis=1)
        expected = x.T  # Should be transposed
        np.testing.assert_array_equal(result, expected)
        assert is_trivial is False

    def test_axis0_1d_array_trivial(self):
        """Test that 1D array returns trivial case for axis=0."""
        x = np.array([1, 2, 3])
        result, is_trivial = prepare_pairwise_computation(x, axis=0)
        np.testing.assert_array_equal(result, x)
        assert is_trivial is True

    def test_axis1_1d_array_trivial(self):
        """Test that 1D array returns trivial case for axis=1."""
        x = np.array([1, 2, 3])
        result, is_trivial = prepare_pairwise_computation(x, axis=1)
        np.testing.assert_array_equal(result, x)
        assert is_trivial is True

    def test_single_element_array(self):
        """Test pairwise computation with single element array."""
        x = np.array([42])
        result, is_trivial = prepare_pairwise_computation(x, axis=0)
        np.testing.assert_array_equal(result, x)
        assert is_trivial is True


class TestSafeDivideUtility:
    """Test cases for the safe_divide utility function."""

    def test_scalar_division_normal(self):
        """Test safe division with non-zero scalar denominator."""
        result = safe_divide(10, 2)
        assert result == 5.0

    def test_scalar_division_by_zero(self):
        """Test safe division with zero scalar denominator."""
        result = safe_divide(10, 0)
        assert result == 0.0

    def test_scalar_division_by_zero_custom_value(self):
        """Test safe division with zero denominator and custom zero_value."""
        result = safe_divide(10, 0, zero_value=-1.0)
        assert result == -1.0

    def test_array_division_normal(self):
        """Test safe division with non-zero array denominators."""
        numerator = np.array([10, 20, 30])
        denominator = np.array([2, 4, 5])
        result = safe_divide(numerator, denominator)
        expected = np.array([5.0, 5.0, 6.0])
        np.testing.assert_array_equal(result, expected)

    def test_array_division_with_zeros(self):
        """Test safe division with some zero denominators."""
        numerator = np.array([10, 20, 30])
        denominator = np.array([2, 0, 5])
        result = safe_divide(numerator, denominator)
        expected = np.array([5.0, 0.0, 6.0])
        np.testing.assert_array_equal(result, expected)

    def test_array_division_all_zeros(self):
        """Test safe division with all zero denominators."""
        numerator = np.array([10, 20, 30])
        denominator = np.array([0, 0, 0])
        result = safe_divide(numerator, denominator)
        expected = np.array([0.0, 0.0, 0.0])
        np.testing.assert_array_equal(result, expected)

    def test_array_division_custom_zero_value(self):
        """Test safe division with custom zero_value for arrays."""
        numerator = np.array([10, 20])
        denominator = np.array([0, 4])
        result = safe_divide(numerator, denominator, zero_value=999.0)
        expected = np.array([999.0, 5.0])
        np.testing.assert_array_equal(result, expected)

    def test_broadcast_division(self):
        """Test safe division with broadcasting."""
        numerator = np.array([10, 20, 30])
        denominator = 2
        result = safe_divide(numerator, denominator)
        expected = np.array([5.0, 10.0, 15.0])
        np.testing.assert_array_equal(result, expected)

    def test_float_precision(self):
        """Test safe division maintains float precision."""
        result = safe_divide(1, 3)
        assert abs(result - 1/3) < 1e-15


class TestValidateNonNegativeUtility:
    """Test cases for the validate_non_negative utility function."""

    def test_valid_non_negative_array(self):
        """Test validation with all non-negative values."""
        arr = np.array([0, 1, 2, 3.5, 100])
        # Should not raise any exception
        validate_non_negative(arr, "Euclidean")

    def test_valid_all_zeros(self):
        """Test validation with all zero values."""
        arr = np.array([0, 0, 0])
        # Should not raise any exception
        validate_non_negative(arr, "Manhattan")

    def test_valid_single_positive(self):
        """Test validation with single positive value."""
        arr = np.array([42.5])
        # Should not raise any exception
        validate_non_negative(arr, "Cosine")

    def test_invalid_negative_values(self):
        """Test that negative values raise ValueError."""
        arr = np.array([1, 2, -1, 4])
        with pytest.raises(ValueError, match="Euclidean distance requires non-negative values"):
            validate_non_negative(arr, "Euclidean")

    def test_invalid_all_negative(self):
        """Test that all negative values raise ValueError."""
        arr = np.array([-1, -2, -3])
        with pytest.raises(ValueError, match="Manhattan distance requires non-negative values"):
            validate_non_negative(arr, "Manhattan")

    def test_invalid_single_negative(self):
        """Test that single negative value raises ValueError."""
        arr = np.array([-0.1])
        with pytest.raises(ValueError, match="Cosine distance requires non-negative values"):
            validate_non_negative(arr, "Cosine")

    def test_custom_distance_name_in_error(self):
        """Test that custom distance name appears in error message."""
        arr = np.array([-1])
        with pytest.raises(ValueError, match="CustomDistance distance requires non-negative values"):
            validate_non_negative(arr, "CustomDistance")

    def test_2d_array_validation(self):
        """Test validation works with 2D arrays."""
        arr = np.array([[1, 2], [3, 4]])
        # Should not raise any exception
        validate_non_negative(arr, "Test")

    def test_2d_array_with_negative(self):
        """Test 2D array with negative values raises ValueError."""
        arr = np.array([[1, 2], [-1, 4]])
        with pytest.raises(ValueError, match="Test distance requires non-negative values"):
            validate_non_negative(arr, "Test")


class TestValidateBinaryDataUtility:
    """Test cases for the validate_binary_data utility function."""

    def test_valid_binary_array(self):
        """Test validation with valid binary array."""
        arr = np.array([0, 1, 0, 1, 1])
        # Should not raise any exception
        validate_binary_data(arr)

    def test_valid_all_zeros(self):
        """Test validation with all zero values."""
        arr = np.array([0, 0, 0])
        # Should not raise any exception
        validate_binary_data(arr)

    def test_valid_all_ones(self):
        """Test validation with all one values."""
        arr = np.array([1, 1, 1])
        # Should not raise any exception
        validate_binary_data(arr)

    def test_valid_2d_binary_array(self):
        """Test validation with 2D binary array."""
        arr = np.array([[0, 1], [1, 0], [1, 1]])
        # Should not raise any exception
        validate_binary_data(arr)

    def test_valid_single_element_zero(self):
        """Test validation with single zero element."""
        arr = np.array([0])
        # Should not raise any exception
        validate_binary_data(arr)

    def test_valid_single_element_one(self):
        """Test validation with single one element."""
        arr = np.array([1])
        # Should not raise any exception
        validate_binary_data(arr)

    def test_invalid_non_binary_values(self):
        """Test that non-binary values raise ValueError."""
        arr = np.array([0, 1, 2, 1])
        with pytest.raises(ValueError, match="Binary data must contain only 0 and 1 values"):
            validate_binary_data(arr)

    def test_invalid_negative_values(self):
        """Test that negative values raise ValueError."""
        arr = np.array([0, 1, -1, 1])
        with pytest.raises(ValueError, match="Binary data must contain only 0 and 1 values"):
            validate_binary_data(arr)

    def test_invalid_float_values(self):
        """Test that non-binary float values raise ValueError."""
        arr = np.array([0.0, 1.0, 0.5, 1.0])
        with pytest.raises(ValueError, match="Binary data must contain only 0 and 1 values"):
            validate_binary_data(arr)

    def test_invalid_non_numeric_type(self):
        """Test that non-numeric array raises TypeError."""
        arr = np.array(['0', '1', '0'])
        with pytest.raises(TypeError, match="Binary data must be numeric"):
            validate_binary_data(arr)

    def test_valid_integer_dtypes(self):
        """Test validation with various integer dtypes."""
        for dtype in [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]:
            arr = np.array([0, 1, 0, 1], dtype=dtype)
            # Should not raise any exception
            validate_binary_data(arr)

    def test_valid_float_binary_values(self):
        """Test validation with float binary values (0.0, 1.0)."""
        arr = np.array([0.0, 1.0, 0.0, 1.0])
        # Should not raise any exception
        validate_binary_data(arr)


class TestCheckEmptyInputsUtility:
    """Test cases for the check_empty_inputs utility function."""

    def test_non_empty_single_input(self):
        """Test with non-empty single input."""
        x = np.array([1, 0, 1])
        result = check_empty_inputs(x)
        assert result is False

    def test_non_empty_both_inputs(self):
        """Test with non-empty both inputs."""
        x = np.array([1, 0, 1])
        y = np.array([0, 1, 0])
        result = check_empty_inputs(x, y)
        assert result is False

    def test_empty_x_input(self):
        """Test with empty x input returns True and warns."""
        x = np.array([])
        with pytest.warns(UserWarning, match="Input array x is empty"):
            result = check_empty_inputs(x)
        assert result is True

    def test_empty_y_input(self):
        """Test with empty y input returns True and warns."""
        x = np.array([1, 0])
        y = np.array([])
        with pytest.warns(UserWarning, match="Input array y is empty"):
            result = check_empty_inputs(x, y)
        assert result is True

    def test_both_empty_inputs(self):
        """Test with both empty inputs (x checked first)."""
        x = np.array([])
        y = np.array([])
        with pytest.warns(UserWarning, match="Input array x is empty"):
            result = check_empty_inputs(x, y)
        assert result is True

    def test_2d_empty_array(self):
        """Test with 2D empty array."""
        x = np.array([]).reshape(0, 3)
        with pytest.warns(UserWarning, match="Input array x is empty"):
            result = check_empty_inputs(x)
        assert result is True

    def test_single_element_array(self):
        """Test with single element array (not empty)."""
        x = np.array([1])
        result = check_empty_inputs(x)
        assert result is False


class TestToBinaryUtility:
    """Test cases for the to_binary utility function."""

    def test_default_threshold(self):
        """Test to_binary with default threshold (0.5)."""
        x = np.array([0.2, 0.5, 0.7, 1.0])
        result = to_binary(x)
        expected = np.array([0, 1, 1, 1], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_custom_threshold(self):
        """Test to_binary with custom threshold."""
        x = np.array([0.1, 0.3, 0.5, 0.8])
        result = to_binary(x, threshold=0.4)
        expected = np.array([0, 0, 1, 1], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_already_binary_data(self):
        """Test to_binary with already binary data."""
        x = np.array([0, 1, 0, 1])
        result = to_binary(x)
        expected = np.array([0, 1, 0, 1], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_2d_array_conversion(self):
        """Test to_binary with 2D array."""
        x = np.array([[0.2, 0.8], [0.6, 0.3]])
        result = to_binary(x)
        expected = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_zero_threshold(self):
        """Test to_binary with zero threshold."""
        x = np.array([0.0, 0.001, -0.1, 0.5])
        result = to_binary(x, threshold=0.0)
        expected = np.array([1, 1, 0, 1], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_high_threshold(self):
        """Test to_binary with high threshold."""
        x = np.array([0.5, 0.8, 0.9, 1.0])
        result = to_binary(x, threshold=0.95)
        expected = np.array([0, 0, 0, 1], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)

    def test_negative_values(self):
        """Test to_binary with negative values."""
        x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        result = to_binary(x)
        expected = np.array([0, 0, 0, 1, 1], dtype=np.uint8)
        np.testing.assert_array_equal(result, expected)


class TestComputeBinaryIntersectionsUtility:
    """Test cases for the compute_binary_intersections utility function."""

    def test_1d_binary_vectors(self):
        """Test intersection computation with 1D binary vectors."""
        x = np.array([1, 0, 1, 1, 0])
        y = np.array([1, 1, 0, 1, 0])
        result = compute_binary_intersections(x, y)
        assert result == 2  # positions 0 and 3

    def test_no_intersection(self):
        """Test intersection computation with no common 1s."""
        x = np.array([1, 0, 1, 0])
        y = np.array([0, 1, 0, 1])
        result = compute_binary_intersections(x, y)
        assert result == 0

    def test_complete_intersection(self):
        """Test intersection computation with identical vectors."""
        x = np.array([1, 1, 0, 0])
        y = np.array([1, 1, 0, 0])
        result = compute_binary_intersections(x, y)
        assert result == 2

    def test_2d_binary_arrays(self):
        """Test intersection computation with 2D binary arrays."""
        x = np.array([[1, 0, 1], [0, 1, 1]])
        y = np.array([[1, 1, 0], [0, 1, 0]])
        result = compute_binary_intersections(x, y)
        expected = np.array([1, 1])  # [1&1], [1&1]
        np.testing.assert_array_equal(result, expected)

    def test_all_zeros(self):
        """Test intersection with all zero vectors."""
        x = np.array([0, 0, 0])
        y = np.array([0, 0, 0])
        result = compute_binary_intersections(x, y)
        assert result == 0

    def test_all_ones(self):
        """Test intersection with all one vectors."""
        x = np.array([1, 1, 1])
        y = np.array([1, 1, 1])
        result = compute_binary_intersections(x, y)
        assert result == 3

    def test_single_element_vectors(self):
        """Test intersection with single element vectors."""
        x = np.array([1])
        y = np.array([1])
        result = compute_binary_intersections(x, y)
        assert result == 1


class TestComputeBinaryUnionsUtility:
    """Test cases for the compute_binary_unions utility function."""

    def test_1d_binary_vectors(self):
        """Test union computation with 1D binary vectors."""
        x = np.array([1, 0, 1, 1, 0])
        y = np.array([1, 1, 0, 1, 0])
        result = compute_binary_unions(x, y)
        assert result == 4  # positions 0, 1, 2, 3

    def test_no_union(self):
        """Test union computation with all zero vectors."""
        x = np.array([0, 0, 0, 0])
        y = np.array([0, 0, 0, 0])
        result = compute_binary_unions(x, y)
        assert result == 0

    def test_complete_union(self):
        """Test union computation covering all positions."""
        x = np.array([1, 0, 1, 0])
        y = np.array([0, 1, 0, 1])
        result = compute_binary_unions(x, y)
        assert result == 4

    def test_2d_binary_arrays(self):
        """Test union computation with 2D binary arrays."""
        x = np.array([[1, 0, 1], [0, 1, 0]])
        y = np.array([[0, 1, 1], [1, 0, 1]])
        result = compute_binary_unions(x, y)
        expected = np.array([3, 3])  # all positions covered in both rows
        np.testing.assert_array_equal(result, expected)

    def test_identical_vectors(self):
        """Test union with identical vectors."""
        x = np.array([1, 0, 1, 0])
        y = np.array([1, 0, 1, 0])
        result = compute_binary_unions(x, y)
        assert result == 2

    def test_single_element_vectors(self):
        """Test union with single element vectors."""
        x = np.array([1])
        y = np.array([0])
        result = compute_binary_unions(x, y)
        assert result == 1


class TestComputeBinaryDifferencesUtility:
    """Test cases for the compute_binary_differences utility function."""

    def test_1d_binary_vectors(self):
        """Test symmetric difference computation with 1D binary vectors."""
        x = np.array([1, 0, 1, 1, 0])
        y = np.array([1, 1, 0, 1, 0])
        result = compute_binary_differences(x, y)
        assert result == 2  # positions 1 and 2 differ

    def test_no_difference(self):
        """Test symmetric difference with identical vectors."""
        x = np.array([1, 0, 1, 0])
        y = np.array([1, 0, 1, 0])
        result = compute_binary_differences(x, y)
        assert result == 0

    def test_complete_difference(self):
        """Test symmetric difference with completely opposite vectors."""
        x = np.array([1, 0, 1, 0])
        y = np.array([0, 1, 0, 1])
        result = compute_binary_differences(x, y)
        assert result == 4

    def test_2d_binary_arrays(self):
        """Test symmetric difference computation with 2D binary arrays."""
        x = np.array([[1, 0, 1], [0, 1, 0]])
        y = np.array([[0, 0, 1], [1, 1, 1]])
        result = compute_binary_differences(x, y)
        expected = np.array([1, 2])  # first row: 1 difference, second row: 2 differences
        np.testing.assert_array_equal(result, expected)

    def test_all_zeros_vs_all_ones(self):
        """Test symmetric difference between all zeros and all ones."""
        x = np.array([0, 0, 0])
        y = np.array([1, 1, 1])
        result = compute_binary_differences(x, y)
        assert result == 3

    def test_single_element_vectors(self):
        """Test symmetric difference with single element vectors."""
        x = np.array([1])
        y = np.array([0])
        result = compute_binary_differences(x, y)
        assert result == 1


class TestComputeBinaryMatchesUtility:
    """Test cases for the compute_binary_matches utility function."""

    def test_1d_binary_vectors(self):
        """Test match computation with 1D binary vectors."""
        x = np.array([1, 0, 1, 1, 0])
        y = np.array([1, 1, 0, 1, 0])
        result = compute_binary_matches(x, y)
        assert result == 3  # positions 0, 3, 4 match

    def test_perfect_match(self):
        """Test match computation with identical vectors."""
        x = np.array([1, 0, 1, 0])
        y = np.array([1, 0, 1, 0])
        result = compute_binary_matches(x, y)
        assert result == 4

    def test_no_matches(self):
        """Test match computation with completely opposite vectors."""
        x = np.array([1, 0, 1, 0])
        y = np.array([0, 1, 0, 1])
        result = compute_binary_matches(x, y)
        assert result == 0

    def test_2d_binary_arrays(self):
        """Test match computation with 2D binary arrays."""
        x = np.array([[1, 0, 1], [0, 1, 0]])
        y = np.array([[1, 1, 0], [0, 1, 1]])
        result = compute_binary_matches(x, y)
        expected = np.array([1, 2])  # first row: 1 match, second row: 2 matches
        np.testing.assert_array_equal(result, expected)

    def test_all_zeros_match(self):
        """Test match computation with all zero vectors."""
        x = np.array([0, 0, 0])
        y = np.array([0, 0, 0])
        result = compute_binary_matches(x, y)
        assert result == 3

    def test_single_element_vectors(self):
        """Test match computation with single element vectors."""
        x = np.array([1])
        y = np.array([1])
        result = compute_binary_matches(x, y)
        assert result == 1


class TestComputeBinaryCardinalitiesUtility:
    """Test cases for the compute_binary_cardinalities utility function."""

    def test_1d_binary_vector(self):
        """Test cardinality computation with 1D binary vector."""
        x = np.array([1, 0, 1, 1, 0])
        result = compute_binary_cardinalities(x)
        assert result == 3

    def test_all_zeros(self):
        """Test cardinality computation with all zero vector."""
        x = np.array([0, 0, 0, 0])
        result = compute_binary_cardinalities(x)
        assert result == 0

    def test_all_ones(self):
        """Test cardinality computation with all one vector."""
        x = np.array([1, 1, 1])
        result = compute_binary_cardinalities(x)
        assert result == 3

    def test_2d_binary_array(self):
        """Test cardinality computation with 2D binary array."""
        x = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 0]])
        result = compute_binary_cardinalities(x)
        expected = np.array([2, 2, 0])
        np.testing.assert_array_equal(result, expected)

    def test_single_element_vector(self):
        """Test cardinality computation with single element vector."""
        x = np.array([1])
        result = compute_binary_cardinalities(x)
        assert result == 1

    def test_single_zero_element(self):
        """Test cardinality computation with single zero element."""
        x = np.array([0])
        result = compute_binary_cardinalities(x)
        assert result == 0


class TestBinaryContingencyMatrixUtility:
    """Test cases for the binary_contingency_matrix utility function."""

    def test_1d_binary_vectors(self):
        """Test contingency matrix computation with 1D binary vectors."""
        x = np.array([1, 0, 1, 1, 0])
        y = np.array([1, 1, 0, 1, 0])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        # a: both 1 (positions 0, 3) = 2
        # b: x=1, y=0 (position 2) = 1
        # c: x=0, y=1 (position 1) = 1
        # d: both 0 (position 4) = 1
        assert a[0] == 2
        assert b[0] == 1
        assert c[0] == 1
        assert d[0] == 1

    def test_identical_vectors(self):
        """Test contingency matrix with identical vectors."""
        x = np.array([1, 0, 1, 0])
        y = np.array([1, 0, 1, 0])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        assert a[0] == 2  # both 1: positions 0, 2
        assert b[0] == 0  # x=1, y=0: none
        assert c[0] == 0  # x=0, y=1: none
        assert d[0] == 2  # both 0: positions 1, 3

    def test_opposite_vectors(self):
        """Test contingency matrix with opposite vectors."""
        x = np.array([1, 0, 1, 0])
        y = np.array([0, 1, 0, 1])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        assert a[0] == 0  # both 1: none
        assert b[0] == 2  # x=1, y=0: positions 0, 2
        assert c[0] == 2  # x=0, y=1: positions 1, 3
        assert d[0] == 0  # both 0: none

    def test_2d_binary_arrays(self):
        """Test contingency matrix computation with 2D binary arrays."""
        x = np.array([[1, 0, 1], [0, 1, 0]])
        y = np.array([[1, 1, 0], [1, 1, 1]])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        # First row: x=[1,0,1], y=[1,1,0]
        # a=1 (pos 0), b=1 (pos 2), c=1 (pos 1), d=0
        # Second row: x=[0,1,0], y=[1,1,1]
        # a=1 (pos 1), b=0, c=2 (pos 0,2), d=0
        np.testing.assert_array_equal(a, [1, 1])
        np.testing.assert_array_equal(b, [1, 0])
        np.testing.assert_array_equal(c, [1, 2])
        np.testing.assert_array_equal(d, [0, 0])

    def test_all_zeros(self):
        """Test contingency matrix with all zero vectors."""
        x = np.array([0, 0, 0])
        y = np.array([0, 0, 0])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        assert a[0] == 0
        assert b[0] == 0
        assert c[0] == 0
        assert d[0] == 3

    def test_all_ones(self):
        """Test contingency matrix with all one vectors."""
        x = np.array([1, 1, 1])
        y = np.array([1, 1, 1])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        assert a[0] == 3
        assert b[0] == 0
        assert c[0] == 0
        assert d[0] == 0

    def test_single_element_vectors(self):
        """Test contingency matrix with single element vectors."""
        x = np.array([1])
        y = np.array([0])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        assert a[0] == 0
        assert b[0] == 1
        assert c[0] == 0
        assert d[0] == 0

    def test_mixed_dimensionality(self):
        """Test contingency matrix with mixed 1D and 2D inputs."""
        x = np.array([1, 0, 1])
        y = np.array([[1, 1, 0], [0, 0, 1]])
        a, b, c, d = binary_contingency_matrix(x, y)
        
        # First comparison: x=[1,0,1], y=[1,1,0]
        # a=1, b=1, c=1, d=0
        # Second comparison: x=[1,0,1], y=[0,0,1]
        # a=1, b=1, c=0, d=1
        np.testing.assert_array_equal(a, [1, 1])
        np.testing.assert_array_equal(b, [1, 1])
        np.testing.assert_array_equal(c, [1, 0])
        np.testing.assert_array_equal(d, [0, 1])


class TestValidateBinaryShapesForSimilarityUtility:
    """Test cases for the validate_binary_shapes_for_similarity utility function."""

    def test_matching_1d_shapes(self):
        """Test validation with matching 1D array shapes."""
        x = np.array([1, 0, 1])
        y = np.array([0, 1, 0])
        # Should not raise any exception
        validate_binary_shapes_for_similarity(x, y)

    def test_matching_2d_shapes(self):
        """Test validation with matching 2D array shapes."""
        x = np.array([[1, 0], [0, 1]])
        y = np.array([[0, 1], [1, 0]])
        # Should not raise any exception
        validate_binary_shapes_for_similarity(x, y)

    def test_matching_3d_shapes(self):
        """Test validation with matching 3D array shapes."""
        x = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])
        y = np.array([[[0, 1], [1, 0]], [[1, 0], [0, 1]]])
        # Should not raise any exception
        validate_binary_shapes_for_similarity(x, y)

    def test_shape_mismatch_error(self):
        """Test that shape mismatch raises ValueError."""
        x = np.array([1, 0, 1])
        y = np.array([0, 1])
        with pytest.raises(ValueError, match="Binary arrays must have same shape: \\(3,\\) != \\(2,\\)"):
            validate_binary_shapes_for_similarity(x, y)

    def test_dimension_mismatch_error(self):
        """Test that dimension mismatch raises ValueError."""
        x = np.array([1, 0, 1])
        y = np.array([[0, 1, 0]])
        with pytest.raises(ValueError, match="Binary arrays must have same shape: \\(3,\\) != \\(1, 3\\)"):
            validate_binary_shapes_for_similarity(x, y)

    def test_2d_shape_mismatch_error(self):
        """Test that 2D shape mismatch raises ValueError."""
        x = np.array([[1, 0], [0, 1]])
        y = np.array([[0, 1, 0], [1, 0, 1]])
        with pytest.raises(ValueError, match="Binary arrays must have same shape: \\(2, 2\\) != \\(2, 3\\)"):
            validate_binary_shapes_for_similarity(x, y)

    def test_scalar_arrays(self):
        """Test validation with scalar arrays."""
        x = np.array(1)
        y = np.array(0)
        # Should not raise any exception
        validate_binary_shapes_for_similarity(x, y)

    def test_empty_arrays(self):
        """Test validation with empty arrays of same shape."""
        x = np.array([])
        y = np.array([])
        # Should not raise any exception
        validate_binary_shapes_for_similarity(x, y)


class TestToBoolArrayUtility:
    """Test cases for the to_bool_array utility function."""

    def test_binary_int_array(self):
        """Test conversion of binary integer array to boolean."""
        x = np.array([1, 0, 1, 0], dtype=np.int32)
        result = to_bool_array(x)
        expected = np.array([True, False, True, False])
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == bool

    def test_binary_uint8_array(self):
        """Test conversion of binary uint8 array to boolean."""
        x = np.array([1, 0, 1, 1], dtype=np.uint8)
        result = to_bool_array(x)
        expected = np.array([True, False, True, True])
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == bool

    def test_binary_float_array(self):
        """Test conversion of binary float array to boolean."""
        x = np.array([1.0, 0.0, 1.0, 0.0])
        result = to_bool_array(x)
        expected = np.array([True, False, True, False])
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == bool

    def test_2d_binary_array(self):
        """Test conversion of 2D binary array to boolean."""
        x = np.array([[1, 0], [0, 1], [1, 1]])
        result = to_bool_array(x)
        expected = np.array([[True, False], [False, True], [True, True]])
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == bool

    def test_already_bool_array(self):
        """Test conversion of already boolean array (should not copy if copy=False)."""
        x = np.array([True, False, True])
        result = to_bool_array(x)
        np.testing.assert_array_equal(result, x)
        assert result.dtype == bool

    def test_single_element_array(self):
        """Test conversion of single element array."""
        x = np.array([1])
        result = to_bool_array(x)
        expected = np.array([True])
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == bool

    def test_empty_array(self):
        """Test conversion of empty array."""
        x = np.array([], dtype=np.int32)
        result = to_bool_array(x)
        expected = np.array([], dtype=bool)
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == bool

    def test_scalar_value(self):
        """Test conversion of scalar value."""
        x = np.array(1)
        result = to_bool_array(x)
        expected = np.array(True)
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == bool

    def test_no_copy_optimization(self):
        """Test that copy=False parameter works correctly."""
        x = np.array([1, 0, 1], dtype=np.int8)
        result = to_bool_array(x)
        # Should be converted to bool type
        assert result.dtype == bool
        # Values should be correct
        expected = np.array([True, False, True])
        np.testing.assert_array_equal(result, expected)


class TestBinaryUtilsIntegration:
    """Integration tests combining multiple binary utility functions."""

    def test_complete_binary_workflow(self):
        """Test complete workflow from input validation to computations."""
        # Start with float data
        x_float = np.array([0.2, 0.8, 0.6, 0.1])
        y_float = np.array([0.9, 0.3, 0.7, 0.4])
        
        # Convert to binary
        x_binary = to_binary(x_float, threshold=0.5)
        y_binary = to_binary(y_float, threshold=0.5)
        
        # Validate binary data
        validate_binary_data(x_binary)
        validate_binary_data(y_binary)
        
        # Validate shapes
        validate_binary_shapes_for_similarity(x_binary, y_binary)
        
        # Compute all binary operations
        intersection = compute_binary_intersections(x_binary, y_binary)
        union = compute_binary_unions(x_binary, y_binary)
        difference = compute_binary_differences(x_binary, y_binary)
        matches = compute_binary_matches(x_binary, y_binary)
        
        # Get contingency matrix
        a, b, c, d = binary_contingency_matrix(x_binary, y_binary)
        
        # Verify relationships
        assert intersection == a[0]
        assert union == a[0] + b[0] + c[0]
        assert difference == b[0] + c[0]
        assert matches == a[0] + d[0]
        assert a[0] + b[0] + c[0] + d[0] == len(x_binary)

    def test_2d_array_workflow(self):
        """Test workflow with 2D arrays."""
        x = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1]])
        y = np.array([[0, 1, 1], [0, 1, 1], [1, 0, 0]])
        
        # Validate
        validate_binary_data(x)
        validate_binary_data(y)
        validate_binary_shapes_for_similarity(x, y)
        
        # Compute operations
        intersections = compute_binary_intersections(x, y)
        unions = compute_binary_unions(x, y)
        cardinalities_x = compute_binary_cardinalities(x)
        cardinalities_y = compute_binary_cardinalities(y)
        
        # Get contingency matrices
        a, b, c, d = binary_contingency_matrix(x, y)
        
        # Verify relationships for each row
        for i in range(x.shape[0]):
            assert intersections[i] == a[i]
            assert unions[i] == a[i] + b[i] + c[i]
            assert cardinalities_x[i] == a[i] + b[i]
            assert cardinalities_y[i] == a[i] + c[i]
            assert a[i] + b[i] + c[i] + d[i] == x.shape[1]

    def test_edge_case_empty_arrays(self):
        """Test edge cases with empty arrays."""
        x = np.array([])
        y = np.array([])
        
        # Should trigger warnings and return True
        assert check_empty_inputs(x, y) is True
        
        # Other functions should handle empty arrays gracefully
        result = to_bool_array(x)
        assert result.size == 0
        assert result.dtype == bool

    def test_edge_case_single_elements(self):
        """Test edge cases with single element arrays."""
        x = np.array([1])
        y = np.array([0])
        
        validate_binary_data(x)
        validate_binary_data(y)
        validate_binary_shapes_for_similarity(x, y)
        
        assert compute_binary_intersections(x, y) == 0
        assert compute_binary_unions(x, y) == 1
        assert compute_binary_differences(x, y) == 1
        assert compute_binary_matches(x, y) == 0
        assert compute_binary_cardinalities(x) == 1
        assert compute_binary_cardinalities(y) == 0

    def test_dtype_preservation_and_conversion(self):
        """Test that dtypes are handled correctly across functions."""
        # Test various input dtypes
        dtypes_to_test = [np.int8, np.int32, np.int64, np.uint8, np.uint16, np.float32, np.float64]
        
        for dtype in dtypes_to_test:
            x = np.array([1, 0, 1], dtype=dtype)
            y = np.array([0, 1, 1], dtype=dtype)
            
            # Should not raise type errors
            validate_binary_data(x)
            validate_binary_data(y)
            
            # Operations should work regardless of input dtype
            intersection = compute_binary_intersections(x, y)
            union = compute_binary_unions(x, y)
            
            # Results should be consistent
            assert intersection == 1  # position 2
            assert union == 3  # all positions

    def test_boolean_optimization_workflow(self):
        """Test workflow using boolean optimization."""
        x = np.array([1, 0, 1, 0, 1])
        y = np.array([1, 1, 0, 0, 1])
        
        # Convert to boolean for optimal performance
        x_bool = to_bool_array(x)
        y_bool = to_bool_array(y)
        
        assert x_bool.dtype == bool
        assert y_bool.dtype == bool
        
        # Operations should work with boolean arrays
        intersection = compute_binary_intersections(x_bool, y_bool)
        union = compute_binary_unions(x_bool, y_bool)
        
        assert intersection == 2  # positions 0, 4
        assert union == 4  # positions 0, 1, 2, 4

    def test_large_array_efficiency(self):
        """Test efficiency with larger arrays (performance check)."""
        size = 1000
        x = np.random.choice([0, 1], size=size)
        y = np.random.choice([0, 1], size=size)
        
        # Should handle large arrays efficiently
        validate_binary_data(x)
        validate_binary_data(y)
        
        intersection = compute_binary_intersections(x, y)
        union = compute_binary_unions(x, y)
        cardinality_x = compute_binary_cardinalities(x)
        cardinality_y = compute_binary_cardinalities(y)
        
        # Verify mathematical relationships
        assert 0 <= intersection <= min(cardinality_x, cardinality_y)
        assert max(cardinality_x, cardinality_y) <= union <= cardinality_x + cardinality_y

    def test_mixed_dimensionality_contingency(self):
        """Test contingency matrix with mixed dimensionalities."""
        x_1d = np.array([1, 0, 1, 0])
        y_2d = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
        
        a, b, c, d = binary_contingency_matrix(x_1d, y_2d)
        
        # Should handle broadcasting correctly
        assert len(a) == 2
        assert len(b) == 2
        assert len(c) == 2
        assert len(d) == 2
        
        # Verify totals
        for i in range(2):
            assert a[i] + b[i] + c[i] + d[i] == 4

    def test_error_propagation(self):
        """Test that errors propagate correctly through the workflow."""
        # Invalid binary data should be caught early
        x_invalid = np.array([1, 0, 2, 1])
        y_valid = np.array([1, 0, 1, 0])
        
        with pytest.raises(ValueError, match="Binary data must contain only 0 and 1 values"):
            validate_binary_data(x_invalid)
        
        # Shape mismatch should be caught
        x_valid = np.array([1, 0, 1])
        y_wrong_shape = np.array([1, 0])
        
        with pytest.raises(ValueError, match="Binary arrays must have same shape"):
            validate_binary_shapes_for_similarity(x_valid, y_wrong_shape)
        
        # Non-numeric data should be caught
        x_string = np.array(['1', '0', '1'])
        with pytest.raises(TypeError, match="Binary data must be numeric"):
            validate_binary_data(x_string)


class TestMemoryUtilsBasic:
    """Test cases for basic memory utility functions."""

    def test_get_available_memory(self):
        """Test that available memory is returned as positive integer."""
        memory = get_available_memory()
        assert isinstance(memory, int)
        assert memory > 0

    def test_estimate_memory_usage(self):
        """Test memory usage estimation."""
        # Test basic estimation
        usage = estimate_memory_usage(100, 10, np.float64)
        expected = 100 * 10 * 8  # float64 = 8 bytes
        assert usage == expected

        # Test different dtypes
        usage_f32 = estimate_memory_usage(100, 10, np.float32)
        expected_f32 = 100 * 10 * 4  # float32 = 4 bytes
        assert usage_f32 == expected_f32

        # Test edge cases
        assert estimate_memory_usage(0, 10) == 0
        assert estimate_memory_usage(10, 0) == 0

    def test_estimate_broadcasting_memory(self):
        """Test broadcasting memory estimation."""
        memory = estimate_broadcasting_memory(100, 10, np.float64)
        assert isinstance(memory, int)
        assert memory > 0

        # Should increase with number of samples (quadratically)
        memory_small = estimate_broadcasting_memory(10, 5)
        memory_large = estimate_broadcasting_memory(20, 5)
        assert memory_large > memory_small

        # Should increase with features (linearly)
        memory_few_features = estimate_broadcasting_memory(10, 5)
        memory_many_features = estimate_broadcasting_memory(10, 20)
        assert memory_many_features > memory_few_features

    def test_estimate_chunked_memory(self):
        """Test chunked memory estimation."""
        memory = estimate_chunked_memory(100, 10, 20, np.float64)
        assert isinstance(memory, int)
        assert memory > 0

        # Larger chunk size should require more memory
        small_chunk = estimate_chunked_memory(100, 10, 10)
        large_chunk = estimate_chunked_memory(100, 10, 30)
        assert large_chunk > small_chunk

    def test_should_use_broadcasting(self):
        """Test broadcasting decision logic."""
        # Small arrays should use broadcasting
        assert should_use_broadcasting(10, 5, memory_budget_gb=1.0)

        # Large arrays should not use broadcasting with small budget
        assert not should_use_broadcasting(1000, 100, memory_budget_gb=0.1)

        # Edge case: single sample should always use broadcasting
        assert should_use_broadcasting(1, 1000)

        # Test safety factor effect
        result_safe = should_use_broadcasting(100, 10, memory_budget_gb=1.0, safety_factor=1.0)
        result_conservative = should_use_broadcasting(100, 10, memory_budget_gb=1.0, safety_factor=3.0)
        # Conservative should be more restrictive (possibly different results)
        assert isinstance(result_safe, bool)
        assert isinstance(result_conservative, bool)

    def test_get_optimal_memory_strategy(self):
        """Test optimal memory strategy selection."""
        # Small dataset should use broadcasting
        strategy, params = get_optimal_memory_strategy(10, 5, memory_budget_gb=2.0)
        assert strategy == "broadcasting"
        assert isinstance(params, dict)

        # Large dataset should use chunked or memory_efficient
        strategy, params = get_optimal_memory_strategy(1000, 100, memory_budget_gb=0.1)
        assert strategy in ["chunked", "memory_efficient"]
        assert isinstance(params, dict)

        # Edge case: single sample
        strategy, params = get_optimal_memory_strategy(1, 1000)
        assert strategy == "broadcasting"

    def test_calculate_optimal_chunk_size_advanced(self):
        """Test advanced chunk size calculation."""
        chunk_size = calculate_optimal_chunk_size_advanced(1000, 50, 1024*1024*100)  # 100MB
        assert isinstance(chunk_size, int)
        assert 1 <= chunk_size <= 1000

        # Larger memory budget should allow larger chunks
        small_budget = calculate_optimal_chunk_size_advanced(1000, 50, 1024*1024*10)   # 10MB
        large_budget = calculate_optimal_chunk_size_advanced(1000, 50, 1024*1024*1000) # 1GB
        assert large_budget >= small_budget

        # Edge case: very small memory
        tiny_chunk = calculate_optimal_chunk_size_advanced(1000, 50, 1000)
        assert tiny_chunk >= 1

    def test_calculate_optimal_chunk_size(self):
        """Test optimal chunk size calculation with system memory."""
        chunk_size = calculate_optimal_chunk_size(100, 10)
        assert isinstance(chunk_size, int)
        assert 1 <= chunk_size <= 100

        # Test with different memory fractions
        conservative = calculate_optimal_chunk_size(100, 10, memory_limit_fraction=0.1)
        generous = calculate_optimal_chunk_size(100, 10, memory_limit_fraction=0.8)
        assert generous >= conservative

    def test_safety_factor_shrinks_the_budget(self):
        """A larger safety factor must actually reserve more headroom.

        This argument was accepted but never applied, so callers raising it to
        avoid an out-of-memory chunk got no effect at all.
        """
        cautious = calculate_optimal_chunk_size(5000, 200, safety_factor=100.0)
        relaxed = calculate_optimal_chunk_size(5000, 200, safety_factor=1.0)
        assert cautious < relaxed

    def test_safety_factor_must_be_positive(self):
        """Zero or negative would invert or divide the budget by zero."""
        with pytest.raises(ValueError, match="safety_factor must be positive"):
            calculate_optimal_chunk_size(100, 10, safety_factor=0.0)


class TestMemoryUtilsChunking:
    """Test cases for chunking utility functions."""

    def setup_method(self):
        """Set up test data."""
        self.small_data = np.random.rand(10, 5)
        self.medium_data = np.random.rand(50, 10)
        
    def dummy_distance_func(self, x, y):
        """Simple L2 distance function for testing."""
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if y.ndim == 1:
            y = y.reshape(1, -1)
        
        # Compute pairwise L2 distances
        x_expanded = x[:, np.newaxis, :]  # (n, 1, d)
        y_expanded = y[np.newaxis, :, :]  # (1, m, d)
        diff = x_expanded - y_expanded     # (n, m, d)
        distances = np.sqrt(np.sum(diff**2, axis=2))  # (n, m)
        return distances

    def test_chunked_pairwise_computation(self):
        """Test chunked pairwise computation."""
        data = self.small_data
        
        # Test with auto chunk size
        result_auto = chunked_pairwise_computation(data, self.dummy_distance_func)
        assert result_auto.shape == (10, 10)
        assert np.allclose(np.diag(result_auto), 0.0, atol=1e-10)  # Distance to self should be 0
        assert np.allclose(result_auto, result_auto.T)  # Should be symmetric

        # Test with manual chunk size
        result_manual = chunked_pairwise_computation(data, self.dummy_distance_func, chunk_size=3)
        assert result_manual.shape == (10, 10)
        np.testing.assert_allclose(result_auto, result_manual, rtol=1e-10)

        # Test edge case: chunk size larger than data
        result_large_chunk = chunked_pairwise_computation(data, self.dummy_distance_func, chunk_size=20)
        np.testing.assert_allclose(result_auto, result_large_chunk, rtol=1e-10)

    def test_symmetric_chunked_pairwise_computation(self):
        """Test symmetric chunked pairwise computation."""
        data = self.small_data
        
        result_symmetric = symmetric_chunked_pairwise_computation(data, self.dummy_distance_func)
        result_regular = chunked_pairwise_computation(data, self.dummy_distance_func)
        
        # Results should be identical for symmetric distance functions
        np.testing.assert_allclose(result_symmetric, result_regular, rtol=1e-10)
        
        # Should be symmetric
        assert np.allclose(result_symmetric, result_symmetric.T)
        
        # Diagonal should be zero for distance metrics
        assert np.allclose(np.diag(result_symmetric), 0.0, atol=1e-10)

    def test_adaptive_pairwise_computation(self):
        """Test adaptive pairwise computation strategy selection."""
        data = self.small_data
        
        # Small data should likely use direct computation
        result = adaptive_pairwise_computation(data, self.dummy_distance_func, max_memory_gb=2.0)
        assert result.shape == (10, 10)
        assert np.allclose(np.diag(result), 0.0, atol=1e-10)
        
        # Test with symmetry disabled
        result_no_sym = adaptive_pairwise_computation(
            data, self.dummy_distance_func, max_memory_gb=2.0, use_symmetry=False
        )
        np.testing.assert_allclose(result, result_no_sym, rtol=1e-10)
        
        # Test with very limited memory (should force chunking)
        result_limited = adaptive_pairwise_computation(
            data, self.dummy_distance_func, max_memory_gb=0.001, use_symmetry=True
        )
        assert result_limited.shape == (10, 10)

    def test_create_pairwise_distance_func(self):
        """Test creation of pairwise distance function."""
        def point_distance(x, y):
            """Simple point to array distance."""
            if x.ndim == 1:
                x = x.reshape(1, -1)
            # Return distances from point x to all points in y
            return np.sqrt(np.sum((x - y)**2, axis=1))
        
        pairwise_func = create_pairwise_distance_func(point_distance)
        
        # Test the created function
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8], [9, 10]])
        
        result = pairwise_func(x, y)
        assert result.shape == (2, 3)
        
        # Verify correctness
        expected_00 = np.sqrt((1-5)**2 + (2-6)**2)
        expected_01 = np.sqrt((1-7)**2 + (2-8)**2)
        assert abs(result[0, 0] - expected_00) < 1e-10
        assert abs(result[0, 1] - expected_01) < 1e-10

    def test_memory_efficient_pairwise(self):
        """Test high-level memory efficient pairwise interface."""
        def point_distance(x, y):
            """Point to array distance function."""
            if x.ndim == 1:
                x = x.reshape(1, -1)
            return np.sqrt(np.sum((x - y)**2, axis=1))
        
        data = self.small_data
        result = memory_efficient_pairwise(data, point_distance, max_memory_gb=1.0)
        
        assert result.shape == (10, 10)
        assert np.allclose(np.diag(result), 0.0, atol=1e-10)
        assert np.allclose(result, result.T)

    def test_memory_efficient_pairwise_similarity(self):
        """Test memory efficient pairwise similarity computation."""
        def point_similarity(x, y):
            """Point to array similarity function (cosine similarity)."""
            if x.ndim == 1:
                x = x.reshape(1, -1)
            
            # Compute cosine similarities
            x_norm = np.linalg.norm(x, axis=1, keepdims=True)
            y_norm = np.linalg.norm(y, axis=1)
            
            dot_products = np.dot(x, y.T).flatten()
            similarities = dot_products / (x_norm.flatten() * y_norm)
            return similarities
        
        data = self.small_data
        result = memory_efficient_pairwise_similarity(data, point_similarity, max_memory_gb=1.0)
        
        assert result.shape == (10, 10)
        # Diagonal should be 1.0 for similarity metrics (self-similarity)
        assert np.allclose(np.diag(result), 1.0, atol=1e-10)
        assert np.allclose(result, result.T)

    def test_edge_cases(self):
        """Test edge cases for memory utilities."""
        # Single sample
        single_data = np.array([[1, 2, 3]])
        result = chunked_pairwise_computation(single_data, self.dummy_distance_func)
        assert result.shape == (1, 1)
        assert result[0, 0] == 0.0

        # Two samples
        two_data = np.array([[1, 2], [3, 4]])
        result = chunked_pairwise_computation(two_data, self.dummy_distance_func, chunk_size=1)
        assert result.shape == (2, 2)
        assert result[0, 0] == 0.0
        assert result[1, 1] == 0.0
        assert result[0, 1] == result[1, 0]


class TestAngularUtilsBasic:
    """Test cases for basic angular utility functions."""

    def test_dot_product_vector_to_vector(self):
        """Test dot product between two vectors."""
        x = np.array([1, 2, 3])
        y = np.array([4, 5, 6])
        result = dot_product(x, y)
        expected = 1*4 + 2*5 + 3*6  # 32
        assert result == expected

    def test_dot_product_vector_to_array(self):
        """Test dot product from vector to array."""
        x = np.array([1, 2])
        y = np.array([[3, 4], [5, 6]])
        result = dot_product(x, y)
        expected = np.array([1*3 + 2*4, 1*5 + 2*6])  # [11, 17]
        np.testing.assert_array_equal(result, expected)

    def test_dot_product_array_to_vector(self):
        """Test dot product from array to vector."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([5, 6])
        result = dot_product(x, y)
        expected = np.array([1*5 + 2*6, 3*5 + 4*6])  # [17, 39]
        np.testing.assert_array_equal(result, expected)

    def test_dot_product_array_to_array(self):
        """Test element-wise dot product between arrays."""
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[5, 6], [7, 8]])
        result = dot_product(x, y)
        expected = np.array([1*5 + 2*6, 3*7 + 4*8])  # [17, 53]
        np.testing.assert_array_equal(result, expected)

    def test_dot_product_unsupported_dimensions(self):
        """Test dot product with unsupported dimensions."""
        x = np.array([[[1, 2]]])  # 3D array
        y = np.array([3, 4])
        with pytest.raises(ValueError, match="Unsupported input dimensions"):
            dot_product(x, y)

    def test_center_vectors_1d(self):
        """Test centering 1D vectors."""
        x = np.array([1, 2, 3, 4, 5])  # mean = 3
        result = center_vectors(x)
        expected = np.array([-2, -1, 0, 1, 2])
        np.testing.assert_array_equal(result, expected)
        assert abs(np.mean(result)) < 1e-10  # Mean should be zero

    def test_center_vectors_1d_both(self):
        """Test centering two 1D vectors."""
        x = np.array([1, 3, 5])  # mean = 3
        y = np.array([2, 4, 6])  # mean = 4
        x_centered, y_centered = center_vectors(x, y)
        
        expected_x = np.array([-2, 0, 2])
        expected_y = np.array([-2, 0, 2])
        
        np.testing.assert_array_equal(x_centered, expected_x)
        np.testing.assert_array_equal(y_centered, expected_y)

    def test_center_vectors_2d(self):
        """Test centering 2D arrays (row-wise)."""
        x = np.array([[1, 2, 3], [4, 5, 6]])  # means = [2, 5]
        result = center_vectors(x)
        expected = np.array([[-1, 0, 1], [-1, 0, 1]])
        np.testing.assert_array_equal(result, expected)
        
        # Check row means are zero
        row_means = np.mean(result, axis=1)
        np.testing.assert_array_almost_equal(row_means, [0, 0])

    def test_center_vectors_2d_both(self):
        """Test centering two 2D arrays."""
        x = np.array([[1, 2], [3, 4]])  # row means = [1.5, 3.5]
        y = np.array([[5, 6], [7, 8]])  # row means = [5.5, 7.5]
        
        x_centered, y_centered = center_vectors(x, y)
        
        expected_x = np.array([[-0.5, 0.5], [-0.5, 0.5]])
        expected_y = np.array([[-0.5, 0.5], [-0.5, 0.5]])
        
        np.testing.assert_array_equal(x_centered, expected_x)
        np.testing.assert_array_equal(y_centered, expected_y)

    def test_center_pairwise_vectors(self):
        """Test centering vectors for pairwise computation."""
        x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        result = center_pairwise_vectors(x)
        
        # Each row should have mean zero
        row_means = np.mean(result, axis=1)
        np.testing.assert_array_almost_equal(row_means, [0, 0, 0])
        
        # Check specific values
        expected = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        np.testing.assert_array_equal(result, expected)

    def test_normalize_vectors_safe_2d(self):
        """Test safe vector normalization for 2D arrays."""
        x = np.array([[3, 4], [0, 0], [5, 12]])  # Includes zero vector
        result = normalize_vectors_safe(x, axis=1, zero_replacement=0.0)
        
        # First vector: [3,4] -> [0.6, 0.8]
        expected_first = np.array([0.6, 0.8])
        np.testing.assert_array_almost_equal(result[0], expected_first)
        
        # Second vector: [0,0] -> [0, 0]
        np.testing.assert_array_equal(result[1], [0, 0])
        
        # Third vector: [5,12] -> [5/13, 12/13]
        expected_third = np.array([5/13, 12/13])
        np.testing.assert_array_almost_equal(result[2], expected_third)
        
        # Check norms (except for zero vector)
        norms = np.linalg.norm(result, axis=1)
        assert abs(norms[0] - 1.0) < 1e-10
        assert norms[1] == 0.0  # Zero vector stays zero
        assert abs(norms[2] - 1.0) < 1e-10

    def test_normalize_vectors_safe_1d(self):
        """Test safe vector normalization for 1D arrays."""
        x = np.array([3, 4])  # norm = 5
        result = normalize_vectors_safe(x, axis=0)
        expected = np.array([0.6, 0.8])
        np.testing.assert_array_almost_equal(result, expected)
        assert abs(np.linalg.norm(result) - 1.0) < 1e-10

    def test_normalize_vectors_safe_zero_vector(self):
        """Test safe normalization of zero vectors."""
        x = np.array([[0, 0, 0]])
        result = normalize_vectors_safe(x, axis=1, zero_replacement=1.0)
        np.testing.assert_array_equal(result, [[1.0, 1.0, 1.0]])

    def test_normalize_vectors_safe_custom_replacement(self):
        """Test safe normalization with custom zero replacement."""
        x = np.array([[1, 0], [0, 0]])
        result = normalize_vectors_safe(x, axis=1, zero_replacement=-1.0)
        
        # First vector normalized
        assert abs(np.linalg.norm(result[0]) - 1.0) < 1e-10
        
        # Second vector replaced with -1.0
        np.testing.assert_array_equal(result[1], [-1.0, -1.0])


class TestAngularUtilsCosine:
    """Test cases for cosine similarity functions."""

    def test_safe_cosine_similarity_identical_vectors(self):
        """Test cosine similarity for identical vectors."""
        x = np.array([1, 2, 3])
        y = np.array([1, 2, 3])
        result = safe_cosine_similarity(x, y)
        assert abs(result - 1.0) < 1e-15  # Should be exactly 1.0

    def test_safe_cosine_similarity_opposite_vectors(self):
        """Test cosine similarity for opposite vectors."""
        x = np.array([1, 2, 3])
        y = np.array([-1, -2, -3])
        result = safe_cosine_similarity(x, y)
        assert abs(result - (-1.0)) < 1e-15  # Should be exactly -1.0

    def test_safe_cosine_similarity_orthogonal_vectors(self):
        """Test cosine similarity for orthogonal vectors."""
        x = np.array([1, 0])
        y = np.array([0, 1])
        result = safe_cosine_similarity(x, y)
        assert abs(result) < 1e-15  # Should be exactly 0.0

    def test_safe_cosine_similarity_zero_vectors(self):
        """Test cosine similarity with zero vectors."""
        x = np.array([0, 0, 0])
        y = np.array([1, 2, 3])
        result = safe_cosine_similarity(x, y)
        assert np.isnan(result)  # A zero vector has no direction: undefined

        # Both zero vectors
        z = np.array([0, 0, 0])
        result2 = safe_cosine_similarity(x, z)
        assert np.isnan(result2)

    def test_safe_cosine_similarity_vector_to_array(self):
        """Test cosine similarity from vector to array."""
        x = np.array([1, 0])
        y = np.array([[1, 0], [0, 1], [-1, 0]])
        result = safe_cosine_similarity(x, y)
        expected = np.array([1.0, 0.0, -1.0])
        np.testing.assert_array_almost_equal(result, expected, decimal=15)

    def test_safe_cosine_similarity_array_to_vector(self):
        """Test cosine similarity from array to vector."""
        x = np.array([[1, 0], [0, 1], [-1, 0]])
        y = np.array([1, 0])
        result = safe_cosine_similarity(x, y)
        expected = np.array([1.0, 0.0, -1.0])
        np.testing.assert_array_almost_equal(result, expected, decimal=15)

    def test_safe_cosine_similarity_array_to_array(self):
        """Test cosine similarity between two arrays (element-wise)."""
        x = np.array([[1, 0], [0, 1]])
        y = np.array([[1, 0], [-1, 0]])
        result = safe_cosine_similarity(x, y)
        expected = np.array([1.0, 0.0])
        np.testing.assert_array_almost_equal(result, expected, decimal=15)

    def test_safe_cosine_similarity_numerical_precision(self):
        """Test numerical precision enhancements."""
        # Test vectors that should give exactly 1.0
        x = np.array([1e-10, 1e-10, 1e-10])
        y = np.array([2e-10, 2e-10, 2e-10])  # Parallel to x
        result = safe_cosine_similarity(x, y)
        assert result == 1.0  # Should be exactly 1.0

        # Test vectors very close to orthogonal
        x = np.array([1.0, 1e-15])
        y = np.array([1e-15, 1.0])
        result = safe_cosine_similarity(x, y)
        assert abs(result) < 1e-10  # Should be very close to 0

    def test_safe_cosine_similarity_custom_clipping(self):
        """Test cosine similarity with custom clipping range."""
        x = np.array([1, 2, 3])
        y = np.array([1, 2, 3])
        result = safe_cosine_similarity(x, y, clip_range=(-0.5, 0.5))
        assert result == 0.5  # Should be clipped to 0.5

    def test_compute_pairwise_cosine_broadcasting(self):
        """Test pairwise cosine similarity using broadcasting."""
        x = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
        result = compute_pairwise_cosine_broadcasting(x)
        
        assert result.shape == (4, 4)
        
        # Check diagonal (should be 1.0 for non-zero vectors)
        assert result[0, 0] == 1.0  # [1,0] with itself
        assert result[1, 1] == 1.0  # [0,1] with itself  
        assert result[2, 2] == 1.0  # [1,1] with itself
        # The zero vector is undefined against everything, itself included
        assert np.isnan(result[3]).all() and np.isnan(result[:, 3]).all()
        result = result[:3, :3]
        
        # Check specific similarities
        assert abs(result[0, 1]) < 1e-15  # [1,0] and [0,1] are orthogonal
        assert abs(result[0, 1] - result[1, 0]) < 1e-15  # Should be symmetric
        
        # Check that result is symmetric
        np.testing.assert_array_almost_equal(result, result.T, decimal=15)
        
        # Check bounds
        assert np.all(result >= -1.0)
        assert np.all(result <= 1.0)

    def test_compute_pairwise_cosine_broadcasting_with_zero_vectors(self):
        """Test pairwise cosine with zero vectors."""
        x = np.array([[1, 0], [0, 0], [0, 1]])
        result = compute_pairwise_cosine_broadcasting(x)
        
        # Zero vector similarities are undefined, as point-to-point
        assert np.isnan(result[1, 0])  # zero vector with [1,0]
        assert np.isnan(result[1, 2])  # zero vector with [0,1]
        assert np.isnan(result[0, 1])  # [1,0] with zero vector
        assert np.isnan(result[2, 1])  # [0,1] with zero vector
        assert result[0, 2] == 0.0     # the defined pair is still exact

    def test_compute_point_to_array_cosine(self):
        """Test cosine similarity from point to array."""
        point = np.array([1, 0])
        array = np.array([[1, 0], [0, 1], [-1, 0], [1, 1]])
        
        result = compute_point_to_array_cosine(point, array)
        expected = np.array([1.0, 0.0, -1.0, 1/np.sqrt(2)])
        
        np.testing.assert_array_almost_equal(result, expected, decimal=10)

    def test_compute_point_to_array_cosine_1d_point(self):
        """Test cosine similarity with 1D point input."""
        point = np.array([1, 1])  # 1D input
        array = np.array([[1, 1], [1, -1], [0, 0]])
        
        result = compute_point_to_array_cosine(point, array)
        expected = np.array([1.0, 0.0, np.nan])
        
        np.testing.assert_array_almost_equal(result, expected, decimal=15)


class TestUtilsPackageExports:
    """Guard against __all__ drifting away from what the package actually imports."""

    def test_all_names_are_importable(self):
        """`from distmeasures.utils import *` must not raise."""
        import distmeasures.utils as u
        missing = [name for name in u.__all__ if not hasattr(u, name)]
        assert missing == [], f"__all__ lists names that do not exist: {missing}"


class TestSafeDivideBroadcasting:
    """safe_divide must accept any scalar/array combination of operands."""

    def test_scalar_numerator_with_array_denominator(self):
        result = safe_divide(1.0, np.array([1.0, 2.0, 0.0]))
        np.testing.assert_array_almost_equal(result, np.array([1.0, 0.5, 0.0]))

    def test_array_numerator_with_scalar_denominator(self):
        result = safe_divide(np.array([1.0, 2.0]), 4.0)
        np.testing.assert_array_almost_equal(result, np.array([0.25, 0.5]))

    def test_scalar_pair_returns_float(self):
        assert isinstance(safe_divide(10, 2), float)
        assert safe_divide(10, 2) == 5.0

    def test_zero_value_honoured_for_scalar_numerator(self):
        result = safe_divide(1.0, np.array([0.0, 2.0]), zero_value=-1.0)
        np.testing.assert_array_almost_equal(result, np.array([-1.0, 0.5]))
