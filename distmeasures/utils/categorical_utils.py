# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Categorical data utility functions for similarity calculations."""

import numpy as np
import warnings
from .math_utils import safe_log10


def validate_categorical_data(x: np.ndarray) -> None:
    """
    Validate that input contains only integer values (categorical codes).
    
    Args:
        x: Input array to validate
        
    Raises:
        ValueError: If array contains non-integer values
        TypeError: If array is not numeric
    """
    if not np.issubdtype(x.dtype, np.number):
        raise TypeError("Categorical data must be numeric (integer codes)")
    
    # Check if all values are integers (allowing for missing values as negative integers)
    if not np.all(np.equal(np.mod(x, 1), 0)):
        raise ValueError("Categorical data must contain only integer values (category codes)")


def check_empty_categorical_inputs(x: np.ndarray, y: np.ndarray | None = None) -> bool:
    """
    Check if categorical inputs are empty and warn user, returning NaN for empty cases.
    
    Args:
        x: First input array
        y: Second input array (optional)
        
    Returns:
        True if inputs are empty (should return NaN), False otherwise
    """
    # Check if x is empty
    if x.size == 0:
        warnings.warn("Input array x is empty. Returning NaN.", UserWarning, stacklevel=3)
        return True
    
    # Check if y is empty (when provided)
    if y is not None and y.size == 0:
        warnings.warn("Input array y is empty. Returning NaN.", UserWarning, stacklevel=3)
        return True
    
    return False


def to_categorical_array(x: np.ndarray) -> np.ndarray:
    """
    Optimize categorical array for faster operations.
    
    Converts to integer dtype for optimal performance in categorical operations.
    
    Args:
        x: Categorical array (integer codes)
        
    Returns:
        Optimized integer array
    """
    return x.astype(np.int32, copy=False)


def validate_categorical_shapes_for_similarity(x: np.ndarray, y: np.ndarray) -> None:
    """
    Validate that categorical arrays have compatible shapes for similarity computation.
    
    Args:
        x: First categorical array
        y: Second categorical array
        
    Raises:
        ValueError: If shapes are incompatible
    """
    if x.shape != y.shape:
        raise ValueError(f"Categorical arrays must have same shape: {x.shape} != {y.shape}")


def compute_categorical_matches(x: np.ndarray, y: np.ndarray) -> int | np.ndarray:
    """
    Compute categorical matches between arrays, excluding missing values.
    
    For categorical vectors, matches = number of positions where both values are valid 
    and equal, excluding comparisons involving missing values (represented as -1).
    
    Args:
        x: First categorical array
        y: Second categorical array
        
    Returns:
        Number of matches (excluding missing value comparisons)
    """
    # Create masks for valid (non-missing) values
    valid_x = x != -1
    valid_y = y != -1
    valid_both = valid_x & valid_y
    
    # Count matches only where both values are valid
    matches = (x == y) & valid_both
    
    return _sum_along_last_axis(matches.astype(np.int32))


def compute_categorical_valid_comparisons(x: np.ndarray, y: np.ndarray) -> int | np.ndarray:
    """
    Compute number of valid comparisons between categorical arrays.
    
    Valid comparisons are positions where both arrays have non-missing values (not -1).
    
    Args:
        x: First categorical array
        y: Second categorical array
        
    Returns:
        Number of valid comparisons
    """
    # Create masks for valid (non-missing) values
    valid_x = x != -1
    valid_y = y != -1
    valid_both = valid_x & valid_y
    
    return _sum_along_last_axis(valid_both.astype(np.int32))


def compute_categorical_mismatches(x: np.ndarray, y: np.ndarray) -> int | np.ndarray:
    """
    Compute categorical mismatches between arrays, excluding missing values.
    
    For categorical vectors, mismatches = number of positions where both values are valid 
    but not equal, excluding comparisons involving missing values (represented as -1).
    
    Args:
        x: First categorical array
        y: Second categorical array
        
    Returns:
        Number of mismatches (excluding missing value comparisons)
    """
    # Create masks for valid (non-missing) values
    valid_x = x != -1
    valid_y = y != -1
    valid_both = valid_x & valid_y
    
    # Count mismatches only where both values are valid
    mismatches = (x != y) & valid_both
    
    return _sum_along_last_axis(mismatches.astype(np.int32))


def categorical_summary_statistics(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute comprehensive categorical comparison statistics.
    
    Args:
        x: First categorical array
        y: Second categorical array
        
    Returns:
        Tuple of (matches, mismatches, valid_comparisons)
    """
    # asarray on each: the three counts are numpy integers for a single pair
    # and arrays for a stack, and every caller treats all three the same way.
    matches = np.asarray(compute_categorical_matches(x, y))
    mismatches = np.asarray(compute_categorical_mismatches(x, y))
    valid_comparisons = np.asarray(compute_categorical_valid_comparisons(x, y))

    return matches, mismatches, valid_comparisons


def _sum_along_last_axis(x: np.ndarray) -> int | np.ndarray:
    """
    Sum along the last axis, handling different array dimensions consistently.
    
    Args:
        x: Input array
        
    Returns:
        Sum along last axis
    """
    if x.ndim == 1:
        return np.sum(x)
    elif x.ndim == 2:
        return np.sum(x, axis=1)
    else:
        return np.sum(x, axis=-1)


def _flat_score_buffer(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Allocate the score array for a pair of categorical inputs, plus a flat view.

    The per-attribute scoring functions below all support three input layouts:
    a single pair of points (1-D), row-wise comparison of two stacks (2-D), and
    the broadcast layout used for pairwise matrices. Those differ only in the
    shape of the result, so each function allocates ``scores`` in the caller's
    shape and accumulates through ``flat``, which aliases it. One indexing form
    then serves every layout.

    Args:
        x: First categorical array
        y: Second categorical array

    Returns:
        Tuple of (scores, flat) where ``flat`` is a 1-D view onto ``scores``
    """
    scores = np.zeros(np.broadcast_shapes(x.shape[:-1], y.shape[:-1]), dtype=np.float64)
    return scores, scores.reshape(-1)


def _attribute_pair(x: np.ndarray, y: np.ndarray, attr_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract one attribute column from both inputs, flattened to match the buffer.

    Values are broadcast to the shared result shape and raveled, so the returned
    arrays are index-aligned with the flat view from :func:`_flat_score_buffer`
    regardless of whether the inputs are points, stacks or a pairwise grid.

    Args:
        x: First categorical array
        y: Second categorical array
        attr_idx: Index of the attribute to extract

    Returns:
        Tuple of (x_values, y_values, valid) as 1-D arrays, where ``valid``
        marks positions at which neither side is missing (-1)
    """
    out_shape = np.broadcast_shapes(x.shape[:-1], y.shape[:-1])
    x_values = np.broadcast_to(x[..., attr_idx], out_shape).reshape(-1)
    y_values = np.broadcast_to(y[..., attr_idx], out_shape).reshape(-1)
    return x_values, y_values, (x_values != -1) & (y_values != -1)


def _restore_scalar(scores: np.ndarray) -> float | np.ndarray:
    """
    Unwrap a 0-d score array to a Python float, leaving other shapes untouched.

    Point-to-point inputs produce a 0-d result; callers expect a scalar there
    and an array everywhere else.

    Args:
        scores: Score array in the caller's result shape

    Returns:
        Scalar for 0-d input, otherwise the array unchanged
    """
    return float(scores) if scores.ndim == 0 else scores


def safe_categorical_divide(matches: np.ndarray | int | float,
                          total: np.ndarray | int | float,
                          nan_value: float = np.nan) -> float | np.ndarray:
    """
    Safely divide categorical match counts by totals, handling zero denominators.
    
    Args:
        matches: Number of matches (numerator)
        total: Total number of valid comparisons (denominator)
        nan_value: Value to return when denominator is zero (default: NaN)
        
    Returns:
        Result of division with nan_value where denominator is zero
    """
    # Handle scalar total case
    if np.isscalar(total):
        return nan_value if total == 0 else float(np.asarray(matches) / np.asarray(total))

    # Handle array total case. Both are arrays from here, so the masked
    # indexing below is valid - which the scalar branch above has just ruled
    # out for anything else.
    matches_array = np.asarray(matches)
    total_array = np.asarray(total)
    result = np.full_like(total_array, nan_value, dtype=float)
    non_zero_mask = total_array != 0
    result[non_zero_mask] = matches_array[non_zero_mask] / total_array[non_zero_mask]
    return result


def has_missing_values(x: np.ndarray) -> bool:
    """
    Check if categorical array contains missing values (represented as -1).
    
    Args:
        x: Categorical array
        
    Returns:
        True if array contains missing values, False otherwise
    """
    return bool(np.any(x == -1))


def count_missing_values(x: np.ndarray) -> int | np.ndarray:
    """
    Count missing values in categorical array (represented as -1).
    
    Args:
        x: Categorical array
        
    Returns:
        Count of missing values
    """
    missing_mask = x == -1
    return _sum_along_last_axis(missing_mask.astype(np.int32))


def get_valid_attribute_count(x: np.ndarray) -> int | np.ndarray:
    """
    Get count of valid (non-missing) attributes in categorical data.
    
    Args:
        x: Categorical array
        
    Returns:
        Count of valid attributes
    """
    valid_mask = x != -1
    return _sum_along_last_axis(valid_mask.astype(np.int32))


def get_attribute_distinct_counts(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """
    Get the number of distinct values for each attribute in categorical data.
    
    Args:
        x: First categorical array of shape (n_samples, n_attributes) or (n_attributes,)
        y: Optional second categorical array for pairwise comparisons
            Missing values should be represented as -1
        
    Returns:
        Array of distinct value counts per attribute (excluding missing values)
    """
    # Ensure we have 2D arrays
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if y is not None and y.ndim == 1:
        y = y[np.newaxis, :]
    
    # Combine data if y is provided
    if y is not None:
        combined_data = np.vstack([x, y])
    else:
        combined_data = x
    
    n_attributes = combined_data.shape[1]
    distinct_counts = np.zeros(n_attributes, dtype=np.int32)
    
    for attr_idx in range(n_attributes):
        # Get values for this attribute, excluding missing values (-1)
        attr_values = combined_data[:, attr_idx]
        valid_values = attr_values[attr_values != -1]
        
        if len(valid_values) > 0:
            distinct_counts[attr_idx] = len(np.unique(valid_values))
        else:
            # If all values are missing, set to 1 to avoid division by zero
            distinct_counts[attr_idx] = 1
    
    return distinct_counts


def compute_eskin_similarity_scores(x: np.ndarray, y: np.ndarray, 
                                        distinct_counts: np.ndarray | None = None) -> float | np.ndarray:
    """
    Compute Eskin similarity scores between categorical arrays.
    
    For each attribute k:
    - Score = 1.0 if x_k == y_k (match)
    - Score = m_k^2 / (m_k^2 + 2) if x_k != y_k (mismatch)
    - m_k is the number of distinct values in attribute k
    
    Args:
        x: First categorical array
        y: Second categorical array  
        distinct_counts: Optional array of distinct value counts per attribute.
                        If None, computed from x and y.
        
    Returns:
        Sum of Eskin similarity scores across attributes (excluding missing value comparisons)
    """
    # Compute distinct counts if not provided
    if distinct_counts is None:
        distinct_counts = get_attribute_distinct_counts(x, y)
    
    # Create masks for valid (non-missing) values
    valid_x = x != -1
    valid_y = y != -1
    valid_both = valid_x & valid_y
    
    # Broadcast distinct_counts to match input dimensions
    if x.ndim > 1:
        # Add dimensions to match x and y shapes except for the last dimension
        shape_prefix = [1] * (x.ndim - 1)
        distinct_counts_bc = distinct_counts.reshape(shape_prefix + [-1])
    else:
        distinct_counts_bc = distinct_counts
    
    # Compute match mask
    matches = (x == y) & valid_both
    
    # For matches, add 1.0 to the score
    match_scores = matches.astype(np.float64)
    
    # For mismatches (different values where both are valid), compute weighted score
    mismatches = (x != y) & valid_both
    
    # Compute m^2 / (m^2 + 2) for each attribute
    m_squared = distinct_counts_bc ** 2
    mismatch_weights = m_squared / (m_squared + 2)
    
    # Apply mismatch weights
    mismatch_scores = mismatches * mismatch_weights
    
    # Total score is sum of match scores + mismatch scores
    total_scores = match_scores + mismatch_scores
    
    # Sum along the last axis
    return _sum_along_last_axis(total_scores)
    

def compute_attribute_frequencies(x: np.ndarray, y: np.ndarray | None = None) -> dict[int, dict[int, int]]:
    """
    Compute frequency counts for each unique value in each attribute.
    
    Args:
        x: First categorical array of shape (n_samples, n_attributes) or (n_attributes,)
        y: Optional second categorical array for pairwise comparisons
        
    Returns:
        Dictionary mapping attribute index to a dictionary of {value: frequency}
        stored as numpy arrays for efficient computation
    """
    # Ensure we have 2D arrays
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if y is not None and y.ndim == 1:
        y = y[np.newaxis, :]
    
    # Combine data if y is provided
    if y is not None:
        combined_data = np.vstack([x, y])
    else:
        combined_data = x
    
    n_attributes = combined_data.shape[1]
    freq_dicts = {}
    
    for attr_idx in range(n_attributes):
        # Get values for this attribute, excluding missing values (-1)
        attr_values = combined_data[:, attr_idx]
        valid_values = attr_values[attr_values != -1]
        
        if len(valid_values) > 0:
            # Count frequencies for each unique value
            unique_vals, counts = np.unique(valid_values, return_counts=True)
            freq_dicts[attr_idx] = dict(zip(unique_vals.tolist(), counts.tolist()))
        else:
            # If all values are missing, create empty dict
            freq_dicts[attr_idx] = {}
    
    return freq_dicts


def compute_iof_scores(x: np.ndarray, y: np.ndarray, 
                      freq_dicts: dict[int, dict[int, int]]) -> float | np.ndarray:
    """
    Compute IOF (Inverse Occurrence Frequency) similarity scores between categorical arrays.
    
    For each attribute k:
    - Score = 1.0 if x_k == y_k (match)
    - Score = 1 / (1 + log10(f_k(x_k)) * log10(f_k(y_k))) if x_k != y_k (mismatch)
    - f_k(v) is the frequency of value v in attribute k
    
    Args:
        x: First categorical array
        y: Second categorical array
        freq_dicts: Dictionary mapping attribute index to frequency dictionaries
        
    Returns:
        Sum of IOF similarity scores across attributes (excluding missing value comparisons)
    """
    scores, flat = _flat_score_buffer(x, y)

    for attr_idx in range(x.shape[-1]):
        freq_dict = freq_dicts.get(attr_idx, {})
        if not freq_dict:
            # Skip attributes with no valid frequencies
            continue

        x_values, y_values, valid = _attribute_pair(x, y, attr_idx)
        matches = (x_values == y_values) & valid

        # Match: full credit
        flat[matches] += 1.0

        # Mismatch: 1 / (1 + log10(f_k(x_k)) * log10(f_k(y_k)))
        for idx in np.flatnonzero(valid & ~matches):
            freq_x = freq_dict.get(int(x_values[idx]), 0)
            freq_y = freq_dict.get(int(y_values[idx]), 0)
            if freq_x > 0 and freq_y > 0:
                mismatch_term = safe_log10(freq_x) * safe_log10(freq_y)
                flat[idx] += 1.0 / (1.0 + mismatch_term)

    return _restore_scalar(scores)
    


def compute_of_scores(x: np.ndarray, y: np.ndarray,
                     freq_dicts: dict[int, dict[int, int]]) -> float | np.ndarray:
    """
    Compute OF (Occurrence Frequency) similarity scores between categorical arrays.

    For each attribute k:
    - Score = 1.0 if x_k == y_k (match)
    - Score = 1 / (1 + log10(n_k/f_k(x_k)) * log10(n_k/f_k(y_k))) if x_k != y_k (mismatch)
    - n_k is the number of objects with a valid value for attribute k
    - f_k(v) is the frequency of value v in attribute k

    Source: Boriah, Chandola & Kumar (2008), via dos Santos & Zarate (2015) Eq. (18).

    n_k is derived from the supplied frequencies as sum(freq_dicts[k].values()),
    which keeps it consistent with whatever frequency data the caller provided and
    naturally excludes missing values.

    Note:
        n_k must be the object count, not the number of distinct values. Because
        f_k(v) <= n_k, log10(n_k/f_k(v)) >= 0, so the product of the two log terms
        is non-negative and the score stays within (0, 1] as the source requires
        ("ensuring that the similarity S_k remains in the range 0 <= S_k <= 1").
        Using the distinct-value count instead makes the log terms negative
        whenever a value occurs more often than there are distinct values, which
        pushes the score above 1.

    Args:
        x: First categorical array
        y: Second categorical array
        freq_dicts: Dictionary mapping attribute index to frequency dictionaries

    Returns:
        Sum of OF similarity scores across attributes (excluding missing value comparisons)
    """
    scores, flat = _flat_score_buffer(x, y)

    for attr_idx in range(x.shape[-1]):
        freq_dict = freq_dicts.get(attr_idx, {})
        if not freq_dict:
            # Skip attributes with no valid frequencies
            continue

        # Number of objects carrying a valid value for this attribute
        n_k = sum(freq_dict.values())
        if n_k <= 0:
            continue

        x_values, y_values, valid = _attribute_pair(x, y, attr_idx)
        matches = (x_values == y_values) & valid

        # Match: full credit
        flat[matches] += 1.0

        # Mismatch: 1 / (1 + log10(n_k / f_k(x_k)) * log10(n_k / f_k(y_k)))
        for idx in np.flatnonzero(valid & ~matches):
            freq_x = freq_dict.get(int(x_values[idx]), 0)
            freq_y = freq_dict.get(int(y_values[idx]), 0)
            if freq_x > 0 and freq_y > 0:
                mismatch_term = safe_log10(n_k / freq_x) * safe_log10(n_k / freq_y)
                flat[idx] += 1.0 / (1.0 + mismatch_term)

    return _restore_scalar(scores)
    

def compute_gower_similarity_scores(x: np.ndarray, y: np.ndarray,
                                    weights: np.ndarray | None = None) -> float | np.ndarray:
    """
    Compute Gower similarity scores between categorical arrays.
    
    For each attribute k:
    - Score = w_k * 1.0 if x_k == y_k (match)
    - Score = w_k * 0.0 if x_k != y_k (mismatch)
    - w_k is the weight for attribute k (default: 1.0)
    
    Args:
        x: First categorical array
        y: Second categorical array
        weights: Optional array of attribute weights. If None, all weights are 1.0.
        
    Returns:
        Sum of weighted Gower similarity scores across attributes (excluding missing value comparisons)
    """
    # Create masks for valid (non-missing) values
    valid_x = x != -1
    valid_y = y != -1
    valid_both = valid_x & valid_y
    
    # Initialize scores array based on dimensionality
    if x.ndim == 1:
        scores = np.zeros(1, dtype=np.float64)
        n_attributes = len(x)
    elif x.ndim == 2:
        scores = np.zeros(x.shape[0], dtype=np.float64)
        n_attributes = x.shape[1]
    else:
        # Handle broadcasting case (e.g., pairwise computation)
        result_shape = np.broadcast_shapes(x.shape[:-1], y.shape[:-1])
        scores = np.zeros(result_shape, dtype=np.float64)
        n_attributes = x.shape[-1]
    
    # Set default weights if not provided
    if weights is None:
        weights = np.ones(n_attributes, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    
    # Compute match mask
    matches = (x == y) & valid_both
    
    # Process each attribute with its weight
    if x.ndim == 1:
        # For 1D case, compute weighted matches directly
        for attr_idx in range(n_attributes):
            if matches[attr_idx]:
                scores[0] += weights[attr_idx]
    elif x.ndim == 2:
        # For 2D case, vectorize across samples
        for attr_idx in range(n_attributes):
            scores += matches[:, attr_idx] * weights[attr_idx]
    else:
        # For broadcasting case (pairwise)
        for attr_idx in range(n_attributes):
            scores += matches[..., attr_idx] * weights[attr_idx]
    
    # Return appropriate format
    if x.ndim == 1:
        return scores[0]
    else:
        return scores


def compute_attribute_probabilities(x: np.ndarray, y: np.ndarray | None = None) -> dict[int, dict[int, float]]:
    """
    Compute occurrence probabilities for each unique value in each attribute.
    
    Args:
        x: First categorical array of shape (n_samples, n_attributes) or (n_attributes,)
        y: Optional second categorical array for pairwise comparisons
        
    Returns:
        Dictionary mapping attribute index to a dictionary of {value: probability}
    """
    # Ensure we have 2D arrays
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if y is not None and y.ndim == 1:
        y = y[np.newaxis, :]
    
    # Combine data if y is provided
    if y is not None:
        combined_data = np.vstack([x, y])
    else:
        combined_data = x
    
    n_attributes = combined_data.shape[1]
    prob_dicts = {}
    
    for attr_idx in range(n_attributes):
        # Get values for this attribute, excluding missing values (-1)
        attr_values = combined_data[:, attr_idx]
        valid_values = attr_values[attr_values != -1]
        
        if len(valid_values) > 0:
            # Count frequencies for each unique value
            unique_vals, counts = np.unique(valid_values, return_counts=True)
            # Convert counts to probabilities
            probabilities = counts / len(valid_values)
            prob_dicts[attr_idx] = dict(zip(unique_vals.tolist(), probabilities.tolist()))
        else:
            # If all values are missing, create empty dict
            prob_dicts[attr_idx] = {}
    
    return prob_dicts


def compute_goodall_dissimilarity(value: int, freq_dict: dict[int, int]) -> float:
    """
    Compute Goodall dissimilarity D(x_ak) for a given value.
    
    D(x_ak) = Σ p_k²(s) for all s ∈ MSFVS(x_ak), with
    p_k²(s) = f_k(s) (f_k(s) - 1) / (N_k (N_k - 1))
    
    p_k²(s) is the probability that two records drawn without replacement both
    take the value s (Boriah, Chandola and Kumar, 2008; dos Santos and Zárate,
    2015, Eq. 7). MSFVS(x_ak) contains all values whose frequency is
    ≤ f_k(x_ak), and N_k is the number of valid values of the attribute. A
    value seen once contributes 0, so the sum is 0 when N_k < 2.
    
    Args:
        value: The categorical value
        freq_dict: Dictionary mapping values to their frequencies for this attribute
        
    Returns:
        Dissimilarity score (the probability of a pair of records agreeing on a
        value at most as frequent as this one)
    """
    if not freq_dict or value not in freq_dict:
        return 0.0
    
    n = sum(freq_dict.values())
    if n < 2:
        return 0.0
    
    f_value = freq_dict[value]
    pairs = sum(f * (f - 1) for f in freq_dict.values() if f <= f_value)
    return float(pairs) / (n * (n - 1))


def compute_goodall_scores(x: np.ndarray, y: np.ndarray, 
                          freq_dicts: dict[int, dict[int, int]]) -> float | np.ndarray:
    """
    Compute Goodall similarity scores between categorical arrays.
    
    For each attribute k:
    - Score = 1 - D(x_k) if x_k == y_k (match)
    - Score = 0 if x_k != y_k (mismatch)
    - D(x_k) is the Goodall dissimilarity for value x_k
    
    Args:
        x: First categorical array
        y: Second categorical array
        freq_dicts: Dictionary mapping attribute index to frequency dictionaries
        
    Returns:
        Sum of Goodall similarity scores across attributes (excluding missing value comparisons)
    """
    scores, flat = _flat_score_buffer(x, y)

    for attr_idx in range(x.shape[-1]):
        freq_dict = freq_dicts.get(attr_idx, {})
        if not freq_dict:
            # Skip attributes with no valid frequencies
            continue

        x_values, y_values, valid = _attribute_pair(x, y, attr_idx)
        dissimilarity = {value: compute_goodall_dissimilarity(value, freq_dict)
                         for value in freq_dict}

        # Only matches contribute; a mismatch scores 0.
        for idx in np.flatnonzero((x_values == y_values) & valid):
            flat[idx] += 1.0 - dissimilarity.get(int(x_values[idx]), 0.0)

    return _restore_scalar(scores)


def compute_gambaryan_scores(x: np.ndarray, y: np.ndarray, 
                            prob_dicts: dict[int, dict[int, float]]) -> float | np.ndarray:
    """
    Compute Gambaryan similarity scores between categorical arrays.
    
    For each attribute k:
    - Score = - [p_k(x_k) * log2(p_k(x_k)) + (1 - p_k(x_k)) * log2(1 - p_k(x_k))] if x_k == y_k (match)
    - Score = 0 if x_k != y_k (mismatch)
    - p_k(x_k) is the probability of value x_k in attribute k
    
    The score reaches maximum when probability is 0.5 and minimum when probability approaches 0 or 1.
    
    Args:
        x: First categorical array
        y: Second categorical array
        prob_dicts: Dictionary mapping attribute index to probability dictionaries
        
    Returns:
        Sum of Gambaryan similarity scores across attributes (excluding missing value comparisons)
    """
    scores, flat = _flat_score_buffer(x, y)

    for attr_idx in range(x.shape[-1]):
        prob_dict = prob_dicts.get(attr_idx, {})
        if not prob_dict:
            # Skip attributes with no valid probabilities
            continue

        x_values, y_values, valid = _attribute_pair(x, y, attr_idx)

        # Only matches contribute; mismatches score 0, as do p of exactly 0 or 1
        # (the binary entropy vanishes at both ends).
        for idx in np.flatnonzero((x_values == y_values) & valid):
            p = prob_dict.get(int(x_values[idx]), 0.0)
            if 0 < p < 1:
                flat[idx] += -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

    return _restore_scalar(scores)



def compute_lin_scores(x: np.ndarray, y: np.ndarray, 
                       prob_dicts: dict[int, dict[int, float]]) -> float | np.ndarray:
    """
    Compute Lin similarity scores between categorical arrays.
    
    For each attribute k:
    - Score = -2 log10 p_k(x_k) if x_k == y_k (match)
    - Score = -2 log10 (p_k(x_k) + p_k(y_k)) if x_k != y_k (mismatch)
    - p_k(v) is the probability of value v in attribute k
    
    Note: Lower scores indicate greater similarity (matches on rare values score lower).
    
    Args:
        x: First categorical array
        y: Second categorical array
        prob_dicts: Dictionary mapping attribute index to probability dictionaries
        
    Returns:
        Sum of Lin similarity scores across attributes (excluding missing value comparisons)
    """
    scores, flat = _flat_score_buffer(x, y)

    for attr_idx in range(x.shape[-1]):
        prob_dict = prob_dicts.get(attr_idx, {})
        if not prob_dict:
            # Skip attributes with no valid probabilities
            continue

        x_values, y_values, valid = _attribute_pair(x, y, attr_idx)

        for idx in np.flatnonzero(valid):
            p_x = prob_dict.get(int(x_values[idx]), 0.0)
            if x_values[idx] == y_values[idx]:
                # Match: S_k = -2 log10 p_k(x_k)
                total_prob = p_x
            else:
                # Mismatch: S_k = -2 log10 (p_k(x_k) + p_k(y_k))
                total_prob = p_x + prob_dict.get(int(y_values[idx]), 0.0)

            if total_prob > 0:
                flat[idx] += -2.0 * np.log10(total_prob)

    return _restore_scalar(scores)


def compute_lin_weights(x: np.ndarray, y: np.ndarray,
                        prob_dicts: dict[int, dict[int, float]]) -> float | np.ndarray:
    """
    Compute Lin normalization weights between categorical arrays.

    This is the denominator of the Lin similarity as defined by Boriah, Chandola
    & Kumar (2008):

        weight = sum_k -(log10 p_k(x_k) + log10 p_k(y_k))

    Dividing compute_lin_scores() by this weight yields a similarity in (0, 1]
    that equals exactly 1.0 when x == y. The leading minus sign matches the sign
    convention used by compute_lin_scores(), so the sign and the logarithm base
    cancel out of the ratio.

    Args:
        x: First categorical array
        y: Second categorical array
        prob_dicts: Dictionary mapping attribute index to probability dictionaries

    Returns:
        Sum of Lin weights across attributes (excluding missing value comparisons)
    """
    # Mirrors the shape handling of compute_lin_scores() exactly.
    weights, flat = _flat_score_buffer(x, y)

    for attr_idx in range(x.shape[-1]):
        prob_dict = prob_dicts.get(attr_idx, {})
        if not prob_dict:
            continue

        x_values, y_values, valid = _attribute_pair(x, y, attr_idx)

        for idx in np.flatnonzero(valid):
            p_x = prob_dict.get(int(x_values[idx]), 0.0)
            p_y = prob_dict.get(int(y_values[idx]), 0.0)
            if p_x > 0 and p_y > 0:
                flat[idx] += -(np.log10(p_x) + np.log10(p_y))

    return _restore_scalar(weights)


def compute_smirnov_scores(x: np.ndarray, y: np.ndarray,
                          freq_dicts: dict[int, dict[int, int]]) -> float | np.ndarray:
    r"""
    Compute Smirnov similarity scores between categorical arrays.
    
    The Smirnov measure considers both the frequency of attribute values and the
    distribution of other values from the same attribute.
    
    For each attribute k:
    - Match case (x_k == y_k):
      S_k = 2 + ((m - f_k(x_k)) / f_k(x_k)) + Σ[f_k(s) / (m - f_k(s))] for s ∈ {x_k \ x_k}
    - Mismatch case (x_k != y_k):
      S_k = Σ[f_k(s) / (m - f_k(s))] for s ∈ {x_k \ {x_k, y_k}}
    
    where:
    - m is the total number of samples
    - f_k(v) is the frequency of value v in attribute k
    
    Args:
        x: First categorical array
        y: Second categorical array
        freq_dicts: Dictionary mapping attribute index to frequency dictionaries
        
    Returns:
        Sum of Smirnov similarity scores across attributes (excluding missing value comparisons)
    """
    scores, flat = _flat_score_buffer(x, y)

    for attr_idx in range(x.shape[-1]):
        freq_dict = freq_dicts.get(attr_idx, {})
        if not freq_dict:
            # Skip attributes with no valid frequencies
            continue

        m = sum(freq_dict.values())
        if m == 0:
            continue

        def other_value_term(freq: int) -> float:
            """Contribution f_k(s) / (m - f_k(s)), zero if s spans every sample."""
            return freq / (m - freq) if freq > 0 and m - freq > 0 else 0.0

        # Summed over every value of the attribute; the per-comparison terms
        # below subtract back the values the definition excludes.
        # sum() rather than a manual loop: since CPython 3.12 it accumulates
        # floats with Neumaier compensation, which is exactly right for a term
        # that can span several orders of magnitude across a skewed attribute.
        common_sum = sum(other_value_term(freq) for freq in freq_dict.values())

        x_values, y_values, valid = _attribute_pair(x, y, attr_idx)

        for idx in np.flatnonzero(valid):
            freq_x = freq_dict.get(int(x_values[idx]), 0)

            if x_values[idx] == y_values[idx]:
                # Match: 2 + (m - f_k(x_k)) / f_k(x_k) + sum over s != x_k
                if freq_x > 0:
                    match_term = 2.0 + (m - freq_x) / freq_x
                    flat[idx] += match_term + (common_sum - other_value_term(freq_x))
            else:
                # Mismatch: sum over s outside {x_k, y_k}
                freq_y = freq_dict.get(int(y_values[idx]), 0)
                flat[idx] += (common_sum - other_value_term(freq_x)
                              - other_value_term(freq_y))

    return _restore_scalar(scores)