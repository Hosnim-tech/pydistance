# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Utility functions for distribution-based metrics (KL divergence, JS distance, etc.)"""

import numpy as np
import warnings


def validate_distribution(arr: np.ndarray, 
                         tolerance: float = 1e-6,
                         name: str = "distribution") -> None:
    """
    Validate that array represents valid probability distribution(s).
    
    Checks:
    1. All values are non-negative
    2. Each distribution sums to 1 (within tolerance)
    
    Args:
        arr: Array to validate (1D for single distribution, 2D for multiple)
        tolerance: Tolerance for sum-to-one check (default: 1e-6)
        name: Name of the distribution for error messages (default: "distribution")
        
    Raises:
        ValueError: If array contains negative values or doesn't sum to 1
        
    Examples:
        >>> validate_distribution(np.array([0.5, 0.3, 0.2]))  # Valid
        >>> validate_distribution(np.array([0.5, 0.6]))  # Raises ValueError (sum > 1)
        >>> validate_distribution(np.array([-0.1, 1.1]))  # Raises ValueError (negative)
    """
    if np.any(arr < 0):
        raise ValueError(f"{name} must contain only non-negative values. "
                        f"Found negative values at indices: {np.where(arr < 0)[0]}")
    
    # Check sum for each distribution
    if arr.ndim == 1:
        total = np.sum(arr)
        if not np.isclose(total, 1.0, atol=tolerance):
            raise ValueError(f"{name} must sum to 1.0, got {total:.10f}. "
                           f"No distribution metric takes a normalize argument; convert the "
                           f"input first with "
                           f"distmeasures.utils.normalize_distribution().")
    elif arr.ndim == 2:
        totals = np.sum(arr, axis=1)
        invalid_indices = np.where(~np.isclose(totals, 1.0, atol=tolerance))[0]
        if len(invalid_indices) > 0:
            raise ValueError(f"{name} rows must sum to 1.0. "
                           f"Invalid rows at indices {invalid_indices}: sums = {totals[invalid_indices]}. "
                           f"No distribution metric takes a normalize argument; convert the "
                           f"input first with "
                           f"distmeasures.utils.normalize_distribution().")
    else:
        raise ValueError(f"{name} must be 1D or 2D array, got shape {arr.shape}")


def normalize_distribution(arr: np.ndarray | list, 
                          axis: int | None = None,
                          epsilon: float = 0.0) -> np.ndarray:
    """
    Normalize array to probability distribution(s).
    
    Converts raw counts/values to probabilities that sum to 1.
    Handles zero-sum cases by returning uniform distribution.
    
    Args:
        arr: Input array (counts or unnormalized probabilities)
        axis: Axis along which to normalize (None for 1D, 1 for row-wise in 2D)
        epsilon: Small value to add before normalization for smoothing (default: 0.0)
        
    Returns:
        Normalized probability distribution(s)
        
    Raises:
        ValueError: If array contains negative values
        
    Examples:
        >>> normalize_distribution([50, 30, 20])
        array([0.5, 0.3, 0.2])
        
        >>> normalize_distribution([[10, 20], [30, 10]])
        array([[0.33333333, 0.66666667],
               [0.75      , 0.25      ]])
        
        >>> # With smoothing
        >>> normalize_distribution([100, 0, 0], epsilon=1e-10)
        array([1.00000000e+00, 1.00000000e-12, 1.00000000e-12])
    """
    arr = np.asarray(arr, dtype=float)
    
    if np.any(arr < 0):
        raise ValueError("Cannot normalize array with negative values. "
                        "All values must be non-negative.")
    
    # Add epsilon smoothing if requested
    if epsilon > 0:
        arr = arr + epsilon
    
    # Handle different dimensions
    if arr.ndim == 1:
        total = np.sum(arr)
        if total == 0:
            warnings.warn("Sum is zero, returning uniform distribution", UserWarning)
            return np.ones_like(arr) / len(arr)
        return arr / total
    
    elif arr.ndim == 2:
        if axis is None:
            axis = 1  # Default to row-wise normalization
        
        totals = np.sum(arr, axis=axis, keepdims=True)
        
        # Handle zero-sum rows/columns
        zero_mask = (totals == 0).flatten()
        if np.any(zero_mask):
            warnings.warn(f"Found {np.sum(zero_mask)} zero-sum distributions, "
                        f"replacing with uniform distributions", UserWarning)
            
            # Create result array
            result = np.zeros_like(arr)
            
            # Normalize non-zero distributions
            if axis == 1:
                result[~zero_mask] = arr[~zero_mask] / totals[~zero_mask]
                # Set uniform for zero-sum rows
                n_features = arr.shape[1]
                result[zero_mask] = 1.0 / n_features
            else:  # axis == 0
                result[:, ~zero_mask] = arr[:, ~zero_mask] / totals[:, ~zero_mask]
                # Set uniform for zero-sum columns
                n_samples = arr.shape[0]
                result[:, zero_mask] = 1.0 / n_samples
            
            return result
        
        return arr / totals
    
    else:
        raise ValueError(f"Only 1D and 2D arrays supported, got shape {arr.shape}")


def add_smoothing(arr: np.ndarray | list, 
                 epsilon: float = 1e-10,
                 method: str = 'additive') -> np.ndarray:
    """
    Add smoothing to distribution to avoid zero probabilities.
    
    Args:
        arr: Input distribution (should already be normalized or will be normalized)
        epsilon: Smoothing parameter (default: 1e-10)
        method: Smoothing method - 'additive' or 'laplace' (default: 'additive')
            - 'additive': Add epsilon to all values, then renormalize
            - 'laplace': Add epsilon * ones, then renormalize (Laplace smoothing)
        
    Returns:
        Smoothed probability distribution
        
    Examples:
        >>> add_smoothing([0.5, 0.5, 0.0], epsilon=1e-10)
        array([0.5, 0.5, 1e-10])  # (after renormalization)
        
        >>> add_smoothing([1.0, 0.0], epsilon=0.1, method='laplace')
        array([0.91666667, 0.08333333])
    """
    arr = np.asarray(arr, dtype=float)
    
    if method == 'additive':
        smoothed = arr + epsilon
    elif method == 'laplace':
        # Add epsilon to all elements (Laplace/additive smoothing)
        smoothed = arr + epsilon
    else:
        raise ValueError(f"Unknown smoothing method: {method}. Use 'additive' or 'laplace'.")
    
    # Renormalize
    return normalize_distribution(smoothed)


def validate_distribution_pair(p: np.ndarray, 
                               q: np.ndarray,
                               tolerance: float = 1e-6) -> None:
    """
    Validate a pair of distributions for metric computation.
    
    Args:
        p: First distribution
        q: Second distribution
        tolerance: Tolerance for validation checks
        
    Raises:
        ValueError: If distributions are invalid or incompatible shapes
    """
    # Validate individual distributions
    validate_distribution(p, tolerance=tolerance, name="P")
    validate_distribution(q, tolerance=tolerance, name="Q")
    
    # Check shape compatibility
    if p.shape != q.shape:
        raise ValueError(f"Distribution shapes must match: P={p.shape}, Q={q.shape}")


def safe_log_ratio(p: np.ndarray, 
                   q: np.ndarray,
                   base: str = 'e') -> np.ndarray:
    """
    Safely compute log(p/q) handling edge cases for distribution metrics.
    
    Handles:
    - p=0, q=0: returns 0 (no contribution)
    - p>0, q=0: returns +inf (infinite divergence)
    - p=0, q>0: returns 0 (no contribution from p)
    - p>0, q>0: returns log(p/q)
    
    Args:
        p: Numerator distribution (any shape)
        q: Denominator distribution (same shape as p)
        base: Logarithm base - 'e' (natural), '2', or '10'
        
    Returns:
        Array of log(p/q) values with proper edge case handling
        
    Examples:
        >>> p = np.array([0.5, 0.0, 0.5])
        >>> q = np.array([0.3, 0.2, 0.0])
        >>> safe_log_ratio(p, q)
        array([0.51082562, 0.        ,        inf])
    """
    # Ensure float type for result
    result = np.zeros_like(p, dtype=float)
    
    # Case 1: p > 0 and q > 0 - normal computation
    valid_mask = (p > 0) & (q > 0)
    
    # Compute ratio where both are positive
    with np.errstate(divide='ignore', invalid='ignore'):
        if base == 'e':
            ratio = np.where(valid_mask, p / q, 1.0)
            result = np.where(valid_mask, np.log(ratio), 0.0)
        elif base == '2':
            ratio = np.where(valid_mask, p / q, 1.0)
            result = np.where(valid_mask, np.log2(ratio), 0.0)
        elif base == '10':
            ratio = np.where(valid_mask, p / q, 1.0)
            result = np.where(valid_mask, np.log10(ratio), 0.0)
        else:
            raise ValueError(f"Unknown base: {base}. Use 'e', '2', or '10'.")
    
    # Case 2: p > 0 and q = 0 - infinite divergence
    infinite_mask = (p > 0) & (q == 0)
    result = np.where(infinite_mask, np.inf, result)
    
    # Case 3: p = 0 - contributes 0 (already set to 0)
    
    return result


def is_valid_distribution(arr: np.ndarray, 
                         tolerance: float = 1e-6) -> bool:
    """
    Check if array is a valid probability distribution without raising errors.
    
    Args:
        arr: Array to check
        tolerance: Tolerance for sum-to-one check
        
    Returns:
        True if valid distribution, False otherwise
        
    Examples:
        >>> is_valid_distribution(np.array([0.5, 0.3, 0.2]))
        True
        
        >>> is_valid_distribution(np.array([0.5, 0.6]))
        False
        
        >>> is_valid_distribution(np.array([-0.1, 1.1]))
        False
    """
    try:
        validate_distribution(arr, tolerance=tolerance)
        return True
    except ValueError:
        return False


def compute_distribution_summary(arr: np.ndarray) -> dict:
    """
    Compute summary statistics for distribution validation and debugging.
    
    Args:
        arr: Distribution array (1D or 2D)
        
    Returns:
        Dictionary with summary statistics
        
    Examples:
        >>> dist = np.array([0.5, 0.3, 0.2])
        >>> summary = compute_distribution_summary(dist)
        >>> summary['sum']
        1.0
        >>> summary['has_negatives']
        False
    """
    return {
        'shape': arr.shape,
        'sum': np.sum(arr) if arr.ndim == 1 else np.sum(arr, axis=1),
        'min': np.min(arr),
        'max': np.max(arr),
        'has_negatives': np.any(arr < 0),
        'has_zeros': np.any(arr == 0),
        'n_zeros': np.sum(arr == 0),
        'is_valid': is_valid_distribution(arr) if arr.ndim == 1 else None
    }


def compute_bhattacharyya_coefficient(p: np.ndarray, 
                                     q: np.ndarray) -> float:
    """
    Compute the Bhattacharyya coefficient between two distributions.
    
    The Bhattacharyya coefficient measures the overlap between two probability
    distributions:
    
    BC(P, Q) = Σ sqrt(p_i * q_i)
    
    Args:
        p: First probability distribution (1D array)
        q: Second probability distribution (1D array, same shape as p)
        
    Returns:
        Bhattacharyya coefficient in range [0, 1]
        - BC = 1: Identical distributions
        - BC = 0: No overlap (disjoint distributions)
        
    Examples:
        >>> p = np.array([0.5, 0.3, 0.2])
        >>> q = np.array([0.5, 0.3, 0.2])
        >>> compute_bhattacharyya_coefficient(p, q)
        1.0
        
        >>> p = np.array([1.0, 0.0, 0.0])
        >>> q = np.array([0.0, 0.5, 0.5])
        >>> compute_bhattacharyya_coefficient(p, q)
        0.0
        
        >>> p = np.array([0.6, 0.3, 0.1])
        >>> q = np.array([0.4, 0.4, 0.2])
        >>> compute_bhattacharyya_coefficient(p, q)
        0.989...
    """
    if p.shape != q.shape:
        raise ValueError(f"Distribution shapes must match: p={p.shape}, q={q.shape}")
    
    # Compute element-wise product and take square root
    sqrt_product = np.sqrt(p * q)
    
    # Sum to get Bhattacharyya coefficient
    bc = np.sum(sqrt_product)
    
    return float(bc)


_EXCLUDED_TERMS_WARNING = (
    "Some positions were excluded because only one distribution has mass there "
    "(min(p, q) = 0), so this result understates the difference. Two "
    "distributions with no support in common are excluded entirely and score 0, "
    "the same as two identical ones. Add a small amount to every bin - see "
    "distmeasures.io.add_smoothing - to compare them on a common support."
)


def _warn_if_terms_excluded(excluded: np.ndarray) -> None:
    """Warn once per call when the min-denominator convention drops terms.

    The exclusion is deliberate and documented on both Vicis measures, but it
    is invisible in the answer: the value simply comes back smaller, and for
    disjoint inputs it comes back as 0. Saying so at the point it happens is
    what stops a caller reading that 0 as agreement.
    """
    if np.any(excluded):
        warnings.warn(_EXCLUDED_TERMS_WARNING, UserWarning, stacklevel=3)


def safe_ratio_with_min(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    Compute |p - q| / min(p, q) safely, skipping terms where min(p, q) = 0.


    This version always skips zero terms (min(p, q) == 0) instead of handling them
    with epsilon or max penalties. Such terms contribute nothing to the result.


    Args:
    p: First distribution (any shape)
    q: Second distribution (same shape as p)


    Returns:
    Array of |p - q| / min(p, q) values, skipping zero-denominator terms.


    Example:
    >>> p = np.array([0.5, 0.0, 0.3])
    >>> q = np.array([0.3, 0.2, 0.0])
    >>> safe_ratio_with_min(p, q)
    array([0.66666667, 0. , 0. ])
    """
    min_pq = np.minimum(p, q)
    abs_diff = np.abs(p - q)
    result = np.zeros_like(abs_diff)
    valid_mask = min_pq > 0
    result[valid_mask] = abs_diff[valid_mask] / min_pq[valid_mask]
    # Only positions where the two disagree are worth reporting: p = q = 0 is
    # genuine agreement and contributes nothing either way.
    _warn_if_terms_excluded(~valid_mask & (abs_diff > 0))
    return result


def safe_chi_square_ratio(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    Compute (p - q)² / min(p, q)² safely, skipping terms where min(p, q) = 0.
    
    This function computes the squared relative difference scaled by the squared
    minimum probability. Terms where min(p, q) = 0 are skipped (contribute 0).
    
    Args:
        p: First distribution (any shape)
        q: Second distribution (same shape as p)
        
    Returns:
        Array of (p - q)² / min(p, q)² values, skipping zero-denominator terms
        
    Examples:
        >>> p = np.array([0.5, 0.0, 0.3])
        >>> q = np.array([0.3, 0.2, 0.0])
        >>> safe_chi_square_ratio(p, q)
        array([0.44444444, 0.        , 0.        ])
    """
    min_pq = np.minimum(p, q)
    squared_diff = (p - q) ** 2
    result = np.zeros_like(squared_diff)
    
    # Only compute where min(p, q) > 0
    valid_mask = min_pq > 0
    result[valid_mask] = squared_diff[valid_mask] / (min_pq[valid_mask] ** 2)
    _warn_if_terms_excluded(~valid_mask & (squared_diff > 0))
    
    return result