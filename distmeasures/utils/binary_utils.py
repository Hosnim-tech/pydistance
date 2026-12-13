# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Binary data utility functions for distance calculations - Updated with generic safe division"""

import numpy as np
import warnings


def validate_binary_data(x: np.ndarray) -> None:
    """
    Validate that input contains only binary values (0 and 1).
    
    Args:
        x: Input array to validate
        
    Raises:
        ValueError: If array contains non-binary values
        TypeError: If array is not numeric
    """
    # Booleans count. They are the natural way to write binary data, and the
    # representation this family converts to anyway - to_bool_array is the next
    # thing that runs - so rejecting them meant refusing the one dtype the
    # metrics actually compute in.
    if not (np.issubdtype(x.dtype, np.number) or np.issubdtype(x.dtype, np.bool_)):
        raise TypeError("Binary data must be numeric")
    
    # Faster binary validation without sorting
    if not np.all((x == 0) | (x == 1)):
        raise ValueError("Binary data must contain only 0 and 1 values")


def check_empty_inputs(x: np.ndarray, y: np.ndarray | None = None) -> bool:
    """
    Check if inputs are empty and warn user, returning NaN for empty cases.
    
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


def to_binary(x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Convert numeric data to binary using threshold.
    
    Args:
        x: Input array
        threshold: Threshold for binarization (values >= threshold become 1)
        
    Returns:
        Binary array (0s and 1s)
    """
    return (x >= threshold).astype(np.uint8)


def _sum_along_last_axis(x: np.ndarray) -> int | np.ndarray:
    if x.ndim == 1:
        return np.sum(x)
    elif x.ndim == 2:
        return np.sum(x, axis=1)
    else:
        return np.sum(x, axis=-1)


def compute_binary_intersections(x: np.ndarray, y: np.ndarray) -> int | np.ndarray:
    """
    Compute binary intersection (AND operation) counts efficiently.
    
    For binary vectors, intersection = sum of element-wise AND operation.
    
    Args:
        x: First binary array
        y: Second binary array
        
    Returns:
        Intersection count(s)
    """
    x_bool = x.astype(bool, copy=False)
    y_bool = y.astype(bool, copy=False)
    intersection = x_bool & y_bool
    return _sum_along_last_axis(intersection)


def compute_binary_unions(x: np.ndarray, y: np.ndarray) -> int | np.ndarray:
    """
    Compute binary union (OR operation) counts efficiently.
    
    For binary vectors, union = sum of element-wise OR operation.
    
    Args:
        x: First binary array  
        y: Second binary array
        
    Returns:
        Union count(s)
    """
    x_bool = x.astype(bool, copy=False)
    y_bool = y.astype(bool, copy=False)
    union = x_bool | y_bool
    return _sum_along_last_axis(union)


def compute_binary_differences(x: np.ndarray, y: np.ndarray) -> int | np.ndarray:
    """
    Compute binary symmetric difference (XOR operation) counts efficiently.
    
    For binary vectors, symmetric difference = sum of element-wise XOR operation.
    
    Args:
        x: First binary array
        y: Second binary array
        
    Returns:
        Symmetric difference count(s)
    """
    x_bool = x.astype(bool, copy=False)
    y_bool = y.astype(bool, copy=False)
    diff = x_bool ^ y_bool
    return _sum_along_last_axis(diff)


def compute_binary_matches(x: np.ndarray, y: np.ndarray) -> int | np.ndarray:
    """
    Compute binary matches (both 0 and 1 matches) efficiently.
    
    For binary vectors, matches = sum of element-wise equality operation.
    
    Args:
        x: First binary array
        y: Second binary array
        
    Returns:
        Match count(s)
    """
    x_bool = x.astype(bool, copy=False)
    y_bool = y.astype(bool, copy=False)
    matches = x_bool == y_bool
    return _sum_along_last_axis(matches)


def compute_binary_cardinalities(x: np.ndarray) -> int | np.ndarray:
    """
    Compute cardinality (number of 1s) for binary data efficiently.
    
    Args:
        x: Binary array
        
    Returns:
        Cardinality count(s)
    """
    x_bool = x.astype(bool, copy=False)
    return _sum_along_last_axis(x_bool)

def binary_contingency_matrix(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2x2 contingency tables for arrays of binary vectors efficiently.
    Always returns arrays (never scalars) for consistency.
    """
    x = x.astype(np.uint8, copy=False)
    y = y.astype(np.uint8, copy=False)

    # Ensure at least 2D shape
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if y.ndim == 1:
        y = y[np.newaxis, :]

    # Vectorized computation
    a = np.sum(x * y, axis=1, dtype=np.int64)
    sum_x = np.sum(x, axis=1, dtype=np.int64)
    sum_y = np.sum(y, axis=1, dtype=np.int64)
    b = sum_x - a
    c = sum_y - a
    d = x.shape[1] - a - b - c

    # asarray on each: the counts are numpy integers for a single pair and
    # arrays for a stack, and every caller treats all four the same way.
    return np.asarray(a), np.asarray(b), np.asarray(c), np.asarray(d)

def validate_binary_shapes_for_similarity(x: np.ndarray, y: np.ndarray) -> None:
    """
    Validate that binary arrays have compatible shapes for similarity computation.
    
    Args:
        x: First binary array
        y: Second binary array
        
    Raises:
        ValueError: If shapes are incompatible
    """
    if x.shape != y.shape:
        raise ValueError(f"Binary arrays must have same shape: {x.shape} != {y.shape}")


def to_bool_array(x: np.ndarray) -> np.ndarray:
    """
    Optimize binary array for faster bitwise operations.
    
    Converts to boolean dtype for optimal performance in bitwise operations.
    
    Args:
        x: Binary array (0s and 1s)
        
    Returns:
        Optimized boolean array
    """
    return x.astype(bool, copy=False)