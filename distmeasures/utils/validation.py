# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Validation utility functions for distance calculations."""

import numpy as np


def validate_axis(axis: int) -> None:
    """
    Validate that axis parameter is either 0 or 1.
    
    Args:
        axis: Axis parameter to validate
        
    Raises:
        ValueError: If axis is not 0 or 1
    """
    if axis not in (0, 1):
        raise ValueError(f"Axis must be 0 or 1, got {axis}")


def validate_vectors(x: np.ndarray, y: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Validate and ensure compatible vector shapes for given axis."""
    validate_axis(axis)
    
    if axis == 0:
        # Operating on rows (points), so the feature count must agree. That is
        # the last axis whether the input is a single vector or a stack, which
        # collapses the four 1-D/2-D combinations into one comparison. Inputs of
        # higher rank are left to the caller, as before.
        if x.ndim <= 2 and y.ndim <= 2 and x.shape[-1] != y.shape[-1]:
            label = "Vector length" if x.ndim == 1 and y.ndim == 1 else "Feature dimension"
            raise ValueError(f"{label} mismatch: {x.shape[-1]} vs {y.shape[-1]}")
    else:  # axis == 1
        # Operating on columns (features), so the sample count must agree.
        if x.ndim == 2 and y.ndim == 2:
            if x.shape[0] != y.shape[0]:
                raise ValueError(f"Sample dimension mismatch: {x.shape[0]} vs {y.shape[0]}")
        elif x.ndim == 1 and y.ndim == 1:
            # One sample each, so there is no sample count to reconcile - but
            # the two are still compared element by element, and that needs the
            # same length here as it does on axis 0. Without this the mismatch
            # surfaced from np.dot instead, as "shapes (3,) and (2,) not
            # aligned", for the three metrics that do not re-check it
            # themselves.
            if x.shape[-1] != y.shape[-1]:
                raise ValueError(
                    f"Vector length mismatch: {x.shape[-1]} vs {y.shape[-1]}"
                )
        else:
            # Any other combination cannot be aligned column-wise.
            raise ValueError(f"Incompatible dimensions for axis=1: {x.shape} vs {y.shape}")

    return x, y


def validate_point_to_array_dimensions(point: np.ndarray, array: np.ndarray) -> None:
    """
    Validate dimensions for point-to-array computations.
    
    Args:
        point: Point array (must be 1-dimensional)
        array: Array of points (must be 2-dimensional)
        
    Raises:
        ValueError: If dimensions are invalid or incompatible
    """
    if point.ndim != 1:
        raise ValueError("Point must be 1-dimensional")
    if array.ndim != 2:
        raise ValueError("Array must be 2-dimensional")
    if point.shape[0] != array.shape[1]:
        raise ValueError(f"Dimension mismatch: {point.shape[0]} vs {array.shape[1]}")


def validate_array_shapes(x: np.ndarray, y: np.ndarray) -> None:
    """
    Validate that two arrays have matching shapes.
    
    Args:
        x: First array
        y: Second array
        
    Raises:
        ValueError: If arrays have different shapes
    """
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {y.shape}")


def validate_non_negative(arr: np.ndarray, distance_name: str) -> None:
    """
    Validate that array contains only non-negative values.
    
    Args:
        arr: Array to validate
        distance_name: Name of the distance metric (for error message)
        
    Raises:
        ValueError: If array contains negative values
    """
    if np.any(arr < 0):
        raise ValueError(f"{distance_name} distance requires non-negative values")