# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Angular utility functions for distance calculations."""

from typing import Any

import numpy as np
from .math_utils import safe_divide


def dot_product(x: np.ndarray, y: np.ndarray) -> float | np.ndarray:
    """
    Compute dot product between vectors or arrays of vectors.
    
    Args:
        x: First input array
        y: Second input array
        
    Returns:
        Dot product(s) as float or array
    """
    if x.ndim == 1 and y.ndim == 1:
        # Vector-to-vector
        return np.dot(x, y)
    elif x.ndim == 1 and y.ndim == 2:
        # Vector-to-array: x · each row of y
        return np.dot(y, x)
    elif x.ndim == 2 and y.ndim == 1:
        # Array-to-vector: each row of x · y
        return np.dot(x, y)
    elif x.ndim == 2 and y.ndim == 2:
        # Array-to-array: element-wise dot products
        return np.sum(x * y, axis=1)
    else:
        raise ValueError(f"Unsupported input dimensions: {x.shape} vs {y.shape}")


def center_vectors(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray | tuple:
    """
    Center vectors by subtracting their means.
    
    This utility function centers vectors by subtracting their respective means,
    which is the key preprocessing step for Pearson correlation and other 
    mean-centered similarity metrics.
    
    Args:
        x: First input array
        y: Second input array (optional, if None only x is centered)
        
    Returns:
        Centered vector(s). If y is None, returns only centered x.
        Otherwise returns tuple of (centered_x, centered_y).
        
    Notes:
        - For 1D arrays, computes global mean
        - For 2D arrays, computes mean along axis 1 (row-wise means)
        - Handles constant vectors (zero variance) gracefully
    """
    if x.ndim == 1:
        # Vector case - subtract scalar mean
        x_centered = x - np.mean(x)
    else:
        # Array case - subtract row-wise means
        x_means = np.mean(x, axis=1, keepdims=True)
        x_centered = x - x_means
    
    if y is None:
        return x_centered
    
    if y.ndim == 1:
        # Vector case - subtract scalar mean
        y_centered = y - np.mean(y)
    else:
        # Array case - subtract row-wise means
        y_means = np.mean(y, axis=1, keepdims=True)
        y_centered = y - y_means
    
    return x_centered, y_centered


def center_pairwise_vectors(x: np.ndarray) -> np.ndarray:
    """
    Center vectors for pairwise computation.
    
    Centers each vector (row) by subtracting its mean. This is used
    for efficient pairwise computations of mean-centered similarity metrics
    like Pearson correlation.
    
    Args:
        x: Input data of shape (n_samples, n_features)
        
    Returns:
        Mean-centered data of shape (n_samples, n_features)
    """
    means = np.mean(x, axis=1, keepdims=True)
    return x - means


def rescale_for_norm(v: np.ndarray, axis: int | None = None) -> np.ndarray:
    """
    Divide each vector by its largest element so that squaring cannot overflow.

    np.linalg.norm forms sum(v*v), which puts the usable range of a norm at
    roughly the square root of the range of a double. A vector of 1e-200
    squares to zero and its norm comes back as 0; a vector of 1e200 squares to
    infinity. Neither is a property of the direction, which is perfectly well
    defined at both magnitudes - and the underflow is the dangerous one, since
    a zero norm takes the zero-vector path and reports a similarity of 0.0,
    indistinguishable from a genuinely orthogonal pair.

    Cosine similarity and vector normalisation are both scale-invariant, so
    dividing each vector through by its own largest element changes nothing
    about the answer while keeping every intermediate in range.

    Args:
        v: Vector or array of vectors
        axis: Axis along which each vector lies, for 2-D input. None treats a
              1-D input as one vector and a 2-D input as rows.

    Returns:
        The input scaled per vector. All-zero vectors, and any carrying a
        non-finite value, are returned untouched so they still reach the
        zero-vector and NaN paths they did before.
    """
    if v.ndim == 1:
        scale = np.max(np.abs(v)) if v.size else 0.0
        # <= rather than ==, though scale is a maximum of absolute values and
        # so cannot be negative: the two are equivalent here, and the
        # inequality says "no usable scale" without reading as a test for
        # exact float equality.
        if not np.isfinite(scale) or scale <= 0.0:
            return v
        return v / scale

    if v.ndim != 2:
        # Anything else is passed through untouched, so the shape rejection
        # stays where it was - in dot_product, which runs next and names both
        # shapes in its message.
        return v

    reduce_axis = 1 if axis is None else axis
    scale = np.max(np.abs(v), axis=reduce_axis, keepdims=True)
    usable = np.isfinite(scale) & (scale > 0.0)
    return np.divide(v, scale,
                     out=np.array(v, dtype=np.float64, copy=True),
                     where=usable)


# An infinity makes the norm infinite and the cosine inf/inf. The result is
# NaN, as documented, and numpy's "invalid value" warning on the way to it
# says nothing the NaN does not.
@np.errstate(invalid='ignore')
def safe_cosine_similarity(x: np.ndarray, y: np.ndarray,
                                   clip_range: tuple = (-1.0, 1.0)) -> float | np.ndarray:
    """
    Compute cosine similarity with enhanced numerical stability for angular distance.
    
    This enhanced version provides better precision for edge cases that are critical
    for angular distance calculations, particularly when the result should be exactly
    -1, 0, or 1.
    
    Args:
        x: First input array
        y: Second input array
        clip_range: Range to clip results for numerical stability
        
    Returns:
        Cosine similarity(ies) with enhanced precision for edge cases
    """
    # Rescale before anything is squared. Cosine is scale-invariant, so this
    # does not change the answer inside the range the norms already handled,
    # and outside it turns a NaN or a silent 0.0 into the right number.
    x = rescale_for_norm(x)
    y = rescale_for_norm(y)

    # Compute dot products
    dot_products = dot_product(x, y)

    # Compute norms
    if x.ndim == 1 and y.ndim == 1:
        # Vector-to-vector case
        norm_x = np.linalg.norm(x)
        norm_y = np.linalg.norm(y)
        denominators = norm_x * norm_y
    elif x.ndim == 1 and y.ndim == 2:
        # Vector-to-array case
        norm_x = np.linalg.norm(x)
        norms_y = np.linalg.norm(y, axis=1)
        denominators = norm_x * norms_y
    elif x.ndim == 2 and y.ndim == 1:
        # Array-to-vector case
        norms_x = np.linalg.norm(x, axis=1)
        norm_y = np.linalg.norm(y)
        denominators = norms_x * norm_y
    else:
        # Array-to-array case. Not guarded further: dot_product above accepts
        # exactly these four combinations and raises on anything else, with
        # this same message, so nothing but 2-D against 2-D arrives here.
        norms_x = np.linalg.norm(x, axis=1)
        norms_y = np.linalg.norm(y, axis=1)
        denominators = norms_x * norms_y
    
    # A zero vector has no direction, so its cosine with anything is
    # undefined: NaN, as in scipy, rather than a 0.0 that reads as "orthogonal".
    similarities = safe_divide(dot_products, denominators, zero_value=np.nan)
    
    # Enhanced precision corrections with tighter tolerance for better accuracy
    tolerance = 1e-12  # Tighter tolerance for better precision
    
    # Check for parallel vectors (cosine similarity should be exactly 1 or -1)
    if isinstance(similarities, np.ndarray):
        # For arrays, check each similarity
        corrected = similarities.copy()
        
        # Parallel vectors (same direction): similarity very close to 1
        parallel_mask = (similarities > 1.0 - tolerance) & (similarities <= 1.0 + tolerance)
        corrected[parallel_mask] = 1.0
        
        # Anti-parallel vectors (opposite direction): similarity very close to -1  
        antiparallel_mask = (similarities < -1.0 + tolerance) & (similarities >= -1.0 - tolerance)
        corrected[antiparallel_mask] = -1.0
        
        # Orthogonal vectors: similarity very close to 0
        orthogonal_mask = np.abs(similarities) <= tolerance
        corrected[orthogonal_mask] = 0.0
        
        similarities = corrected
    else:
        # Scalar case with improved logic
        if similarities > 1.0 - tolerance and similarities <= 1.0 + tolerance:
            similarities = 1.0
        elif similarities < -1.0 + tolerance and similarities >= -1.0 - tolerance:
            similarities = -1.0
        elif abs(similarities) <= tolerance:
            similarities = 0.0
    
    # Final clipping for numerical stability - this now serves as a safety net
    if isinstance(similarities, np.ndarray):
        # Apply stricter clipping to ensure exact bounds
        similarities = np.clip(similarities, clip_range[0], clip_range[1])
        # Round values very close to the bounds
        similarities[similarities > 1.0 - 1e-15] = 1.0
        similarities[similarities < -1.0 + 1e-15] = -1.0
        return similarities
    else:
        clipped = float(np.clip(similarities, clip_range[0], clip_range[1]))
        # Round values very close to the bounds
        if clipped > 1.0 - 1e-15:
            return 1.0
        elif clipped < -1.0 + 1e-15:
            return -1.0
        else:
            return clipped


# An infinity makes the norm infinite and the cosine inf/inf. The result is
# NaN, as documented, and numpy's "invalid value" warning on the way to it
# says nothing the NaN does not.
@np.errstate(invalid='ignore')
def compute_pairwise_cosine_broadcasting(x: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarities from one product of normalised rows.
    
    This function normalizes all vectors once, then computes similarities via 
    matrix multiplication of normalized vectors. Despite the name nothing is
    broadcast: the only n x n allocation is the result itself, so this is the
    path at every size.
    
    Args:
        x: Input data of shape (n_samples, n_features)
        
    Returns:
        Pairwise cosine similarity matrix of shape (n_samples, n_samples).
        Rows and columns of zero or non-finite vectors are NaN, as their
        point-to-point cosine is.
    """
    # Normalize all vectors safely
    x_normalized = normalize_vectors_safe(x, axis=1, zero_replacement=0.0)
    
    # Compute cosine similarities via dot product of normalized vectors
    similarities = np.dot(x_normalized, x_normalized.T)
    
    # Apply precision corrections before final clipping
    tolerance = 1e-12
    
    # Fix diagonal elements (self-similarity should be exactly 1.0 for non-zero vectors)
    diagonal_mask = np.eye(similarities.shape[0], dtype=bool)
    # Only set diagonal to 1.0 where the original vector wasn't zero. Asked as
    # "does any element differ from zero" rather than by taking a norm: the
    # norm squares its input, so it reported a spurious overflow for large rows
    # and answered "zero" for rows too small to square - which is the failure
    # the rescaling above exists to remove, not one to reintroduce here.
    non_zero_mask = np.max(np.abs(x), axis=1) > 0.0
    diagonal_non_zero = diagonal_mask & non_zero_mask[:, np.newaxis]
    similarities[diagonal_non_zero] = 1.0
    
    # Correct values very close to 1, -1, or 0
    similarities[np.abs(similarities - 1.0) <= tolerance] = 1.0
    similarities[np.abs(similarities + 1.0) <= tolerance] = -1.0
    similarities[np.abs(similarities) <= tolerance] = 0.0
    
    # Final clipping with precision enhancement
    similarities = np.clip(similarities, -1.0, 1.0)
    
    # Ensure perfect bounds
    similarities[similarities > 1.0 - 1e-15] = 1.0
    similarities[similarities < -1.0 + 1e-15] = -1.0

    undefined = ~(non_zero_mask & np.all(np.isfinite(x), axis=1))
    similarities[undefined, :] = np.nan
    similarities[:, undefined] = np.nan
    return similarities


def standardize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Centre each row on its mean and scale it to unit length, for correlation.

    The Pearson correlation of two rows is then the dot product of their
    standardised forms, which turns every computation mode into one product:
    a sum of element-wise products for paired rows, a matrix product for the
    pairwise matrix.

    Args:
        x: One vector or a 2-D array of row vectors

    Returns:
        (z, defined): z holds the standardised rows, 2-D even for a single
        vector; defined is False for each row whose correlation is undefined -
        a constant row, fewer than two elements, or a non-finite value. Those
        rows are left at zero in z and the caller turns them into NaN.
    """
    rows = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n_rows, n_features = rows.shape
    if n_features < 2:
        return np.zeros_like(rows), np.zeros(n_rows, dtype=bool)

    # Constant is decided on the raw values, exactly: centring [0.1, 0.1, 0.1]
    # leaves residues of 1e-17 rather than zeros, and a test on the standard
    # deviation would then report a correlation for a row that has none.
    finite = np.all(np.isfinite(rows), axis=1)
    # A row with an infinity or NaN has no correlation. It is zeroed before
    # centring, which would otherwise compute inf - inf and warn about it.
    rows = np.where(finite[:, np.newaxis], rows, 0.0)
    defined = finite & (np.ptp(rows, axis=1) > 0)
    centered = rescale_for_norm(rows - rows.mean(axis=1, keepdims=True))
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    z = np.divide(centered, norms, out=np.zeros_like(centered), where=defined[:, np.newaxis])
    return z, defined


def _snap_to_unit(r: np.ndarray) -> np.ndarray:
    """Set correlations within 1e-12 of +1 or -1 to exactly that value.

    The sum of z*z over a standardised row lands an ulp or two below 1, so
    without this a row correlated with itself gave 0.9999999999999998 and a
    correlation distance of 2.2e-16. The tolerance is the one cosine
    similarity snaps with.
    """
    r = np.clip(r, -1.0, 1.0)
    r[np.abs(r - 1.0) <= 1e-12] = 1.0
    r[np.abs(r + 1.0) <= 1e-12] = -1.0
    return r


def pearson_paired(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation of row i of x with row i of y (rows broadcast).

    Returns a 1-D array; NaN wherever either row is undefined.
    """
    zx, dx = standardize_rows(x)
    zy, dy = standardize_rows(y)
    r = _snap_to_unit(np.atleast_1d(np.sum(zx * zy, axis=1)))
    return np.where(dx & dy, r, np.nan)


def pearson_pairwise_matrix(x: np.ndarray) -> np.ndarray:
    """Pearson correlation between every pair of rows of x.

    One matrix product; the diagonal is exactly 1 for every defined row, and
    rows and columns of undefined rows are NaN.
    """
    z, defined = standardize_rows(x)
    r = _snap_to_unit(z @ z.T)
    np.fill_diagonal(r, 1.0)
    r[~defined, :] = np.nan
    r[:, ~defined] = np.nan
    return r


def compute_point_to_array_cosine(point: np.ndarray, array: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity from a single point to an array of points.
    
    Optimized helper function for memory-efficient pairwise computations.
    
    Args:
        point: Single point of shape (1, n_features) or (n_features,)
        array: Array of points of shape (n_points, n_features)
        
    Returns:
        Array of cosine similarities of shape (n_points,)
    """
    if point.ndim == 1:
        point = point[np.newaxis, :]
    
    return np.asarray(safe_cosine_similarity(point, array))


def normalize_vectors_safe(x: np.ndarray, axis: int = 1, 
                          zero_replacement: float = 0.0) -> np.ndarray:
    """
    Safely normalize vectors, handling zero vectors gracefully.
    
    Args:
        x: Input array of vectors
        axis: Axis along which to normalize (default: 1 for row vectors)
        zero_replacement: Value to use for zero vectors (default: 0.0)
        
    Returns:
        Normalized vectors with zero vectors replaced by zero_replacement
    """
    # Same rescaling as safe_cosine_similarity, and for the same reason: a
    # direction is well defined at magnitudes where its squared norm is not.
    x = rescale_for_norm(x, axis=axis)
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    # Use NumPy's divide with out and where for safe broadcasting
    # Ensure output has float dtype to handle division results
    normalized = np.divide(x, norms, out=np.full_like(x, zero_replacement, dtype=float), where=norms != 0)
    
    # Post-normalization precision fix: ensure unit vectors have norm exactly 1.0
    # This helps prevent accumulation of small numerical errors
    non_zero_mask = norms.squeeze(axis=axis) > 1e-15
    if axis == 1:
        # Renormalise only the rows that came out measurably off unit length.
        current_norms = np.linalg.norm(normalized, axis=1)
        renorm = non_zero_mask & (np.abs(current_norms - 1.0) > 1e-14)
        normalized[renorm] /= current_norms[renorm, np.newaxis]
    else:
        # For other axes, apply similar logic but adapted to the axis
        current_norms = np.linalg.norm(normalized, axis=axis, keepdims=True)
        significant_error = np.abs(current_norms - 1.0) > 1e-14
        renorm_mask = non_zero_mask.reshape(current_norms.shape) & significant_error
        normalized = np.where(renorm_mask, normalized / current_norms, normalized)
    
    return normalized

# -- Products of whole sets of rows, dense or scipy sparse ------------------
#
# The cross matrix of cosine (or the inner product) between n and m rows is
# one matrix product, and the same product serves sparse rows without making
# them dense. These are the cross kernels of the angular measures and their
# sparse path; on dense rows they agree with the row-by-row code to rounding.

def _unit_rows(x: Any) -> tuple[Any, np.ndarray]:
    """x (2-D float64, dense or CSR) with rows scaled to unit length, and which rows have a direction.

    A row has a direction when it is finite and not all zeros; the others are
    returned as zeros, and the caller makes their cells NaN. Each row is first
    divided by its largest element, as rescale_for_norm does, so that its
    squared norm can neither overflow nor underflow.
    """
    from .preprocessing import _is_scipy_sparse
    from .sparse import row_max_abs, row_of_entries, rows_all_finite
    scale = row_max_abs(x)
    defined = rows_all_finite(x) & (scale > 0)
    if _is_scipy_sparse(x):
        unit = x.copy()
        rows = row_of_entries(unit)
        unit.data = np.divide(unit.data, scale[rows], out=np.zeros_like(unit.data),
                              where=defined[rows])
        norms = np.sqrt(np.asarray(unit.multiply(unit).sum(axis=1), dtype=np.float64).ravel())
        unit.data = np.divide(unit.data, norms[rows], out=np.zeros_like(unit.data),
                              where=defined[rows])
        return unit, defined
    unit = np.divide(x, scale[:, np.newaxis], out=np.zeros_like(x), where=defined[:, np.newaxis])
    norms = np.linalg.norm(unit, axis=1)
    np.divide(unit, norms[:, np.newaxis], out=unit, where=defined[:, np.newaxis])
    return unit, defined


def _snap_cosine(values: np.ndarray) -> np.ndarray:
    """The corrections compute_pairwise_cosine_broadcasting applies, in place."""
    tolerance = 1e-12
    with np.errstate(invalid="ignore"):
        values[np.abs(values - 1.0) <= tolerance] = 1.0
        values[np.abs(values + 1.0) <= tolerance] = -1.0
        values[np.abs(values) <= tolerance] = 0.0
        np.clip(values, -1.0, 1.0, out=values)
        values[values > 1.0 - 1e-15] = 1.0
        values[values < -1.0 + 1e-15] = -1.0
    return values


def cosine_cross(x: Any, y: Any) -> np.ndarray:
    """Cosine similarity between every row of x and every row of y, dense or sparse.

    Returns:
        An (n, m) array; cells of a zero or non-finite row are NaN.
    """
    from .sparse import as_rows, dense
    xu, x_defined = _unit_rows(as_rows(x))
    yu, y_defined = _unit_rows(as_rows(y))
    values = _snap_cosine(dense(xu @ yu.T))
    values[~x_defined, :] = np.nan
    values[:, ~y_defined] = np.nan
    return values


def cosine_rowwise(x: Any, y: Any) -> np.ndarray:
    """Cosine similarity of each pair of rows x[i], y[i], dense or sparse."""
    from .sparse import as_rows, paired_sums
    xu, x_defined = _unit_rows(as_rows(x))
    yu, y_defined = _unit_rows(as_rows(y))
    values = _snap_cosine(paired_sums(xu, yu))
    values[~(x_defined & y_defined)] = np.nan
    return values


def inner_product_cross(x: Any, y: Any) -> np.ndarray:
    """The inner product of every row of x with every row of y, dense or sparse."""
    from .sparse import as_rows, dense
    return dense(as_rows(x) @ as_rows(y).T)


def inner_product_rowwise(x: Any, y: Any) -> np.ndarray:
    """The inner product of each pair of rows x[i], y[i], dense or sparse."""
    from .sparse import as_rows, paired_sums
    return paired_sums(as_rows(x), as_rows(y))
