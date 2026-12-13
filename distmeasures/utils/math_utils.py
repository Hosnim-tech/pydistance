# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Mathematical utility functions for distance calculations."""

import numpy as np
import warnings
from .preprocessing import normalize_input


def safe_divide(numerator: np.ndarray | float | np.floating,
                denominator: np.ndarray | float | np.floating,
                zero_value: float = 0.0) -> float | np.ndarray:
    """
    Safely divide arrays or scalars, handling zero denominators.
    
    Args:
        numerator: Numerator (array or scalar)
        denominator: Denominator (array or scalar)
        zero_value: Value to return when denominator is zero (default: 0.0)
        
    Returns:
        Result of division with zero_value where denominator is zero.
        Returns a float when both inputs are scalars, otherwise an array
        broadcast to the combined shape of the inputs.
    """
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)

    # Broadcasting covers all four scalar/array combinations uniformly.
    result = np.full(np.broadcast_shapes(num.shape, den.shape), zero_value, dtype=float)
    np.divide(num, den, out=result, where=(den != 0))

    return float(result) if result.ndim == 0 else result


def safe_log(x: np.ndarray | float | int, epsilon: float = 1e-10) -> np.ndarray | float:
    """
    Compute natural logarithm with offset to handle zero and negative values.
    
    Args:
        x: Input values (scalar, list, or numpy array)
        epsilon: Small positive offset to add before taking logarithm
        
    Returns:
        Natural logarithm of (x + epsilon)
        
    Raises:
        ValueError: If any shifted value (x + epsilon) is not positive
        
    Examples:
        >>> safe_log(2.0)
        0.6931471806099453

        >>> safe_log(0.0)  # Zero handled via the epsilon offset
        -23.025850929940457

        >>> safe_log([0.5, 0.0])
        array([ -0.69314718, -23.02585093])
    """
    if epsilon <= 0:
        raise ValueError(f"Epsilon must be positive, got {epsilon}")
    
    # Normalize input to numpy array
    x_arr = np.asarray(x, dtype=float)
    
    # Add epsilon offset
    x_shifted = x_arr + epsilon
    
    # Validate all shifted values are positive
    if np.any(x_shifted <= 0):
        x_checked = np.atleast_1d(x_shifted)
        negative_indices = np.where(x_checked <= 0)[0]
        raise ValueError(f"Values at indices {negative_indices} are too negative: "
                         f"x + epsilon = {x_checked[negative_indices]} <= 0")
    
    # Compute natural logarithm
    result = np.log(x_shifted)
    
    # Return scalar if input was scalar (Python or NumPy)
    if np.isscalar(x) or isinstance(x, (np.integer, np.floating)):
        return float(result)
    
    return result


def safe_log10(x: np.ndarray | float | int, epsilon: float = 1e-10) -> np.ndarray | float:
    """
    Compute base-10 logarithm with offset to handle zero and negative values.
    
    Args:
        x: Input values (scalar, list, or numpy array)
        epsilon: Small positive offset to add before taking logarithm
        
    Returns:
        Base-10 logarithm of (x + epsilon)
        
    Raises:
        ValueError: If any shifted value (x + epsilon) is not positive
        
    Examples:
        >>> safe_log10(3)  # log10(3) ≈ 0.477
        0.4771212547341389

        >>> safe_log10(0.0)  # Zero handled via the epsilon offset
        -10.0

        >>> safe_log10([1, 10, 100])
        array([4.34294518e-11, 1.00000000e+00, 2.00000000e+00])
    """
    if epsilon <= 0:
        raise ValueError(f"Epsilon must be positive, got {epsilon}")
    
    # Normalize input to numpy array
    x_arr = np.asarray(x, dtype=float)
    
    # Add epsilon offset
    x_shifted = x_arr + epsilon
    
    # Validate all shifted values are positive
    if np.any(x_shifted <= 0):
        x_checked = np.atleast_1d(x_shifted)
        negative_indices = np.where(x_checked <= 0)[0]
        raise ValueError(f"Values at indices {negative_indices} are too negative: "
                         f"x + epsilon = {x_checked[negative_indices]} <= 0")
    
    # Compute base-10 logarithm
    result = np.log10(x_shifted)
    
    # Return scalar if input was scalar (Python or NumPy)
    if np.isscalar(x) or isinstance(x, (np.integer, np.floating)):
        return float(result)
    
    return result


def solve_triangular_lower(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Solve lower triangular system L @ x = b using forward substitution.
    Pure NumPy implementation to avoid external dependencies.
    
    Args:
        L: Lower triangular matrix (n, n)
        b: Right-hand side vector(s) (n,) or (n, m)
    
    Returns:
        Solution x where L @ x = b
    
    Examples:
        >>> L = np.array([[2, 0], [1, 3]])
        >>> b = np.array([4, 5])
        >>> solve_triangular_lower(L, b)
        array([2., 1.])
    """
    if L.ndim == 0 or L.shape == ():
        return b / L
    
    if L.shape == (1, 1):
        return b / L[0, 0]
    
    n = L.shape[0]
    if b.ndim == 1:
        x = np.zeros_like(b, dtype=np.float64)
        for i in range(n):
            x[i] = (b[i] - np.dot(L[i, :i], x[:i])) / L[i, i]
        return x
    else:
        # Multiple right-hand sides: b is (n, m)
        x = np.zeros_like(b, dtype=np.float64)
        for i in range(n):
            x[i, :] = (b[i, :] - np.dot(L[i, :i], x[:i, :])) / L[i, i]
        return x


def _cholesky_is_unreliable(cov: np.ndarray) -> bool:
    """Whether a Cholesky solve on ``cov`` should be skipped for invert_covariance.

    Cholesky raises only when a pivot is non-positive, so it succeeds on many
    matrices that are singular to working precision. The triangular solve then
    divides by pivots of order sqrt(eps) and returns quadratic forms that are
    finite, large and wrong: four samples of five features gave distances of
    4.4e8 where the pseudo-inverse gives 3 to 5, with no warning. The same
    condition-number test invert_covariance uses therefore runs first.
    Non-finite matrices are routed there too, so that its error message,
    which names the input data as the cause, is the one the caller sees.
    """
    if cov.size == 0:
        return False  # zero-width input; Cholesky handles it, cond() cannot
    if not np.all(np.isfinite(cov)):
        return True
    return bool(np.linalg.cond(cov) > 1.0 / np.finfo(float).eps)


def _clip_rounding_negatives(squared: np.ndarray, diff: np.ndarray,
                             inv_cov: np.ndarray) -> np.ndarray:
    """Zero quadratic forms that are negative only by rounding.

    The inverse of a covariance is positive semi-definite, so diff @ inv @ diff
    is never negative in exact arithmetic. In floating point a form whose true
    value is zero can come out as -1e-17, and the caller's square root then
    reports NaN. Values within the rounding bound of the computation are set
    to zero. A clearly negative value means the matrix supplied was not a
    covariance (it is indefinite) and is left alone, so it still yields NaN.
    """
    bound = (4 * inv_cov.shape[0] * np.finfo(float).eps
             * np.sum((np.abs(diff) @ np.abs(inv_cov)) * np.abs(diff), axis=-1))
    return np.where((squared < 0) & (squared >= -bound), 0.0, squared)


def cholesky_solve_distances(cov: np.ndarray, diff: np.ndarray) -> float | np.ndarray:
    """
    Solve quadratic form distances using Cholesky decomposition without matrix inversion.
    Computes x.T @ inv(cov) @ x efficiently for Mahalanobis-type distances.
    
    Args:
        cov: Covariance/precision matrix (n_features, n_features)
        diff: Difference vector(s) - (n_features,) or (n_samples, n_features)
    
    Returns:
        Squared distances (caller should take sqrt if needed)
    
    Examples:
        >>> cov = np.array([[2, 1], [1, 2]])
        >>> diff = np.array([1, 1])
        >>> cholesky_solve_distances(cov, diff)
        0.6666666666666666
    """
    # Handle scalar case (1D covariance)
    if cov.ndim == 0 or cov.shape == ():
        if diff.ndim == 1:
            return np.sum(diff * diff) / cov
        else:
            return np.sum(diff * diff, axis=1) / cov
    
    # Handle 1x1 matrix case
    if cov.shape == (1, 1):
        if diff.ndim == 1:
            return np.sum(diff * diff) / cov[0, 0]
        else:
            return np.sum(diff * diff, axis=1) / cov[0, 0]

    if _cholesky_is_unreliable(cov):
        return fallback_matrix_solve(cov, diff)

    try:
        # Cholesky decomposition: cov = L @ L.T
        L = np.linalg.cholesky(cov)
        
        # Solve L @ z = diff (where z.T @ z gives us the squared distance)
        if diff.ndim == 1:
            z = solve_triangular_lower(L, diff)
            return float(np.sum(z * z))
        else:
            # Multiple vectors: diff is (n_samples, n_features)
            z = solve_triangular_lower(L, diff.T).T
            return np.sum(z * z, axis=1)
            
    except np.linalg.LinAlgError:
        # Fallback to matrix inversion
        return fallback_matrix_solve(cov, diff)


def invert_covariance(cov: np.ndarray) -> np.ndarray:
    """Invert a covariance matrix, falling back to the pseudo-inverse.

    The obvious version of this - try np.linalg.inv, catch LinAlgError, use
    pinv - does not work, and the way it fails is silent. LAPACK raises only
    when it detects an exactly zero pivot; a matrix that is singular to working
    precision usually inverts without complaint and returns entries of order
    1/eps. The quadratic form built from those entries is dominated by rounding
    and routinely comes out *negative*, so the square root the caller takes
    yields NaN.

    That is not hypothetical. Mahalanobis over four samples of five features
    gives a covariance of rank 3 and condition number 1e17. np.linalg.inv
    returned entries of 5.8e17 without raising, every quadratic form came out
    at -6.4e16, and the demo printed a row of NaN. The pseudo-inverse gives
    the correct 6.85, 4.49, 3.32, 0.76.

    So the condition number decides, not an exception.
    """
    if not np.all(np.isfinite(cov)):
        # Not a warning-and-continue: pinv raises "SVD did not converge" on a
        # matrix holding NaN, so falling through would report a numpy internal
        # instead of the actual problem, which is the input data.
        raise ValueError(
            "Covariance matrix contains non-finite values, so it cannot be "
            "inverted. This usually means the input data contains NaN or inf; "
            "remove or impute those rows before computing distances."
        )

    # 1/eps is where a double-precision inverse stops carrying any correct
    # digits, which is exactly the point at which pinv becomes the better
    # answer rather than a worse one.
    if np.linalg.cond(cov) > 1.0 / np.finfo(float).eps:
        warnings.warn(
            "Covariance matrix is singular or near-singular; using the "
            "pseudo-inverse. This happens when there are no more samples than "
            "features. Results may be unreliable.",
            UserWarning, stacklevel=3
        )
        return np.linalg.pinv(cov)

    try:
        return np.linalg.inv(cov)
    except np.linalg.LinAlgError:  # pragma: no cover - unreachable via cond()
        # Kept as a net rather than deleted. The condition-number test above
        # already diverts everything LAPACK would refuse - cond() is inf for an
        # exactly singular matrix - so no input reaches this branch, and no
        # honest test can construct one. It costs nothing and covers the case
        # where inv (LU) and cond (SVD) disagree at the boundary.
        warnings.warn(
            "Covariance matrix is singular; using the pseudo-inverse. "
            "Results may be unreliable.",
            UserWarning, stacklevel=3
        )
        return np.linalg.pinv(cov)


def fallback_matrix_solve(cov: np.ndarray, diff: np.ndarray) -> float | np.ndarray:
    """
    Fallback method for solving quadratic forms using matrix inversion.
    Used when Cholesky decomposition fails (singular/non-positive definite matrices).

    Args:
        cov: Covariance matrix (n_features, n_features)
        diff: Difference vector(s) - (n_features,) or (n_samples, n_features)

    Returns:
        Squared distances
    """
    inv_cov = invert_covariance(cov)

    if diff.ndim == 1:
        return np.float64(_clip_rounding_negatives(diff.T @ inv_cov @ diff,
                                                   diff, inv_cov))
    else:
        # Multiple vectors
        return _clip_rounding_negatives(np.sum((diff @ inv_cov) * diff, axis=1),
                                        diff, inv_cov)


def compute_pairwise_cholesky(X: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """
    Compute pairwise distances using Cholesky transformation for efficiency.
    Transforms data once, then uses Euclidean distance on transformed space.
    
    Args:
        X: Data matrix (n_samples, n_features)
        cov_matrix: Covariance matrix (n_features, n_features)
    
    Returns:
        Pairwise distance matrix (n_samples, n_samples)
    
    Examples:
        >>> X = np.array([[1, 2], [3, 4], [5, 6]])
        >>> cov = np.eye(2)
        >>> compute_pairwise_cholesky(X, cov)
        array([[0.   , 2.828, 5.657],
               [2.828, 0.   , 2.828],
               [5.657, 2.828, 0.   ]])
    """
    # Handle scalar and 1x1 covariance cases
    if cov_matrix.ndim == 0 or cov_matrix.shape == ():
        # Scalar covariance (1D case)
        X_expanded = X[:, np.newaxis, :]
        X_broadcasted = X[np.newaxis, :, :]
        diff = X_expanded - X_broadcasted
        return np.sqrt(np.sum(diff * diff, axis=2) / cov_matrix)
    elif cov_matrix.shape == (1, 1):
        # 1x1 matrix covariance
        X_expanded = X[:, np.newaxis, :]
        X_broadcasted = X[np.newaxis, :, :]
        diff = X_expanded - X_broadcasted
        return np.sqrt(np.sum(diff * diff, axis=2) / cov_matrix[0, 0])
    
    # Full matrix covariance
    if _cholesky_is_unreliable(cov_matrix):
        return _pairwise_with_inverse(X, cov_matrix)

    try:
        # Cholesky decomposition
        L = np.linalg.cholesky(cov_matrix)
        
        # Transform data: solve L @ X_transformed.T = X.T
        # This is equivalent to X_transformed = X @ inv(L.T)
        X_transformed = solve_triangular_lower(L, X.T).T
        
        # Compute pairwise Euclidean distances on transformed data
        X_expanded = X_transformed[:, np.newaxis, :]
        X_broadcasted = X_transformed[np.newaxis, :, :]
        diff = X_expanded - X_broadcasted
        return np.sqrt(np.sum(diff * diff, axis=2))
        
    except np.linalg.LinAlgError:
        return _pairwise_with_inverse(X, cov_matrix)


def _pairwise_with_inverse(X: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """Pairwise Mahalanobis distances through invert_covariance.

    Same reasoning as fallback_matrix_solve: an inverse that did not raise is
    not necessarily an inverse worth having.
    """
    inv_cov = invert_covariance(cov_matrix)

    n_samples = X.shape[0]
    distances = np.zeros((n_samples, n_samples))
    for i in range(n_samples):
        diff = X - X[i:i+1]  # Broadcasting
        # Named rather than parenthesised: @ and * bind equally and
        # associate left, so the grouping is easy to misread inline.
        scaled = diff @ inv_cov
        distances_squared = _clip_rounding_negatives(
            np.sum(scaled * diff, axis=1), diff, inv_cov)
        distances[i] = np.sqrt(distances_squared)

    return distances


def validate_covariance_matrix(cov: np.ndarray, data: np.ndarray):
    """
    Validate covariance matrix properties and dimensionality match.
    
    Args:
        cov: Covariance matrix to validate
        data: Data array to check dimensionality against
    
    Raises:
        ValueError: If covariance matrix is invalid
    
    Examples:
        >>> cov = np.array([[1, 0], [0, 1]])
        >>> data = np.array([[1, 2], [3, 4]])
        >>> validate_covariance_matrix(cov, data)  # No error
    """
    if cov.ndim != 2:
        raise ValueError("Covariance matrix must be 2-dimensional")
    
    if cov.shape[0] != cov.shape[1]:
        raise ValueError("Covariance matrix must be square")
    
    if not np.allclose(cov, cov.T):
        raise ValueError("Covariance matrix must be symmetric")
    
    # Check dimensionality match
    n_features = data.shape[-1] if data.ndim > 0 else 1
    if cov.shape[0] != n_features:
        raise ValueError(f"Covariance matrix shape {cov.shape} doesn't match "
                       f"data dimensionality {n_features}")


def check_positive_semidefinite(cov: np.ndarray, tolerance: float = 1e-10) -> None:
    """
    Raise unless a symmetric matrix is positive semi-definite.

    Every covariance matrix is. One with a negative eigenvalue gives a quadratic
    form that is negative in some direction, so a "distance" computed from it is
    either the square root of a negative number or a value from a solver
    fallback that answers a different question; either way not a Mahalanobis
    distance. Eigenvalues within tolerance (relative to the largest) of zero
    are accepted: a singular covariance is still a covariance.

    Args:
        cov: Symmetric matrix to test
        tolerance: Relative tolerance below zero for the smallest eigenvalue

    Raises:
        ValueError: If the smallest eigenvalue is clearly negative
    """
    eigenvalues = np.linalg.eigvalsh(cov)
    scale = max(1.0, float(np.max(np.abs(eigenvalues)))) if eigenvalues.size else 1.0
    smallest = float(eigenvalues.min()) if eigenvalues.size else 0.0
    if smallest < -tolerance * scale:
        raise ValueError(
            f"Covariance matrix is not positive semi-definite: its smallest "
            f"eigenvalue is {smallest:.6g}. A covariance matrix has no negative "
            f"eigenvalues; add regularization=... or pass a valid matrix."
        )


def is_positive_definite(matrix: np.ndarray) -> bool:
    """
    Check if a matrix is positive definite.

    Tested by attempting a Cholesky decomposition, which succeeds exactly when
    every eigenvalue is positive. That is a strict test with no tolerance to
    tune - a matrix whose smallest eigenvalue is positive but tiny still counts
    as positive definite here.

    Args:
        matrix: Square matrix to test

    Returns:
        True if matrix is positive definite
    
    Examples:
        >>> cov = np.array([[2, 1], [1, 2]])
        >>> is_positive_definite(cov)
        True
        
        >>> singular = np.array([[1, 1], [1, 1]])
        >>> is_positive_definite(singular)
        False
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    
    try:
        # Try Cholesky decomposition - fastest test for positive definiteness
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False
    

def safe_arccos(x: np.ndarray | float, 
                clip_range: tuple = (-1.0, 1.0)) -> float | np.ndarray:
    """
    Compute arc-cosine with safe handling of numerical precision issues.
    
    Clips input to valid domain [-1, 1] before computing arccos to avoid
    numerical errors from floating point precision issues.
    
    Args:
        x: Input values (scalar, list, or numpy array)
        clip_range: Range to clip input values (default: (-1.0, 1.0))
        
    Returns:
        Arc-cosine values in range [0, π] radians
        
    Raises:
        ValueError: If clip_range is invalid
        
    Examples:
        >>> safe_arccos(1.0)
        0.0
        
        >>> safe_arccos(0.0)
        1.5707963267948966
        
        >>> safe_arccos(-1.0)
        3.141592653589793
        
        >>> # Handles numerical precision issues
        >>> safe_arccos(1.0000000001)  # Would cause error with np.arccos
        0.0
        
        >>> safe_arccos([-1, 0, 1])
        array([3.14159265, 1.57079633, 0.        ])
    """
    if clip_range[0] >= clip_range[1]:
        raise ValueError(f"Invalid clip_range: {clip_range}. "
                        "clip_range[0] must be less than clip_range[1]")
    
    # Normalize input to numpy array
    x_norm = normalize_input(x)
    
    # Clip to valid domain for arccos
    x_clipped = np.clip(x_norm, clip_range[0], clip_range[1])
    
    # Compute arc-cosine
    result = np.arccos(x_clipped)
    
    # Return scalar if input was scalar
    if isinstance(x, (int, float)):
        return float(result[0]) if hasattr(result, '__getitem__') else float(result)
    
    return result