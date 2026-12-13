# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Utility functions for learned distance metrics."""

from typing import Any

import numpy as np
import warnings

from .preprocessing import readable_input


def validate_training_data(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and prepare training data for learned metrics.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        y: Label array of shape (n_samples,)
        
    Returns:
        Tuple of validated (X, y) as numpy arrays
        
    Raises:
        ValueError: If data is invalid
    """
    X = np.asarray(readable_input(X))
    y = np.asarray(readable_input(y))
    
    if X.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got {X.ndim}")
    
    if y.ndim != 1:
        raise ValueError(f"y must be 1-dimensional, got {y.ndim}")
    
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"Number of samples in X ({X.shape[0]}) doesn't match y ({y.shape[0]})"
        )
    
    if X.shape[0] < 2:
        raise ValueError(f"Need at least 2 samples for learning, got {X.shape[0]} sample")
    
    # Check for unique classes
    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError("Need at least 2 classes for metric learning")
    
    # Check for minimum samples per class
    for cls in unique_classes:
        n_cls = np.sum(y == cls)
        if n_cls < 2:
            warnings.warn(
                f"Class {cls} has only {n_cls} sample(s). "
                "This may cause issues with target neighbor selection.",
                UserWarning
            )
    
    return X.astype(np.float64), y


def find_target_neighbors(
    X: np.ndarray, 
    y: np.ndarray, 
    k: int = 3
) -> np.ndarray:
    """
    Find k target neighbors (same-class nearest neighbors) for each point.
    
    For LMNN, target neighbors are the k closest points of the same class.
    These are fixed before optimization and used throughout training.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Label array (n_samples,)
        k: Number of target neighbors per point
        
    Returns:
        Array of shape (n_samples, k) containing indices of target neighbors
    """
    n_samples = X.shape[0]
    target_neighbors = np.zeros((n_samples, k), dtype=np.int64)
    
    for i in range(n_samples):
        # Find same-class points
        same_class_mask = y == y[i]
        same_class_mask[i] = False  # Exclude self
        same_class_indices = np.where(same_class_mask)[0]
        
        n_same_class = len(same_class_indices)
        
        if n_same_class < k:
            # Not enough same-class points, use all available and repeat
            if n_same_class == 0:
                warnings.warn(
                    f"Point {i} has no other same-class points. Using self as target.",
                    UserWarning
                )
                target_neighbors[i] = i
                continue
            
            # Compute distances to same-class points
            diff = X[same_class_indices] - X[i]
            distances = np.sum(diff * diff, axis=1)
            sorted_indices = same_class_indices[np.argsort(distances)]
            
            # Fill with available neighbors, repeating if necessary
            target_neighbors[i] = np.resize(sorted_indices, k)
        else:
            # Compute distances to same-class points
            diff = X[same_class_indices] - X[i]
            distances = np.sum(diff * diff, axis=1)
            
            # Get k nearest
            k_nearest_local = np.argsort(distances)[:k]
            target_neighbors[i] = same_class_indices[k_nearest_local]
    
    return target_neighbors


def compute_psd_projection(M: np.ndarray, epsilon: float = 1e-10) -> np.ndarray:
    """
    Project a matrix onto the positive semi-definite cone.
    
    Projects M to the nearest PSD matrix by setting negative eigenvalues to zero.
    
    Args:
        M: Square matrix to project
        epsilon: Small value to ensure strict positive definiteness
        
    Returns:
        Projected PSD matrix
    """
    # Symmetrize
    M_sym = (M + M.T) / 2
    
    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(M_sym)
    
    # Clip negative eigenvalues
    eigenvalues = np.maximum(eigenvalues, epsilon)
    
    # Reconstruct
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T


def factorize_psd_matrix(M: np.ndarray) -> np.ndarray:
    """
    Factorize a PSD matrix M = L^T L.
    
    Uses Cholesky decomposition if M is strictly positive definite,
    falls back to eigendecomposition if near-singular.
    
    Args:
        M: Positive semi-definite matrix
        
    Returns:
        Matrix L such that M = L^T @ L
    """
    try:
        # Try Cholesky decomposition
        L = np.linalg.cholesky(M)
        return L.T  # Return upper triangular so M = L.T @ L
    except np.linalg.LinAlgError:
        # Fall back to eigendecomposition for near-singular matrices
        eigenvalues, eigenvectors = np.linalg.eigh(M)
        eigenvalues = np.maximum(eigenvalues, 0)
        sqrt_eigenvalues = np.sqrt(eigenvalues)
        return np.diag(sqrt_eigenvalues) @ eigenvectors.T


def compute_squared_distances(
    X: np.ndarray, 
    L: np.ndarray
) -> np.ndarray:
    """
    Compute pairwise squared Mahalanobis distances after transformation.
    
    d²(x_i, x_j) = ||L(x_i - x_j)||² = (x_i - x_j)^T M (x_i - x_j)
    where M = L^T L
    
    Args:
        X: Data matrix (n_samples, n_features)
        L: Transformation matrix (n_components, n_features)
        
    Returns:
        Pairwise squared distance matrix (n_samples, n_samples)
    """
    # Transform data
    X_transformed = X @ L.T  # (n_samples, n_components)
    
    # Compute pairwise squared distances efficiently
    # ||x_i - x_j||² = ||x_i||² + ||x_j||² - 2 x_i^T x_j
    norms_sq = np.sum(X_transformed * X_transformed, axis=1)
    distances_sq = norms_sq[:, np.newaxis] + norms_sq[np.newaxis, :] - 2 * X_transformed @ X_transformed.T
    
    # Ensure non-negative (numerical issues)
    return np.maximum(distances_sq, 0)


def compute_triplet_loss(
    X: np.ndarray,
    L: np.ndarray,
    target_neighbors: np.ndarray,
    y: np.ndarray,
    margin: float = 1.0
) -> tuple[float, list[tuple[int, int, int]]]:
    """
    Compute the triplet (hinge) loss and find active triplets.
    
    An impostor l violates the margin if:
    ||L(x_i - x_l)||² < ||L(x_i - x_j)||² + margin
    where j is a target neighbor of i and l has different class.
    
    Args:
        X: Data matrix (n_samples, n_features)
        L: Transformation matrix
        target_neighbors: Target neighbor indices (n_samples, k)
        y: Labels
        margin: Margin for hinge loss
        
    Returns:
        Tuple of (total_loss, list_of_active_triplets)
    """
    distances_sq = compute_squared_distances(X, L)
    anchors, positives = _target_pairs(target_neighbors)
    y = np.asarray(readable_input(y))

    total_loss = 0.0
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Every (anchor, target neighbour) pair against every sample at once, in
    # blocks of pairs so the comparison matrix stays near 4 million entries.
    # Rows follow the anchor-then-neighbour order and columns run in sample
    # order, so the triplets come out in the order a nested loop finds them.
    block = max(1, 4_000_000 // max(1, X.shape[0]))
    for start in range(0, len(anchors), block):
        i = anchors[start:start + block]
        j = positives[start:start + block]
        hinge = margin + distances_sq[i, j][:, np.newaxis] - distances_sq[i]
        active = (y[np.newaxis, :] != y[i][:, np.newaxis]) & (hinge > 0)
        total_loss += float(hinge[active].sum())
        rows, impostors = np.nonzero(active)
        found.append((i[rows], j[rows], impostors))

    active_triplets = [
        (int(a), int(b), int(c))
        for i, j, l in found for a, b, c in zip(i, j, l)
    ]
    return total_loss, active_triplets


def _target_pairs(target_neighbors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(anchor, neighbour) index pairs from a neighbour table, self-pairs dropped."""
    target_neighbors = np.asarray(target_neighbors)
    anchors = np.repeat(np.arange(target_neighbors.shape[0]), target_neighbors.shape[1])
    positives = target_neighbors.ravel()
    keep = positives != anchors
    return anchors[keep], positives[keep]


def _outer_product_gradient(L: np.ndarray, diffs: np.ndarray) -> np.ndarray:
    """Sum over rows d of diffs of 2 L d d^T, as one product: 2 L (D^T D)."""
    return 2.0 * L @ (diffs.T @ diffs)


def compute_pull_gradient(
    X: np.ndarray,
    L: np.ndarray,
    target_neighbors: np.ndarray
) -> np.ndarray:
    """
    Compute gradient for the pull term (minimize distance to target neighbors).
    
    Pull term: Σ_i Σ_j∈N_i ||L(x_i - x_j)||²
    
    Args:
        X: Data matrix (n_samples, n_features)
        L: Transformation matrix (n_components, n_features)
        target_neighbors: Target neighbor indices (n_samples, k)
        
    Returns:
        Gradient w.r.t. L
    """
    anchors, positives = _target_pairs(target_neighbors)
    if len(anchors) == 0:
        return np.zeros_like(L)
    return _outer_product_gradient(L, X[anchors] - X[positives])


def compute_push_gradient(
    X: np.ndarray,
    L: np.ndarray,
    active_triplets: list[tuple[int, int, int]]
) -> np.ndarray:
    """
    Compute gradient for the push term (push impostors away).
    
    Push term: Σ_{i,j,l} [1 + d²_ij - d²_il]_+
    
    Gradient for active triplets: 2L(x_i - x_j)(x_i - x_j)^T - 2L(x_i - x_l)(x_i - x_l)^T
    
    Args:
        X: Data matrix
        L: Transformation matrix
        active_triplets: List of (anchor, positive, negative) triplets
        
    Returns:
        Gradient w.r.t. L
    """
    if len(active_triplets) == 0:
        return np.zeros_like(L)
    i, j, l = np.asarray(active_triplets).T
    # Push x_j closer, push x_l further.
    return (_outer_product_gradient(L, X[i] - X[j])
            - _outer_product_gradient(L, X[i] - X[l]))


def initialize_transformation(
    X: np.ndarray,
    n_components: int | None = None,
    method: str = 'identity',
    random_state: int | None = None
) -> np.ndarray:
    """
    Initialize the transformation matrix L.

    Args:
        X: Data matrix (n_samples, n_features)
        n_components: Number of components (default: n_features)
        method: Initialization method ('identity', 'pca', 'random')
        random_state: Seed for the 'random' method. Pass a value to make the
            initialization - and therefore the fitted metric - reproducible;
            None draws fresh entropy on every call. Ignored by the
            deterministic 'identity' and 'pca' methods.

    Returns:
        Initial transformation matrix L (n_components, n_features)
    """
    # int() is narrowing for the type checker as much as for the runtime:
    # X.shape[1] types as Any under the numpy stubs, and assigning Any to a
    # parameter declared int | None leaves it int | None at every later use.
    n_features = int(X.shape[1])

    if n_components is None:
        n_components = n_features

    if method == 'identity':
        if n_components == n_features:
            return np.eye(n_features)
        elif n_components < n_features:
            # Use first n_components dimensions
            L = np.zeros((n_components, n_features))
            for i in range(n_components):
                L[i, i] = 1.0
            return L
        else:
            raise ValueError("n_components cannot exceed n_features for identity init")
            
    elif method == 'pca':
        # Use PCA for initialization
        X_centered = X - X.mean(axis=0)
        _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
        return Vt[:n_components]
        
    elif method == 'random':
        rng = np.random.default_rng(random_state)
        L = rng.standard_normal((n_components, n_features))
        # Orthogonalize for stability
        L, _ = np.linalg.qr(L.T)
        return L.T[:n_components]
        
    else:
        raise ValueError(f"Unknown initialization method: {method}")


# =============================================================================
# Kernel Functions
# =============================================================================

def linear_kernel(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Compute linear kernel k(x,y) = x^T y."""
    return X @ Y.T


def polynomial_kernel(
    X: np.ndarray,
    Y: np.ndarray,
    degree: int = 3,
    gamma: float | None = None,
    coef0: float = 1.0
) -> np.ndarray:
    """
    Compute polynomial kernel k(x,y) = (gamma * x^T y + coef0)^degree.
    """
    if gamma is None:
        gamma = 1.0 / float(X.shape[1])
    
    K = X @ Y.T
    K *= gamma
    K += coef0
    K **= degree
    return K


def rbf_kernel(
    X: np.ndarray,
    Y: np.ndarray,
    gamma: float | None = None
) -> np.ndarray:
    """
    Compute RBF (Gaussian) kernel k(x,y) = exp(-gamma * ||x-y||^2).
    """
    if gamma is None:
        gamma = 1.0 / float(X.shape[1])
    
    # ||x-y||^2 = ||x||^2 + ||y||^2 - 2x^Ty
    X_norm_sq = np.sum(X * X, axis=1)
    Y_norm_sq = np.sum(Y * Y, axis=1)
    
    K = X_norm_sq[:, np.newaxis] + Y_norm_sq[np.newaxis, :] - 2 * X @ Y.T
    K *= -gamma
    np.exp(K, out=K)
    return K


def sigmoid_kernel(
    X: np.ndarray,
    Y: np.ndarray,
    gamma: float | None = None,
    coef0: float = 1.0
) -> np.ndarray:
    """
    Compute sigmoid (tanh) kernel k(x,y) = tanh(gamma * x^T y + coef0).
    """
    if gamma is None:
        gamma = 1.0 / float(X.shape[1])
    
    K = X @ Y.T
    K *= gamma
    K += coef0
    np.tanh(K, out=K)
    return K


def cosine_kernel(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Compute cosine kernel k(x,y) = (x^T y) / (||x|| ||y||).
    """
    X_norm = np.linalg.norm(X, axis=1, keepdims=True)
    Y_norm = np.linalg.norm(Y, axis=1, keepdims=True)
    
    # Avoid division by zero
    X_norm = np.maximum(X_norm, 1e-10)
    Y_norm = np.maximum(Y_norm, 1e-10)
    
    K = X @ Y.T
    K /= (X_norm @ Y_norm.T)
    return K


def pairwise_kernels(
    X: np.ndarray,
    Y: np.ndarray | None = None,
    metric: str = 'linear',
    **params
) -> np.ndarray:
    """
    Compute kernel matrix between X and Y.
    
    Args:
        X: First matrix (n_samples_X, n_features)
        Y: Second matrix (n_samples_Y, n_features), defaults to X
        metric: Kernel type ('linear', 'polynomial', 'rbf', 'sigmoid', 'cosine')
        **params: Additional kernel parameters (gamma, degree, coef0)
        
    Returns:
        Kernel matrix (n_samples_X, n_samples_Y)
    """
    X = np.asarray(readable_input(X))
    if Y is None:
        Y = X
    else:
        Y = np.asarray(Y)
    
    if metric == 'linear':
        return linear_kernel(X, Y)
    elif metric == 'polynomial' or metric == 'poly':
        return polynomial_kernel(X, Y, **params)
    elif metric == 'rbf':
        return rbf_kernel(X, Y, **params)
    elif metric == 'sigmoid':
        return sigmoid_kernel(X, Y, **params)
    elif metric == 'cosine':
        return cosine_kernel(X, Y)
    else:
        raise ValueError(f"Unknown kernel metric: {metric}")


def validate_iteration_budget(max_iter: int, metric_name: str) -> None:
    """
    Reject an iteration budget that would leave the metric untrained.

    The iterative metrics record how many passes they ran by reading the loop
    variable afterwards. A budget below 1 skips the loop entirely, so that
    variable is never bound and fit() fails with an UnboundLocalError naming an
    internal name - which says nothing about the argument that caused it.
    Rejecting the value up front reports the real problem, and asking for zero
    iterations of an optimiser is a mistake rather than a request: the result
    would be the random or PCA initialisation, not a learned metric.

    Args:
        max_iter: Requested number of optimisation passes
        metric_name: Name of the metric, used in the error message

    Raises:
        ValueError: If max_iter is less than 1
    """
    if max_iter < 1:
        raise ValueError(
            f"{metric_name} needs at least one iteration to fit, got max_iter="
            f"{max_iter}. A budget below 1 would return the initial "
            "transformation without learning anything from the data."
        )


def validate_axis_for_learned_metric(axis: int, metric_name: str) -> None:
    """
    Reject a computation axis a fitted metric cannot honour.

    A learned metric is fitted on data of a fixed width and its transform is
    defined only for vectors of that width. The columns of an input are
    n_samples long, not n_features, so axis=1 has no meaning here - transposing
    would feed the wrong dimensionality to transform(). Silently falling back to
    the axis=0 result would be worse still: a caller asking for distances
    between features would receive distances between samples.

    Args:
        axis: Requested computation axis
        metric_name: Name of the metric, used in the error message

    Raises:
        ValueError: If axis is not 0
    """
    if axis == 1:
        raise ValueError(
            f"{metric_name} does not support axis=1. A learned metric is tied to the "
            "feature space it was fitted on, so its columns cannot be compared as "
            "points. To measure distances between features, transpose the data and "
            "fit a new metric on it."
        )
    if axis != 0:
        raise ValueError(f"Axis must be 0 or 1, got {axis}")


def pairwise_euclidean_in_learned_space(points: np.ndarray) -> np.ndarray:
    """Euclidean distance between every pair of rows, each pair differenced.

    Differencing each pair, as the point-to-point mode does, makes a
    self-distance exactly 0; the expansion ||a||^2 + ||b||^2 - 2a.b cancels
    and left residues of up to 1e-7. squareform writes 0 on the whole
    diagonal, so a row holding NaN or an infinity, whose distance to itself
    point-to-point is NaN, gets NaN there too.
    """
    from scipy.spatial.distance import pdist, squareform

    points = np.atleast_2d(points)
    distances = squareform(pdist(points))
    undefined = np.flatnonzero(~np.all(np.isfinite(points), axis=1))
    distances[undefined, undefined] = np.nan
    return distances


def as_float_array(values: Any) -> np.ndarray:
    """Points for a learned metric, as float64, checked as for every metric.

    The same inputs as the other families are accepted and refused (see
    readable_input): an iterator is read into a list, while text, sets and
    mappings are refused with the same message.
    """
    return np.asarray(readable_input(values), dtype=np.float64)
