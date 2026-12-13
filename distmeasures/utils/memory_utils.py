# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Memory management utilities for distance calculations.

This module provides memory-efficient computation utilities for large-scale
distance and similarity calculations, particularly for pairwise computations.
"""

import numpy as np
import numpy.typing as npt
from collections.abc import Callable
from typing import Any
import gc
import psutil


def get_available_memory() -> int:
    """Get available system memory in bytes."""
    return psutil.virtual_memory().available


def estimate_memory_usage(n: int, m: int, dtype: npt.DTypeLike = np.float64) -> int:
    """
    Estimate memory usage for a matrix of shape (n, m).
    
    Args:
        n: Number of rows
        m: Number of columns  
        dtype: Data type
        
    Returns:
        Estimated memory usage in bytes
    """
    return n * m * np.dtype(dtype).itemsize


def estimate_broadcasting_memory(n_samples: int, n_features: int,
                                 dtype: npt.DTypeLike = np.float64) -> int:
    """
    Estimate memory usage for broadcasting-based pairwise computation.
    
    For computing pairwise distances using broadcasting, we create:
    - x_expanded: shape (n_samples, 1, n_features) 
    - x_broadcasted: shape (1, n_samples, n_features)
    - diff: shape (n_samples, n_samples, n_features)
    - result: shape (n_samples, n_samples)
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        dtype: Data type for computations
        
    Returns:
        Estimated peak memory usage in bytes
    """
    element_size = np.dtype(dtype).itemsize
    
    # Input data (already exists, but we might duplicate it)
    input_memory = n_samples * n_features * element_size
    
    # Broadcasting arrays
    x_expanded_memory = n_samples * 1 * n_features * element_size
    x_broadcasted_memory = 1 * n_samples * n_features * element_size
    
    # Difference array (this is the big one!)
    diff_memory = n_samples * n_samples * n_features * element_size
    
    # Result matrix
    result_memory = n_samples * n_samples * element_size
    
    # Peak usage: input + expanded + broadcasted + diff + result
    # (We assume some intermediate cleanup happens)
    peak_memory = input_memory + x_expanded_memory + x_broadcasted_memory + diff_memory + result_memory
    
    return peak_memory


def estimate_chunked_memory(n_samples: int, n_features: int, chunk_size: int,
                            dtype: npt.DTypeLike = np.float64) -> int:
    """
    Estimate memory usage for chunked pairwise computation.
    
    Args:
        n_samples: Total number of samples
        n_features: Number of features
        chunk_size: Size of chunks
        dtype: Data type for computations
        
    Returns:
        Estimated peak memory usage in bytes
    """
    element_size = np.dtype(dtype).itemsize
    
    # Input data (already exists)
    input_memory = n_samples * n_features * element_size
    
    # Two chunks being processed
    chunk_memory = 2 * chunk_size * n_features * element_size
    
    # Chunk result
    chunk_result_memory = chunk_size * chunk_size * element_size
    
    # Full result matrix (grows throughout computation)
    result_memory = n_samples * n_samples * element_size
    
    # Peak usage
    peak_memory = input_memory + chunk_memory + chunk_result_memory + result_memory
    
    return peak_memory


def should_use_broadcasting(n_samples: int, n_features: int, 
                          memory_budget_gb: float = 1.0, 
                          safety_factor: float = 1.5) -> bool:
    """
    Determine if broadcasting approach is safe given memory constraints.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        memory_budget_gb: Memory budget in GB
        safety_factor: Safety factor for memory estimation
        
    Returns:
        True if broadcasting is safe, False if chunking should be used
    """
    if n_samples <= 1:
        return True
        
    broadcasting_memory = estimate_broadcasting_memory(n_samples, n_features)
    memory_budget_bytes = memory_budget_gb * (1024 ** 3)
    
    # Apply safety factor
    estimated_memory_with_safety = broadcasting_memory * safety_factor
    
    return estimated_memory_with_safety <= memory_budget_bytes


def get_optimal_memory_strategy(n_samples: int, n_features: int, 
                               memory_budget_gb: float = 1.0) -> tuple[str, dict]:
    """
    Determine optimal memory strategy for pairwise computation.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        memory_budget_gb: Memory budget in GB
        
    Returns:
        Tuple of (strategy_name, strategy_params)
        strategy_name: "broadcasting", "chunked", or "memory_efficient"
        strategy_params: Dictionary with relevant parameters
    """
    if n_samples <= 1:
        return "broadcasting", {}
    
    # Check if broadcasting is feasible
    if should_use_broadcasting(n_samples, n_features, memory_budget_gb):
        return "broadcasting", {}
    
    # Calculate optimal chunk size for chunked approach
    available_memory = get_available_memory()
    budget_bytes = int(min(memory_budget_gb * (1024 ** 3), available_memory * 0.8))
    
    chunk_size = calculate_optimal_chunk_size_advanced(
        n_samples, n_features, budget_bytes
    )
    
    if chunk_size >= n_samples // 4:  # If chunks are reasonably large
        return "chunked", {"chunk_size": chunk_size}
    else:
        return "memory_efficient", {"max_memory_gb": memory_budget_gb}


def calculate_optimal_chunk_size_advanced(n_samples: int, n_features: int, 
                                         memory_budget_bytes: int) -> int:
    """
    Calculate optimal chunk size considering both samples and features.
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        memory_budget_bytes: Available memory in bytes
        
    Returns:
        Optimal chunk size
    """
    element_size = np.float64().itemsize
    
    # Reserve memory for input data and result matrix
    input_memory = n_samples * n_features * element_size
    result_memory = n_samples * n_samples * element_size
    reserved_memory = input_memory + result_memory
    
    available_for_chunks = max(memory_budget_bytes - reserved_memory, 
                              memory_budget_bytes * 0.1)  # At least 10% for chunks
    
    # Estimate chunk size: 2 * chunk_size * n_features + chunk_size^2
    # Solve: chunk_size * (2 * n_features + chunk_size) * element_size <= available
    
    # Quadratic formula: chunk_size^2 + 2*n_features*chunk_size - available/element_size <= 0
    a = 1
    b = 2 * n_features
    c = -available_for_chunks / element_size
    
    discriminant = b**2 - 4*a*c
    if discriminant < 0:
        return 1  # Fallback to minimum chunk size
    
    chunk_size = int((-b + np.sqrt(discriminant)) / (2*a))
    
    # Ensure reasonable bounds
    chunk_size = max(1, min(chunk_size, n_samples))
    
    return chunk_size


def calculate_optimal_chunk_size(
    n_samples: int, 
    feature_dim: int, 
    memory_limit_fraction: float = 0.5,
    safety_factor: float = 2.0
) -> int:
    """
    Calculate optimal chunk size for pairwise computations.
    
    Args:
        n_samples: Number of samples
        feature_dim: Feature dimensionality
        memory_limit_fraction: Fraction of available memory to use
        safety_factor: Divisor applied to the budget to leave headroom for
            intermediate allocations. 1.0 spends the whole budget; larger
            values are more conservative and yield smaller chunks.

    Returns:
        Optimal chunk size

    Raises:
        ValueError: If safety_factor is not positive
    """
    if safety_factor <= 0:
        raise ValueError(f"safety_factor must be positive, got {safety_factor}")

    available_memory = get_available_memory()
    usable_memory = int(available_memory * memory_limit_fraction / safety_factor)

    return calculate_optimal_chunk_size_advanced(n_samples, feature_dim, usable_memory)


def chunked_pairwise_computation(
    data: np.ndarray,
    distance_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    chunk_size: int | None = None,
    memory_limit_fraction: float = 0.5
) -> np.ndarray:
    """
    Perform memory-efficient pairwise computation using chunking.
    
    Args:
        data: Input data of shape (n_samples, n_features)
        distance_func: Function that computes distances between two arrays
        chunk_size: Size of chunks (auto-calculated if None)
        memory_limit_fraction: Fraction of available memory to use
        
    Returns:
        Pairwise distance matrix of shape (n_samples, n_samples)
    """
    n_samples, n_features = data.shape
    
    # Auto-calculate chunk size if not provided
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(
            n_samples, n_features, memory_limit_fraction
        )
    
    # Initialize result matrix
    result = np.zeros((n_samples, n_samples), dtype=np.float64)
    
    # Process in chunks
    for i in range(0, n_samples, chunk_size):
        end_i = min(i + chunk_size, n_samples)
        chunk_i = data[i:end_i]
        
        for j in range(0, n_samples, chunk_size):
            end_j = min(j + chunk_size, n_samples)
            chunk_j = data[j:end_j]
            
            # Compute distance between chunks
            chunk_distances = distance_func(chunk_i, chunk_j)
            result[i:end_i, j:end_j] = chunk_distances
            
            # Force garbage collection for large chunks
            if (end_i - i) * (end_j - j) > 10000:
                gc.collect()
    
    return result


def symmetric_chunked_pairwise_computation(
    data: np.ndarray,
    distance_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    chunk_size: int | None = None,
    memory_limit_fraction: float = 0.5
) -> np.ndarray:
    """
    Perform memory-efficient symmetric pairwise computation using chunking.
    
    This function takes advantage of the symmetry of distance matrices to
    reduce computation by approximately half.
    
    Args:
        data: Input data of shape (n_samples, n_features)
        distance_func: Function that computes distances between two arrays
        chunk_size: Size of chunks (auto-calculated if None)
        memory_limit_fraction: Fraction of available memory to use
        
    Returns:
        Symmetric pairwise distance matrix of shape (n_samples, n_samples)
    """
    n_samples, n_features = data.shape
    
    # Auto-calculate chunk size if not provided
    if chunk_size is None:
        chunk_size = calculate_optimal_chunk_size(
            n_samples, n_features, memory_limit_fraction
        )
    
    # Initialize result matrix
    result = np.zeros((n_samples, n_samples), dtype=np.float64)
    
    # Process in chunks, taking advantage of symmetry
    for i in range(0, n_samples, chunk_size):
        end_i = min(i + chunk_size, n_samples)
        chunk_i = data[i:end_i]
        
        # Diagonal block
        diagonal_distances = distance_func(chunk_i, chunk_i)
        result[i:end_i, i:end_i] = diagonal_distances
        
        # Off-diagonal blocks (only upper triangle)
        for j in range(i + chunk_size, n_samples, chunk_size):
            end_j = min(j + chunk_size, n_samples)
            chunk_j = data[j:end_j]
            
            # Compute distance between chunks
            chunk_distances = distance_func(chunk_i, chunk_j)
            result[i:end_i, j:end_j] = chunk_distances
            result[j:end_j, i:end_i] = chunk_distances.T  # Use symmetry
            
            # Force garbage collection for large chunks
            if (end_i - i) * (end_j - j) > 10000:
                gc.collect()
    
    return result


def adaptive_pairwise_computation(
    data: np.ndarray,
    distance_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    max_memory_gb: float = 2.0,
    use_symmetry: bool = True
) -> np.ndarray:
    """
    Adaptively choose between direct and chunked computation based on data size.
    
    Args:
        data: Input data of shape (n_samples, n_features)
        distance_func: Function that computes distances between two arrays
        max_memory_gb: Maximum memory to use in GB
        use_symmetry: Whether to exploit symmetry for symmetric distance functions
        
    Returns:
        Pairwise distance matrix of shape (n_samples, n_samples)
    """
    n_samples, n_features = data.shape
    
    # Use the new strategy selection
    strategy, params = get_optimal_memory_strategy(n_samples, n_features, max_memory_gb)
    
    if strategy == "broadcasting":
        # Direct computation - caller should handle this
        return distance_func(data, data)
    elif strategy == "chunked":
        # Chunked computation with optimal chunk size
        if use_symmetry:
            return symmetric_chunked_pairwise_computation(
                data, distance_func, chunk_size=params["chunk_size"]
            )
        else:
            return chunked_pairwise_computation(
                data, distance_func, chunk_size=params["chunk_size"]
            )
    else:  # memory_efficient
        # Fallback to most conservative approach
        memory_limit_fraction = max_memory_gb / (get_available_memory() / (1024**3))
        memory_limit_fraction = min(memory_limit_fraction, 0.8)  # Cap at 80%
        
        if use_symmetry:
            return symmetric_chunked_pairwise_computation(
                data, distance_func, memory_limit_fraction=memory_limit_fraction
            )
        else:
            return chunked_pairwise_computation(
                data, distance_func, memory_limit_fraction=memory_limit_fraction
            )


def create_pairwise_distance_func(
    point_distance_func: Callable[[np.ndarray, np.ndarray], float | np.ndarray]
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """
    Create a pairwise distance function from a point-to-array distance function.
    
    Args:
        point_distance_func: Function that computes distances from one point/array to another
        
    Returns:
        Function that computes pairwise distances between two arrays
    """
    def pairwise_func(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute pairwise distances between rows of x and rows of y.
        
        Args:
            x: Array of shape (n, d)
            y: Array of shape (m, d)
            
        Returns:
            Distance matrix of shape (n, m)
        """
        n, _ = x.shape
        m, _ = y.shape
        
        result = np.zeros((n, m), dtype=np.float64)
        
        for i in range(n):
            distances = point_distance_func(x[i:i+1], y)
            if isinstance(distances, (int, float)):
                result[i, :] = distances
            else:
                result[i, :] = distances.flatten()
        
        return result
    
    return pairwise_func


def memory_efficient_pairwise(
    data: np.ndarray,
    point_distance_func: Callable[[np.ndarray, np.ndarray], float | np.ndarray],
    max_memory_gb: float = 2.0,
    use_symmetry: bool = True
) -> np.ndarray:
    """
    High-level interface for memory-efficient pairwise distance computation.
    
    Args:
        data: Input data of shape (n_samples, n_features)
        point_distance_func: Function that computes distance from point to array
        max_memory_gb: Maximum memory to use in GB
        use_symmetry: Whether to exploit symmetry
        
    Returns:
        Pairwise distance matrix of shape (n_samples, n_samples)
    """
    # Create pairwise function from point distance function
    pairwise_func = create_pairwise_distance_func(point_distance_func)
    
    # Use adaptive computation
    return adaptive_pairwise_computation(
        data, pairwise_func, max_memory_gb, use_symmetry
    )


def create_pairwise_similarity_func(
    point_similarity_func: Callable[[np.ndarray, np.ndarray], float | np.ndarray]
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """
    Create a pairwise similarity function from a point-to-array similarity function.
    
    This is similar to create_pairwise_distance_func but designed for similarity metrics.
    
    Args:
        point_similarity_func: Function that computes similarities from one point/array to another
        
    Returns:
        Function that computes pairwise similarities between two arrays
    """
    def pairwise_func(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Compute pairwise similarities between rows of x and rows of y.
        
        Args:
            x: Array of shape (n, d)
            y: Array of shape (m, d)
            
        Returns:
            Similarity matrix of shape (n, m)
        """
        n, _ = x.shape
        m, _ = y.shape
        
        result = np.zeros((n, m), dtype=np.float64)
        
        for i in range(n):
            similarities = point_similarity_func(x[i:i+1], y)
            if isinstance(similarities, (int, float)):
                result[i, :] = similarities
            else:
                result[i, :] = similarities.flatten()
        
        return result
    
    return pairwise_func


def memory_efficient_pairwise_similarity(
    data: np.ndarray,
    point_similarity_func: Callable[[np.ndarray, np.ndarray], float | np.ndarray],
    max_memory_gb: float = 2.0,
    use_symmetry: bool = True
) -> np.ndarray:
    """
    High-level interface for memory-efficient pairwise similarity computation.
    
    This is specifically designed for similarity metrics (like Jaccard) that return
    similarity values rather than distances.
    
    Args:
        data: Input data of shape (n_samples, n_features)
        point_similarity_func: Function that computes similarity from point to array
        max_memory_gb: Maximum memory to use in GB
        use_symmetry: Whether to exploit symmetry
        
    Returns:
        Pairwise similarity matrix of shape (n_samples, n_samples)
    """
    # Create pairwise function from point similarity function
    pairwise_func = create_pairwise_similarity_func(point_similarity_func)
    
    # Use adaptive computation
    return adaptive_pairwise_computation(
        data, pairwise_func, max_memory_gb, use_symmetry
    )


def compiled_pairwise(data: np.ndarray, metric: str,
                      row_fn: Callable[..., np.ndarray],
                      **kwargs: Any) -> np.ndarray:
    """
    Pairwise matrix from scipy's compiled pdist, for the metrics it defines identically.

    For Euclidean, squared Euclidean, Manhattan, Chebyshev and Minkowski
    distance, scipy's definition is this package's, and its C loop differences
    each pair directly: exact, with no n x n x d intermediate, and several times
    faster than any numpy formulation. Memory is the n x n result plus the
    condensed n(n-1)/2 vector it is expanded from.

    Rows holding NaN or infinity are the exception. pdist does not propagate
    NaN the way numpy does - its Chebyshev skips it - and squareform writes 0
    on the diagonal even where the point-to-point distance is NaN. Those rows,
    and their columns, are recomputed with the metric's own point-to-array
    function, so every mode agrees on them.

    Args:
        data: Input of shape (n_samples, n_features)
        metric: scipy metric name
        row_fn: The metric's point-to-array function, row_fn(point, array)
        **kwargs: Passed to pdist and to row_fn (p for Minkowski)

    Returns:
        (n_samples, n_samples) distance matrix
    """
    from scipy.spatial.distance import pdist, squareform

    data = np.asarray(data, dtype=np.float64)
    # Any: scipy's stubs type metric as a Literal of its names, overloaded
    # against the keyword arguments each one takes.
    name: Any = metric
    result = squareform(pdist(data, name, **kwargs))
    for i in np.flatnonzero(~np.all(np.isfinite(data), axis=1)):
        result[i, :] = result[:, i] = row_fn(data[i], data, **kwargs)
    return result


def compiled_cross(x: np.ndarray, y: np.ndarray, metric: str,
                   row_fn: Callable[..., np.ndarray], **kwargs: Any) -> np.ndarray:
    """
    Cross matrix from scipy's compiled cdist, for the metrics it defines identically.

    The counterpart of compiled_pairwise for two sets: cell (i, j) is the
    distance between x[i] and y[j]. Rows of x holding NaN or infinity are
    recomputed with the metric's point-to-array function, and columns of y
    likewise, so that the matrix agrees with point-to-array calls on them.

    Args:
        x: Input of shape (n, n_features)
        y: Input of shape (m, n_features)
        metric: scipy metric name
        row_fn: The metric's point-to-array function, row_fn(point, array)
        **kwargs: Passed to cdist and to row_fn (p for Minkowski)

    Returns:
        (n, m) distance matrix
    """
    from scipy.spatial.distance import cdist

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    name: Any = metric
    result = cdist(x, y, name, **kwargs)
    for i in np.flatnonzero(~np.all(np.isfinite(x), axis=1)):
        result[i, :] = row_fn(x[i], y, **kwargs)
    for j in np.flatnonzero(~np.all(np.isfinite(y), axis=1)):
        result[:, j] = row_fn(y[j], x, **kwargs)
    return result
