# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Utility functions for information-theoretic metrics (Mutual Information, Entropy, etc.)"""

import numpy as np


def validate_discrete_samples(x: np.ndarray, y: np.ndarray, name_x: str = "X", name_y: str = "Y") -> None:
    """
    Validate that two arrays are suitable for information-theoretic computation.
    
    Checks:
    1. Both arrays are 1D
    2. Both arrays have the same length
    3. Arrays are non-empty
    
    Args:
        x: First array of discrete samples
        y: Second array of discrete samples
        name_x: Name of first variable for error messages
        name_y: Name of second variable for error messages
        
    Raises:
        ValueError: If arrays don't meet requirements
        
    Examples:
        >>> validate_discrete_samples(np.array([1, 2, 3]), np.array([4, 5, 6]))  # Valid
        >>> validate_discrete_samples(np.array([1, 2]), np.array([3, 4, 5]))  # Raises ValueError
    """
    if x.ndim != 1:
        raise ValueError(f"{name_x} must be 1D array, got shape {x.shape}")
    if y.ndim != 1:
        raise ValueError(f"{name_y} must be 1D array, got shape {y.shape}")
    if len(x) == 0 or len(y) == 0:
        raise ValueError(f"Arrays cannot be empty: len({name_x})={len(x)}, len({name_y})={len(y)}")
    if len(x) != len(y):
        raise ValueError(f"Arrays must have same length: len({name_x})={len(x)}, len({name_y})={len(y)}")


def compute_entropy(counts: np.ndarray, base: str = 'e') -> float:
    """
    Compute Shannon entropy from counts or frequencies.
    
    H(X) = -Σ p(x) * log(p(x))
    
    where p(x) = count(x) / total_count
    
    Args:
        counts: Array of counts (non-negative integers) or frequencies
        base: Logarithm base - 'e' (nats), '2' (bits), or '10'
        
    Returns:
        Shannon entropy (non-negative float)
        
    Examples:
        >>> compute_entropy(np.array([50, 50]))  # Uniform binary
        0.693...  # ln(2) in nats
        
        >>> compute_entropy(np.array([50, 50]), base='2')  
        1.0  # 1 bit for uniform binary
        
        >>> compute_entropy(np.array([100, 0]))  # Deterministic
        0.0
    """
    counts = np.asarray(counts, dtype=float)
    
    if np.any(counts < 0):
        raise ValueError("Counts must be non-negative")
    
    total = np.sum(counts)
    if total == 0:
        return 0.0
    
    # Compute probabilities
    probs = counts / total
    
    # Filter out zeros to avoid log(0)
    nonzero_probs = probs[probs > 0]
    
    # Compute entropy
    if base == 'e':
        entropy = -np.sum(nonzero_probs * np.log(nonzero_probs))
    elif base == '2':
        entropy = -np.sum(nonzero_probs * np.log2(nonzero_probs))
    elif base == '10':
        entropy = -np.sum(nonzero_probs * np.log10(nonzero_probs))
    else:
        raise ValueError(f"Unknown base: {base}. Use 'e', '2', or '10'.")
    
    return float(entropy)


def compute_joint_entropy(joint_counts: np.ndarray, base: str = 'e') -> float:
    """
    Compute joint entropy from a contingency table (joint counts).
    
    H(X, Y) = -Σ Σ p(x, y) * log(p(x, y))
    
    Args:
        joint_counts: 2D array of joint counts (contingency table)
        base: Logarithm base - 'e' (nats), '2' (bits), or '10'
        
    Returns:
        Joint entropy (non-negative float)
        
    Examples:
        >>> # Independent variables: H(X,Y) = H(X) + H(Y)
        >>> joint = np.array([[25, 25], [25, 25]])  # Independent uniform
        >>> compute_joint_entropy(joint, base='2')
        2.0  # Two bits (sum of individual entropies)
    """
    joint_counts = np.asarray(joint_counts, dtype=float)
    
    if joint_counts.ndim != 2:
        raise ValueError(f"Joint counts must be 2D array, got shape {joint_counts.shape}")
    
    if np.any(joint_counts < 0):
        raise ValueError("Joint counts must be non-negative")
    
    # Flatten and compute like regular entropy
    return compute_entropy(joint_counts.flatten(), base=base)


def compute_contingency_table(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute contingency table (joint frequency table) from two discrete sample arrays.
    
    Args:
        x: First array of discrete samples
        y: Second array of discrete samples (same length as x)
        
    Returns:
        Tuple of (contingency_table, x_unique, y_unique) where:
        - contingency_table[i, j] = count of samples where x == x_unique[i] and y == y_unique[j]
        - x_unique: Sorted unique values in x
        - y_unique: Sorted unique values in y
        
    Examples:
        >>> x = np.array([0, 0, 1, 1])
        >>> y = np.array([0, 1, 0, 1])
        >>> table, x_uniq, y_uniq = compute_contingency_table(x, y)
        >>> table
        array([[1, 1],
               [1, 1]])
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    validate_discrete_samples(x, y)
    
    # Get unique values
    x_unique = np.unique(x)
    y_unique = np.unique(y)
    
    # Create mapping from value to index
    x_map = {val: idx for idx, val in enumerate(x_unique)}
    y_map = {val: idx for idx, val in enumerate(y_unique)}
    
    # Build contingency table
    table = np.zeros((len(x_unique), len(y_unique)), dtype=int)
    
    for xi, yi in zip(x, y):
        table[x_map[xi], y_map[yi]] += 1
    
    return table, x_unique, y_unique


def compute_mutual_information(x: np.ndarray, y: np.ndarray, 
                               base: str = 'e',
                               normalize: str | None = None) -> float:
    """
    Compute Mutual Information between two discrete variables.
    
    I(X; Y) = H(X) + H(Y) - H(X, Y)
    
    This measures the statistical dependence between X and Y:
    - I(X; Y) = 0 ⟺ X and Y are independent
    - I(X; Y) = H(X) when Y = X (or any deterministic function of X)
    
    Args:
        x: Array of discrete samples for variable X
        y: Array of discrete samples for variable Y (same length as x)
        base: Logarithm base - 'e' (nats), '2' (bits), or '10'
        normalize: Normalization method:
            - None: Return raw MI (default)
            - 'arithmetic': NMI = 2 * I(X;Y) / (H(X) + H(Y)), bounded [0, 1]
            - 'geometric': NMI = I(X;Y) / sqrt(H(X) * H(Y)), bounded [0, 1]
            - 'min': NMI = I(X;Y) / min(H(X), H(Y)), bounded [0, 1]
            - 'max': NMI = I(X;Y) / max(H(X), H(Y)), bounded [0, 1]
        
    Returns:
        Mutual information (or normalized MI) as float
        
    Notes:
        - MI is symmetric: I(X; Y) = I(Y; X)
        - MI is non-negative: I(X; Y) >= 0
        - For identical variables: I(X; X) = H(X)
        - Empirical MI has upward bias for small samples
        
    Examples:
        >>> x = np.array([0, 0, 1, 1, 2, 2])
        >>> y = x.copy()  # Identical
        >>> mi = compute_mutual_information(x, y, base='2')
        >>> # MI should equal entropy of x (≈ 1.585 bits for 3 equiprobable values)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    validate_discrete_samples(x, y)
    
    # Compute contingency table
    contingency, _, _ = compute_contingency_table(x, y)
    
    # Compute marginal counts
    x_counts = contingency.sum(axis=1)  # Sum over y
    y_counts = contingency.sum(axis=0)  # Sum over x
    
    # Compute entropies
    h_x = compute_entropy(x_counts, base=base)
    h_y = compute_entropy(y_counts, base=base)
    h_xy = compute_joint_entropy(contingency, base=base)
    
    # Mutual information: I(X;Y) = H(X) + H(Y) - H(X,Y)
    mi = h_x + h_y - h_xy
    
    # Handle numerical errors (MI should be non-negative)
    mi = max(0.0, mi)
    
    # Apply normalization if requested
    if normalize is None:
        return float(mi)
    
    elif normalize == 'arithmetic':
        # NMI = 2 * I(X;Y) / (H(X) + H(Y))
        denom = h_x + h_y
        if denom == 0:
            return 0.0 if mi == 0 else 1.0
        return float(2.0 * mi / denom)
    
    elif normalize == 'geometric':
        # NMI = I(X;Y) / sqrt(H(X) * H(Y))
        denom = np.sqrt(h_x * h_y)
        if denom == 0:
            return 0.0 if mi == 0 else 1.0
        return float(mi / denom)
    
    elif normalize == 'min':
        # NMI = I(X;Y) / min(H(X), H(Y))
        denom = min(h_x, h_y)
        if denom == 0:
            return 0.0 if mi == 0 else 1.0
        return float(mi / denom)
    
    elif normalize == 'max':
        # NMI = I(X;Y) / max(H(X), H(Y))
        denom = max(h_x, h_y)
        if denom == 0:
            return 0.0 if mi == 0 else 1.0
        return float(mi / denom)
    
    else:
        raise ValueError(f"Unknown normalization: {normalize}. "
                        f"Use None, 'arithmetic', 'geometric', 'min', or 'max'.")


def compute_joint_entropy_from_samples(x: np.ndarray, y: np.ndarray, 
                                       base: str = 'e') -> float:
    """
    Compute Joint Entropy H(X,Y) directly from discrete samples.
    
    H(X, Y) = -Σ Σ p(x, y) * log(p(x, y))
    
    This measures the total uncertainty in the joint system (X, Y).
    It is NOT a metric in the mathematical sense (d(x,x) != 0).
    
    Args:
        x: Array of discrete samples for variable X
        y: Array of discrete samples for variable Y (same length as x)
        base: Logarithm base - 'e', '2', or '10'
        
    Returns:
        Joint entropy as float
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    validate_discrete_samples(x, y)
    
    # Compute contingency table
    contingency, _, _ = compute_contingency_table(x, y)
    
    return compute_joint_entropy(contingency, base=base)


def compute_entropy_from_samples(x: np.ndarray, base: str = 'e') -> float:
    """
    Compute Shannon entropy directly from discrete samples.
    
    Convenience function that computes value counts and then entropy.
    
    Args:
        x: 1D array of discrete samples
        base: Logarithm base - 'e' (nats), '2' (bits), or '10'
        
    Returns:
        Shannon entropy of the empirical distribution
        
    Examples:
        >>> x = np.array([0, 0, 1, 1])  # Uniform binary samples
        >>> compute_entropy_from_samples(x, base='2')
        1.0  # 1 bit
    """
    x = np.asarray(x)
    
    if x.ndim != 1:
        raise ValueError(f"Input must be 1D array, got shape {x.shape}")
    if len(x) == 0:
        raise ValueError("Input array cannot be empty")
    
    # Get counts of unique values
    _, counts = np.unique(x, return_counts=True)
    
    return compute_entropy(counts, base=base)


def compute_variation_of_information(x: np.ndarray, y: np.ndarray,
                                     base: str = 'e',
                                     normalize: bool = False) -> float:
    """
    Compute Variation of Information (VI) distance between two discrete variables.
    
    VI(X, Y) = H(X|Y) + H(Y|X) = H(X,Y) - I(X;Y)
    
    This is a TRUE METRIC that measures the information not shared between X and Y.
    
    Properties:
    - ✅ Symmetric: VI(X,Y) = VI(Y,X)
    - ✅ Non-negative: VI(X,Y) >= 0
    - ✅ Identity: VI(X,Y) = 0 ⟺ X and Y are equal up to a renaming of values
    - ✅ Triangle inequality: VI(X,Z) <= VI(X,Y) + VI(Y,Z)
    - Bounded: 0 <= VI(X,Y) <= H(X) + H(Y)
    
    Args:
        x: Array of discrete samples for variable X
        y: Array of discrete samples for variable Y (same length as x)
        base: Logarithm base - 'e' (nats), '2' (bits), or '10'
        normalize: If True, return normalized VI: VI / (H(X) + H(Y)), bounded [0, 1]
        
    Returns:
        Variation of Information as float
        
    Edge Cases:
        - Identical variables: VI = 0
        - Independent variables: VI = H(X) + H(Y) (maximum)
        - Deterministic mapping Y = f(X): VI = H(X) - H(Y) if f is not injective
        
    Examples:
        >>> x = np.array([0, 0, 1, 1, 2, 2])
        >>> y = x.copy()  # Identical
        >>> compute_variation_of_information(x, y)
        0.0  # No information loss
        
        >>> # Independent variables
        >>> x = np.array([0, 0, 1, 1])
        >>> y = np.array([0, 1, 0, 1])
        >>> vi = compute_variation_of_information(x, y, base='2')
        >>> # VI ≈ H(X) + H(Y) = 2 bits
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    validate_discrete_samples(x, y)
    
    # Compute contingency table
    contingency, _, _ = compute_contingency_table(x, y)
    
    # Compute marginal counts
    x_counts = contingency.sum(axis=1)  # Sum over y
    y_counts = contingency.sum(axis=0)  # Sum over x
    
    # Compute entropies
    h_x = compute_entropy(x_counts, base=base)
    h_y = compute_entropy(y_counts, base=base)
    h_xy = compute_joint_entropy(contingency, base=base)
    
    # Mutual information: I(X;Y) = H(X) + H(Y) - H(X,Y)
    mi = h_x + h_y - h_xy
    mi = max(0.0, mi)  # Handle numerical errors
    
    # Variation of Information: VI = H(X,Y) - I(X;Y)
    # Equivalent to: VI = H(X|Y) + H(Y|X) = 2*H(X,Y) - H(X) - H(Y)
    vi = h_xy - mi
    
    # Handle numerical errors (VI should be non-negative)
    vi = max(0.0, vi)
    
    if normalize:
        # Normalized VI: VI / (H(X) + H(Y))
        denom = h_x + h_y
        if denom == 0:
            return 0.0
        return float(vi / denom)
    
    return float(vi)


# =============================================================================
# Normalized Compression Distance (NCD) Utilities
# =============================================================================


def _to_bytes(data) -> bytes:
    """
    Convert input data to bytes for compression.
    
    Args:
        data: str, bytes, or any object with a string representation
        
    Returns:
        bytes representation of the data
        
    Raises:
        TypeError: If data is None
    """
    if data is None:
        raise TypeError("NCD input cannot be None")
    if isinstance(data, bytes):
        return data
    if isinstance(data, str):
        return data.encode('utf-8')
    # Fallback: convert to string then bytes
    return str(data).encode('utf-8')


def compress_data(data, compressor=None) -> int:
    """
    Compress data and return the compressed size in bytes.
    
    Args:
        data: Input data (str, bytes, or convertible to string)
        compressor: Callable that takes bytes and returns compressed bytes.
                    Defaults to gzip.compress (level 9).
                    
    Returns:
        Length of compressed data in bytes
        
    Examples:
        >>> compress_data("hello world")  # gzip compressed size
        31
        >>> import bz2
        >>> compress_data("hello world", compressor=bz2.compress)
        40
    """
    import gzip
    
    if compressor is None:
        compressor = lambda b: gzip.compress(b, compresslevel=9)
    
    data_bytes = _to_bytes(data)
    return len(compressor(data_bytes))


def compute_ncd(x, y, compressor=None) -> float:
    """
    Compute Normalized Compression Distance between two data objects.
    
    NCD approximates the incomputable Normalized Information Distance (NID),
    which is based on Kolmogorov complexity. It replaces K(x) with C(x),
    the compressed size of x using a real-world compressor.
    
    Formula:
        NCD(x, y) = [C(xy) - min(C(x), C(y))] / max(C(x), C(y))
    
    where C(x) is the compressed length of x, and xy is the concatenation
    of x and y. A real compressor need not give C(xy) == C(yx), so the
    smaller of the two is used and the value is exactly symmetric. Identical
    inputs give exactly 0: a real compressor would give a small positive
    value, its overhead on the repeated input, which is no difference between
    x and itself.
    
    This is an APPROXIMATION of Kolmogorov complexity distance.
    The quality of the approximation depends on the compressor used.
    
    Args:
        x: First data object (str or bytes)
        y: Second data object (str or bytes)
        compressor: Callable(bytes) -> bytes. Compressor function.
                    Defaults to gzip.compress (level 9).
                    Alternatives: bz2.compress, lzma.compress
    
    Returns:
        NCD value as float, typically in [0, 1+ε]
        - 0 means identical (after compression)
        - 1 means maximally different
        - Values slightly above 1 are possible due to compressor imperfections
    
    Raises:
        TypeError: If inputs are None
        ValueError: If compressed sizes are invalid
        
    Notes:
        - NCD is symmetric: NCD(x, y) = NCD(y, x), exactly
        - NCD(x, x) = 0, exactly
        - The triangle inequality holds only approximately, up to compressor
          imperfections
        - For best accuracy, use lzma (slowest) or bz2
        - For speed, use gzip (default)
        - Very short inputs may give unreliable results due to
          compressor overhead (headers, dictionaries)
        
    Examples:
        >>> compute_ncd("hello", "hello")  # Identical → 0.0
        >>> compute_ncd("hello", "world")  # Different → closer to 1
        >>> import lzma
        >>> compute_ncd("hello", "world", compressor=lzma.compress)
    """
    import gzip
    
    if compressor is None:
        compressor = lambda b: gzip.compress(b, compresslevel=9)
    
    # Convert to bytes
    x_bytes = _to_bytes(x)
    y_bytes = _to_bytes(y)
    if x_bytes == y_bytes:
        return 0.0
    
    # Compress individual and concatenated, in both orders
    cx = len(compressor(x_bytes))
    cy = len(compressor(y_bytes))
    cxy = min(len(compressor(x_bytes + y_bytes)), len(compressor(y_bytes + x_bytes)))
    
    # Handle edge case: max compressed size is 0
    max_c = max(cx, cy)
    if max_c == 0:
        return 0.0
    
    min_c = min(cx, cy)
    
    # NCD formula
    ncd = (cxy - min_c) / max_c
    
    return float(ncd)

