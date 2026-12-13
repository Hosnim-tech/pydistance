# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Normalized Compression Distance (NCD): an approximation of Kolmogorov complexity.

The Normalized Compression Distance approximates the incomputable Normalized
Information Distance (NID) by replacing Kolmogorov complexity K(x) with the
compressed size C(x) using a real-world compressor.

Formula:
    NCD(x, y) = [C(xy) - min(C(x), C(y))] / max(C(x), C(y))

where C(x) is the compressed length and xy is the concatenation.

.. warning::
    This is an **approximation** of Kolmogorov complexity distance.
    Kolmogorov complexity is uncomputable; NCD uses real compressors
    (gzip, bz2, lzma) as practical substitutes. The quality of the
    approximation depends on the compressor and input data.

Properties:
- Non-negative: NCD(x, y) >= 0
- Identity: NCD(x, x) = 0. A real compressor would give a small positive
  value, its overhead on the repeated input, so identical inputs are given 0
  directly; the pairwise diagonal is the same value.
- Symmetric: NCD(x, y) = NCD(y, x), exactly: C(xy) is the smaller of the
  compressed sizes of the two concatenation orders.
- Range: typically [0, 1+ε] (values slightly above 1 possible)

Supported compressors (all in the Python standard library, so no extra dependencies):
- gzip (default): fast, good for general purpose
- bz2: better compression ratio, slower
- lzma: best compression, slowest

Input format:
- str or bytes (raw data to compress)
- Unlike other information metrics, does NOT take numpy arrays
"""

from collections.abc import Callable
import numpy as np
from ..base import BaseDistance
from ..utils.information_utils import compute_ncd


class NormalizedCompressionDistance(BaseDistance):
    """
    Formula: NCD(x, y) = (C(xy) - min(C(x), C(y))) / max(C(x), C(y))
    Normalized Compression Distance: an approximation of Kolmogorov complexity distance.
    
    Computes similarity between arbitrary data objects (strings, bytes) using
    compression-based distance. Works on ANY data type without requiring
    domain-specific features or preprocessing.
    
    .. warning::
        This is an **approximation**. Kolmogorov complexity is uncomputable;
        NCD substitutes it with the compressed size from a real compressor.
        Results depend on the choice of compressor and data characteristics.
    
    This implementation:
    - Uses gzip by default (fast, available everywhere)
    - Supports bz2 and lzma for better accuracy
    - Accepts custom compressor functions
    - Handles str and bytes inputs
    - Supports pairwise mode for lists of data objects
    
    Examples:
        >>> from distmeasures.information import NormalizedCompressionDistance
        >>> ncd = NormalizedCompressionDistance()
        
        >>> # Similar strings → low NCD
        >>> ncd.compute("hello world", "hello world")  # 0.0
        
        >>> # Different strings → higher NCD
        >>> ncd.compute("aaaaaaa", "zzzzzzz")  # closer to 1
        
        >>> # With bz2 compressor
        >>> import bz2
        >>> ncd.compute("hello", "world", compressor=bz2.compress)
    """
    
    @property
    def name(self) -> str:
        return "ncd"
    
    def compute(
        self,
        x,
        y=None,
        axis: int = 0,
        compressor: Callable | None = None,
    ) -> float | np.ndarray:
        """
        Compute Normalized Compression Distance.
        
        Approximates Kolmogorov complexity distance using real compressors.
        
        Args:
            x: First data object (str or bytes), or list of data objects
               for pairwise mode
            y: Second data object (str or bytes), or None for pairwise mode
            axis: Ignored (exists for API consistency)
            compressor: Optional callable(bytes) -> bytes.
                        Defaults to gzip.compress (level 9).
                        Built-in alternatives: bz2.compress, lzma.compress
        
        Returns:
            float: NCD value for point-to-point (typically [0, 1+ε])
            np.ndarray: Pairwise NCD matrix for list input with y=None
        
        Raises:
            TypeError: If inputs are None or not str/bytes
        
        Notes:
            This is an APPROXIMATION of Kolmogorov complexity distance.
            
            NCD values:
            - 0: identical data; near 0: very similar data
            - ≈ 1: maximally different data
            - > 1: possible due to compressor imperfections
            
            For short strings (< ~100 bytes), results may be unreliable
            due to compressor header overhead dominating the compressed size.
        
        Examples:
            >>> ncd = NormalizedCompressionDistance()
            
            >>> # Point-to-point
            >>> ncd.compute("aaaa", "aaaa")  # 0.0
            >>> ncd.compute("aaaa", "zzzz")  # closer to 1
            
            >>> # Pairwise mode
            >>> data = ["hello", "hallo", "world"]
            >>> ncd.compute(data)  # Returns 3x3 NCD matrix
            
            >>> # Custom compressor
            >>> import lzma
            >>> ncd.compute("text1", "text2", compressor=lzma.compress)
        """
        if y is None:
            # Pairwise mode: x must be a list
            if not isinstance(x, (list, tuple)):
                raise TypeError(
                    "For pairwise mode (y=None), x must be a list of "
                    "data objects (str or bytes)."
                )
            return self._compute_pairwise(list(x), compressor)
        
        # Point-to-point mode
        return self._compute_point_to_point(x, y, compressor)
    
    def _compute_point_to_point(self, x, y, compressor=None) -> float:
        """Compute NCD between two data objects."""
        return compute_ncd(x, y, compressor=compressor)
    
    def _compute_pairwise(self, data_list: list, compressor=None) -> np.ndarray:
        """
        Compute pairwise NCD between all items in a list.
        
        Returns symmetric matrix where [i,j] = NCD(data_i, data_j).
        """
        n = len(data_list)
        
        if n == 0:
            return np.array([]).reshape(0, 0)
        if n == 1:
            return np.array([[0.0]])
        
        result = np.zeros((n, n), dtype=np.float64)
        
        for i in range(n):
            for j in range(i + 1, n):
                d = compute_ncd(data_list[i], data_list[j], compressor=compressor)
                result[i, j] = d
                result[j, i] = d  # Symmetric
        
        return result


def normalized_compression_distance(
    x,
    y=None,
    axis: int = 0,
    compressor: Callable | None = None,
) -> float | np.ndarray:
    """
    Compute Normalized Compression Distance (Kolmogorov complexity approximation).
    
    NCD approximates the incomputable Normalized Information Distance by
    replacing Kolmogorov complexity K(x) with compressed size C(x).
    
    .. warning::
        This is an **approximation**. Kolmogorov complexity is uncomputable.
        Results depend on the choice of compressor.
    
    Formula:
        NCD(x, y) = [C(xy) - min(C(x), C(y))] / max(C(x), C(y))
    
    Uses Python stdlib compressors (no extra dependencies):
    - gzip (default): fast, general purpose
    - bz2: better compression, slower
    - lzma: best compression, slowest
    
    Args:
        x: First data object (str/bytes), or list for pairwise mode
        y: Second data object (str/bytes), or None for pairwise
        axis: Ignored (exists for API consistency)
        compressor: Optional callable(bytes) -> bytes.
                    Defaults to gzip.compress (level 9).
    
    Returns:
        float or np.ndarray: NCD value(s), typically in [0, 1+ε]
    
    Examples:
        >>> from distmeasures.information import normalized_compression_distance
        
        >>> # Identical → 0.0
        >>> normalized_compression_distance("hello world", "hello world")
        
        >>> # Different → closer to 1
        >>> s1 = "a" * 1000
        >>> s2 = "b" * 1000
        >>> normalized_compression_distance(s1, s2)  # ≈ 1.0
        
        >>> # Pairwise
        >>> data = ["cat", "car", "bar"]
        >>> normalized_compression_distance(data)  # 3x3 matrix
        
        >>> # With bz2
        >>> import bz2
        >>> normalized_compression_distance("hello", "world", compressor=bz2.compress)
    
    See Also:
        - mutual_information_similarity: Information-theoretic similarity
        - variation_of_information_distance: True metric for discrete variables
        - NormalizedCompressionDistance: Class-based interface
    """
    calculator = NormalizedCompressionDistance()
    return calculator.compute(x, y, axis, compressor=compressor)
