# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Information-theoretic similarity and distance measures.

This module provides information-theoretic metrics for measuring
similarity and dependence between variables:

- Mutual Information: Measures statistical dependence between discrete variables
- Variation of Information: True metric measuring information distance
- Joint Entropy: Total uncertainty in joint system (H(X,Y))
- Normalized Compression Distance: Kolmogorov complexity approximation via compression
"""

from .mutual_information import MutualInformationSimilarity, mutual_information_similarity
from .variation_of_information import VariationOfInformationDistance, variation_of_information_distance
from .joint_entropy import JointEntropyDistance, joint_entropy_distance
from .ncd import NormalizedCompressionDistance, normalized_compression_distance

__all__ = [
    'MutualInformationSimilarity',
    'mutual_information_similarity',
    'VariationOfInformationDistance',
    'variation_of_information_distance',
    'JointEntropyDistance',
    'joint_entropy_distance',
    'NormalizedCompressionDistance',
    'normalized_compression_distance',
]
