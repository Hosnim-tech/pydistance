# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Structure distance metrics for sequences, trees, and graphs.

This module provides distance metrics for structured data including:
- Edit distance (Levenshtein) for strings and sequences
- Normalized edit distance variants (sum and max normalization)
- Tree edit distance (Zhang-Shasha) for ordered labeled trees
- Graph edit distance (Riesen-Bunke bipartite approximation) for labeled graphs

Unlike numeric distances that operate on fixed-dimension vectors,
structure distances handle variable-length sequences, hierarchical
structures (trees), and graph topologies.
"""

from .edit_distance import EditDistance, edit_distance
from .normalized_edit_distance import (
    NormalizedEditDistanceSum, normalized_edit_distance_sum,
    NormalizedEditDistanceMax, normalized_edit_distance_max,
)
from .tree_edit_distance import TreeEditDistance, tree_edit_distance
from .graph_distance import GraphEditDistance, graph_edit_distance
from .damerau_levenshtein import DamerauLevenshteinDistance, damerau_levenshtein_distance
from .lcs import LCSDistance, lcs_distance
from .smith_waterman import SmithWatermanSimilarity, smith_waterman_similarity
from .jaro import JaroSimilarity, jaro_similarity
from .jaro_winkler import JaroWinklerSimilarity, jaro_winkler_similarity
__all__ = [
    "EditDistance", "edit_distance",
    "NormalizedEditDistanceSum", "normalized_edit_distance_sum",
    "NormalizedEditDistanceMax", "normalized_edit_distance_max",
    "TreeEditDistance", "tree_edit_distance",
    "GraphEditDistance", "graph_edit_distance",
    "DamerauLevenshteinDistance", "damerau_levenshtein_distance",
    "LCSDistance", "lcs_distance",
    "SmithWatermanSimilarity", "smith_waterman_similarity",
    "JaroSimilarity", "jaro_similarity",
    "JaroWinklerSimilarity", "jaro_winkler_similarity",
]