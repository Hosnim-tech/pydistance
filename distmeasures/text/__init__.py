# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Measures between strings and token sequences, for text and record linkage.

- Normalised Levenshtein similarity
- Jaccard and cosine similarities of n-grams
- The Hamming distance between strings of one length
- Monge-Elkan similarity for multi-word strings

The edit distances of the structure family (edit_distance,
damerau_levenshtein_distance, lcs_distance, jaro and jaro_winkler) apply to
strings too.
"""

from .hamming import StringHammingDistance, string_hamming_distance
from .levenshtein import LevenshteinSimilarity, levenshtein_similarity
from .monge_elkan import MongeElkanSimilarity, monge_elkan_similarity
from .ngram import (
    NGramCosineSimilarity,
    NGramJaccardSimilarity,
    ngram_cosine_similarity,
    ngram_jaccard_similarity,
)

__all__ = [
    "LevenshteinSimilarity", "levenshtein_similarity",
    "NGramJaccardSimilarity", "ngram_jaccard_similarity",
    "NGramCosineSimilarity", "ngram_cosine_similarity",
    "StringHammingDistance", "string_hamming_distance",
    "MongeElkanSimilarity", "monge_elkan_similarity",
]
