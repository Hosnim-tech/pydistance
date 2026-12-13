# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Categorical distance metrics and similarities."""

from .match_mismatch import match_mismatch_similarity, MatchMismatchSimilarity
from .overlap_coefficient import overlap_coefficient_similarity, OverlapCoefficientSimilarity
from .gower import gower_similarity, GowerSimilarity
from .eskin import eskin_similarity, EskinSimilarity
from .iof import iof_similarity, IOFSimilarity
from .of import of_similarity, OFSimilarity
from .goodall import goodall_similarity, GoodallSimilarity
from .gambaryan import gambaryan_similarity, GambaryanSimilarity
from .lin import (lin_similarity, LinSimilarity,
                  lin_normalized_similarity, LinNormalizedSimilarity)
from .smirnov import smirnov_similarity, SmirnovSimilarity

__all__ = [
    'match_mismatch_similarity', 'MatchMismatchSimilarity',
    'overlap_coefficient_similarity', 'OverlapCoefficientSimilarity',
    'gower_similarity', 'GowerSimilarity',
    'eskin_similarity', 'EskinSimilarity',
    'iof_similarity', 'IOFSimilarity',
    'of_similarity', 'OFSimilarity',
    'goodall_similarity', 'GoodallSimilarity',
    'gambaryan_similarity', 'GambaryanSimilarity',
    'lin_similarity', 'LinSimilarity',
    'lin_normalized_similarity', 'LinNormalizedSimilarity',
    'smirnov_similarity', 'SmirnovSimilarity',
]