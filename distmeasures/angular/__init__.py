# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Angular distance metrics and similarities."""

from .cosine import cosine_similarity, CosineSimilarity
from .angular_distance import AngularDistance, angular_distance
from .inner_product import InnerProductSimilarity, inner_product_similarity
from .pearson import PearsonSimilarity, pearson_similarity
from .correlation_distance import CorrelationDistance, correlation_distance

__all__ = [
    "cosine_similarity",
    "CosineSimilarity",
    "AngularDistance",
    "angular_distance",
    "InnerProductSimilarity", 
    "inner_product_similarity",
    "PearsonSimilarity",
    "pearson_similarity",
    "CorrelationDistance",
    "correlation_distance",
]