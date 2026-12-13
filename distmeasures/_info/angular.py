# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the angular measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "cosine": dict(
        kind='similarity',
        range=(-1.0, 1.0),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=1.0,
        conversion='(1-s)/2',
        reference='Salton and McGill (1983)',
        function='cosine_similarity',
        notes='Identity value for a non-zero vector; vectors that differ only by a positive scale also score 1.',
    ),
    "angular_distance": dict(
        kind='distance',
        range=(0.0, math.pi),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=0.0,
        reference='Deza and Deza (2009), Encyclopedia of Distances',
        function='angular_distance',
        notes='A metric on directions; on vectors a pseudometric, since x and 2x are at distance 0.',
    ),
    "inner_product": dict(
        kind='similarity',
        range=(-INF, INF),
        symmetric=True,
        metric=False,
        input='vectors',
        reference='Deza and Deza (2009), Encyclopedia of Distances',
        function='inner_product_similarity',
        notes='Unbounded, and largest for long vectors rather than for x itself, so it has no conversion to a distance.',
    ),
    "pearson": dict(
        kind='similarity',
        range=(-1.0, 1.0),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=1.0,
        conversion='(1-s)/2',
        reference='Pearson (1895)',
        function='pearson_similarity',
    ),
    "correlation": dict(
        kind='distance',
        range=(0.0, 2.0),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=0.0,
        reference='Deza and Deza (2009), Encyclopedia of Distances',
        function='correlation_distance',
        notes="1 - Pearson's r. Not a metric, and 0 for any two vectors related by a positive affine map.",
    ),
}
