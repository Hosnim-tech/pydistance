# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the distribution measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "kullback_leibler": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=False,
        metric=False,
        input='probability vectors',
        identity=0.0,
        reference='Kullback and Leibler (1951)',
        function='kullback_leibler_divergence',
        notes='A divergence: asymmetric, and infinite where q is 0 and p is not.',
    ),
    "jensen_shannon": dict(
        kind='distance',
        range=(0.0, 1.0),
        symmetric=True,
        metric=True,
        input='probability vectors',
        identity=0.0,
        reference='Lin (1991); Endres and Schindelin (2003)',
        function='jensen_shannon_distance',
        notes='The square root of the divergence, a metric. At most 1 in base 2, sqrt(ln 2) in base e.',
    ),
    "hellinger": dict(
        kind='distance',
        range=(0.0, 1.0),
        symmetric=True,
        metric=True,
        input='probability vectors',
        identity=0.0,
        reference='Hellinger (1909)',
        function='hellinger_distance',
    ),
    "bhattacharyya": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='probability vectors',
        identity=0.0,
        reference='Bhattacharyya (1943)',
        function='bhattacharyya_distance',
        notes='Infinite for distributions with disjoint supports. Not a metric.',
    ),
    "jeffrey": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='probability vectors',
        identity=0.0,
        reference='Jeffreys (1946)',
        function='jeffrey_divergence',
        notes='The symmetrised Kullback-Leibler divergence. Not a metric.',
    ),
    "total_variation": dict(
        kind='distance',
        range=(0.0, 1.0),
        symmetric=True,
        metric=True,
        input='probability vectors',
        identity=0.0,
        reference='Deza and Deza (2009), Encyclopedia of Distances',
        function='total_variation_distance',
    ),
    "vicis_wave_hedges": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='probability vectors',
        identity=0.0,
        reference='Cha (2007)',
        function='vicis_wave_hedges_distance',
    ),
    "vicis_symmetric_chi_square": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='probability vectors',
        identity=0.0,
        reference='Cha (2007)',
        function='vicis_symmetric_chi_square_distance',
    ),
}
