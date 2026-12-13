# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the information measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "mutual_information": dict(
        kind='similarity',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='variables',
        conversion=None,
        reference='Shannon (1948); Cover and Thomas (2006)',
        function='mutual_information_similarity',
        notes='I(X; X) = H(X), so the value at identity depends on the variable. In [0, 1] with normalize.',
    ),
    "variation_of_information": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=True,
        input='variables',
        identity=0.0,
        reference='Meila (2007)',
        function='variation_of_information_distance',
        notes='A metric on partitions. In [0, 1] with normalize=True.',
    ),
    "joint_entropy": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='variables',
        identity=None,
        reference='Cover and Thomas (2006)',
        function='joint_entropy_distance',
        notes='H(X, X) = H(X), not 0: smaller means more alike, but a variable is not at distance 0 from itself.',
    ),
    "ncd": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='objects',
        identity=0.0,
        reference='Cilibrasi and Vitanyi (2005)',
        function='normalized_compression_distance',
        notes="Usually in [0, 1 + e] with a small e from the compressor's overhead. Not a metric for real compressors.",
    ),
}
