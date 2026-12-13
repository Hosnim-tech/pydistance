# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the mixed measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "gower": dict(
        kind='distance',
        range=(0.0, 1.0),
        symmetric=True,
        metric=False,
        input='mixed rows',
        statistics=('ranges',),
        identity=0.0,
        reference='Gower (1971)',
        function='gower_distance',
        notes='Weighted mean of per-feature scores in [0, 1] over the features both records '
              'have; a metric on complete records without binary features. One minus '
              "Gower's similarity.",
    ),
    "heom": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='mixed rows',
        statistics=('ranges',),
        identity=0.0,
        reference='Wilson and Martinez (1997)',
        function='heom_distance',
        notes='Range-scaled differences and category overlap in a Euclidean sum, 1 for a '
              'missing value; a metric on complete records (a missing value is 1 even '
              'against itself).',
    ),
    "hvdm": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='mixed rows',
        requires=('fit',),
        identity=0.0,
        reference='Wilson and Martinez (1997)',
        function='hvdm_distance',
        notes='Fitted on labelled records: categories are as far apart as their class '
              'distributions, numbers scaled by four standard deviations. Two categories '
              'with the same class distribution are at distance 0, so it is a pseudometric.',
    ),
}
