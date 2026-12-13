# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the learned measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "lmnn": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=0.0,
        reference='Weinberger and Saul (2009)',
        function='lmnn_distance',
        requires=("fit",),
        notes='A Mahalanobis distance with a learned matrix: a pseudometric.',
    ),
    "rca": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=0.0,
        reference='Bar-Hillel et al. (2005)',
        function='rca_distance',
        requires=("fit",),
        notes='A Mahalanobis distance with a learned matrix: a pseudometric.',
    ),
    "nca": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=0.0,
        reference='Goldberger et al. (2004)',
        function='nca_distance',
        requires=("fit",),
        notes='A Mahalanobis distance with a learned matrix: a pseudometric.',
    ),
    "kernel": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=0.0,
        reference='Scholkopf, Smola and Muller (1997)',
        function='kernel_mahalanobis_distance',
        requires=("fit",),
        notes='A Mahalanobis distance in a kernel feature space: a pseudometric.',
    ),
    "local": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='vectors',
        identity=0.0,
        reference='Yang and Jin (2006)',
        function='local_adaptive_metric_distance',
        requires=("fit",),
        notes='Uses the metric of the region of the first point, so it can be asymmetric; not a metric.',
    ),
}
