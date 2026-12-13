# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the sample measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "wasserstein": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=True,
        input='samples',
        identity=0.0,
        reference='Villani (2009)',
        function='wasserstein_distance',
        notes='Order p (default 1, the earth mover\'s distance); exact in one variable, an '
              'optimal transport problem in several. A metric between distributions: samples '
              'with the same empirical distribution are at 0.',
    ),
    "energy": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=True,
        input='samples',
        identity=0.0,
        reference='Szekely and Rizzo (2013)',
        function='energy_distance',
        notes='sqrt(2E||X-Y|| - E||X-X\'|| - E||Y-Y\'||) over the two samples; scipy\'s '
              'energy_distance in one variable. A metric between distributions.',
    ),
    "mmd": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=True,
        input='samples',
        identity=0.0,
        reference='Gretton et al. (2012)',
        function='mmd_distance',
        notes='The biased V-statistic, square-rooted. A metric between distributions with a '
              'characteristic kernel (rbf, the default, or laplacian); with the linear kernel '
              'it compares the means only.',
    ),
}
