# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the timeseries measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "dtw": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='time series',
        identity=0.0,
        reference='Sakoe and Chiba (1978)',
        function='dtw_distance',
        notes='The square root of the least sum of squared differences along a warping path, '
              'as in tslearn; window=0 on series of equal length gives the Euclidean distance. '
              'Not a metric: the triangle inequality can fail, and a repeated observation is free.',
    ),
    "lcss": dict(
        kind='distance',
        range=(0.0, 1.0),
        symmetric=True,
        metric=False,
        input='time series',
        identity=0.0,
        reference='Vlachos, Kollios and Gunopulos (2002)',
        function='lcss_distance',
        notes='1 - LCSS / min(|x|, |y|), observations matching within epsilon (default 1.0, '
              'to be chosen on the scale of the data). Robust to outliers. Not a metric.',
    ),
    "erp": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=True,
        input='time series',
        identity=0.0,
        reference='Chen and Ng (2004)',
        function='erp_distance',
        notes='An edit distance on real values: a gap costs its distance from the gap value g '
              '(default 0). A metric.',
    ),
    "discrete_frechet": dict(
        kind='distance',
        range=(0.0, INF),
        symmetric=True,
        metric=False,
        input='time series',
        identity=0.0,
        reference='Eiter and Mannila (1994)',
        function='discrete_frechet_distance',
        notes='The largest distance between coupled observations, minimised over couplings. '
              'A pseudometric: the triangle inequality holds, but a repeated observation is '
              'free, so different series can be at distance 0.',
    ),
}
