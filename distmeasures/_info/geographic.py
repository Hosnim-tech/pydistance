# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Metadata for the geographic measures; the fields are those of metadata.MetricInfo."""

import math

INF = math.inf

INFO: dict[str, dict] = {
    "haversine": dict(
        kind='distance',
        range=(0.0, 20015.1145),
        symmetric=True,
        metric=True,
        input='coordinates',
        identity=0.0,
        reference='Sinnott (1984)',
        function='haversine_distance',
        notes='Great-circle distance on a sphere of radius 6371.0088 km, in km by default; '
              'points are (latitude, longitude) in degrees.',
    ),
    "vincenty": dict(
        kind='distance',
        range=(0.0, 20003.9315),
        symmetric=True,
        metric=True,
        input='coordinates',
        identity=0.0,
        reference='Vincenty (1975)',
        function='vincenty_distance',
        notes='Geodesic distance on the WGS-84 ellipsoid, in km by default, accurate to the '
              'millimetre; NaN with a warning for nearly antipodal points.',
    ),
}
