# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Distances between points on the Earth, given as (latitude, longitude) in degrees.

- The haversine distance, along a great circle of a spherical Earth
- Vincenty's geodesic distance on the WGS-84 ellipsoid

Results are in kilometres by default; unit="m", "mi" or "nmi" changes that.
"""

from .haversine import HaversineDistance, haversine_distance
from .vincenty import VincentyDistance, vincenty_distance

__all__ = [
    "HaversineDistance", "haversine_distance",
    "VincentyDistance", "vincenty_distance",
]
