# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The haversine (great-circle) distance between points on the Earth.

The length of the shortest path between two points along the surface of a
sphere, here of the Earth's mean radius, 6371.0088 km (IUGG). The Earth is
slightly flattened, so the result differs from the true geodesic by up to
about 0.5%; vincenty_distance is accurate to the millimetre where that
matters. The haversine form keeps its precision for points close together,
where the spherical law of cosines loses it.
"""

from typing import Any

import numpy as np

from ._geo import GeographicDistance

#: The mean radius of the Earth in metres (IUGG): (2a + b) / 3 for WGS-84.
EARTH_RADIUS = 6371008.8


class HaversineDistance(GeographicDistance):
    """Great-circle distance on a sphere of the Earth's mean radius.

    Formula: d = 2R asin(sqrt(sin^2(dphi/2) + cos(phi1) cos(phi2) sin^2(dlambda/2)))

    Examples:
        >>> round(HaversineDistance().compute([48.8566, 2.3522], [51.5074, -0.1278]), 1)
        343.6
    """

    @property
    def name(self) -> str:
        return "haversine"

    def _metres(self, lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray,
                lon2: np.ndarray) -> np.ndarray:
        h = (np.sin((lat2 - lat1) / 2) ** 2
             + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
        return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(np.minimum(h, 1.0)))


def haversine_distance(x: Any, y: Any = None, axis: int = 0, unit: str = "km") -> float | np.ndarray:
    """Great-circle distance between (latitude, longitude) points in degrees.

    Args:
        x: A point (latitude, longitude), or an (n, 2) array of points.
        y: A point or an array of points, or None for the pairwise matrix.
        axis: 0 when points are rows, 1 when they are columns.
        unit: "km" (default), "m", "mi" or "nmi".

    Returns:
        A float for two points, an array otherwise.

    Examples:
        >>> round(haversine_distance([48.8566, 2.3522], [51.5074, -0.1278]), 1)
        343.6
        >>> haversine_distance([0, 0], [0, 180], unit="m")
        20015114.442035925
    """
    return HaversineDistance().compute(x, y, axis, unit=unit)
