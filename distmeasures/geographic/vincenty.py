# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The geodesic distance on the WGS-84 ellipsoid, by Vincenty's inverse formula (1975).

The Earth is an ellipsoid, flatter at the poles, and the shortest path along
its surface is a geodesic. Vincenty's iterative solution gives its length to
within a millimetre on the WGS-84 ellipsoid that GPS uses. For two points
nearly opposite each other on the globe the iteration does not converge;
there the result is NaN, with a warning (haversine_distance, or Karney's
method in the geographiclib package, handles those points).
"""

import warnings
from typing import Any

import numpy as np

from ._geo import GeographicDistance

#: WGS-84: semi-major axis in metres, flattening, semi-minor axis.
WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
WGS84_B = (1 - WGS84_F) * WGS84_A

MAX_ITERATIONS = 200
TOLERANCE = 1e-12


def vincenty_metres(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray,
                    lon2: np.ndarray) -> np.ndarray:
    """Vincenty's inverse formula on arrays of radians that broadcast together."""
    a, f, b = WGS84_A, WGS84_F, WGS84_B
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(lat1, lon1, lat2, lon2)
    L = lon2 - lon1
    U1 = np.arctan((1 - f) * np.tan(lat1))
    U2 = np.arctan((1 - f) * np.tan(lat2))
    sinU1, cosU1, sinU2, cosU2 = np.sin(U1), np.cos(U1), np.sin(U2), np.cos(U2)
    lam = L.copy()
    pending = np.isfinite(L) & np.isfinite(U1) & np.isfinite(U2)
    sin_sigma = cos_sigma = sigma = cos2_alpha = cos_2sm = np.zeros_like(L)
    with np.errstate(invalid="ignore", divide="ignore"):
        for _ in range(MAX_ITERATIONS):
            sin_lam, cos_lam = np.sin(lam), np.cos(lam)
            sin_sigma = np.hypot(cosU2 * sin_lam, cosU1 * sinU2 - sinU1 * cosU2 * cos_lam)
            cos_sigma = sinU1 * sinU2 + cosU1 * cosU2 * cos_lam
            sigma = np.arctan2(sin_sigma, cos_sigma)
            sin_alpha = np.where(sin_sigma == 0, 0.0, cosU1 * cosU2 * sin_lam / sin_sigma)
            cos2_alpha = 1 - sin_alpha ** 2
            # On the equator cos^2(alpha) is 0 and the term is taken as 0.
            cos_2sm = np.where(cos2_alpha == 0, 0.0,
                               cos_sigma - 2 * sinU1 * sinU2 / cos2_alpha)
            C = f / 16 * cos2_alpha * (4 + f * (4 - 3 * cos2_alpha))
            following = L + (1 - C) * f * sin_alpha * (
                sigma + C * sin_sigma * (cos_2sm + C * cos_sigma * (-1 + 2 * cos_2sm ** 2)))
            pending = pending & ~(np.abs(following - lam) <= TOLERANCE)
            lam = np.where(pending | ~np.isfinite(following), following, lam)
            if not pending.any():
                break
        u2 = cos2_alpha * (a ** 2 - b ** 2) / b ** 2
        A = 1 + u2 / 16384 * (4096 + u2 * (-768 + u2 * (320 - 175 * u2)))
        B = u2 / 1024 * (256 + u2 * (-128 + u2 * (74 - 47 * u2)))
        delta_sigma = B * sin_sigma * (cos_2sm + B / 4 * (
            cos_sigma * (-1 + 2 * cos_2sm ** 2)
            - B / 6 * cos_2sm * (-3 + 4 * sin_sigma ** 2) * (-3 + 4 * cos_2sm ** 2)))
        result = b * A * (sigma - delta_sigma)
    result = np.where(sin_sigma == 0, 0.0, result)
    if pending.any():
        warnings.warn(f"Vincenty's formula did not converge for {int(pending.sum())} pair(s) "
                      "of nearly antipodal points; their distance is NaN. haversine_distance "
                      "gives the spherical distance there.", RuntimeWarning, stacklevel=5)
        result = np.where(pending, np.nan, result)
    return result


class VincentyDistance(GeographicDistance):
    """Geodesic distance on the WGS-84 ellipsoid (Vincenty's inverse formula).

    Formula: s = b A (sigma - delta_sigma), with lambda found by iteration

    Examples:
        >>> round(VincentyDistance().compute([48.8566, 2.3522], [51.5074, -0.1278]), 3)
        343.923
    """

    @property
    def name(self) -> str:
        return "vincenty"

    def _metres(self, lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray,
                lon2: np.ndarray) -> np.ndarray:
        return vincenty_metres(lat1, lon1, lat2, lon2)


def vincenty_distance(x: Any, y: Any = None, axis: int = 0, unit: str = "km") -> float | np.ndarray:
    """Geodesic distance on the WGS-84 ellipsoid between (latitude, longitude) points.

    Args:
        x: A point (latitude, longitude) in degrees, or an (n, 2) array of points.
        y: A point or an array of points, or None for the pairwise matrix.
        axis: 0 when points are rows, 1 when they are columns.
        unit: "km" (default), "m", "mi" or "nmi".

    Returns:
        A float for two points, an array otherwise; NaN, with a warning, for
        nearly antipodal points, where the iteration does not converge.

    Examples:
        >>> round(vincenty_distance([48.8566, 2.3522], [51.5074, -0.1278]), 3)
        343.923
        >>> # Flinders Peak to Buninyong, the test line of Vincenty's paper
        >>> flinders, buninyong = [-37.9510334167, 144.4248678889], [-37.6528211389, 143.9264955278]
        >>> round(vincenty_distance(flinders, buninyong, unit="m"), 3)
        54972.271
    """
    return VincentyDistance().compute(x, y, axis, unit=unit)
