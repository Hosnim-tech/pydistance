# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Points on the Earth, and the shape every geographic measure shares.

A point is (latitude, longitude) in decimal degrees, latitude first, as GPS
devices and most datasets give it; a set of points is an (n, 2) array (a
(2, n) array with axis=1). The modes are those of the numeric measures:
point to point, point to set, row by row, pairwise, and cross_distance()
between two sets. Distances come in kilometres unless another unit is asked
for.
"""

from typing import Any

import numpy as np

from ..base import BaseDistance
from ..utils import prepare_pairwise_computation, validate_array_shapes

#: Metres in each unit a result can be given in.
UNITS = {"km": 1000.0, "m": 1.0, "mi": 1609.344, "nmi": 1852.0}


def check_unit(unit: Any) -> float:
    """The number of metres in the unit."""
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {', '.join(UNITS)}, got {unit!r}")
    return UNITS[unit]


def coordinates(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Latitudes and longitudes, in radians, of a point (2,) or of points (n, 2)."""
    points = np.asarray(points, dtype=np.float64)
    if points.shape[-1] != 2:
        raise ValueError(f"A point is (latitude, longitude): 2 coordinates, got "
                         f"{points.shape[-1]}. Sets of points are (n, 2) arrays, or (2, n) "
                         "with axis=1.")
    latitude, longitude = points[..., 0], points[..., 1]
    if np.any(np.abs(latitude) > 90):
        raise ValueError("Latitudes must lie between -90 and 90 degrees; latitude comes "
                         "first in each point, then longitude.")
    return np.radians(latitude), np.radians(longitude)


class GeographicDistance(BaseDistance):
    """A distance between points on the Earth, from a vectorised core.

    Subclasses define name and _metres(lat1, lon1, lat2, lon2), which takes
    arrays of radians that broadcast together and returns metres.
    """

    def _metres(self, lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray,
                lon2: np.ndarray) -> np.ndarray:
        raise NotImplementedError  # pragma: no cover - every subclass defines it

    def compute(self, x: Any, y: Any = None, axis: int = 0, unit: str = "km") -> float | np.ndarray:
        """Distance between points given as (latitude, longitude) in degrees.

        Args:
            x: A point (latitude, longitude), or an (n, 2) array of points.
            y: A point or an array of points, or None for the pairwise matrix.
            axis: 0 when points are rows, 1 when they are columns.
            unit: "km" (default), "m", "mi" (statute miles) or "nmi"
                (nautical miles).

        Returns:
            A float for two points, an array otherwise.
        """
        return self._dispatch(x, y, axis, metres=check_unit(unit))

    def _between(self, a: np.ndarray, b: np.ndarray, metres: float) -> np.ndarray:
        lat1, lon1 = coordinates(a)
        lat2, lon2 = coordinates(b)
        return np.asarray(self._metres(lat1, lon1, lat2, lon2)) / metres

    def _compute_point_to_point(self, x: np.ndarray, y: np.ndarray, metres: float = 1000.0) -> float:
        return float(self._between(x, y, metres))

    def _compute_point_to_array(self, point: np.ndarray, array: np.ndarray,
                                metres: float = 1000.0) -> np.ndarray:
        return self._between(point[np.newaxis, :], array, metres)

    def _compute_array_to_array(self, x: np.ndarray, y: np.ndarray,
                                metres: float = 1000.0) -> np.ndarray:
        validate_array_shapes(x, y)
        return self._between(x, y, metres)

    def _compute_pairwise(self, x: np.ndarray, axis: int = 0, metres: float = 1000.0) -> np.ndarray:
        rows, _ = prepare_pairwise_computation(x, axis)
        rows = np.atleast_2d(rows)
        return self._between(rows[:, np.newaxis, :], rows[np.newaxis, :, :], metres)

    def _compute_cross(self, x: np.ndarray, y: np.ndarray, unit: str = "km") -> np.ndarray:
        """Every row of x against every row of y, broadcast in one call."""
        return self._between(x[:, np.newaxis, :], y[np.newaxis, :, :], check_unit(unit))
