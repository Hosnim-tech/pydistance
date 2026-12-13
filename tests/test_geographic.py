# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The geographic measures: haversine and Vincenty.

Vincenty is checked against the test line of his 1975 paper and against
lengths known in closed form (a quarter of the equator, half a meridian);
haversine against scikit-learn. Where geographiclib is installed, Vincenty
is compared with Karney's geodesics on random points.
"""

import math
import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.cross import cross_distance, nearest
from distmeasures.geographic import haversine_distance, vincenty_distance
from distmeasures.geographic.haversine import EARTH_RADIUS
from distmeasures.geographic.vincenty import WGS84_A

FLINDERS_PEAK = [-37.9510334167, 144.4248678889]
BUNINYONG = [-37.6528211389, 143.9264955278]
CITIES = np.array([[48.8566, 2.3522], [51.5074, -0.1278], [40.7128, -74.0060],
                   [35.6762, 139.6503], [-33.8688, 151.2093], [34.0209, -6.8416]])

_rng = np.random.default_rng(1975)
A = np.column_stack([_rng.uniform(-89, 89, 300), _rng.uniform(-180, 180, 300)])
B = np.column_stack([_rng.uniform(-89, 89, 300), _rng.uniform(-180, 180, 300)])


class TestVincenty:

    def test_the_test_line_of_the_paper(self):
        assert vincenty_distance(FLINDERS_PEAK, BUNINYONG, unit="m") == pytest.approx(54972.271,
                                                                                    abs=5e-4)

    def test_lengths_known_in_closed_form(self):
        quarter_equator = WGS84_A * math.pi / 2
        assert vincenty_distance([0, 0], [0, 90], unit="m") == pytest.approx(quarter_equator,
                                                                             rel=1e-12)
        assert vincenty_distance([90, 0], [-90, 0]) == pytest.approx(20003.931458, abs=1e-6)
        assert vincenty_distance([10, 20], [10, 20]) == 0.0

    def test_nearly_antipodal_points_give_nan_with_a_warning(self):
        with pytest.warns(RuntimeWarning, match="did not converge for 1 pair"):
            result = vincenty_distance([[0, 0], [10, 10]], [[0.5, 179.7], [10, 11]])
        assert math.isnan(result[0]) and result[1] > 0
        assert haversine_distance([0, 0], [0.5, 179.7]) > 19900

    def test_against_karney(self):
        geodesic = pytest.importorskip("geographiclib.geodesic").Geodesic.WGS84
        ours = vincenty_distance(A, B, unit="m")
        reference = np.array([geodesic.Inverse(a[0], a[1], b[0], b[1])["s12"] for a, b in zip(A, B)])
        assert np.max(np.abs(ours - reference)) < 1e-3


class TestHaversine:

    def test_against_scikit_learn(self):
        from sklearn.metrics.pairwise import haversine_distances
        expected = haversine_distances(np.radians(A[:20]), np.radians(B[:30])) * EARTH_RADIUS
        np.testing.assert_allclose(cross_distance("haversine", A[:20], B[:30], unit="m"),
                                   expected, rtol=1e-12)

    def test_half_the_circumference(self):
        assert haversine_distance([0, 0], [0, 180], unit="m") == pytest.approx(math.pi * EARTH_RADIUS,
                                                                              rel=1e-15)

    def test_within_half_a_percent_of_the_geodesic(self):
        h, v = haversine_distance(A, B), vincenty_distance(A, B)
        assert np.max(np.abs(h - v) / v) < 0.0055


@pytest.mark.parametrize("name", ["haversine", "vincenty"])
class TestBoth:

    def test_units(self, name):
        km = get_distance(name, CITIES[0], CITIES[1])
        assert get_distance(name, CITIES[0], CITIES[1], unit="m") == pytest.approx(1000 * km,
                                                                                  rel=1e-15)
        assert get_distance(name, CITIES[0], CITIES[1], unit="mi") == pytest.approx(km / 1.609344,
                                                                                   rel=1e-15)
        assert get_distance(name, CITIES[0], CITIES[1], unit="nmi") == pytest.approx(km / 1.852,
                                                                                    rel=1e-15)
        with pytest.raises(ValueError, match="unit must be one of km, m, mi, nmi"):
            get_distance(name, CITIES[0], CITIES[1], unit="feet")

    def test_cross_rows_are_point_to_array_calls(self, name):
        result = cross_distance(name, CITIES, CITIES[::-1][:4], unit="mi")
        for i, city in enumerate(CITIES):
            np.testing.assert_array_equal(result[i], get_distance(name, city, CITIES[::-1][:4],
                                                                  unit="mi"))

    def test_longitude_wraps(self, name):
        assert get_distance(name, [10, 179], [10, -179]) == pytest.approx(
            get_distance(name, [10, -1], [10, 1]), rel=1e-9)
        assert get_distance(name, [10, 370], [12, 5]) == pytest.approx(
            get_distance(name, [10, 10], [12, 5]), rel=1e-9)

    def test_latitude_first_and_in_range(self, name):
        with pytest.raises(ValueError, match="Latitudes must lie between -90 and 90"):
            get_distance(name, [120, 10], [0, 0])
        with pytest.raises(ValueError, match="2 coordinates, got 3"):
            get_distance(name, [1, 2, 3], [0, 0, 0])

    def test_a_missing_coordinate_gives_nan(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert math.isnan(get_distance(name, [np.nan, 10], [0, 0]))

    def test_the_nearest_city(self, name):
        idx, values = nearest(name, [48.0, 2.0], CITIES, k=2)
        assert idx.tolist() == [0, 1]
