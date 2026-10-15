import numpy as np
import pytest

from energywise.common.geo import (
    county_centroids,
    distance_matrix_km,
    geometry_centroid,
    haversine_km,
    points_in_geometry,
)
from tests.ops_fixtures import mini_geojson, square


def test_square_centroid():
    lon, lat = geometry_centroid({"type": "Polygon", "coordinates": [square(0.0, 0.0, 2.0)]})
    assert (lon, lat) == pytest.approx((1.0, 1.0))


def test_l_shape_centroid_is_area_weighted():
    # 2x2 square minus its top-right 1x1 quadrant: three unit squares centered at
    # (0.5, 0.5), (1.5, 0.5), (0.5, 1.5) -> centroid (5/6, 5/6).
    ring = [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2], [0, 0]]
    lon, lat = geometry_centroid({"type": "Polygon", "coordinates": [ring]})
    assert (lon, lat) == pytest.approx((5 / 6, 5 / 6))


def test_multipolygon_weights_parts_by_area_and_ignores_orientation():
    big = square(0.0, 0.0, 2.0)  # area 4, centroid (1, 1)
    small = list(reversed(square(10.0, 0.0, 1.0)))  # area 1 (clockwise), centroid (10.5, 0.5)
    lon, lat = geometry_centroid({"type": "MultiPolygon", "coordinates": [[big], [small]]})
    assert lon == pytest.approx((4 * 1.0 + 1 * 10.5) / 5)
    assert lat == pytest.approx((4 * 1.0 + 1 * 0.5) / 5)


def test_hole_is_subtracted():
    outer = square(0.0, 0.0, 4.0)  # area 16, centroid (2, 2)
    hole = square(2.0, 2.0, 2.0)  # area 4, centroid (3, 3)
    lon, _ = geometry_centroid({"type": "Polygon", "coordinates": [outer, hole]})
    assert lon == pytest.approx((16 * 2 - 4 * 3) / 12)


def test_points_in_geometry_handles_holes():
    geom = {"type": "Polygon", "coordinates": [square(0.0, 0.0, 4.0), square(1.0, 1.0, 2.0)]}
    inside = points_in_geometry(np.array([0.5, 2.0, 5.0]), np.array([0.5, 2.0, 2.0]), geom)
    assert inside.tolist() == [True, False, False]


def test_haversine_sf_to_la():
    d = haversine_km(37.7749, -122.4194, 34.0522, -118.2437)
    assert float(d) == pytest.approx(559, abs=2)


def test_haversine_is_vectorized_and_zero_on_self():
    lat = np.array([0.0, 10.0])
    lon = np.array([0.0, 20.0])
    assert haversine_km(lat, lon, lat, lon) == pytest.approx([0.0, 0.0])
    # One degree of longitude on the equator = 2*pi*R/360.
    assert distance_matrix_km([0.0], [0.0], [0.0], [1.0])[0, 0] == pytest.approx(111.195, abs=1e-3)


def test_county_centroids_schema():
    cent = county_centroids(mini_geojson())
    assert list(cent.columns) == ["county_fips", "lat", "lon"]
    assert cent["lat"].tolist() == pytest.approx([37.5] * 3)
    assert cent["lon"].tolist() == pytest.approx([-121.5, -120.5, -119.5])
