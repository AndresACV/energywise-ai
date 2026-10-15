"""Lightweight geometry helpers (numpy only) for county-scale service-area analysis.

Why not geopandas/shapely: they are an optional extra (`geo`) and the optimization
milestone only needs centroids, point-in-polygon tests and great-circle distances.

Centroids are computed with the planar shoelace formula directly on lon/lat degrees.
At county scale (< ~2 degrees across) the distortion of treating degrees as a plane is
small relative to the jitter and straight-line travel approximations used downstream,
so this is acceptable here; it would NOT be acceptable for large or polar regions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energywise.ingestion.boundaries import GEOID_PROPERTY

EARTH_RADIUS_KM = 6371.0088  # IUGG mean Earth radius


def _ring_area_centroid(ring: list[list[float]]) -> tuple[float, float, float]:
    """Signed planar area and centroid (lon, lat) of a closed or open linear ring."""
    xy = np.asarray(ring, dtype=float)[:, :2]
    x, y = xy[:, 0], xy[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if area == 0.0:
        # Degenerate ring: fall back to the vertex mean so callers still get a point.
        return 0.0, float(x.mean()), float(y.mean())
    cx = ((x + x1) * cross).sum() / (6.0 * area)
    cy = ((y + y1) * cross).sum() / (6.0 * area)
    return float(area), float(cx), float(cy)


def _polygons(geometry: dict[str, Any]) -> list[list[list[list[float]]]]:
    """Normalize Polygon / MultiPolygon to a list of polygons (each a list of rings)."""
    gtype = geometry["type"]
    if gtype == "Polygon":
        return [geometry["coordinates"]]
    if gtype == "MultiPolygon":
        return list(geometry["coordinates"])
    raise ValueError(f"Unsupported geometry type: {gtype}")


def geometry_centroid(geometry: dict[str, Any]) -> tuple[float, float]:
    """Area-weighted centroid (lon, lat) of a GeoJSON Polygon or MultiPolygon.

    Holes are subtracted (by absolute area, so ring orientation does not matter) and
    multipolygon parts are weighted by their area, so small islands barely move it.
    """
    total_area, sx, sy = 0.0, 0.0, 0.0
    for rings in _polygons(geometry):
        for i, ring in enumerate(rings):
            area, cx, cy = _ring_area_centroid(ring)
            weight = abs(area) if i == 0 else -abs(area)
            total_area += weight
            sx += weight * cx
            sy += weight * cy
    if total_area == 0.0:
        first = np.asarray(_polygons(geometry)[0][0], dtype=float)
        return float(first[:, 0].mean()), float(first[:, 1].mean())
    return sx / total_area, sy / total_area


def points_in_geometry(lon: np.ndarray, lat: np.ndarray, geometry: dict[str, Any]) -> np.ndarray:
    """Vectorized even-odd ray casting: boolean mask of points inside the geometry.

    Holes are handled naturally by the even-odd rule (a hole ring adds one crossing).
    """
    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    inside_any = np.zeros(lon.shape, dtype=bool)
    for rings in _polygons(geometry):
        inside = np.zeros(lon.shape, dtype=bool)
        for ring in rings:
            xy = np.asarray(ring, dtype=float)[:, :2]
            x0, y0 = xy[:, 0], xy[:, 1]
            x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
            # Edges straddling each point's latitude (points x edges broadcast).
            py = lat[:, None]
            straddle = (y0 > py) != (y1 > py)
            with np.errstate(divide="ignore", invalid="ignore"):
                x_cross = x0 + (py - y0) * (x1 - x0) / (y1 - y0)
            crossings = (straddle & (lon[:, None] < x_cross)).sum(axis=1)
            inside ^= crossings % 2 == 1
        inside_any |= inside
    return inside_any


def county_geometries(geojson: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map county FIPS -> GeoJSON geometry."""
    return {str(f["properties"][GEOID_PROPERTY]): f["geometry"] for f in geojson["features"]}


def county_centroids(geojson: dict[str, Any]) -> pd.DataFrame:
    """One row per county: county_fips, lat, lon (area-weighted planar centroid)."""
    rows = []
    for fips, geometry in county_geometries(geojson).items():
        lon, lat = geometry_centroid(geometry)
        rows.append({"county_fips": fips, "lat": lat, "lon": lon})
    return pd.DataFrame(rows).sort_values("county_fips").reset_index(drop=True)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km; inputs broadcast like numpy arrays (degrees)."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def distance_matrix_km(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    """Pairwise haversine distances, shape (len(a), len(b))."""
    lat_a, lon_a = np.asarray(lat_a, dtype=float), np.asarray(lon_a, dtype=float)
    return haversine_km(lat_a[:, None], lon_a[:, None], np.asarray(lat_b), np.asarray(lon_b))


def offset_km(lat: np.ndarray, lon: np.ndarray, dy_km: np.ndarray, dx_km: np.ndarray):
    """Shift points by (north, east) kilometres using a local equirectangular step."""
    lat = np.asarray(lat, dtype=float)
    new_lat = lat + np.degrees(np.asarray(dy_km) / EARTH_RADIUS_KM)
    new_lon = np.asarray(lon, dtype=float) + np.degrees(
        np.asarray(dx_km) / (EARTH_RADIUS_KM * np.cos(np.radians(lat)))
    )
    return new_lat, new_lon
