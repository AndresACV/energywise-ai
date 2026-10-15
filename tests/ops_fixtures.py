"""Tiny hand-made geography and consumption used by the optimization tests."""

from __future__ import annotations

import pandas as pd

# Three 1x1 degree square "counties" side by side around 37N (values are not real).
MINI_COUNTIES = (("06001", "Alpha", -122.0), ("06003", "Beta", -121.0), ("06005", "Gamma", -120.0))


def square(lon0: float, lat0: float, size: float = 1.0) -> list[list[float]]:
    return [[lon0, lat0], [lon0 + size, lat0], [lon0 + size, lat0 + size], [lon0, lat0 + size],
            [lon0, lat0]]  # fmt: skip


def mini_geojson() -> dict:
    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [square(lon0, 37.0)]},
            "properties": {"CENSUS_GEOID": fips, "CDT_NAME_SHORT": name, "AREA_SQMI": 3400.0},
        }
        for fips, name, lon0 in MINI_COUNTIES
    ]
    return {"type": "FeatureCollection", "features": features}


def mini_gold(start: str = "2022-01-01", end: str = "2024-12-01") -> pd.DataFrame:
    months = pd.date_range(start, end, freq="MS")
    rows = []
    for i, (fips, name, _) in enumerate(MINI_COUNTIES):
        for m in months:
            # County scale differs (1x, 5x, 25x); summer months are 20% higher.
            gwh = 10.0 * 5**i * (1.2 if m.month in (7, 8, 9) else 1.0)
            rows.append((fips, name.upper(), m, m.year, m.month, gwh))
    return pd.DataFrame(
        rows, columns=["county_fips", "county_name", "period_month", "year", "month", "total_gwh"]
    )
