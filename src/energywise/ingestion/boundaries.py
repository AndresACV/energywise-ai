"""Load official California county boundaries (GeoJSON) and derive a county reference table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from energywise.common.counties import COUNTY_FIPS, normalize_county_name
from energywise.common.regions import REGION_LABELS, REGION_OF_COUNTY

GEOID_PROPERTY = "CENSUS_GEOID"
NAME_PROPERTY = "CDT_NAME_SHORT"


class BoundaryValidationError(ValueError):
    pass


def load_geojson(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("type") != "FeatureCollection" or not data.get("features"):
        raise BoundaryValidationError(f"{path} is not a non-empty GeoJSON FeatureCollection")
    return data


def county_reference(geojson: dict[str, Any]) -> pd.DataFrame:
    """One row per county: FIPS, canonical name, abbreviation and area from the official layer."""
    rows = []
    for feat in geojson["features"]:
        p = feat["properties"]
        rows.append(
            {
                "county_fips": str(p[GEOID_PROPERTY]),
                "county_name": normalize_county_name(p[NAME_PROPERTY]),
                "county_abbr": p.get("CDT_COUNTY_ABBR"),
                "area_sq_mi": p.get("AREA_SQMI"),
            }
        )
    ref = pd.DataFrame(rows).sort_values("county_fips").reset_index(drop=True)
    ref["region"] = ref["county_name"].map(REGION_OF_COUNTY)  # federated client partition
    ref["region_label"] = ref["region"].map(REGION_LABELS)
    return ref


def validate_against_static_reference(ref: pd.DataFrame) -> None:
    """Fail if the official boundaries disagree with the static FIPS table used by Silver."""
    official = dict(zip(ref["county_name"], ref["county_fips"], strict=True))
    if official != COUNTY_FIPS:
        diff = set(official.items()) ^ set(COUNTY_FIPS.items())
        raise BoundaryValidationError(f"County FIPS mismatch vs static reference: {sorted(diff)}")
