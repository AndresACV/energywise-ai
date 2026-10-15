import pytest

from energywise.common.counties import COUNTY_FIPS
from energywise.ingestion.boundaries import (
    BoundaryValidationError,
    county_reference,
    validate_against_static_reference,
)


def _feature(name: str, fips: str) -> dict:
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
        "properties": {
            "CENSUS_GEOID": fips,
            "CDT_NAME_SHORT": name.title(),
            "CDT_COUNTY_ABBR": name[:3],
            "AREA_SQMI": 1.0,
        },
    }


def _collection(items) -> dict:
    return {"type": "FeatureCollection", "features": [_feature(n, f) for n, f in items]}


def test_reference_matches_static_table():
    ref = county_reference(_collection(COUNTY_FIPS.items()))
    assert len(ref) == 58
    assert ref["region"].notna().all() and ref["region"].nunique() == 5
    validate_against_static_reference(ref)


def test_reference_mismatch_is_reported():
    items = dict(COUNTY_FIPS)
    items["YUBA"] = "06999"
    with pytest.raises(BoundaryValidationError, match="06999"):
        validate_against_static_reference(county_reference(_collection(items.items())))
