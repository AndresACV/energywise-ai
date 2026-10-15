"""Integration test against the real public sources. Run with: pytest -m network"""

import pytest

from energywise.common.config import load_settings
from energywise.ingestion.boundaries import (
    county_reference,
    load_geojson,
    validate_against_static_reference,
)
from energywise.ingestion.cec import read_cec_workbook, to_bronze
from energywise.ingestion.download import download
from energywise.processing.pipeline import build_medallion

pytestmark = pytest.mark.network


def test_real_cec_and_boundaries_build_valid_medallion():
    s = load_settings()
    cec = download("cec_elec_county_monthly", s.cec_elec_county_monthly_url,
                   s.raw_dir / "cec_elec_county_monthly.xlsx")  # fmt: skip
    geo = download("ca_county_boundaries", s.county_boundaries_url,
                   s.raw_dir / "ca_county_boundaries.geojson")  # fmt: skip

    validate_against_static_reference(county_reference(load_geojson(geo.path)))
    tables = build_medallion(to_bronze(read_cec_workbook(cec.path), cec))  # strict

    gold = tables.gold_consumption
    assert gold["county_fips"].nunique() == 58
    assert gold["period_month"].min().year <= 2008
    assert gold["total_gwh"].gt(0).all()
