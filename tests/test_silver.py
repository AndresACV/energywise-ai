import pandas as pd
import pytest

from energywise.ingestion.cec import to_bronze
from energywise.processing.silver import (
    SilverTransformError,
    normalize_sector,
    parse_month,
    to_silver,
)


@pytest.mark.parametrize("value,expected", [("January", 1), ("dec", 12), (7, 7), ("09", 9)])
def test_parse_month(value, expected):
    assert parse_month(value) == expected


@pytest.mark.parametrize("value", ["Ju", "13", "Smarch"])
def test_parse_month_rejects_ambiguous_or_invalid(value):
    with pytest.raises(SilverTransformError):
        parse_month(value)


def test_normalize_sector():
    assert normalize_sector("Residential") == "residential"
    assert normalize_sector("Non-Residential") == "non_residential"
    with pytest.raises(SilverTransformError):
        normalize_sector("Industrial")


def test_silver_sums_subrows_per_county_month_sector(raw_cec, downloaded_stub):
    silver = to_silver(to_bronze(raw_cec, downloaded_stub))
    # 58 counties x 24 months x 2 sectors
    assert len(silver) == 58 * 24 * 2
    row = silver[
        (silver.county_name == "ALAMEDA")
        & (silver.period_month == pd.Timestamp("2024-03-01"))
        & (silver.sector == "non_residential")
    ].iloc[0]
    base = 100.0 + 0 + 3
    assert row.consumption_gwh == pytest.approx(base * 0.75)
    assert row.n_source_rows == 2
    assert row.county_fips == "06001"


def test_silver_keys_on_name_not_unreliable_county_num(raw_cec, downloaded_stub):
    # Reproduce the real 2024 defect: SAN DIEGO rows tagged with RIVERSIDE's COUNTY_NUM (33).
    raw = raw_cec.copy()
    raw.loc[raw.COUNTY_NAME == "SAN DIEGO", "COUNTY_NUM"] = 33
    silver = to_silver(to_bronze(raw, downloaded_stub))
    assert set(silver.loc[silver.county_name == "SAN DIEGO", "county_fips"]) == {"06073"}
    assert set(silver.loc[silver.county_name == "RIVERSIDE", "county_fips"]) == {"06065"}


def test_silver_counts_negative_subrows(raw_cec, downloaded_stub):
    raw = raw_cec.copy()
    idx = raw.index[(raw.COUNTY_NAME == "ALPINE") & (raw.RNR == "Non-Residential")][0]
    raw.loc[idx, "GWH"] = -1.5
    silver = to_silver(to_bronze(raw, downloaded_stub))
    assert silver["n_negative_source_rows"].sum() == 1


def test_silver_rejects_unknown_county(raw_cec, downloaded_stub):
    raw = raw_cec.copy()
    raw.loc[0, "COUNTY_NAME"] = "ATLANTIS"
    with pytest.raises(SilverTransformError, match="ATLANTIS"):
        to_silver(to_bronze(raw, downloaded_stub))
