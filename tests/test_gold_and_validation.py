import pandas as pd
import pytest

from energywise.ingestion.cec import to_bronze
from energywise.processing.gold import county_monthly_consumption
from energywise.processing.pipeline import build_medallion
from energywise.processing.silver import to_silver
from energywise.processing.validation import ValidationFailed, validate_gold_consumption

from .conftest import make_raw_cec


def _gold(raw, stub):
    return county_monthly_consumption(to_silver(to_bronze(raw, stub)))


def _checks(gold):
    return {c.name: c for c in validate_gold_consumption(gold)}


def test_gold_pivots_sectors_and_totals(raw_cec, downloaded_stub):
    gold = _gold(raw_cec, downloaded_stub)
    assert len(gold) == 58 * 24
    assert (gold["data_type"] == "historical").all()
    pd.testing.assert_series_equal(
        gold["total_gwh"],
        gold["residential_gwh"] + gold["non_residential_gwh"],
        check_names=False,
    )


def test_gold_total_is_null_when_a_sector_is_missing(raw_cec, downloaded_stub):
    raw = raw_cec[~((raw_cec.COUNTY_NAME == "YOLO") & (raw_cec.RNR == "Residential")
                    & (raw_cec.MONTH == "May") & (raw_cec.YEAR == 2024))]  # fmt: skip
    gold = _gold(raw, downloaded_stub)
    row = gold[(gold.county_name == "YOLO") & (gold.period_month == pd.Timestamp("2024-05-01"))]
    assert row["total_gwh"].isna().all()
    assert not _checks(gold)["total_not_null"].passed


def test_validation_passes_on_complete_fixture(raw_cec, downloaded_stub):
    checks = _checks(_gold(raw_cec, downloaded_stub))
    assert {n for n, c in checks.items() if not c.passed} == set()


def _unit_error(raw):
    """Simulate a unit mistake (values 1000x too small, e.g. TWh read as GWh)."""
    return raw.assign(GWH=raw["GWH"] / 1000.0)


def test_validation_flags_implausible_statewide_totals(raw_cec, downloaded_stub):
    checks = _checks(_gold(_unit_error(raw_cec), downloaded_stub))
    assert {n for n, c in checks.items() if not c.passed} == {"statewide_annual_plausible"}


def test_validation_detects_missing_month_and_county(downloaded_stub):
    raw = make_raw_cec(counties=("ALAMEDA", "ALPINE"))
    raw = raw[~((raw.COUNTY_NAME == "ALPINE") & (raw.YEAR == 2023) & (raw.MONTH == "June"))]
    checks = _checks(_gold(raw, downloaded_stub))
    assert not checks["monthly_continuity"].passed
    assert "06003" in checks["monthly_continuity"].detail
    assert not checks["all_58_counties_present"].passed


def test_negative_components_are_a_warning_not_an_error(raw_cec, downloaded_stub):
    raw = raw_cec.copy()
    raw.loc[raw.index[1], "GWH"] = -0.1
    check = _checks(_gold(raw, downloaded_stub))["negative_components"]
    assert not check.passed and check.severity == "warning"


def test_build_medallion_strict_raises_on_errors(raw_cec, downloaded_stub):
    with pytest.raises(ValidationFailed, match="statewide_annual_plausible"):
        build_medallion(to_bronze(_unit_error(raw_cec), downloaded_stub))
    tables = build_medallion(to_bronze(_unit_error(raw_cec), downloaded_stub), strict=False)
    assert len(tables.gold_consumption) == 58 * 24
