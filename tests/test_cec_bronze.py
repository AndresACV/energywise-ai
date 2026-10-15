from datetime import UTC, datetime

import pandas as pd
import pytest

from energywise.ingestion.cec import (
    BRONZE_PROVENANCE_COLUMNS,
    SchemaMismatchError,
    read_cec_workbook,
    to_bronze,
)


def test_read_workbook_roundtrip(tmp_path, raw_cec):
    path = tmp_path / "cec.xlsx"
    raw_cec.head(30).to_excel(path, index=False, sheet_name="AGG_CONSUMPTION_ELEC_COUNTY_TBL")
    df = read_cec_workbook(path)
    assert len(df) == 30
    assert list(df.columns) == ["YEAR", "MONTH", "COUNTY_NUM", "COUNTY_NAME", "RNR", "GWH"]


def test_read_workbook_rejects_schema_drift(tmp_path, raw_cec):
    path = tmp_path / "cec.xlsx"
    raw_cec.head(5).rename(columns={"GWH": "MWH"}).to_excel(path, index=False)
    with pytest.raises(SchemaMismatchError, match="GWH"):
        read_cec_workbook(path)


def test_bronze_keeps_values_and_adds_provenance(raw_cec, downloaded_stub):
    ts = datetime(2026, 10, 14, 12, 0, tzinfo=UTC)
    bronze = to_bronze(raw_cec, downloaded_stub, ingested_at=ts)
    assert len(bronze) == len(raw_cec)
    for col in BRONZE_PROVENANCE_COLUMNS:
        assert col in bronze.columns
    assert bronze["gwh"].sum() == pytest.approx(raw_cec["GWH"].sum())
    assert not bronze["is_synthetic"].any()
    assert bronze["source_row_number"].iloc[0] == 1
    assert bronze["ingested_at_utc"].iloc[0] == pd.Timestamp("2026-10-14 12:00:00")
    assert (bronze["source_sha256"] == downloaded_stub.sha256).all()
