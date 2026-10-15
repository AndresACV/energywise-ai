"""Read the CEC monthly county electricity workbook into a Bronze-shaped DataFrame.

Bronze keeps source values as delivered (no aggregation, no unit changes) and adds
provenance columns. Column names are lower-cased for Delta/UC friendliness.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from energywise.ingestion.download import DownloadedFile
from energywise.ingestion.sources import CEC_ELEC_COUNTY_MONTHLY

# Actual header row of AGG_CONSUMPTION_ELEC_COUNTY_TBL_MONTHLY_ada.xlsx (inspected 2026-10-14).
EXPECTED_COLUMNS: tuple[str, ...] = ("YEAR", "MONTH", "COUNTY_NUM", "COUNTY_NAME", "RNR", "GWH")

BRONZE_PROVENANCE_COLUMNS: tuple[str, ...] = (
    "source_name",
    "source_url",
    "source_sha256",
    "source_row_number",
    "ingested_at_utc",
    "is_synthetic",
)


class SchemaMismatchError(ValueError):
    """The source file no longer has the columns this pipeline was built against."""


def read_cec_workbook(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaMismatchError(
            f"{path.name}: missing expected columns {missing}; found {list(df.columns)}"
        )
    return df


def to_bronze(
    raw: pd.DataFrame,
    downloaded: DownloadedFile,
    ingested_at: datetime | None = None,
) -> pd.DataFrame:
    """Attach provenance columns to the raw CEC records (values untouched)."""
    ingested_at = ingested_at or datetime.now(UTC)
    out = raw.loc[:, list(EXPECTED_COLUMNS)].copy()
    out.columns = [c.lower() for c in out.columns]
    out = out.astype(
        {"year": "int64", "month": "object", "county_num": "int64",
         "county_name": "object", "rnr": "object", "gwh": "float64"}
    )  # fmt: skip
    out["source_name"] = CEC_ELEC_COUNTY_MONTHLY.name
    out["source_url"] = downloaded.url
    out["source_sha256"] = downloaded.sha256
    out["source_row_number"] = range(1, len(out) + 1)  # 1-based data row in the sheet
    ts = pd.Timestamp(ingested_at)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    out["ingested_at_utc"] = ts.tz_localize(None)  # naive UTC: maps cleanly to Spark TIMESTAMP
    out["is_synthetic"] = False
    return out
