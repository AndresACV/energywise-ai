"""Bronze -> Silver: standardize CEC monthly county electricity records.

Observed source quirks this module handles (CEC file inspected 2026-10-14):

* Several unlabeled Non-Residential sub-rows exist per county/month (the "_ada" export
  drops the sub-sector column), so values are summed per county/month/sector.
* COUNTY_NUM is unreliable (2024 rows for IMPERIAL and SAN DIEGO carry 33, which is
  RIVERSIDE), so geography is keyed on the normalized county *name* -> Census FIPS.
* A small number of sub-rows are negative (likely billing adjustments). They are kept
  in the sum and counted in `n_negative_source_rows` rather than silently dropped.
"""

from __future__ import annotations

import pandas as pd

from energywise.common.counties import COUNTY_FIPS, normalize_county_name

MONTHS = {
    m: i
    for i, m in enumerate(
        ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
         "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"],
        start=1,
    )
}  # fmt: skip

SECTORS = {"RESIDENTIAL": "residential", "NON-RESIDENTIAL": "non_residential"}

SILVER_COLUMNS: tuple[str, ...] = (
    "county_fips",
    "county_name",
    "period_month",
    "year",
    "month",
    "sector",
    "consumption_gwh",
    "n_source_rows",
    "n_negative_source_rows",
    "source_name",
    "source_sha256",
)


class SilverTransformError(ValueError):
    pass


def parse_month(value: object) -> int:
    """Parse 'January', 'jan', 1 or '01' into a month number 1..12."""
    s = str(value).strip().upper()
    if s.isdigit() and 1 <= int(s) <= 12:
        return int(s)
    for name, num in MONTHS.items():
        if len(s) >= 3 and name.startswith(s):
            return num
    raise SilverTransformError(f"Unrecognized month value: {value!r}")


def normalize_sector(value: object) -> str:
    key = str(value).strip().upper().replace("_", "-").replace(" ", "-")
    if key not in SECTORS:
        raise SilverTransformError(f"Unrecognized sector (RNR) value: {value!r}")
    return SECTORS[key]


def to_silver(bronze: pd.DataFrame) -> pd.DataFrame:
    """Return one row per county x month x sector with consumption in GWh."""
    df = bronze.copy()
    df["county_name"] = df["county_name"].map(normalize_county_name)
    unknown = sorted(set(df["county_name"]) - set(COUNTY_FIPS))
    if unknown:
        raise SilverTransformError(f"Unknown county names (not in CA reference): {unknown}")
    df["county_fips"] = df["county_name"].map(COUNTY_FIPS)

    df["month"] = df["month"].map(parse_month).astype("int64")
    df["year"] = df["year"].astype("int64")
    df["sector"] = df["rnr"].map(normalize_sector)
    if df["gwh"].isna().any():
        raise SilverTransformError(f"{int(df['gwh'].isna().sum())} records have null GWH")
    df["is_negative"] = (df["gwh"] < 0).astype("int64")

    keys = ["county_fips", "county_name", "year", "month", "sector", "source_name", "source_sha256"]
    out = df.groupby(keys, as_index=False).agg(
        consumption_gwh=("gwh", "sum"),
        n_source_rows=("gwh", "size"),
        n_negative_source_rows=("is_negative", "sum"),
    )
    out["period_month"] = pd.to_datetime({"year": out["year"], "month": out["month"], "day": 1})
    out["n_source_rows"] = out["n_source_rows"].astype("int64")
    out["n_negative_source_rows"] = out["n_negative_source_rows"].astype("int64")
    return (
        out.loc[:, list(SILVER_COLUMNS)]
        .sort_values(["county_fips", "period_month", "sector"])
        .reset_index(drop=True)
    )
