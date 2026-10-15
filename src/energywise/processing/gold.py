"""Silver -> Gold: analytical regional consumption history."""

from __future__ import annotations

import pandas as pd

GOLD_CONSUMPTION_COLUMNS: tuple[str, ...] = (
    "county_fips",
    "county_name",
    "period_month",
    "year",
    "month",
    "residential_gwh",
    "non_residential_gwh",
    "total_gwh",
    "has_negative_component",
    "data_type",
    "source_name",
)


def county_monthly_consumption(silver: pd.DataFrame) -> pd.DataFrame:
    """Pivot sectors to columns: one row per county x month (data_type='historical')."""
    keys = ["county_fips", "county_name", "period_month", "year", "month", "source_name"]
    wide = (
        silver.pivot_table(index=keys, columns="sector", values="consumption_gwh", aggfunc="sum")
        .reset_index()
        .rename_axis(columns=None)
    )
    for sector in ("residential", "non_residential"):
        if sector not in wide.columns:
            wide[sector] = float("nan")
    wide = wide.rename(
        columns={"residential": "residential_gwh", "non_residential": "non_residential_gwh"}
    )
    # A missing sector for a county-month is treated as missing, not zero, in the total.
    wide["total_gwh"] = wide[["residential_gwh", "non_residential_gwh"]].sum(axis=1, min_count=2)
    neg = silver.groupby(["county_fips", "period_month"], as_index=False)[
        "n_negative_source_rows"
    ].sum()
    wide = wide.merge(neg, on=["county_fips", "period_month"], how="left", validate="1:1")
    wide["has_negative_component"] = wide["n_negative_source_rows"].fillna(0) > 0
    wide["data_type"] = "historical"
    return (
        wide.loc[:, list(GOLD_CONSUMPTION_COLUMNS)]
        .sort_values(["county_fips", "period_month"])
        .reset_index(drop=True)
    )
