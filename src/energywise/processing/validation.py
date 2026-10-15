"""Data validation checks for the consumption medallion tables.

Checks return structured results so they can be logged, persisted as a table, and
asserted in tests. Severity 'error' blocks the pipeline; 'warning' is reported only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from energywise.common.counties import COUNTY_FIPS

Severity = Literal["error", "warning"]

# Plausibility band for statewide annual consumption. CEC reports ~270-290 TWh/yr for
# 2008-2024; a wide band only catches unit or aggregation mistakes (e.g. MWh vs GWh).
STATEWIDE_TWH_RANGE = (150.0, 450.0)


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    severity: Severity
    detail: str


class ValidationFailed(RuntimeError):
    def __init__(self, failures: list[CheckResult]):
        self.failures = failures
        super().__init__("; ".join(f"{f.name}: {f.detail}" for f in failures))


def validate_gold_consumption(gold: pd.DataFrame) -> list[CheckResult]:
    results: list[CheckResult] = []

    def add(name: str, passed: bool, detail: str, severity: Severity = "error") -> None:
        results.append(CheckResult(name, bool(passed), severity, detail))

    dupes = int(gold.duplicated(["county_fips", "period_month"]).sum())
    add("unique_county_month", dupes == 0, f"{dupes} duplicate county-month keys")

    unknown = sorted(set(gold["county_fips"]) - set(COUNTY_FIPS.values()))
    add("known_county_fips", not unknown, f"unknown FIPS: {unknown}")

    missing = sorted(set(COUNTY_FIPS.values()) - set(gold["county_fips"]))
    add("all_58_counties_present", not missing, f"missing FIPS: {missing}")

    gaps: dict[str, int] = {}
    for fips, grp in gold.groupby("county_fips"):
        months = pd.DatetimeIndex(grp["period_month"])
        expected = pd.date_range(months.min(), months.max(), freq="MS")
        n_gap = len(expected.difference(months))
        if n_gap:
            gaps[str(fips)] = n_gap
    add("monthly_continuity", not gaps, f"counties with missing months: {gaps}")

    spans = gold.groupby("county_fips")["period_month"].agg(["min", "max"]).drop_duplicates()
    add(
        "common_time_span",
        len(spans) == 1,
        f"{len(spans)} distinct (start, end) spans across counties",
        severity="warning",
    )

    null_totals = int(gold["total_gwh"].isna().sum())
    add("total_not_null", null_totals == 0, f"{null_totals} county-months with null total")

    non_positive = int((gold["total_gwh"] <= 0).sum())
    add("total_positive", non_positive == 0, f"{non_positive} county-months with total <= 0")

    neg = int(gold["has_negative_component"].sum())
    add(
        "negative_components",
        neg == 0,
        f"{neg} county-months include negative source sub-rows (kept in totals)",
        severity="warning",
    )

    annual_twh = gold.groupby("year")["total_gwh"].sum() / 1000.0
    # Only judge complete years (all 12 months for all present counties).
    complete = gold.groupby("year")["period_month"].nunique() == 12
    lo, hi = STATEWIDE_TWH_RANGE
    bad_years = {
        int(y): round(float(v), 1) for y, v in annual_twh[complete].items() if not lo <= v <= hi
    }
    add(
        "statewide_annual_plausible",
        not bad_years,
        f"years outside {lo}-{hi} TWh: {bad_years}",
    )
    return results


def assert_valid(results: list[CheckResult]) -> None:
    failures = [r for r in results if not r.passed and r.severity == "error"]
    if failures:
        raise ValidationFailed(failures)


def results_frame(results: list[CheckResult]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in results])
