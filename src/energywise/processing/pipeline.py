"""Engine-agnostic medallion build shared by the local pipeline and the Databricks job.

The CEC dataset is ~80k rows, so the transformation logic is plain pandas: it is unit
tested locally and reused verbatim on Databricks, where Spark/Delta provide storage,
governance (Unity Catalog) and idempotent writes.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from energywise.processing.gold import county_monthly_consumption
from energywise.processing.silver import to_silver
from energywise.processing.validation import CheckResult, assert_valid, validate_gold_consumption


@dataclass(frozen=True)
class MedallionTables:
    silver: pd.DataFrame
    gold_consumption: pd.DataFrame
    checks: list[CheckResult]


def build_medallion(bronze: pd.DataFrame, *, strict: bool = True) -> MedallionTables:
    silver = to_silver(bronze)
    gold = county_monthly_consumption(silver)
    checks = validate_gold_consumption(gold)
    if strict:
        assert_valid(checks)
    return MedallionTables(silver=silver, gold_consumption=gold, checks=checks)
