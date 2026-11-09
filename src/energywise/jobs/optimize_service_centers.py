"""Databricks job: synthetic operations + forecast-informed service-center planning (H2).

Inputs: real Gold consumption, official county boundaries (UC volume), and the demand
forecasts of a chosen model from `gold_county_forecasts` (default: federated). Outputs
are SYNTHETIC decision-support tables (see `energywise.optimization.pipeline`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from energywise.common.config import load_settings
from energywise.common.logging import get_logger
from energywise.jobs.spark_io import read_table, write_table
from energywise.optimization.pipeline import OUTPUT_TABLES, run_optimization

log = get_logger(__name__)

COMMENTS = {
    "sim_service_centers": "SYNTHETIC service centers: existing (legacy) and candidate sites.",
    "sim_crews": "SYNTHETIC technician crew allocation per center and scenario.",
    "sim_incidents": "SYNTHETIC service incidents (history set for planning, holdout set for "
    "evaluation). Not real utility outage data.",
    "sim_dispatches": "SYNTHETIC historical dispatches of the history incidents (baseline).",
    "gold_candidate_recommendations": "Ranked candidate service-center sites with weighted "
    "factor contributions and explanations. Based on SYNTHETIC operations + real forecasts.",
    "gold_scenario_comparison": "Scenario KPIs (baseline_static, sites_only, forecast_informed) "
    "on the SYNTHETIC holdout incident set; straight-line travel-time approximation.",
    "gold_county_coverage": "Per-county simulated response time and coverage by scenario.",
    "sim_work_types": "SYNTHETIC work types and labor assumptions for logistics planning.",
    "sim_materials": "SYNTHETIC material catalog with unit cost, volume and criticality.",
    "sim_bill_of_materials": "SYNTHETIC bill of materials per work type.",
    "sim_fleet": "SYNTHETIC fleet catalog with truck capacity and driver availability.",
    "sim_warehouses": "SYNTHETIC warehouses selected from service-center locations.",
    "sim_inventory": "SYNTHETIC inventory positions, target stock, shortage and overstock risk.",
    "gold_workforce_recommendations": "Forecast-informed SYNTHETIC work and crew recommendations.",
    "gold_material_allocations": (
        "Forecast-informed SYNTHETIC material allocation and truckload estimates."
    ),
    "gold_inventory_recommendations": (
        "SYNTHETIC replenishment recommendations intended to reduce stockout risk."
    ),
    "gold_logistics_scenario_comparison": (
        "Estimated SYNTHETIC baseline versus optimized inventory/logistics KPIs."
    ),
}


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="EnergyWise service-center optimization")
    p.add_argument("--catalog")
    p.add_argument("--schema")
    p.add_argument("--forecast-model", default="federated")
    a = p.parse_args()
    overrides = {k: v for k, v in {"catalog": a.catalog, "schema": a.schema}.items() if v}
    s = load_settings(**overrides)

    gold = read_table(s, "gold_county_monthly_consumption")
    gold["period_month"] = pd.to_datetime(gold["period_month"])
    geojson = json.loads(
        Path(f"/Volumes/{s.catalog}/{s.schema}/raw/ca_county_boundaries.geojson").read_text()
    )
    fc = read_table(s, "gold_county_forecasts")
    fc = fc[fc["model"] == a.forecast_model][["county_fips", "period_month", "predicted_gwh"]]
    fc["period_month"] = pd.to_datetime(fc["period_month"])
    log.info("Using %d %s forecast rows", len(fc), a.forecast_model)

    tables = run_optimization(geojson, gold, fc if len(fc) else None)
    for name in OUTPUT_TABLES:
        df = tables[name].assign(forecast_model=a.forecast_model)
        write_table(s, name, df, comment=COMMENTS[name])
        log.info("Wrote %d rows to %s", len(df), s.table(name))
    comp = tables["gold_scenario_comparison"]
    log.info("Scenario comparison:\n%s", comp.pivot(index="metric", columns="scenario",
                                                     values="value").to_string())  # fmt: skip


if __name__ == "__main__":  # pragma: no cover
    main()
