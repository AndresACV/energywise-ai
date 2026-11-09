"""Create or update the EnergyWise Genie space over the curated views (idempotent by title).

    uv run python scripts/create_genie_space.py [--warehouse-id ID]

Prints the space id; put it in databricks.yml (variable genie_space_id) so the app binds it.
"""

from __future__ import annotations

import argparse
import json
import os
import uuid

from databricks.sdk import WorkspaceClient

TITLE = "EnergyWise AI - Demand, Forecasts and Service Coverage"
VIEWS = (
    "v_candidate_sites",
    "v_continuous_learning",
    "v_county_consumption_annual",
    "v_county_consumption_monthly",
    "v_county_service_coverage",
    "v_data_update_history",
    "v_forecast_summary",
    "v_h1_federated_vs_local",
    "v_inventory_recommendations",
    "v_logistics_scenario_comparison",
    "v_model_accuracy_test",
    "v_scenario_comparison",
)
INSTRUCTIONS = (
    "You are an analyst for EnergyWise AI, a research prototype about California "
    "electricity demand.\n"
    "\n"
    "DATA PROVENANCE (always respect it in answers):\n"
    "- Consumption data (v_county_consumption_annual, v_county_consumption_monthly)"
    " is REAL historical data from the California Energy Commission, in GWh, "
    "monthly by county, 2008-2024.\n"
    "- Forecasts (v_forecast_summary) are MODEL PREDICTIONS from a federated "
    '(Flower FedAvg) neural network, not measurements. Say "forecast" or '
    '"predicted" when using them.\n'
    "- Service centers, crews, incidents, inventory, materials and response times "
    "(v_scenario_comparison, v_county_service_coverage, v_candidate_sites, "
    "v_inventory_recommendations, v_logistics_scenario_comparison) are SYNTHETIC simulation "
    "outputs. Always state that they are simulated and never present them as real "
    "utility (e.g. PG&E) data. Travel times are straight-line approximations. "
    "Inventory savings are estimates, not approved purchase orders.\n"
    "- v_data_update_history is the audit trail for source snapshots and administrator "
    "approval. Never claim a model used a dataset unless the audit record identifies it.\n"
    "- Do not claim that electricity consumption predicts equipment failures.\n"
    "\n"
    "TERMS:\n"
    "- Regions are the five federated-learning clients: Bay Area, Southern "
    "California, Central Coast, Central Valley, North State & Sierra (column "
    "region_label).\n"
    "- Models: seasonal_naive (same month last year), local (independent regional "
    "models), centralized (all data pooled), federated (FedAvg), federated_ft "
    "(federated + local fine-tuning).\n"
    "- For model comparisons use v_model_accuracy_test (lower error is better; "
    "region = 'ALL' means all counties) and v_h1_federated_vs_local (negative "
    "mean_diff means model_a is better; if the CI includes 0 the difference is "
    "inconclusive).\n"
    '- "Proposed scenario" means forecast_informed; "baseline" means '
    "baseline_static.\n"
    "- Round GWh to whole numbers, TWh to one decimal, percentages to two decimals."
)
SAMPLE_QUESTIONS = (
    "Which region has the highest historical electricity consumption?",
    "Which regions are forecast to experience increased demand?",
    "How does the federated model compare with independently trained regional models?",
    "Which simulated service center configuration provides better coverage?",
    "What is the estimated improvement in response time under the proposed scenario?",
    "Which materials have shortage risk and what replenishment is recommended?",
    "What estimated savings does the optimized logistics scenario provide?",
    "Which dataset update is waiting for administrator approval?",
)


def _id() -> str:
    return uuid.uuid4().hex


def serialized_space(catalog: str, schema: str) -> str:
    space = {
        "version": 2,
        "config": {"sample_questions": [{"id": _id(), "question": [q]} for q in SAMPLE_QUESTIONS]},
        "data_sources": {
            "tables": [{"identifier": f"{catalog}.{schema}.{v}"} for v in sorted(VIEWS)]
        },
        "instructions": {
            "text_instructions": [
                {"id": _id(), "content": [line + "\n" for line in INSTRUCTIONS.splitlines()]}
            ]
        },
    }
    return json.dumps(space)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--warehouse-id", default=os.environ.get("ENERGYWISE_WAREHOUSE_ID"))
    a = p.parse_args()
    w = WorkspaceClient(profile=os.environ.get("DATABRICKS_CONFIG_PROFILE", "dev"))
    catalog = os.environ.get("ENERGYWISE_CATALOG", "workspace")
    schema = os.environ.get("ENERGYWISE_SCHEMA", "energywise_dev")
    wid = a.warehouse_id or next(iter(w.warehouses.list())).id
    payload = serialized_space(catalog, schema)
    description = (
        "Ask about real CEC county electricity consumption, federated-model demand forecasts, "
        "forecast accuracy (H1), simulated service-center coverage (H2) and synthetic "
        "inventory/logistics recommendations."
    )
    existing = next((s for s in (w.genie.list_spaces().spaces or []) if s.title == TITLE), None)
    if existing:
        space = w.genie.update_space(
            existing.space_id, serialized_space=payload, warehouse_id=wid,
            title=TITLE, description=description,
        )  # fmt: skip
        print(f"Updated Genie space {space.space_id}")
    else:
        space = w.genie.create_space(wid, payload, title=TITLE, description=description)
        print(f"Created Genie space {space.space_id}")
    print(space.space_id)


if __name__ == "__main__":
    main()
