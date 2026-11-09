import pandas as pd

from energywise.optimization.logistics import (
    LogisticsConfig,
    bill_of_materials,
    build_material_demand,
    build_workload,
    run_logistics_planning,
)


def _forecast() -> pd.DataFrame:
    rows = []
    for month in pd.date_range("2025-01-01", periods=3, freq="MS"):
        rows.extend(
            [
                {
                    "county_fips": "06001",
                    "county_name": "Alameda",
                    "lat": 37.65,
                    "lon": -121.9,
                    "period_month": month,
                    "predicted_gwh": 1200.0,
                },
                {
                    "county_fips": "06003",
                    "county_name": "Alpine",
                    "lat": 38.6,
                    "lon": -120.1,
                    "period_month": month,
                    "predicted_gwh": 700.0,
                },
            ]
        )
    return pd.DataFrame(rows)


def _centers() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "center_id": "EX01",
                "site_type": "existing",
                "county_fips": "06001",
                "county_name": "Alameda",
                "lat": 37.65,
                "lon": -121.9,
            },
            {
                "center_id": "EX02",
                "site_type": "existing",
                "county_fips": "06003",
                "county_name": "Alpine",
                "lat": 38.6,
                "lon": -120.1,
            },
        ]
    )


def test_workload_expands_forecast_into_work_types_and_crews():
    workload = build_workload(_forecast(), LogisticsConfig(jobs_per_1000_gwh=3.0))
    assert set(workload.work_type) == {"repair", "inspection", "maintenance"}
    assert workload.expected_jobs.sum() > 0
    assert (workload.recommended_crews_per_day >= 0).all()


def test_material_demand_respects_bill_of_materials():
    workload = build_workload(_forecast())
    materials = build_material_demand(workload)
    assert set(materials.material_id) == set(bill_of_materials().material_id)
    assert (materials.forecast_units >= 0).all()
    assert materials.groupby("material_id").forecast_units.sum().sum() > 0


def test_logistics_plan_reduces_shortage_risk_and_consolidates_shipments():
    tables = run_logistics_planning(
        _centers(),
        _forecast(),
        LogisticsConfig(n_warehouses=2, truck_capacity_m3=10.0),
    )
    expected = {
        "sim_materials",
        "sim_bill_of_materials",
        "sim_fleet",
        "sim_warehouses",
        "sim_inventory",
        "gold_workforce_recommendations",
        "gold_material_allocations",
        "gold_inventory_recommendations",
        "gold_logistics_scenario_comparison",
    }
    assert expected <= tables.keys()

    inventory = tables["sim_inventory"]
    assert (inventory.shortage_after_replenishment_units == 0).all()
    assert (inventory.recommended_order_units >= 0).all()

    comparison = tables["gold_logistics_scenario_comparison"].set_index("metric")
    assert comparison.loc["shortage_units", "optimized"] == 0
    assert comparison.loc["truckloads", "optimized"] <= comparison.loc["truckloads", "baseline"]
