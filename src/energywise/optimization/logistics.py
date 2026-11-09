"""Forecast-informed inventory and field-logistics planning.

This module is deliberately a deterministic prototype.  The demand signal comes from
EnergyWise forecasts, while work orders, bills of material, warehouses and inventory
positions are synthetic until operational data is connected.  The outputs are suitable
for scenario comparison, not for releasing purchase orders or dispatching trucks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energywise.common.geo import distance_matrix_km
from energywise.simulation.synthetic_ops import stamp_synthetic


@dataclass(frozen=True)
class LogisticsConfig:
    """Assumptions for the first inventory/logistics prototype."""

    seed: int = 20261015
    jobs_per_1000_gwh: float = 3.0
    workdays_per_month: int = 20
    hours_per_crew_day: float = 8.0
    n_warehouses: int = 4
    n_trucks: int = 20
    n_drivers: int = 30
    truck_capacity_m3: float = 20.0
    lead_time_days: int = 14
    review_period_days: int = 30
    safety_stock_days: int = 14
    baseline_stock_days: int = 45
    transport_cost_per_km: float = 1.80
    expedite_multiplier: float = 1.35
    holding_cost_rate_month: float = 0.02

    def __post_init__(self) -> None:
        if self.jobs_per_1000_gwh < 0:
            raise ValueError("jobs_per_1000_gwh must be non-negative")
        if self.n_warehouses < 1 or self.n_trucks < 1 or self.n_drivers < 1:
            raise ValueError("warehouses, trucks and drivers must be positive")
        if self.truck_capacity_m3 <= 0 or self.hours_per_crew_day <= 0:
            raise ValueError("truck capacity and crew hours must be positive")
        if min(self.lead_time_days, self.review_period_days, self.safety_stock_days) < 0:
            raise ValueError("inventory timing assumptions cannot be negative")


def work_type_catalog() -> pd.DataFrame:
    """Return synthetic work types and their expected labor requirements."""
    return pd.DataFrame(
        [
            {"work_type": "repair", "work_share": 0.45, "hours_per_job": 8.0, "crew_size": 2},
            {
                "work_type": "inspection",
                "work_share": 0.25,
                "hours_per_job": 4.0,
                "crew_size": 1,
            },
            {
                "work_type": "maintenance",
                "work_share": 0.30,
                "hours_per_job": 6.0,
                "crew_size": 2,
            },
        ]
    )


def material_catalog() -> pd.DataFrame:
    """Return the synthetic material catalog used by the prototype."""
    return pd.DataFrame(
        [
            {
                "material_id": "MAT-CABLE",
                "material_name": "Distribution cable kit",
                "unit_cost": 1250.0,
                "unit_volume_m3": 0.40,
                "criticality": "high",
            },
            {
                "material_id": "MAT-CONNECTOR",
                "material_name": "Connector and hardware kit",
                "unit_cost": 180.0,
                "unit_volume_m3": 0.05,
                "criticality": "high",
            },
            {
                "material_id": "MAT-PPE",
                "material_name": "Safety/PPE kit",
                "unit_cost": 95.0,
                "unit_volume_m3": 0.08,
                "criticality": "medium",
            },
            {
                "material_id": "MAT-INSULATOR",
                "material_name": "Insulator kit",
                "unit_cost": 420.0,
                "unit_volume_m3": 0.15,
                "criticality": "high",
            },
            {
                "material_id": "MAT-SPLICE",
                "material_name": "Splice enclosure",
                "unit_cost": 650.0,
                "unit_volume_m3": 0.20,
                "criticality": "medium",
            },
        ]
    )


def bill_of_materials() -> pd.DataFrame:
    """Return material units required by each synthetic work type."""
    return pd.DataFrame(
        [
            ("repair", "MAT-CABLE", 1.0),
            ("repair", "MAT-CONNECTOR", 4.0),
            ("repair", "MAT-INSULATOR", 1.0),
            ("repair", "MAT-SPLICE", 1.0),
            ("inspection", "MAT-PPE", 1.0),
            ("inspection", "MAT-CONNECTOR", 1.0),
            ("maintenance", "MAT-CABLE", 0.5),
            ("maintenance", "MAT-CONNECTOR", 2.0),
            ("maintenance", "MAT-PPE", 1.0),
        ],
        columns=["work_type", "material_id", "units_per_job"],
    )


def fleet_catalog(config: LogisticsConfig | None = None) -> pd.DataFrame:
    """Return the synthetic truck and driver capacity used by the scenario model."""
    cfg = config or LogisticsConfig()
    trucks = pd.DataFrame(
        {
            "asset_id": [f"TRK{i:02d}" for i in range(1, cfg.n_trucks + 1)],
            "asset_type": "truck",
            "capacity_m3": float(cfg.truck_capacity_m3),
            "available_hours_per_day": 10.0,
            "skill": "material_delivery",
        }
    )
    drivers = pd.DataFrame(
        {
            "asset_id": [f"DRV{i:02d}" for i in range(1, cfg.n_drivers + 1)],
            "asset_type": "driver",
            "capacity_m3": 0.0,
            "available_hours_per_day": 8.0,
            "skill": "class_a_delivery",
        }
    )
    return stamp_synthetic(
        pd.concat([trucks, drivers], ignore_index=True), "logistics_fleet", cfg.seed
    )


def _require_forecast_columns(forecasts: pd.DataFrame) -> None:
    required = {"county_fips", "period_month", "predicted_gwh", "county_name", "lat", "lon"}
    missing = required - set(forecasts.columns)
    if missing:
        raise ValueError(f"forecast rows are missing columns: {sorted(missing)}")


def forecast_rows(
    gold_consumption: pd.DataFrame, forecasts: pd.DataFrame | None
) -> pd.DataFrame:
    """Return future monthly forecast rows, using a seasonal-naive fallback when needed."""
    required = {"county_fips", "period_month", "total_gwh"}
    missing = required - set(gold_consumption.columns)
    if missing:
        raise ValueError(f"gold consumption is missing columns: {sorted(missing)}")
    gold = gold_consumption.copy()
    gold["period_month"] = pd.to_datetime(gold["period_month"])
    last = gold["period_month"].max()
    if forecasts is not None and not forecasts.empty:
        out = forecasts.copy()
        out["period_month"] = pd.to_datetime(out["period_month"])
        out = out[out["period_month"] > last].copy()
        if not out.empty:
            return out
    recent = gold[gold["period_month"] > last - pd.DateOffset(months=12)].copy()
    recent["period_month"] = recent["period_month"] + pd.DateOffset(years=1)
    return recent.rename(columns={"total_gwh": "predicted_gwh"})


def build_workload(forecasts: pd.DataFrame, config: LogisticsConfig | None = None) -> pd.DataFrame:
    """Translate forecast energy into synthetic monthly work by county and work type."""
    cfg = config or LogisticsConfig()
    _require_forecast_columns(forecasts)
    fc = forecasts.copy()
    fc["period_month"] = pd.to_datetime(fc["period_month"])
    fc["predicted_gwh"] = pd.to_numeric(fc["predicted_gwh"], errors="coerce").fillna(0.0)
    if (fc["predicted_gwh"] < 0).any():
        raise ValueError("predicted_gwh cannot be negative")
    out = fc.merge(work_type_catalog(), how="cross")
    out["expected_jobs"] = np.rint(
        out["predicted_gwh"] / 1000.0 * cfg.jobs_per_1000_gwh * out["work_share"]
    ).astype(int)
    out["crew_hours"] = out["expected_jobs"] * out["hours_per_job"]
    out["crew_days"] = out["crew_hours"] / cfg.hours_per_crew_day
    out["recommended_crews_per_day"] = np.ceil(
        out["crew_hours"] / (cfg.workdays_per_month * cfg.hours_per_crew_day)
    ).astype(int)
    columns = [
        "county_fips",
        "county_name",
        "lat",
        "lon",
        "period_month",
        "predicted_gwh",
        "work_type",
        "expected_jobs",
        "hours_per_job",
        "crew_size",
        "crew_hours",
        "crew_days",
        "recommended_crews_per_day",
    ]
    return stamp_synthetic(out[columns], "logistics_workload", cfg.seed)


def build_material_demand(
    workload: pd.DataFrame, config: LogisticsConfig | None = None
) -> pd.DataFrame:
    """Expand work into forecast material demand using the synthetic BOM."""
    cfg = config or LogisticsConfig()
    out = workload.merge(bill_of_materials(), on="work_type", validate="many_to_many")
    out["forecast_units"] = out["expected_jobs"] * out["units_per_job"]
    out = out.merge(material_catalog(), on="material_id", validate="many_to_one")
    grouped = (
        out.groupby(
            [
                "county_fips",
                "county_name",
                "lat",
                "lon",
                "period_month",
                "material_id",
                "material_name",
                "unit_cost",
                "unit_volume_m3",
                "criticality",
            ],
            as_index=False,
        )
        .agg(forecast_units=("forecast_units", "sum"), forecast_jobs=("expected_jobs", "sum"))
    )
    return stamp_synthetic(grouped, "logistics_material_demand", cfg.seed)


def select_warehouses(
    centers: pd.DataFrame, material_demand: pd.DataFrame, config: LogisticsConfig | None = None
) -> pd.DataFrame:
    """Select synthetic warehouses from existing service centers by nearby forecast load."""
    cfg = config or LogisticsConfig()
    existing = centers[centers["site_type"] == "existing"].copy()
    if existing.empty:
        existing = centers.copy()
    if existing.empty:
        raise ValueError("at least one service center is required to select warehouses")
    demand = material_demand.groupby(
        ["county_fips", "lat", "lon"], as_index=False
    ).forecast_units.sum()
    distances = distance_matrix_km(
        demand["lat"], demand["lon"], existing["lat"], existing["lon"]
    )
    nearest = np.argmin(distances, axis=1)
    scores = np.bincount(nearest, weights=demand["forecast_units"], minlength=len(existing))
    ranked = existing.assign(forecast_load=scores).sort_values(
        ["forecast_load", "center_id"], ascending=[False, True]
    ).head(min(cfg.n_warehouses, len(existing)))
    out = ranked.reset_index(drop=True).copy()
    out.insert(0, "warehouse_id", [f"WH{i:02d}" for i in range(1, len(out) + 1)])
    out["warehouse_capacity_m3"] = float(cfg.truck_capacity_m3 * 50.0)
    out["operating_hours_per_day"] = 16.0
    return stamp_synthetic(out, "logistics_warehouses", cfg.seed)


def _assign_nearest(material_demand: pd.DataFrame, warehouses: pd.DataFrame) -> pd.DataFrame:
    distances = distance_matrix_km(
        material_demand["lat"], material_demand["lon"], warehouses["lat"], warehouses["lon"]
    )
    nearest = np.argmin(distances, axis=1)
    out = material_demand.copy()
    out["warehouse_id"] = warehouses.iloc[nearest]["warehouse_id"].to_numpy()
    out["distance_km"] = distances[np.arange(len(out)), nearest]
    return out


def _inventory_positions(
    assigned: pd.DataFrame, config: LogisticsConfig
) -> pd.DataFrame:
    """Calculate target stock, shortage risk and excess stock by warehouse/material."""
    horizon = max(1, assigned["period_month"].nunique())
    summary = (
        assigned.groupby(
            [
                "warehouse_id",
                "material_id",
                "material_name",
                "unit_cost",
                "unit_volume_m3",
                "criticality",
            ],
            as_index=False,
        )
        .agg(
            forecast_horizon_units=("forecast_units", "sum"),
            forecast_jobs=("forecast_jobs", "sum"),
        )
    )
    summary["avg_monthly_units"] = summary["forecast_horizon_units"] / horizon
    cycle_days = config.lead_time_days + config.review_period_days
    summary["cycle_demand_units"] = np.ceil(summary["avg_monthly_units"] * cycle_days / 30.0)
    summary["safety_stock_units"] = np.ceil(
        summary["avg_monthly_units"] * config.safety_stock_days / 30.0
    )
    summary["target_stock_units"] = (
        summary["cycle_demand_units"] + summary["safety_stock_units"]
    ).astype(int)
    rng = np.random.default_rng(config.seed + 71)
    factors = rng.choice([0.55, 0.85, 1.20, 1.80], size=len(summary), p=[0.28, 0.37, 0.20, 0.15])
    summary["synthetic_stock_factor"] = factors
    summary["on_hand_units"] = np.rint(
        summary["avg_monthly_units"] * config.baseline_stock_days / 30.0 * factors
    ).astype(int)
    summary["shortage_units"] = np.maximum(
        summary["target_stock_units"] - summary["on_hand_units"], 0
    )
    summary["overstock_units"] = np.maximum(
        summary["on_hand_units"] - summary["target_stock_units"], 0
    )
    summary["recommended_order_units"] = summary["shortage_units"]
    summary["post_replenishment_units"] = (
        summary["on_hand_units"] + summary["recommended_order_units"]
    )
    summary["shortage_after_replenishment_units"] = np.maximum(
        summary["target_stock_units"] - summary["post_replenishment_units"], 0
    )
    summary["status"] = np.select(
        [summary["shortage_units"] > 0, summary["overstock_units"] > 0],
        ["SHORTAGE_RISK", "OVERSTOCK"],
        default="BALANCED",
    )
    summary["baseline_purchase_cost"] = (
        summary["shortage_units"] * summary["unit_cost"] * config.expedite_multiplier
    )
    summary["optimized_purchase_cost"] = (
        summary["recommended_order_units"] * summary["unit_cost"]
    )
    summary["baseline_holding_cost"] = (
        summary["overstock_units"]
        * summary["unit_cost"]
        * config.holding_cost_rate_month
        * horizon
    )
    summary["optimized_holding_cost"] = (
        summary["safety_stock_units"]
        * summary["unit_cost"]
        * config.holding_cost_rate_month
        * horizon
    )
    summary["estimated_inventory_savings"] = (
        summary["baseline_purchase_cost"]
        + summary["baseline_holding_cost"]
        - summary["optimized_purchase_cost"]
        - summary["optimized_holding_cost"]
    )
    return summary


def _allocation_table(assigned: pd.DataFrame, config: LogisticsConfig) -> pd.DataFrame:
    """Estimate direct versus consolidated material movement from warehouses."""
    out = assigned.copy()
    out["shipment_volume_m3"] = out["forecast_units"] * out["unit_volume_m3"]
    out["baseline_truckloads"] = np.ceil(
        out["shipment_volume_m3"] / config.truck_capacity_m3
    )
    out["baseline_route_km"] = out["distance_km"] * 2.0
    out["baseline_transport_cost"] = (
        out["baseline_truckloads"] * out["baseline_route_km"] * config.transport_cost_per_km
    )
    keys = ["warehouse_id", "material_id", "period_month"]
    totals = out.groupby(keys)["shipment_volume_m3"].transform("sum")
    consolidated_loads = np.ceil(totals / config.truck_capacity_m3)
    share = np.divide(
        out["shipment_volume_m3"], totals, out=np.zeros(len(out), dtype=float), where=totals > 0
    )
    out["optimized_truckloads"] = consolidated_loads * share
    out["optimized_route_km"] = out["baseline_route_km"]
    out["optimized_transport_cost"] = (
        consolidated_loads * out["optimized_route_km"] * config.transport_cost_per_km * share
    )
    return out[
        [
            "warehouse_id",
            "county_fips",
            "county_name",
            "period_month",
            "material_id",
            "material_name",
            "forecast_units",
            "distance_km",
            "shipment_volume_m3",
            "baseline_truckloads",
            "optimized_truckloads",
            "baseline_route_km",
            "optimized_route_km",
            "baseline_transport_cost",
            "optimized_transport_cost",
        ]
    ]


def _scenario_comparison(
    workload: pd.DataFrame,
    inventory: pd.DataFrame,
    allocations: pd.DataFrame,
    config: LogisticsConfig,
) -> pd.DataFrame:
    """Return decision-support KPIs for current-state and optimized scenarios."""
    baseline_shortage = float(inventory["shortage_units"].sum())
    baseline_overstock = float(inventory["overstock_units"].sum())
    material_units = float(inventory["forecast_horizon_units"].sum())
    base_transport = float(allocations["baseline_transport_cost"].sum())
    opt_transport = float(allocations["optimized_transport_cost"].sum())
    baseline_truckloads = float(allocations["baseline_truckloads"].sum())
    optimized_truckloads = float(allocations["optimized_truckloads"].sum())
    horizon_months = max(1, workload["period_month"].nunique())
    available_truckloads = max(
        1.0, config.n_trucks * horizon_months * config.workdays_per_month
    )
    baseline_inventory = float(
        inventory["baseline_purchase_cost"].sum() + inventory["baseline_holding_cost"].sum()
    )
    optimized_inventory = float(
        inventory["optimized_purchase_cost"].sum() + inventory["optimized_holding_cost"].sum()
    )
    rows = [
        ("forecast_work_orders", float(workload["expected_jobs"].sum()),
         float(workload["expected_jobs"].sum()), "jobs"),
        ("crew_hours", float(workload["crew_hours"].sum()),
         float(workload["crew_hours"].sum()), "hours"),
        ("forecast_material_units", material_units, material_units, "units"),
        ("shortage_units", baseline_shortage, 0.0, "units"),
        ("overstock_units", baseline_overstock, 0.0, "units"),
        ("truckloads", baseline_truckloads, optimized_truckloads, "loads"),
        ("transport_cost", base_transport, opt_transport, "USD"),
        ("inventory_cost", baseline_inventory, optimized_inventory, "USD"),
        ("total_cost", baseline_inventory + base_transport,
         optimized_inventory + opt_transport, "USD"),
        ("on_time_material_coverage_pct",
         100.0 * max(0.0, 1.0 - baseline_shortage / max(material_units, 1.0)),
         100.0, "%"),
        ("truck_utilization_pct",
         min(100.0, baseline_truckloads / available_truckloads * 100.0),
         min(100.0, optimized_truckloads / available_truckloads * 100.0), "%"),
        ("available_trucks", float(config.n_trucks), float(config.n_trucks), "vehicles"),
        ("available_drivers", float(config.n_drivers), float(config.n_drivers), "people"),
        ("driver_utilization_pct",
         min(100.0, baseline_truckloads / max(
             1.0, config.n_drivers * horizon_months * config.workdays_per_month
         ) * 100.0),
         min(100.0, optimized_truckloads / max(
             1.0, config.n_drivers * horizon_months * config.workdays_per_month
         ) * 100.0), "%"),
    ]
    out = pd.DataFrame(rows, columns=["metric", "baseline", "optimized", "unit"])
    out["estimated_savings"] = out["baseline"] - out["optimized"]
    out["scenario_note"] = (
        "Baseline represents synthetic current-state inventory and direct shipments; "
        "optimized represents target-stock replenishment and shipment consolidation."
    )
    return stamp_synthetic(out, "logistics_scenario", config.seed)


def run_logistics_planning(
    centers: pd.DataFrame,
    forecast_data: pd.DataFrame,
    config: LogisticsConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Build the first end-to-end inventory and workforce recommendation tables."""
    cfg = config or LogisticsConfig()
    workload = build_workload(forecast_data, cfg)
    materials = build_material_demand(workload, cfg)
    warehouses = select_warehouses(centers, materials, cfg)
    assigned = _assign_nearest(materials, warehouses)
    inventory = _inventory_positions(assigned, cfg)
    allocations = _allocation_table(assigned, cfg)
    workforce = (
        workload.groupby(["county_fips", "county_name", "period_month"], as_index=False)
        .agg(
            predicted_gwh=("predicted_gwh", "sum"),
            expected_jobs=("expected_jobs", "sum"),
            crew_hours=("crew_hours", "sum"),
            crew_days=("crew_days", "sum"),
            recommended_crews_per_day=("recommended_crews_per_day", "sum"),
        )
    )
    workforce["recommended_trucks_per_day"] = np.ceil(
        workforce["expected_jobs"] / max(cfg.workdays_per_month, 1)
    ).astype(int)
    workforce = stamp_synthetic(workforce, "logistics_workforce", cfg.seed)
    inventory = stamp_synthetic(inventory, "logistics_inventory", cfg.seed)
    allocations = stamp_synthetic(allocations, "logistics_allocations", cfg.seed)
    comparison = _scenario_comparison(workload, inventory, allocations, cfg)
    return {
        "sim_work_types": stamp_synthetic(work_type_catalog(), "logistics_work_types", cfg.seed),
        "sim_materials": stamp_synthetic(material_catalog(), "logistics_materials", cfg.seed),
        "sim_bill_of_materials": stamp_synthetic(
            bill_of_materials(), "logistics_bom", cfg.seed
        ),
        "sim_fleet": fleet_catalog(cfg),
        "sim_warehouses": warehouses,
        "sim_inventory": inventory,
        "gold_workforce_recommendations": workforce,
        "gold_material_allocations": allocations,
        "gold_inventory_recommendations": inventory.copy(),
        "gold_logistics_scenario_comparison": comparison,
    }
