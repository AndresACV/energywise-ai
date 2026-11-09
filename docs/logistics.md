# Forecast-informed inventory and field logistics prototype

This first version turns EnergyWise forecast rows into synthetic work demand and
decision-support recommendations. It is designed to demonstrate the workflow before
operational data is available; it must not be used to release purchase orders or dispatch
vehicles.

## Flow

```text
forecast by county/month
        -> synthetic work orders and crew hours
        -> bill of materials (BOM)
        -> material demand by location and month
        -> nearest-warehouse assignment
        -> target stock, shortage risk, overstock and replenishment
        -> shipment consolidation and baseline-vs-optimized cost KPIs
```

The implementation is in `src/energywise/optimization/logistics.py` and is called from
`optimization.pipeline.run_optimization`. The existing service-center job writes the
additional tables listed below, so the dashboard can consume the same prepared Gold
outputs as the existing pages.

| Table | Purpose |
|---|---|
| `sim_work_types` | Synthetic work types, labor hours and crew size |
| `sim_materials` | Material catalog, unit cost, volume and criticality |
| `sim_bill_of_materials` | Materials required by each work type |
| `sim_fleet` | Synthetic truck and driver availability |
| `sim_warehouses` | Synthetic warehouses selected from existing centers |
| `sim_inventory` | Synthetic on-hand, target stock and inventory risk |
| `gold_workforce_recommendations` | Expected jobs, crew hours and crews/trucks per day |
| `gold_material_allocations` | Warehouse-to-location demand and shipment estimates |
| `gold_inventory_recommendations` | Replenishment quantities and estimated inventory savings |
| `gold_logistics_scenario_comparison` | Baseline versus optimized cost and service KPIs |

## How the inventory logic works

- `target_stock = cycle demand + safety stock`, where cycle demand covers the configured
  lead time plus review period.
- `shortage_units = max(target stock - on hand, 0)`.
- `overstock_units = max(on hand - target stock, 0)`.
- `recommended_order_units` closes the shortage risk to the target stock level.
- Baseline cost uses synthetic expedite and holding-cost assumptions; optimized cost uses
  normal replenishment, target-stock holding cost and consolidated truckloads.

## Required production data

To claim real savings, replace the synthetic inputs with historical and operational data:

- work orders by location, type, timestamp, priority and duration;
- material consumption and approved BOMs by work type;
- inventory snapshots, open purchase orders, lead times, min/max levels and suppliers;
- warehouse, service-center and job-site coordinates;
- truck capacity, driver shifts, crew skills, availability and delivery windows;
- actual route, mileage, fuel, overtime, wait time and on-time delivery outcomes.

The current prototype uses straight-line distance and shipment consolidation, not a road
network, live traffic, dynamic re-routing or a procurement transaction. All outputs carry
`is_synthetic = true` and should be presented as estimated scenario results.
