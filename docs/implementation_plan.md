# Implementation plan

## Current implementation status

Observed 2026-10-14 (America/Costa_Rica). The original plan is implemented through
development deployment, browser acceptance and ordinary verification. Native
review is disabled/unmanaged by user choice; no production release is claimed.

| # | Milestone | Current evidence / remaining boundary |
|---|---|---|
| 1 | Environment & repository | CLI/OAuth development workspace configured; interrupted changes preserved |
| 2 | Data foundation | Real CEC and county boundaries prepared in Bronze/Silver/Gold; 58 counties, 2008–2024, 33 tables/views |
| 3 | Forecasting baseline | Seasonal-naive, local, centralized and federated outputs/backtests available; 2025 forecasts are predictions, not observations |
| 4 | Federated learning | Five regional clients, 40 rounds; H1 comparison and seed-robustness evidence available. Simulation does not prove isolated clients or formal privacy |
| 5 | Continuous learning | Historical arrivals, champion/candidate comparisons, promotions and rejections recorded; simulation clock differs from wall clock. Schedule remains **PAUSED** |
| 6 | Operational optimization | Seeded synthetic centers/incidents, weighted recommendations and scenario comparisons available; straight-line travel approximation, not actual utility operations |
| 7 | Inventory and field logistics | Synthetic work types, BOM, forecast-informed stock targets, shortage/overstock risk, replenishment, workforce and shipment-consolidation recommendations added; real inventory savings not established |
| 8 | Databricks App | Seven-page app; existing six pages remain populated without UI exceptions; logistics page is fail-closed until its new Gold tables are produced |
| 9 | Genie | Configured space and curated views; live user-authenticated query returned SQL and a nonempty table. Deployed Genie generated SQL over the curated consumption view and returned a nonempty table without fallback |
| 10 | Continuous-learning governance | Automatic ingestion records immutable snapshots; admin approval, analysis status and promotion-to-dataset lineage are implemented locally. External notifications and production RBAC are not implemented |
| 11 | Deployment & validation | Development app deployment **SUCCEEDED**, app **RUNNING**, compute **ACTIVE**. These new source changes remain local until separately authorized deployment and job execution |

## Acceptance evidence and next step

- Offline pytest: **102 passed, 1 network deselected**; focused overview regressions:
  **21 passed**. Three existing dependency warnings do not indicate test failures.
- Real-data network test: **1 passed**. Ruff and development bundle validation passed.
- Overview replay labels identify their origin/horizon, and growth compares against
  trailing actuals ending at that origin. Invalid or incomplete forecast windows
  are unavailable, not zero or partial totals.
- Authenticated deployed-browser checks covered all six pages and exercised
  app-principal SQL/Genie access. At the inspected 428 px viewport, long Plotly
  titles may clip and maps are small; broader responsive visual QA is not proven.
- Native review is **disabled/unmanaged** by explicit user instruction; all eight
  local source checkpoints preserve main. Final independent ordinary verification
  passed, including offline lock and wheel-build checks. Existing-environment
  tests and wheel construction do not prove a clean installation.
- No production-readiness, push, PR, merge or release approval is implied.

Deployment identity, bindings and exact evidence:
[deployment record](deployment.md). Recoverable completion tasks:
[EnergyWise completion](../odd/tasks/energywise-completion.md).

## Research caveats to keep in mind

- With 58 counties × 204 months the dataset is small; a federated MLP is not guaranteed
  to beat seasonal-naive. H1 conclusions must follow the recorded metrics and
  uncertainty, not the intended hypothesis.
- Regions differ by orders of magnitude in consumption; per-client normalization
  is required for FedAvg to aggregate meaningful parameters.
- H2 relies entirely on synthetic operational data; results demonstrate the method,
  not real-world utility impact.
