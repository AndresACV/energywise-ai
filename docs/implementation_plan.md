# Implementation plan

## Current implementation status

Observed 2026-10-14 (America/Costa_Rica). The original plan is implemented through
development deployment; remaining acceptance work is tracked separately rather
than presenting delivered components as future milestones.

| # | Milestone | Current evidence / remaining boundary |
|---|---|---|
| 1 | Environment & repository | CLI/OAuth development workspace configured; interrupted changes preserved |
| 2 | Data foundation | Real CEC and county boundaries prepared in Bronze/Silver/Gold; 58 counties, 2008–2024, 33 tables/views |
| 3 | Forecasting baseline | Seasonal-naive, local, centralized and federated outputs/backtests available; 2025 forecasts are predictions, not observations |
| 4 | Federated learning | Five regional clients, 40 rounds; H1 comparison and seed-robustness evidence available. Simulation does not prove isolated clients or formal privacy |
| 5 | Continuous learning | Historical arrivals, champion/candidate comparisons, promotions and rejections recorded; simulation clock differs from wall clock. Schedule remains **PAUSED** |
| 6 | Operational optimization | Seeded synthetic centers/incidents, weighted recommendations and scenario comparisons available; straight-line travel approximation, not actual utility operations |
| 7 | Databricks App | All six deployed pages populated without UI exceptions; map, replay controls, Bay Area filter and service scenario switch exercised. Visual inspection limited to 428 px viewport |
| 8 | Genie | Configured space and curated views; live user-authenticated query returned SQL and a nonempty table. Deployed Genie generated SQL over the curated consumption view and returned a nonempty table without fallback |
| 9 | Deployment & validation | Development app deployment **SUCCEEDED**, app **RUNNING**, compute **ACTIVE**, authenticated health HTTP 200. Final source hashes matched deployed snapshot; six-page browser and exercised app-principal SQL/Genie checks passed; local source checkpoints are recorded in the task document; final independent verification remains pending |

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
- Native review is **disabled/unmanaged** by explicit user instruction; local
  source checkpoints preserve main. Final independent verification remains pending.
  No production-readiness,
  push, PR or release approval is implied.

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
