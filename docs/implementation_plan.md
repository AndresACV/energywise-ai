# Implementation plan

Status legend: ✅ done · 🔜 next · ⏳ later

| # | Milestone | Status | Scope / key decisions |
|---|---|---|---|
| 1 | Environment & repository | ✅ | CLI/auth/workspace discovery, project skeleton, docs |
| 2 | Data foundation | ✅ local · 🔜 Databricks | Real CEC + boundaries; Bronze/Silver/Gold; validation; county map. Bundle validated, **not yet deployed** |
| 3 | Forecasting baseline | 🔜 | Monthly horizon (h = 1…12). Features: lags 1, 2, 3, 12; rolling 3/12-month means; month sin/cos; per-county scaling (log or z-score). Models: seasonal-naive (y[t-12]) and a small PyTorch MLP. Chronological split, e.g. train ≤ 2021, validation 2022, test 2023–2024. Metrics MAE, RMSE, sMAPE; MLflow logging |
| 4 | Federated learning | ⏳ | Flower `ClientApp`/`ServerApp` + simulation engine, FedAvg, ≥ 3 regional clients. Partition proposal: group counties into regions (e.g. Northern / Bay Area–Central Coast / Central Valley / Southern) — to be finalized and justified in docs. Compare seasonal-naive, local-only, centralized, federated |
| 5 | Continuous learning | ⏳ | Replay months from Bronze as "new arrivals" (simulation clock ≠ wall clock), detect new data, retrain, champion/challenger promotion via MLflow aliases |
| 6 | Operational optimization | ⏳ | Seeded synthetic centers/incidents; weighted scoring + greedy facility location; haversine-distance travel approximation (labeled); baseline vs forecast-informed |
| 7 | Databricks App | ⏳ | Streamlit + Plotly, pastel light theme, reads Gold tables via SQL warehouse |
| 8 | Genie | ⏳ | Space over curated Gold views with table/column comments and example SQL |
| 9 | Deployment & validation | ⏳ | Bundle deploy, end-to-end run, limitations |

## Research caveats to keep in mind

- With 58 counties × 204 months the dataset is small; a federated MLP is not guaranteed
  to beat seasonal-naive. H1 will be reported honestly, whichever way it falls.
- Regions differ by orders of magnitude in consumption; per-client normalization
  is required for FedAvg to aggregate meaningful parameters.
- H2 relies entirely on synthetic operational data; results demonstrate the method,
  not real-world utility impact.
