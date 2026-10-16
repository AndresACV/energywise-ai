# EnergyWise App

Databricks App (Streamlit + Plotly) that reads prepared Gold tables and stored
predictions only — no training runs in the app. Six pages: overview map, demand
forecasting, federated learning, continuous learning, service-center planning and a
Genie assistant.

## Runtime configuration

Settings are validated in `lib/settings.py` before any warehouse or Genie call. An
invalid or missing value stops the app with a message naming the variable (never its
value). There is no fallback to an arbitrary warehouse.

| Variable | Required | Default | Bound |
| --- | --- | --- | --- |
| `DATABRICKS_WAREHOUSE_ID` | yes | — | 16 hex characters |
| `ENERGYWISE_CATALOG` / `ENERGYWISE_SCHEMA` | no | `workspace` / `energywise_dev` | letters, digits, `_` |
| `ENERGYWISE_GENIE_SPACE_ID` | no | none (fixed fallback queries) | 32 hex characters |
| `ENERGYWISE_MAX_ROWS` | no | 50000 | 1–500000 rows per query or Genie table |
| `ENERGYWISE_QUERY_TIMEOUT_S` | no | 120 | 1–900 s server-side statement timeout |
| `ENERGYWISE_GENIE_TIMEOUT_S` | no | 120 | 1–600 s wait per Genie answer |
| `ENERGYWISE_MAX_QUESTION_CHARS` | no | 500 | 1–4000 characters |
| `ENERGYWISE_MAX_HISTORY` | no | 20 | 1–200 Genie turns kept per session |

These limits are safeguards, not service-level promises. Each query opens and closes
its own SQL connection; query results are cached for 15 minutes (at most 128 entries).
Raw Genie errors and Python tracebacks are not shown in the browser.

Locally, also set `DATABRICKS_CONFIG_PROFILE` (default `dev`) and run
`streamlit run app.py` from this folder.
