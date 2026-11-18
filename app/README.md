# EnergyWise App

Databricks App (Streamlit + Plotly) that reads prepared Gold tables and stored
predictions only — no training runs in the app. Eight pages: overview map,
understanding forecasts, demand forecasting, federated learning, continuous learning,
service-center planning, materials and logistics, and a Genie assistant.

## Understanding forecasts

Open **Understanding forecasts** in the sidebar for county/month GWh scope,
actual-versus-predicted semantics, modeled inputs, baselines and evaluation limits.
It explains historical replay separately from live learning and gives operational
planning examples with synthetic-data caveats. This is methodology guidance, not
causal or per-prediction feature attribution. The page needs no warehouse queries;
the app's normal configuration validation still applies.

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
| `ENERGYWISE_ADMIN_MODE` | no | `false` | Set `true` to show approval controls |
| `ENERGYWISE_ADMIN_ACTOR` | no | `configured-admin` | Audit label used for approval decisions |
| `ENERGYWISE_CONTINUOUS_JOB_ID` | no | none | Numeric job ID used to start an approved analysis |

These limits are safeguards, not service-level promises. Each query opens and closes
its own SQL connection; query results are cached for 15 minutes (at most 128 entries).
Raw Genie errors and Python tracebacks are not shown in the browser.

The Continuous Learning page includes a dataset-update history. The ingestion job can
run automatically and records each immutable source snapshot, quality checks and data
lineage in `data_update_requests`; model analysis remains blocked until an administrator
approves a `PENDING_REVIEW` row. Enabling `ENERGYWISE_ADMIN_MODE` is only a UI/runtime
switch: Databricks permissions must still grant the app principal `SELECT`/`MODIFY` on
that table and `CAN_RUN` on the continuous-learning job. The current prototype records
in-app notifications and audit history; it does not send email or Slack notifications.

Locally, also set `DATABRICKS_CONFIG_PROFILE` (default `dev`) and run
`streamlit run app.py` from this folder.

## New-data audit results

Continuous learning shows **New data** before the independent historical replay.
It reads only the latest `live_evaluation_successes` acknowledgement, ordered by
`completed_at_utc`, with `LIMIT 1` and the existing timeout/row cap. The app does
not query MLflow, train, backfill, promote or change the served champion.

For rollout, deploy the updated ingestion wheel and app separately under explicit
authorization. An administrator must grant the app service principal `USE CATALOG`
on the configured catalog, `USE SCHEMA` on the configured schema, and `SELECT` on
`<catalog>.<schema>.live_evaluation_successes` (plus existing warehouse access).
No permissions are granted by this code. A missing table or denied read shows an
unavailable state without blocking replay or exposing raw errors.

The first accepted snapshot bootstraps only a cutoff, with no scores or null-only
metric columns. The next successful eligible audit appends flat numeric MAE,
sMAPE and sample-count columns using the existing Delta `mergeSchema` append;
older rows remain unchanged. Legacy rows show no reconstructed scores. Metrics
come from the exact paired test rows logged in the finished MLflow run, and share
the displayed window and sample count. Lower error is better; the seasonal
reference repeats the same month last year. Failed attempts are not acknowledgements:
this is the last recorded success, not live job health. Ledger-write failures stay
retryable and may result in another audit run. Cached reads may lag by 15 minutes.
