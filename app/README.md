# EnergyWise App

Databricks App (Streamlit + Plotly) that reads prepared Gold tables and stored
predictions only — no training runs in the app. Eight pages: overview map,
understanding forecasts, demand forecasting, federated learning, continuous learning,
service-center planning, materials and logistics, and a Genie assistant.

## Presentation locale

The sidebar **Language / Idioma** selector stores `en` or `es` in the session's
`app_locale` key, defaulting to English. It remains available when configuration
validation fails. Locale changes do not change page URLs or data/model behavior.
Only the shell, Understanding forecasts and New data are translated in this slice;
remaining page translations follow separately.

Use `lib.i18n.tr(english, spanish, **format_values)` at render time for app-owned
copy and `month_label(datetime_like)` for abbreviated month/year labels. Neither
helper changes process-global locale. Keep SQL, data/model identifiers, official
geographic names and service-generated responses untouched. Do not cache localized
presentation under a locale-independent key. Widgets must keep stable keys and
canonical option values; translated display functions must not reset selections.
The language selector itself has fixed bilingual labels and options across reruns.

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

These limits are safeguards, not service-level promises. Each query opens and closes
its own SQL connection; query results are cached for 15 minutes (at most 128 entries).
Raw Genie errors and Python tracebacks are not shown in the browser.

Continuous learning is observation-only: **New data** shows automatic live candidate
checks, and **Historical replay** shows separately stored simulation results. There
is no administrator approval queue, decision action or job-launch control in the app.
Retired admin environment variables are ignored and cannot restore those controls.
The app needs no approval-table write or replay-job run permission.

Ingestion records immutable snapshots, quality checks and lineage in
`data_update_requests`. New valid snapshots use `QUALITY_PASSED`; quality failures
remain `BLOCKED_QUALITY`. Existing rows, legacy approval fields and snapshot
identifiers are preserved without backfill. Live evaluation stays audit-only and
does not wait for human approval. The separate replay job stays paused and retains
its CLI approval safeguard; removing app controls does not authorize replay or
serving promotion.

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


## Bilingual operational presentation

Historical replay, service-center planning, logistics and Genie use the session's
English/Spanish selector. Translations apply only to display copies and stable
widget IDs retain native scenario, inventory and candidate selections. The
Spanish candidate explanation summarizes the stored rank, score and leading
weighted factors; stored analytical text and data remain unchanged.

Built-in Genie questions have explicit English/Spanish aliases to the same fixed
fallback SQL. Switching language re-renders app-owned fallback chrome without
executing history again; prior question text, service-generated answers, SQL and
native result columns stay verbatim. Unknown operational values are shown as-is.
