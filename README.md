# EnergyWise AI

**Federated energy demand forecasting, service-center and inventory logistics optimization** — an academic
research prototype (Distributed AI) and proof of concept for a utility analytics
platform, using California as the case study.

> **Research hypotheses**
> - **H1** — A federated model (Flower, FedAvg) trained across regional clients forecasts
>   monthly county electricity demand better than independently trained regional models.
> - **H2** — Forecast-informed allocation of service centers / crews reduces *simulated*
>   response times compared with static planning (synthetic operational data only).
> - **H3** — Forecast-informed work, inventory and shipment planning can reduce *estimated*
>   shortage, overstock and logistics cost under explicit synthetic assumptions.

## Status

Updated 2026-10-15. The research prototype is complete and the development app is
deployed and running. Open [EnergyWise AI](https://energywise-ai-7474648966717601.aws.databricksapps.com)
with an authorized workspace account. It is a research prototype, not a production
release.

| Component | Verified state |
|---|---|
| Data foundation | 33 prepared tables/views; real CEC history for 58 counties, 2008–2024 |
| Forecasting and federated learning | Model outputs and backtests available; five regional clients, 40 FL rounds |
| Continuous learning | Historical replay remains approval-gated and **PAUSED**. The local ingestion bundle now enables audit-only live evaluation; deployment/runtime are not verified for this change. |
| Service-center planning | Synthetic scenarios and recommendations available; approximate travel only |
| Inventory and logistics | Synthetic work types, BOM, inventory risk, replenishment and shipment-consolidation prototype |
| App and Genie | App deployment **SUCCEEDED**, application **RUNNING**; warehouse, Genie and volume resources configured |
| Dependencies and CI | Versions locked in `uv.lock`; GitHub Actions runs lint, the full suite, wheel build, `pip-audit` and gitleaks on every push |
| Runtime safeguards | The app validates its configuration before any remote call and bounds query rows and timeouts, Genie waits, question length and chat history ([app/README.md](app/README.md)) |
| Acceptance checks | Offline tests **142 passed, 1 network deselected**; Ruff, lock validation, wheel build and bundle validation passed |

After user sign-in, the previously deployed pages populated without UI exceptions.
The county choropleth, historical/replay controls, Bay Area forecasting filter,
FL tables, continuous-learning history and service-scenario switch worked. Live
Genie generated SQL over a curated view and returned a nonempty table without
fallback, proving the exercised app-principal SQL/Genie paths.

One dependency advisory is accepted on purpose: `oauthlib` 3.3.1 (CVE-2026-49265)
has no compatible fix, because `databricks-sql-connector` 4.6.0 requires
`oauthlib<4`. The advisory concerns server-side PKCE checks, and EnergyWise only uses
oauthlib as an OAuth client. The acceptance in
`scripts/check_dependency_contract.py` fails as soon as either version changes.

Visual inspection covered a narrow 428 px viewport earlier and desktop checks of
page content now. Long Plotly titles may clip on small screens. See the
[deployment evidence and limitations](docs/deployment.md).

## Data

- **Real:** California Energy Commission monthly electricity consumption by county
  (2008-01 → 2024-12, 58 counties, GWh) and official CA county boundaries.
- **Synthetic:** service centers, crews, incidents, work orders, materials, inventory and logistics — always flagged
  `is_synthetic = true`; never presented as real utility data. Travel times are
  straight-line approximations, not road-network routing.
- **Predicted:** full-history model forecasts for 2025 are not measurements.
  Continuous-learning forecasts are historical replays labeled with their
  simulation origin and prediction horizon.

Schemas, quirks and licenses: [docs/data_sources.md](docs/data_sources.md).
The inventory/logistics prototype and its data contracts are documented in
[docs/logistics.md](docs/logistics.md).

## Repository layout

```
app/                     seven-page Databricks App (Streamlit + Plotly)
src/energywise/
  common/                config, logging, county FIPS reference
  ingestion/             source registry, hashed downloads, CEC + boundary readers
  processing/            silver / gold transforms, validation, pipeline
  visualization/         Plotly county choropleth
  jobs/                  Databricks job entry points
  forecasting/ federated/ optimization/ simulation/   model, inventory and planning logic
resources/               bundle resources (jobs and app)
scripts/                 local utilities
tests/                   pytest suite
docs/                    architecture, data, workspace, plan
databricks.yml           Declarative Automation Bundle
```

## Setup (Windows PowerShell; also works in bash)

Requirements: [uv](https://docs.astral.sh/uv/) 0.11.29 or newer, Databricks CLI ≥ 0.250
(tested 1.11.0), Python 3.11+ (uv installs it if missing).

```powershell
git clone https://github.com/AndresACV/energywise-ai.git
cd energywise-ai
uv sync --locked --extra ml --extra app --group security   # full locked environment (CI uses the same)
Copy-Item .env.example .env          # optional: adjust non-secret settings
```

### Run tests

```powershell
uv run pytest                        # unit tests (offline)
uv run pytest -m network             # integration test: downloads real CEC + boundary data
uv run ruff check .
uv run python scripts/check_dependency_contract.py --require-ml --audit   # lock export + vulnerability audit
```

### Run the pipeline locally

```powershell
uv run python scripts/run_local_pipeline.py
```

Outputs (gitignored) under `data/`:
`raw/` (downloaded files + SHA-256 manifests), `tables/*.parquet` (bronze, silver, gold,
reference), `tables/data_quality_checks.csv`, and `outputs/county_demand_map.html`.

### Databricks

```powershell
databricks auth login --profile dev          # once; never commit tokens
databricks bundle validate -t dev
databricks bundle deploy -t dev              # creates/updates resources; does not run jobs
databricks bundle run energywise_ingest_medallion -t dev
```

The ingestion job (serverless, environment v3) writes to `workspace.energywise_dev` by default;
override with `--var catalog=<c> --var schema=<s>`. Workspace capability notes:
[docs/workspace_capabilities.md](docs/workspace_capabilities.md). For the existing
app and its least-privilege configuration, see [deployment](docs/deployment.md);
do not rerun deployment commands merely to open it.

## Live candidate evaluation (audit only)

The weekly ingestion bundle explicitly enables `--evaluate-live` in its existing
serialized wheel task (`max_concurrent_runs: 1`), with CPU Torch, Flower
and MLflow. Ray is installed explicitly in the fixed minor range used by the uv override.
Direct `energywise-ingest` execution
keeps this stage **off** unless that flag is supplied. This configuration change
has not been deployed or exercised against Databricks.

- The stage runs only after medallion writes and dataset-update registration
  succeed. It receives that invocation's validated in-memory Gold, source SHA,
  update ID, current ingestion run ID and deterministic dataset version. It never
  re-reads mutable Gold and does not use notebook-only task-value setters.
- The first complete 58-county snapshot bootstraps `live_evaluation_successes`
  without fitting. Later snapshots must advance its complete-month watermark;
  duplicate, older and corrected-at-the-same-end snapshots do not retrain.
  Incomplete history or tails and insufficient training history do not advance it.
- Eligible snapshots fit only federated FedAvg (40 rounds, 5 local epochs, five
  simulated regional clients). Training ends before the 12-month validation
  window ending at the prior watermark. All newly arrived complete months form
  one shared rolling **one-step** holdout for candidate and seasonal-naive:
  earlier held-out actuals can supply later lags, but never fit or select models.
  This is not recursive forecasting or a claim of multi-month-ahead accuracy.
- MLflow records MAE, sMAPE, RMSE, WAPE and sample counts, predictions, training,
  candidate model and county-level normalization/feature metadata. Immutable audit
  lineage includes source/data versions, canonical Gold digest, transform/policy
  versions and cutoffs. Changes to transform or policy semantics must bump their
  explicit versions. No candidate is registered or promoted; no registry alias,
  serving forecast table, existing champion or replay approval is changed.
- Only finished audit runs are acknowledged in the separate success ledger.
  Fit/artifact/ledger failures surface as job failures and remain retryable;
  MLflow-context failures are marked failed, and earlier setup failures are logged.
  If MLflow succeeds before the Delta acknowledgement fails, retry may create
  another audit run. Deduplication assumes this serialized bundle workflow, not
  concurrent manual invocations or exactly-once MLflow execution. The ledger is
  neither a distributed lock nor a cross-service transaction.

New quality-validated ingestion snapshots record `QUALITY_PASSED`, not a human
review request; failed checks remain `BLOCKED_QUALITY`. Existing snapshot history,
legacy approval fields and deduplication remain unchanged. The app is read-only:
there is no approval queue, decision action or job-launch control.

Historical replay remains separate, paused and protected by its existing CLI
approval safeguard. Live
candidate evaluation does **not** unpause replay or authorize serving promotion.
Offline mocks validate these contracts; real Spark/MLflow permissions, artifacts
and runtime execution require a separately authorized deployment check.

## Honest limitations

- Federated learning is **simulated** on one machine (data partitions as clients); it
  does not demonstrate physical isolation, network effects or formal privacy.
- H1 and H2 are empirical hypotheses, not guaranteed outcomes. Model-comparison
  results are scoped to the recorded splits, metrics and seeds; synthetic scenario
  gains do not establish real-world utility impact.
- Passing checks do not establish a production release, load capacity, restart
  persistence or complete visual acceptance. Runtime limits are safeguards, not SLOs.
- CAISO hourly data is not mapped to counties (no defensible mapping exists).

## License

Code: MIT. Data: see per-source notes in [docs/data_sources.md](docs/data_sources.md).
