# EnergyWise Databricks App deployment

The app is deployed only to the authorized development workspace. Its tables are
prepared by separate jobs; opening the app does not train models or run ingestion.

The inventory and field-logistics extension is source-controlled on `main` and is kept
separate from the approval-gated continuous-learning change below. Deploying source
changes still requires separate authorization.

## Continuous-learning data approval

The ingestion job is configured to run automatically after deployment. Each successful
CEC snapshot is recorded in `workspace.energywise_dev.data_update_requests` with a
content-derived version, source hash, quality outcome and ingestion run ID. The
Continuous Learning page displays this history and an in-app pending-review notice.

Analysis is intentionally not automatic: an administrator approves a pending snapshot,
then starts the continuous-learning job from the page. The job re-checks the approval,
marks it `PROCESSING`, records the `analysis_run_id` on the model-promotion rows, and
finishes as `PROCESSED` or `FAILED`. A quality-error snapshot is `BLOCKED_QUALITY` and
cannot be approved through the prototype controls.

Before enabling the controls, configure `ENERGYWISE_ADMIN_MODE=true`, a non-secret
`ENERGYWISE_ADMIN_ACTOR` audit label and `ENERGYWISE_CONTINUOUS_JOB_ID`. The app
principal needs `SELECT` and `MODIFY` on `data_update_requests` and permission to run
the continuous-learning job. Those grants are intentionally not applied by this local
code change. The app currently provides in-app notification/history, not external email
or Slack delivery, and this is not production-grade identity/RBAC enforcement.

## Destination and resources

| Item | Configuration |
|---|---|
| Workspace | `https://dbc-930b1420-7969.cloud.databricks.com` |
| Authentication for deployment | Existing `dev` Databricks CLI OAuth profile |
| App URL | [Open EnergyWise AI](https://energywise-ai-7474648966717601.aws.databricksapps.com) |
| App | `energywise-ai` |
| App service principal client ID | `cad5f9c9-1d3d-4681-9b1f-63d639f93cd7` |
| App service principal numeric ID | `73972597348418` |
| SQL warehouse | `6057f5d4b4548ed1`, `CAN_USE` |
| Genie space | `01f1c83738801d06a6dd6892e0becfa2`, `CAN_RUN` |
| Boundary volume | `workspace.energywise_dev.raw`, `READ_VOLUME` |

The app uses its automatically provisioned service principal at runtime, not the
developer's OAuth credentials. No secrets or credential files are packaged.

## Least-privilege data access

The app principal has `USE_CATALOG` on `workspace`, `USE_SCHEMA` on
`workspace.energywise_dev`, and `READ_VOLUME` only on its `raw` volume. `SELECT`
was granted individually on these 25 tables/views, not on the catalog or schema:

```text
gold_candidate_recommendations   gold_county_coverage
gold_county_forecasts            gold_county_monthly_consumption
gold_federated_rounds            gold_forecast_backtest
gold_h1_comparison              gold_h1_seed_robustness
gold_live_forecasts             gold_model_comparison
gold_model_promotions           gold_scenario_comparison
gold_training_runs              ref_ca_county
sim_incidents                   sim_service_centers
v_candidate_sites              v_continuous_learning
v_county_consumption_annual     v_county_consumption_monthly
v_county_service_coverage       v_forecast_summary
v_h1_federated_vs_local          v_model_accuracy_test
v_scenario_comparison
```

These are the app's direct query targets plus the curated Genie views. All fully
qualified names begin with `workspace.energywise_dev`. No write, ownership,
catalog-wide SELECT, or new unrelated principal grants were added. User-authenticated tests alone do not establish app-principal runtime access.
Subsequent authenticated deployed-browser checks exercised all six pages and
live Genie, establishing those SQL/Genie runtime paths without proving every
possible query or broader production security properties.

## Reproduce the scoped deployment when an update is authorized

The app already exists; opening it does not require replaying these mutations.

```powershell
databricks bundle validate -t dev
databricks bundle plan -t dev --select apps.energywise_app
databricks bundle deploy -t dev --select apps.energywise_app --auto-approve
databricks bundle run energywise_app -t dev
databricks apps get energywise-ai -p dev -o json
databricks apps logs energywise-ai -p dev --tail-lines 50
```

The selected deployment creates/updates the app only. It does not redeploy or run
the ML/ingestion jobs, create another warehouse, or upsize app compute. The initial
app uses the platform's default `MEDIUM` compute size.

## Verification record

Observed 2026-10-14 (America/Costa_Rica):

- Bundle validation passed.
- Targeted plan: one app to create, zero resources to change or delete.
- Targeted bundle deployment completed successfully.
- App resource readback confirms the exact warehouse, Genie and raw-volume bindings.
- Direct UC grant readback confirmed all 28 requested object assignments.
- Final app deployment `01f1c83d127d149c9e0cce9c97efea6e` is `SUCCEEDED`;
  application state is `RUNNING` and compute is `ACTIVE`.
- Authenticated `/_stcore/health` returned HTTP 200 with body `ok`.
- Latest application logs show successful Streamlit startup and deployment.
- SHA-256 comparison against the immutable deployed snapshot matches local
  `app.py`, `lib/overview.py`, `lib/data.py`, `lib/genie.py`, `requirements.txt`
  and `.streamlit/config.toml`, including the final replay-completeness correction.
- Local verification: offline pytest **102 passed, 1 network deselected**;
  focused overview regressions **21 passed**; real-data network test **1 passed**;
  Ruff passed. The offline suite emitted three existing dependency warnings.
- Six user-authenticated AppTest pages rendered without exceptions and live Genie
  returned SQL plus a nonempty result; this is not visual or app-principal proof.
- After user sign-in, all six deployed pages populated without UI exceptions;
  the actual California county choropleth rendered.
- Overview historical/replay controls worked, showing simulation origin Dec 2024,
  horizon Jan–Dec 2025 and 281.0 TWh / -0.6% versus trailing 2024 actuals.
- Forecasting: the Bay Area selection visibly changed the chart.
- Federated learning: five clients, 40 rounds, selected round 22, metrics and H1
  tables rendered. Continuous learning: nine candidates, four promotions,
  champion v7 and latest simulation clock Dec 2024 rendered.
- Service planning: switching forecast-informed to baseline changed response
  time / within-threshold coverage from 131 min / 38.2% to 228 min / 24.6%;
  county map and center markers were visible. These remain synthetic outcomes.
- Deployed Genie generated SQL over `v_county_consumption_annual` and returned
  southern / 2,449,497.314406591 GWh without fallback. This is a query result,
  not a claimed annual statewide measurement; inspect the generated SQL for scope.
- These checks establish the exercised app-principal SQL/Genie runtime paths.
  Screenshot inspection covered a narrow **428 px viewport** only: long Plotly
  titles may clip and maps are small. Broad desktop/mobile perfection is not
  established.
- One early log request returned HTTP 503 while app compute was still starting;
  this is not a successful application health check.

The first deployment succeeded but captured source before the last local
correction. One subsequent app-only deployment included the corrected files;
the final snapshot comparison above verifies that boundary. No training,
ingestion or optimization job was run during this deployment work.

Headless AppTest and SQL checks are functional evidence, not visual correctness.
Actual CEC consumption, model forecasts, historical replay and synthetic service
planning remain different data categories. Travel times are straight-line
approximations; synthetic results are not real utility operational outcomes.
Full-history forecasts for 2025 are predictions, not measurements. Five regional
FL clients and 40 rounds are empirical experiment evidence, not a guarantee that
H1 beats every baseline. Synthetic H2 gains do not establish actual utility
impact. The continuous-learning schedule remains **PAUSED**.

Passing checks and a running development app do not establish production
hardening, restart persistence, broad responsive visual acceptance or release approval.
Source checkpoint boundaries are recorded as scoped local work-unit commits on
`codex/energywise-completion`; `main` is unchanged. The user explicitly disabled
native review globally: status is **disabled/unmanaged**, not approved. All eight
source work units and final independent ordinary verification are complete. No
push, pull request or merge has been performed.

### Final ordinary verification

The independent final check observed Ruff passing; offline pytest **102 passed,
1 network deselected** (28.35s, three existing Typer/Click/Ray warnings); network
pytest **1 passed** (2.66s); offline lock check passing with 174 packages; offline
wheel build passing with 44 Python modules and four valid entry points; and
bundle validation passing. Nine local Markdown links resolved. Parent's focused
overview spot check passed all 21 tests (0.49s). These existing-environment and
build checks do not prove a clean installation.

Fresh authorized app readback reconfirmed RUNNING / ACTIVE, the SUCCEEDED
identity above, HTTP 200 `ok`, matching bindings and all six matching source
hashes. The source chain has eight attribution-free Conventional Commits and
preserves main. No ignored credentials or datasets are tracked; a bounded
secret-pattern scan returned zero findings, not an exhaustive security audit.
See [completion tasks](../odd/tasks/energywise-completion.md) for all commit
identities and the eight local rollback boundaries.

## References

- [App resources and bundle syntax](https://docs.databricks.com/aws/en/dev-tools/bundles/resources)
- [App volume access](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/uc-volumes)
- [Official CLI selected-resource deployment examples](https://github.com/databricks/cli/tree/main/acceptance/bundle/resource_deps/run_state_resolution/apps)
