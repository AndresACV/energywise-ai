# Databricks development workspace capabilities

## Current verified state

Observed 2026-10-14 (America/Costa_Rica), using the authorized `dev` OAuth profile
and workspace `https://dbc-930b1420-7969.cloud.databricks.com`. This is a development
prototype deployment, not an assertion of production readiness.

| Capability | Observed evidence |
|---|---|
| Target data | `workspace.energywise_dev` contains 33 expected tables/views; 58 counties and 11,832 real monthly consumption rows (2008–2024) |
| SQL warehouse | Existing warehouse `6057f5d4b4548ed1` served real queries; app binding grants `CAN_USE`. No new warehouse or upsize was introduced |
| Forecasting / FL | Prepared outputs include 2025 forecasts and backtests; five simulated regional FL clients, 40 rounds |
| Continuous learning | Historical replay has promotion and rejection records; recurring schedule remains **PAUSED** |
| Databricks App | `energywise-ai` deployment `SUCCEEDED`; application `RUNNING`, compute `ACTIVE`; authenticated health returns HTTP 200 `ok` |
| Genie | Space `01f1c83738801d06a6dd6892e0becfa2` has `CAN_RUN` binding; deployed browser Genie generated SQL and a nonempty result without fallback |
| Runtime data grants | App principal has catalog/schema usage, SELECT on 25 app/Genie targets and READ_VOLUME on `workspace.energywise_dev.raw`; scoped grant readback completed |
| Local verification | Offline tests 102 passed / 1 network deselected; network test 1 passed; Ruff and bundle validation passed |
| Browser acceptance | All six deployed pages populated without UI exceptions; actual county map, filters, scenarios and live Genie exercised. Visual inspection limited to 428 px viewport |

The app uses its provisioned service principal, not the developer's credentials.
User-authenticated SQL/AppTest, configured grants and a healthy HTTP endpoint do
not alone prove runtime or visual correctness. The subsequent authenticated
browser checks establish the exercised app-principal SQL/Genie paths, not every
possible query. Long Plotly titles may clip and maps are small at the inspected
428 px viewport; broader responsive visual QA remains unproven. See the
[deployment record](deployment.md) for exact evidence and boundaries.

## Initial discovery snapshot (2026-10-14, before project deployment)

The initial CLI v1.11.0 inventory found an attached Unity Catalog metastore, a
serverless-first workspace, the starter SQL warehouse, existing unrelated Apps
and Genie spaces, and MLflow availability. At that earlier point the target
schema had not been created and project resources had not been deployed. Those
initial findings are historical, not the current project status above.

Classic clusters were not needed. Local Flower simulation and prepared
warehouse outputs are evidence of this prototype, not proof of distributed
physical isolation or arbitrary serverless dependency compatibility. Successful
real-data ingestion does not establish unrestricted outbound network access for
unrelated jobs or destinations.

## Data interpretation

CEC consumption is real historical data. Forecasts, including the 2025 horizon,
are model predictions. Continuous-learning output is a historical replay with a
separate simulation clock. Service-center scenarios are synthetic; travel times
are straight-line approximations, not actual utility response times or road
routing. H1/H2 results are empirical and do not guarantee accuracy or business
impact beyond the recorded experiment.
