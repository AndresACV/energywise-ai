# Databricks workspace capabilities (discovered 2026-10-14)

Read-only discovery with Databricks CLI v1.11.0, profile `dev`
(`https://dbc-930b1420-7969.cloud.databricks.com`, AWS, auth type `databricks-cli` / OAuth).

| Capability | Status | Evidence |
|---|---|---|
| Authentication (`dev`) | ✅ valid | `databricks auth profiles`, `current-user me` |
| Unity Catalog | ✅ | metastore attached; default catalog `workspace`; `account users` have ALL_PRIVILEGES on `workspace` |
| Target schema | ⏳ not created yet | `workspace` only has `default`; the job runs `CREATE SCHEMA IF NOT EXISTS workspace.energywise_dev` |
| Serverless job compute | ✅ | existing jobs use `environments` with `client: "3"` |
| Classic clusters | ⚠️ none running; policies exist (Personal/Job Compute) | not needed so far |
| SQL warehouse | ✅ `Serverless Starter Warehouse` (2X-Small, id `6057f5d4b4548ed1`, stopped) | `warehouses list` |
| Databricks Apps | ✅ | two existing apps (stopped) with service principals |
| Genie | ✅ | `genie list-spaces` returns spaces bound to the starter warehouse |
| MLflow | ✅ | `experiments list-experiments` |
| Model execution deps (torch, flwr) | ❓ untested on serverless | to verify in Milestone 3/4; local simulation first |

Notes / limitations

- The workspace appears to be serverless-first (no clusters). Flower simulation uses Ray
  by default; whether it runs on serverless job compute must be tested. Plan: run Flower
  locally (and/or in a serverless job with the Ray-free in-process backend if available),
  log to the workspace MLflow.
- Serverless outbound internet is assumed for the ingestion job (downloads from
  energy.ca.gov and arcgis.com). If blocked by network policy, upload raw files to the
  `raw` volume and point the URLs at `/Volumes/...` instead (not yet implemented).
- No resources have been deployed or run by this project yet.
