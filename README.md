# EnergyWise AI

**Federated energy demand forecasting and service center optimization** — an academic
research prototype (Distributed AI) and proof of concept for a utility analytics
platform, using California as the case study.

> **Research hypotheses**
> - **H1** — A federated model (Flower, FedAvg) trained across regional clients forecasts
>   monthly county electricity demand better than independently trained regional models.
> - **H2** — Forecast-informed allocation of service centers / crews reduces *simulated*
>   response times compared with static planning (synthetic operational data only).

## Status

| Milestone | Status |
|---|---|
| 1. Environment & repository | ✅ |
| 2. Data foundation (real CEC data → Bronze/Silver/Gold, county map) | ✅ locally · Databricks job defined & validated, not deployed |
| 3–9. Forecasting, Flower FL, continuous learning, optimization, App, Genie, deployment | planned — see [docs/implementation_plan.md](docs/implementation_plan.md) |

## Data

- **Real:** California Energy Commission monthly electricity consumption by county
  (2008-01 → 2024-12, 58 counties, GWh) and official CA county boundaries.
- **Synthetic (later):** service centers, crews, incidents — always flagged
  `is_synthetic = true`; never presented as real utility data.

Schemas, quirks and licenses: [docs/data_sources.md](docs/data_sources.md).

## Repository layout

```
app/                     Databricks App (Streamlit) - Milestone 7
src/energywise/
  common/                config, logging, county FIPS reference
  ingestion/             source registry, hashed downloads, CEC + boundary readers
  processing/            silver / gold transforms, validation, pipeline
  visualization/         Plotly county choropleth
  jobs/                  Databricks job entry points
  forecasting/ federated/ optimization/ simulation/   (upcoming milestones)
resources/               bundle resources (jobs)
scripts/                 local utilities
tests/                   pytest suite
docs/                    architecture, data, workspace, plan
databricks.yml           Declarative Automation Bundle
```

## Setup (Windows PowerShell; also works in bash)

Requirements: [uv](https://docs.astral.sh/uv/), Databricks CLI ≥ 0.250 (tested 1.11.0),
Python 3.12 (uv installs it if missing).

```powershell
git clone https://github.com/AndresACV/energywise-ai.git
cd energywise-ai
uv sync --python 3.12                # creates .venv with core + dev dependencies
Copy-Item .env.example .env          # optional: adjust non-secret settings
```

### Run tests

```powershell
uv run pytest                        # unit tests (offline)
uv run pytest -m network             # integration test: downloads real CEC + boundary data
uv run ruff check .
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
databricks bundle deploy -t dev              # creates the job; does not run it
databricks bundle run energywise_ingest_medallion -t dev
```

The job (serverless, environment v3) writes to `workspace.energywise_dev` by default;
override with `--var catalog=<c> --var schema=<s>`. Workspace capability notes:
[docs/workspace_capabilities.md](docs/workspace_capabilities.md).

## Honest limitations

- Federated learning is **simulated** on one machine (data partitions as clients); it
  does not demonstrate physical isolation, network effects or formal privacy.
- No accuracy or business-impact claims are made until experiments are run and documented.
- CAISO hourly data is not mapped to counties (no defensible mapping exists).

## License

Code: MIT. Data: see per-source notes in [docs/data_sources.md](docs/data_sources.md).
