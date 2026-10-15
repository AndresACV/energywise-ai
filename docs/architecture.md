# Architecture

```
            real public data                         synthetic (seeded, Milestone 6)
  CEC county-monthly xlsx   CA county GeoJSON          service centers / incidents
            │                     │                              │
            ▼                     ▼                              ▼
  ┌──────────────── Unity Catalog: <catalog>.<schema> ───────────────────────┐
  │ Volume raw/   →  Bronze (append, sha-keyed)  →  Silver  →  Gold          │
  │                                    data_quality_checks (per run)         │
  └──────────────────────────────────────────────────────────────────────────┘
            │                                              │
            ▼                                              ▼
  Forecasting & Flower FL (M3–M5)              Service-center scoring (M6)
  local / centralized / FedAvg, MLflow          baseline vs forecast-informed
            │                                              │
            └──────────────► Gold forecast & metrics tables ◄┘
                                     │
                 Databricks App (Streamlit + Plotly)  +  Genie space (M7–M8)
```

## Design decisions

1. **One transformation core, two runtimes.** `energywise.processing` is pure pandas and
   unit-tested locally. The Databricks job (`energywise.jobs.ingest_medallion`) reuses it
   and uses Spark only to persist Delta tables in Unity Catalog. Rationale: the dataset
   is ~80k rows; distributing it buys nothing, while a single code path keeps local and
   cloud results identical. If larger sources are added (e.g. hourly CAISO), Silver can
   move to native PySpark without changing table contracts.
2. **Idempotency.** Bronze is append-only keyed by source file SHA-256; Silver/Gold are
   deterministic rebuilds; the job has `max_concurrent_runs: 1`.
3. **Geography keyed on FIPS from names.** The source `COUNTY_NUM` is defective; names are
   normalized and mapped to Census FIPS, cross-checked with the official boundary layer.
4. **Validation gates.** Error-severity checks (uniqueness, 58 counties, monthly
   continuity, positive totals, statewide plausibility) abort the build; warnings
   (negative sub-rows) are recorded in `data_quality_checks`.
5. **Training separated from serving.** The app will only read Gold tables and stored
   predictions; training runs as jobs.
6. **Simulated federation.** Regional clients in Flower simulation are partitions of one
   dataset on one machine. This demonstrates the algorithm and communication pattern,
   not physical data isolation, network latency or privacy guarantees.
