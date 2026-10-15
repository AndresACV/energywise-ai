"""Run the H1 forecasting experiment locally on data/tables/gold_county_monthly_consumption.parquet.

    uv run --extra ml python scripts/run_local_experiment.py [--fl-rounds 40] [--fl-local-epochs 5]

Writes CSV/Parquet results to data/outputs/experiment/ (no MLflow, no Databricks).
Run scripts/run_local_pipeline.py first to create the Gold table.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd

from energywise.common.config import load_settings
from energywise.federated.simulation import FederatedConfig
from energywise.forecasting.experiment import ExperimentConfig, run_experiment, seed_robustness


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fl-rounds", type=int, default=40)
    p.add_argument("--fl-local-epochs", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="*", default=[], help="extra robustness seeds")
    a = p.parse_args()
    s = load_settings()
    gold = pd.read_parquet(s.local_tables_dir / "gold_county_monthly_consumption.parquet")
    base = ExperimentConfig()
    cfg = replace(base, federated=FederatedConfig(a.fl_rounds, a.fl_local_epochs, base.model))
    result = run_experiment(gold, cfg)

    out = s.outputs_dir / "experiment"
    out.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(out / "metrics.csv", index=False)
    result.h1.to_csv(out / "h1_comparison.csv", index=False)
    result.training.to_csv(out / "training.csv", index=False)
    result.fl_rounds.to_csv(out / "fl_rounds.csv", index=False)
    result.predictions.to_parquet(out / "predictions.parquet", index=False)
    result.forecasts.to_parquet(out / "forecasts.parquet", index=False)

    pd.set_option("display.width", 200)
    m = result.metrics
    print("\nTEST (2023-01..2024-12), all counties")
    print(m[(m.split == "test") & (m.region == "ALL")].round(3).to_string(index=False))
    print("\nTEST sMAPE by region")
    print(m[m.split == "test"].pivot(index="region", columns="model", values="smape_pct").round(3))
    print("\nH1 paired comparisons (per-county sMAPE, test)")
    print(result.h1.round(4).to_string(index=False))
    print("\nTraining")
    print(result.training.round(3).to_string(index=False))

    if a.seeds:
        sm, sh = seed_robustness(gold, cfg, tuple(a.seeds))
        sm.to_csv(out / "seed_metrics.csv", index=False)
        sh.to_csv(out / "seed_h1.csv", index=False)
        allm = sm[sm.region == "ALL"].groupby("model")[["smape_pct", "mae_gwh", "rmse_gwh"]]
        print("\nSeed robustness (test, all counties): mean / std over seeds", a.seeds)
        print(allm.agg(["mean", "std"]).round(3))
        pairs = sh.groupby(["model_a", "model_b"])["mean_diff"]
        print(pairs.agg(["mean", "std", "min", "max"]).round(4))


if __name__ == "__main__":
    main()
