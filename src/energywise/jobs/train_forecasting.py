"""Databricks job: run the H1 forecasting experiment and publish Gold result tables.

Reads `gold_county_monthly_consumption`, trains seasonal-naive / local / centralized /
federated (Flower FedAvg) forecasters, logs everything to MLflow, and writes:

* gold_forecast_backtest      - per county-month predictions vs actuals (train/val/test)
* gold_model_comparison       - MAE / RMSE / sMAPE / WAPE per model x split x region
* gold_h1_comparison          - paired per-county sMAPE comparisons with bootstrap CIs
* gold_federated_rounds       - per-round FedAvg train/val loss and bytes exchanged
* gold_training_runs          - duration, epochs/rounds, communication per model
* gold_county_forecasts       - 1..12 month-ahead forecasts beyond the last observation
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import pandas as pd

from energywise.common.config import Settings, load_settings
from energywise.common.logging import get_logger
from energywise.federated.simulation import FederatedConfig
from energywise.forecasting.experiment import (
    ExperimentConfig,
    ExperimentResult,
    run_experiment,
    seed_robustness,
)
from energywise.forecasting.features import FEATURE_COLUMNS, SplitConfig
from energywise.jobs.spark_io import read_table, write_table

log = get_logger(__name__)

COMMENTS = {
    "gold_forecast_backtest": "Backtest predictions vs actuals (GWh) per county-month for each "
    "model (seasonal_naive, local, centralized, federated) and split (train/val/test).",
    "gold_model_comparison": "Forecast accuracy (MAE/RMSE GWh, sMAPE/WAPE %) per model, split "
    "and region; region='ALL' pools all 58 counties. Test split = 2023-01..2024-12.",
    "gold_h1_comparison": "H1 test: per-county paired sMAPE differences (model_a - model_b) with "
    "95% bootstrap CI over counties; negative mean_diff means model_a is more accurate.",
    "gold_federated_rounds": "Flower FedAvg training rounds: aggregated client train/val loss "
    "and bytes exchanged (simulated federation, 5 regional clients).",
    "gold_training_runs": "Training cost per model: duration, epochs or rounds, bytes exchanged.",
    "gold_h1_seed_robustness": "Test metrics per model and region re-run with several random "
    "seeds; model differences smaller than the seed-to-seed spread are not meaningful.",
    "gold_county_forecasts": "Monthly electricity demand forecasts (GWh) for 1-12 months after "
    "the last observed month, per county and model. data_type='predicted'.",
}


def log_to_mlflow(result: ExperimentResult) -> str:  # pragma: no cover - needs MLflow server
    import mlflow

    from energywise.forecasting.tracking import configure_mlflow, log_frames, log_torch_model

    configure_mlflow()
    test_all = result.metrics[(result.metrics.split == "test") & (result.metrics.region == "ALL")]
    x_example = result.x_example
    with mlflow.start_run(run_name="h1_forecasting_experiment") as parent:
        mlflow.log_params(result.config.params())
        mlflow.set_tags({"milestone": "M3-M4", "data_source": "cec_elec_county_monthly",
                         "federation": "simulated (Flower simulation engine, Ray)"})  # fmt: skip
        for row in test_all.itertuples():
            for metric in ("mae_gwh", "rmse_gwh", "smape_pct", "wape_pct"):
                mlflow.log_metric(f"test_{metric}_{row.model}", float(getattr(row, metric)))
        for row in result.fl_rounds.itertuples():
            mlflow.log_metric("fl_val_loss", float(row.val_loss), step=int(row.round))
            mlflow.log_metric("fl_train_loss", float(row.train_loss), step=int(row.round))
        log_frames({"metrics": result.metrics, "h1_comparison": result.h1,
                    "training": result.training, "fl_rounds": result.fl_rounds})  # fmt: skip
        for name, model in result.models.items():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tag("model_family", name.split("_")[0])
                row = result.training[result.training.model == name.split("_")[0]]
                if not row.empty:
                    mlflow.log_metric("training_duration_s", float(row.duration_s.sum()))
                    mlflow.log_metric("comm_bytes", float(row.comm_bytes.sum()))
                log_torch_model(model, x_example)
        return parent.info.run_id


def publish(
    settings: Settings, result: ExperimentResult, mlflow_run_id: str
) -> None:  # pragma: no cover
    tables = {
        "gold_forecast_backtest": result.predictions,
        "gold_model_comparison": result.metrics,
        "gold_h1_comparison": result.h1,
        "gold_federated_rounds": result.fl_rounds,
        "gold_training_runs": result.training,
        "gold_county_forecasts": result.forecasts,
    }
    for name, df in tables.items():
        write_table(settings, name, df.assign(mlflow_run_id=mlflow_run_id), comment=COMMENTS[name])
        log.info("Wrote %d rows to %s", len(df), settings.table(name))


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="EnergyWise H1 forecasting experiment")
    p.add_argument("--catalog")
    p.add_argument("--schema")
    p.add_argument("--fl-rounds", type=int, default=40)
    p.add_argument("--fl-local-epochs", type=int, default=5)
    p.add_argument("--train-end", default="2020-12-01")
    p.add_argument("--val-end", default="2022-12-01")
    p.add_argument("--test-end", default="2024-12-01")
    p.add_argument("--robustness-seeds", default="7,123,2024,31337",
                   help="comma-separated extra seeds; empty to skip")  # fmt: skip
    a = p.parse_args()
    overrides = {k: v for k, v in {"catalog": a.catalog, "schema": a.schema}.items() if v}
    settings = load_settings(**overrides)

    gold = read_table(settings, "gold_county_monthly_consumption")
    gold["period_month"] = pd.to_datetime(gold["period_month"])
    base = ExperimentConfig()
    cfg = replace(
        base,
        split=SplitConfig(a.train_end, a.val_end, a.test_end),
        federated=FederatedConfig(a.fl_rounds, a.fl_local_epochs, base.model),
    )
    result = run_experiment(gold, cfg)
    test_all = result.metrics[(result.metrics.split == "test") & (result.metrics.region == "ALL")]
    log.info("Test metrics (all counties):\n%s", test_all.to_string(index=False))
    log.info("H1 comparisons:\n%s", result.h1.to_string(index=False))
    log.info("Features: %s", ", ".join(FEATURE_COLUMNS))
    run_id = log_to_mlflow(result)
    publish(settings, result, run_id)

    seeds = tuple(int(x) for x in a.robustness_seeds.split(",") if x.strip())
    if seeds:
        seed_metrics, seed_h1 = seed_robustness(gold, cfg, (cfg.model.seed, *seeds))
        write_table(settings, "gold_h1_seed_robustness", seed_metrics.assign(mlflow_run_id=run_id),
                    comment=COMMENTS["gold_h1_seed_robustness"])  # fmt: skip
        write_table(settings, "gold_h1_seed_comparisons", seed_h1.assign(mlflow_run_id=run_id),
                    comment="H1 paired comparisons repeated per random seed.")  # fmt: skip
        summary = seed_h1.groupby(["model_a", "model_b"])["mean_diff"].agg(["mean", "std"])
        log.info("Seed robustness of paired sMAPE differences:\n%s", summary.to_string())


if __name__ == "__main__":  # pragma: no cover
    main()
