"""Audit-only candidate evaluation and immutable artifact contract.

This evaluator does not schedule work, persist watermarks, register models or alter
serving. Callers authorize eligibility and acknowledge only successful completion.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from energywise.forecasting.live_policy import LiveEvaluationPlan
from energywise.forecasting.metrics import metric_row

POLICY_VERSION = "complete-58-rolling-one-step-v1"
TRANSFORM_VERSION = "cec-medallion-features-v1"


def gold_digest(gold: pd.DataFrame) -> str:
    columns = ["county_fips", "county_name", "period_month", "total_gwh"]
    canonical = gold[columns].sort_values(["county_fips", "period_month"])
    payload = canonical.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.17g")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_lineage(
    gold: pd.DataFrame,
    plan: LiveEvaluationPlan,
    *,
    source_sha256: str,
    update_id: str,
    ingestion_run_id: str,
    version: str,
) -> dict:
    """Describe the exact normalized snapshot and evaluation cutoffs for audit."""
    prior = plan.acknowledged_watermark
    return {
        "source_sha256": source_sha256,
        "update_id": update_id,
        "ingestion_run_id": ingestion_run_id,
        "dataset_version": version,
        "gold_sha256": gold_digest(gold),
        "policy_version": POLICY_VERSION,
        "transform_version": TRANSFORM_VERSION,
        "evaluation_mode": "rolling_one_step",
        "prior_watermark": "" if prior is None else prior.strftime("%Y-%m-%d"),
        "data_through": plan.next_watermark.strftime("%Y-%m-%d"),
        "train_end": "" if plan.split is None else plan.split.train_end,
        "val_end": "" if plan.split is None else plan.split.val_end,
        "test_end": "" if plan.split is None else plan.split.test_end,
        "snapshot_rows": len(gold),
    }


def _test_metrics(predictions: pd.DataFrame, gold: pd.DataFrame, plan: LiveEvaluationPlan):
    """Fail closed unless both models score every incoming county-month exactly once."""
    keys = ["county_fips", "period_month"]
    expected = gold[gold.period_month.isin(plan.test_months)].set_index(keys).total_gwh.sort_index()
    rows = []
    test = predictions[predictions.split == "test"]
    if set(test.model) != {"federated", "seasonal_naive"}:
        raise ValueError("Live evaluation requires federated and seasonal_naive only")
    for name in ("federated", "seasonal_naive"):
        part = test[test.model == name].set_index(keys).sort_index()
        if not part.index.is_unique or not part.index.equals(expected.index):
            raise ValueError("Candidate and reference must score the exact shared holdout")
        if not np.array_equal(part.actual_gwh.to_numpy(), expected.to_numpy()):
            raise ValueError("Evaluation actuals differ from the ingested snapshot")
        if not np.isfinite(part.predicted_gwh.to_numpy()).all():
            raise ValueError("Non-finite live predictions")
        rows.append(
            {"model": name, **metric_row(expected.to_numpy(), part.predicted_gwh.to_numpy())}
        )
    return pd.DataFrame(rows)


def evaluate_and_log(gold: pd.DataFrame, plan: LiveEvaluationPlan, lineage: dict) -> str:
    # Lazy imports preserve ingestion's default lightweight, non-ML execution path.
    import mlflow

    from energywise.federated.simulation import FederatedConfig
    from energywise.forecasting.experiment import ExperimentConfig, run_experiment
    from energywise.forecasting.features import FEATURE_COLUMNS
    from energywise.forecasting.tracking import configure_mlflow, log_frames, log_torch_model

    cfg = ExperimentConfig(
        split=plan.split,
        forecast_horizon=0,
        learned_models=("federated",),
        federated=FederatedConfig(num_rounds=40, local_epochs=5),
    )
    configure_mlflow()
    # Fit is inside the tracking context: failures are visible as failed runs and
    # propagate to the job, while the successful-watermark ledger stays untouched.
    with mlflow.start_run(run_name="live_candidate_evaluation") as run:
        mlflow.set_tags({"workflow": "live_audit_only", "promotion": "disabled"})
        mlflow.log_params(cfg.params())
        mlflow.log_dict(lineage, "lineage.json")
        result = run_experiment(gold, cfg)
        metrics = _test_metrics(result.predictions, gold, plan)
        for row in metrics.itertuples():
            for metric in ("mae_gwh", "rmse_gwh", "smape_pct", "wape_pct", "n_obs"):
                mlflow.log_metric(f"test_{metric}_{row.model}", float(getattr(row, metric)))
        mlflow.log_metric("test_months", len(plan.test_months))
        mlflow.log_metric("test_counties", gold.county_fips.nunique())
        log_frames(
            {
                "test_metrics": metrics,
                "predictions": result.predictions,
                "training": result.training,
                "fl_rounds": result.fl_rounds,
            }
        )
        mlflow.log_dict(
            {
                "county_levels": {str(k): float(v) for k, v in result.levels.items()},
                "feature_columns": list(FEATURE_COLUMNS),
                "train_end": cfg.split.train_end,
                "transform_version": TRANSFORM_VERSION,
            },
            "normalization.json",
        )
        # Artifact only; deliberately omit registered_model_name and all serving APIs.
        log_torch_model(result.models["federated"], result.x_example, name="candidate")
        run_id = str(run.info.run_id)
    return run_id
