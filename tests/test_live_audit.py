"""Direct offline contracts for audit-only evaluation and artifacts."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from energywise.common.counties import COUNTY_FIPS
from energywise.forecasting.live_policy import plan_live_evaluation
from energywise.jobs import live_audit as audit_module
from energywise.jobs.data_governance import dataset_version


def gold(months=40):
    return pd.DataFrame(
        [
            (fips, name, month, float(100 + i))
            for name, fips in COUNTY_FIPS.items()
            for i, month in enumerate(pd.date_range("2020-01-01", periods=months, freq="MS"))
        ],
        columns=["county_fips", "county_name", "period_month", "total_gwh"],
    )


def invoke(snapshot):
    plan = plan_live_evaluation(snapshot, "2023-04-01")
    lineage = audit_module.build_lineage(
        snapshot,
        plan,
        source_sha256="a" * 64,
        update_id="update-1",
        ingestion_run_id="current-ingestion",
        version=dataset_version("a" * 64, snapshot.period_month.max(), len(snapshot)),
    )
    return audit_module.evaluate_and_log(snapshot, plan, lineage)


@pytest.fixture
def audit(monkeypatch):
    from energywise.forecasting import experiment, tracking

    state = SimpleNamespace(fail=None, closed=[], configs=[])
    mlflow = Mock()

    @contextmanager
    def start_run(**kwargs):
        try:
            yield SimpleNamespace(info=SimpleNamespace(run_id="audit-1"))
        except Exception:
            state.closed.append("FAILED")
            raise
        else:
            if state.fail == "close":
                raise RuntimeError("tracking close failed")
            state.closed.append("FINISHED")

    mlflow.start_run.side_effect = start_run
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setattr(tracking, "configure_mlflow", Mock())
    monkeypatch.setattr(tracking, "log_frames", Mock())
    monkeypatch.setattr(tracking, "log_torch_model", Mock())

    def experiment_result(snapshot, cfg):
        state.configs.append(cfg)
        if state.fail == "fit":
            raise RuntimeError("fit failed")
        test = snapshot[cfg.split.label(snapshot.period_month) == "test"]
        predictions = pd.concat(
            [
                test.assign(
                    model=name,
                    split="test",
                    region="ALL",
                    actual_gwh=test.total_gwh,
                    predicted_gwh=test.total_gwh + error,
                )
                for name, error in [("federated", 1), ("seasonal_naive", 2)]
            ],
            ignore_index=True,
        )
        if state.fail == "pairing":
            predictions = predictions.iloc[1:]
        return SimpleNamespace(
            predictions=predictions,
            models={"federated": object()},
            levels=pd.Series(100.0, index=list(COUNTY_FIPS.values())),
            x_example=np.ones((2, 3)),
            training=pd.DataFrame(),
            fl_rounds=pd.DataFrame(),
        )

    monkeypatch.setattr(experiment, "run_experiment", experiment_result)
    state.mlflow, state.tracking = mlflow, tracking
    return state


def test_forward_shared_holdout_logs_audit_model_normalization_and_lineage(audit):
    summary = invoke(gold(42))
    assert summary.mlflow_run_id == "audit-1"
    assert summary.n_obs == 116
    assert summary.candidate_mae_gwh == 1
    assert summary.reference_mae_gwh == 2
    cfg = audit.configs[0]
    assert cfg.learned_models == ("federated",)
    assert cfg.forecast_horizon == 0
    assert cfg.split.val_end == "2023-04-01"
    assert cfg.split.test_end == "2023-06-01"
    assert cfg.federated.num_rounds == 40
    assert cfg.federated.local_epochs == 5
    metrics = dict((c.args[0], c.args[1]) for c in audit.mlflow.log_metric.call_args_list)
    assert metrics["test_n_obs_federated"] == 116
    assert metrics["test_n_obs_seasonal_naive"] == 116
    assert metrics["test_mae_gwh_federated"] == 1
    assert summary.candidate_smape_pct == metrics["test_smape_pct_federated"]
    assert summary.reference_smape_pct == metrics["test_smape_pct_seasonal_naive"]
    artifacts = {c.args[1]: c.args[0] for c in audit.mlflow.log_dict.call_args_list}
    assert len(artifacts["normalization.json"]["county_levels"]) == 58
    lineage = artifacts["lineage.json"]
    assert lineage["source_sha256"] == "a" * 64
    assert lineage["ingestion_run_id"] == "current-ingestion"
    assert lineage["update_id"] == "update-1"
    assert len(lineage["gold_sha256"]) == 64
    assert lineage["evaluation_mode"] == "rolling_one_step"
    audit.tracking.log_torch_model.assert_called_once()
    assert "registered_model_name" not in audit.tracking.log_torch_model.call_args.kwargs
    audit.mlflow.register_model.assert_not_called()
    audit.mlflow.set_registered_model_alias.assert_not_called()
    assert audit.closed == ["FINISHED"]


@pytest.mark.parametrize("kind", ["fit", "log", "pairing"])
def test_failed_audit_is_visible_and_retry_succeeds(audit, kind):
    audit.fail = kind
    if kind == "log":
        audit.mlflow.log_dict.side_effect = RuntimeError("artifact failed")
    with pytest.raises((RuntimeError, ValueError)):
        invoke(gold(41))
    assert audit.closed == ["FAILED"]
    audit.fail = None
    audit.mlflow.log_dict.side_effect = None
    assert invoke(gold(41)).mlflow_run_id == "audit-1"
    assert audit.closed[-1] == "FINISHED"


def test_model_artifact_failure_does_not_acknowledge_and_retries(audit):
    audit.tracking.log_torch_model.side_effect = RuntimeError("model artifact failed")
    with pytest.raises(RuntimeError, match="model artifact failed"):
        invoke(gold(41))
    assert audit.closed == ["FAILED"]
    audit.tracking.log_torch_model.side_effect = None
    assert invoke(gold(41)).mlflow_run_id == "audit-1"


def test_digest_is_row_order_independent_and_content_sensitive():
    snapshot = gold()
    assert audit_module.gold_digest(snapshot) == audit_module.gold_digest(
        snapshot.sample(frac=1, random_state=5)
    )
    assert audit_module.gold_digest(snapshot) != audit_module.gold_digest(
        snapshot.assign(total_gwh=999.0)
    )


def test_tracking_close_failure_never_returns_a_success(audit):
    audit.fail = "close"
    with pytest.raises(RuntimeError, match="tracking close failed"):
        invoke(gold(41))
    assert not audit.closed


def test_nonfinite_derived_metrics_fail_before_logging(audit, monkeypatch):
    original = audit_module.metric_row

    def invalid(actual, predicted):
        return {**original(actual, predicted), "mae_gwh": float("nan")}

    monkeypatch.setattr(audit_module, "metric_row", invalid)
    with pytest.raises(ValueError, match="Non-finite live metrics"):
        invoke(gold(41))
    assert audit.closed == ["FAILED"]
    audit.mlflow.log_metric.assert_not_called()
