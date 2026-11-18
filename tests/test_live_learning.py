"""Offline contracts for the serialized, audit-only live evaluation stage."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pandas as pd
import pytest
import yaml

from energywise.common.config import load_settings
from energywise.common.counties import COUNTY_FIPS
from energywise.jobs import live_learning as live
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


def invoke(snapshot, **kwargs):
    return live.run_live_evaluation(
        load_settings(),
        snapshot,
        source_sha256="a" * 64,
        update_id="update-1",
        ingestion_run_id="current-ingestion",
        version=dataset_version("a" * 64, snapshot.period_month.max(), len(snapshot)),
        **kwargs,
    )


@pytest.fixture
def ledger(monkeypatch):
    rows = []
    monkeypatch.setattr(live, "_load_ledger", lambda settings: pd.DataFrame(rows))
    monkeypatch.setattr(live, "_append_success", lambda settings, row: rows.append(row))
    return rows


@pytest.fixture
def audit(monkeypatch):
    state = SimpleNamespace(fail=False, configs=[])

    def evaluate(snapshot, plan, lineage):
        state.configs.append((snapshot, plan, lineage))
        if state.fail:
            raise RuntimeError("evaluation failed")
        return live.LiveAuditResult("audit-1", 1.0, 2.0, 3.0, 4.0, 58 * len(plan.test_months))

    state.evaluator = Mock(side_effect=evaluate)
    monkeypatch.setattr(live, "evaluate_and_log", state.evaluator)
    return state


def test_bootstrap_without_fit_then_duplicate_corrected_and_older_noop(ledger, audit):
    assert invoke(gold()) == "bootstrap"
    assert len(ledger) == 1
    assert not audit.configs
    assert ledger[0]["watermark"] == pd.Timestamp("2023-04-01")
    assert ledger[0]["mlflow_run_id"] == ""
    assert "candidate_mae_gwh" not in ledger[0]
    for snapshot in (gold(), gold().assign(total_gwh=999.0), gold(39)):
        assert invoke(snapshot) == "unchanged"
    assert len(ledger) == 1
    audit.evaluator.assert_not_called()


def test_forward_snapshot_acknowledges_only_completed_audit(ledger, audit):
    invoke(gold())
    snapshot = gold(42)
    assert invoke(snapshot) == "evaluated"
    passed_snapshot, plan, lineage = audit.configs[0]
    assert passed_snapshot is snapshot
    assert plan.split.val_end == "2023-04-01"
    assert lineage["source_sha256"] == "a" * 64
    assert lineage["ingestion_run_id"] == "current-ingestion"
    assert lineage["update_id"] == "update-1"
    assert len(lineage["gold_sha256"]) == 64
    assert ledger[-1]["mlflow_run_id"] == "audit-1"
    assert ledger[-1]["candidate_mae_gwh"] == 1.0
    assert ledger[-1]["reference_smape_pct"] == 4.0
    assert ledger[-1]["n_obs"] == 116
    assert ledger[-1]["watermark"] == pd.Timestamp("2023-06-01")
    assert invoke(gold(42)) == "unchanged"
    audit.evaluator.assert_called_once()


def test_failure_does_not_advance_and_retry_succeeds(ledger, audit):
    invoke(gold())
    audit.fail = True
    with pytest.raises(RuntimeError, match="evaluation failed"):
        invoke(gold(41))
    assert len(ledger) == 1
    audit.fail = False
    assert invoke(gold(41)) == "evaluated"
    assert len(ledger) == 2


def test_ledger_write_failure_keeps_watermark_retryable(ledger, audit, monkeypatch):
    invoke(gold())
    append = live._append_success
    monkeypatch.setattr(live, "_append_success", Mock(side_effect=RuntimeError("Delta failed")))
    with pytest.raises(RuntimeError, match="Delta failed"):
        invoke(gold(41))
    assert len(ledger) == 1
    monkeypatch.setattr(live, "_append_success", append)
    assert invoke(gold(41)) == "evaluated"
    assert len(audit.configs) == 2  # no exactly-once claim across partial audit/Delta failure


@pytest.mark.parametrize("snapshot", [gold(41).iloc[1:], gold(41).query("total_gwh != 125")])
def test_incomplete_rejected_without_fit_or_watermark(ledger, audit, snapshot):
    invoke(gold())
    assert invoke(snapshot) == "incomplete"
    assert len(ledger) == 1
    assert not audit.configs


def test_insufficient_history_does_not_consume_new_month(ledger, audit):
    invoke(gold(3))
    assert invoke(gold(4)) == "insufficient_history"
    assert len(ledger) == 1
    assert not audit.configs


def test_bundle_explicitly_enables_serialized_stage_with_ml_dependencies():
    job = yaml.safe_load(Path("resources/ingest_job.yml").read_text())["resources"]["jobs"][
        "energywise_ingest_medallion"
    ]
    assert job["max_concurrent_runs"] == 1
    assert job["schedule"]["pause_status"] == "UNPAUSED"
    assert len(job["tasks"]) == 1
    assert "--evaluate-live" in job["tasks"][0]["python_wheel_task"]["parameters"]
    dependencies = job["environments"][0]["spec"]["dependencies"]
    assert "torch==2.6.0+cpu" in dependencies
    assert "flwr==1.40.0" in dependencies
    assert "ray>=2.56.0,<2.57" in dependencies
    assert not any(item.startswith("flwr[simulation]") for item in dependencies)
    assert "mlflow>=3.0" in dependencies


@pytest.fixture
def ingestion(monkeypatch):
    from energywise.jobs import ingest_medallion as ingest

    snapshot = gold()
    checks = pd.DataFrame([{"passed": True, "severity": "error", "detail": "valid"}])
    events = []
    spark = MagicMock()
    spark.catalog.tableExists.return_value = False
    monkeypatch.setattr(ingest, "_spark", lambda: spark)
    source = SimpleNamespace(sha256="a" * 64, path=Path("unused"))
    for name in ("download", "load_geojson", "read_cec_workbook"):
        monkeypatch.setattr(ingest, name, Mock(return_value=source))
    monkeypatch.setattr(ingest, "to_bronze", Mock(return_value=pd.DataFrame()))
    monkeypatch.setattr(ingest, "_stage_to_volume", Mock())
    monkeypatch.setattr(ingest, "county_reference", Mock(return_value=pd.DataFrame()))
    monkeypatch.setattr(ingest, "validate_against_static_reference", Mock())
    monkeypatch.setattr(ingest, "_to_spark_safe", lambda frame: frame)
    monkeypatch.setattr(ingest, "results_frame", Mock(return_value=checks))
    monkeypatch.setattr(
        ingest,
        "build_medallion",
        Mock(
            return_value=SimpleNamespace(
                silver=pd.DataFrame(), gold_consumption=snapshot, checks=[]
            )
        ),
    )

    def register(*args, **kwargs):
        events.append(("register", kwargs))
        return "registered-update"

    monkeypatch.setattr(ingest, "register_update", register)

    def evaluate(settings, frame, **kwargs):
        assert events[0][0] == "register"
        assert frame is snapshot  # same invocation, not mutable table readback
        assert kwargs["ingestion_run_id"] == events[0][1]["run_id"]
        assert kwargs["update_id"] == "registered-update"
        assert kwargs["source_sha256"] == source.sha256
        assert kwargs["version"] == dataset_version(
            source.sha256, frame.period_month.max(), len(frame)
        )
        events.append(("evaluate", kwargs))

    evaluator = Mock(side_effect=evaluate)
    monkeypatch.setattr(live, "run_live_evaluation", evaluator)
    return SimpleNamespace(ingest=ingest, evaluator=evaluator, events=events)


def test_ingestion_explicit_stage_gets_same_snapshot_after_registration(ingestion):
    ingestion.ingest.run(load_settings(), evaluate_live=True)
    assert [event[0] for event in ingestion.events] == ["register", "evaluate"]


def test_ingestion_default_off_and_registration_failure_never_evaluates(ingestion, monkeypatch):
    ingestion.ingest.run(load_settings())
    ingestion.evaluator.assert_not_called()
    monkeypatch.setattr(
        ingestion.ingest, "register_update", Mock(side_effect=RuntimeError("registration failed"))
    )
    with pytest.raises(RuntimeError, match="registration failed"):
        ingestion.ingest.run(load_settings(), evaluate_live=True)
    ingestion.evaluator.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_cli_flag_reaches_ingestion(monkeypatch, enabled):
    from energywise.jobs import ingest_medallion as ingest

    runner = Mock()
    monkeypatch.setattr(ingest, "run", runner)
    monkeypatch.setattr(
        sys, "argv", ["energywise-ingest"] + (["--evaluate-live"] if enabled else [])
    )
    ingest.main()
    assert runner.call_args.kwargs["evaluate_live"] is enabled


def test_bad_lineage_rejected_before_fit_or_watermark(ledger, audit):
    with pytest.raises(ValueError, match="Dataset version"):
        live.run_live_evaluation(
            load_settings(),
            gold(),
            source_sha256="a" * 64,
            update_id="update",
            ingestion_run_id="run",
            version="wrong",
        )
    assert not ledger
    assert not audit.configs


def test_failed_bootstrap_persistence_can_retry_without_fit(ledger, audit, monkeypatch):
    append = live._append_success
    monkeypatch.setattr(live, "_append_success", Mock(side_effect=RuntimeError("Delta failed")))
    with pytest.raises(RuntimeError, match="Delta failed"):
        invoke(gold())
    assert not ledger
    monkeypatch.setattr(live, "_append_success", append)
    assert invoke(gold()) == "bootstrap"
    assert not audit.configs


def test_ledger_adapter_uses_separate_delta_table_and_append_only(monkeypatch):
    settings = load_settings()
    spark = MagicMock()
    spark.catalog.tableExists.return_value = False
    reader, writer = Mock(), Mock()
    monkeypatch.setattr(live, "spark", lambda: spark)
    monkeypatch.setattr(live, "read_table", reader)
    monkeypatch.setattr(live, "write_table", writer)
    assert live._load_ledger(settings).empty
    reader.assert_not_called()
    spark.catalog.tableExists.assert_called_once_with(settings.table("live_evaluation_successes"))
    spark.catalog.tableExists.return_value = True
    frame = pd.DataFrame({"watermark": [pd.Timestamp("2023-04-01")]})
    reader.return_value = frame
    assert live._load_ledger(settings) is frame
    reader.assert_called_once_with(settings, "live_evaluation_successes")
    live._append_success(settings, {"watermark": pd.Timestamp("2023-05-01")})
    assert writer.call_args.args[:2] == (settings, "live_evaluation_successes")
    assert writer.call_args.kwargs == {"mode": "append"}


def test_ingestion_validation_and_live_failures_propagate(ingestion, monkeypatch):
    ingestion.evaluator.side_effect = RuntimeError("live stage failed")
    with pytest.raises(RuntimeError, match="live stage failed"):
        ingestion.ingest.run(load_settings(), evaluate_live=True)
    ingestion.evaluator.reset_mock()
    monkeypatch.setattr(
        ingestion.ingest, "build_medallion", Mock(side_effect=ValueError("invalid Gold"))
    )
    with pytest.raises(ValueError, match="invalid Gold"):
        ingestion.ingest.run(load_settings(), evaluate_live=True)
    ingestion.evaluator.assert_not_called()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_invalid_summary_preserves_prior_and_can_retry(ledger, audit, bad):
    invoke(gold())
    audit.evaluator.side_effect = None
    audit.evaluator.return_value = live.LiveAuditResult("audit-1", bad, 2, 3, 4, 58)
    with pytest.raises(ValueError):
        invoke(gold(41))
    assert len(ledger) == 1
    assert ledger[0]["watermark"] == pd.Timestamp("2023-04-01")
    audit.evaluator.return_value = live.LiveAuditResult("audit-2", 1, 2, 3, 4, 58)
    assert invoke(gold(41)) == "evaluated"


def test_acknowledgement_append_reuses_delta_schema_merge(monkeypatch):
    from energywise.jobs import spark_io

    session = MagicMock()
    writer = session.createDataFrame.return_value.write.format.return_value.mode.return_value
    monkeypatch.setattr(spark_io, "spark", lambda: session)
    row = {"watermark": pd.Timestamp("2023-05-01"),
           **live.LiveAuditResult("audit-1", 1, 2, 3, 4, 58).ledger_fields(58)}
    live._append_success(load_settings(), row)
    writer.option.assert_called_once_with("mergeSchema", "true")
    session.sql.assert_not_called()
    actual = session.createDataFrame.call_args.args[0]
    assert all(pd.api.types.is_numeric_dtype(actual[name])
               for name in ["candidate_mae_gwh", "reference_mae_gwh", "n_obs"])
