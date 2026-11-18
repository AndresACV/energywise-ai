"""Audit-only live evaluation for the serialized ingestion workflow.

Only successful evaluations (or initial bootstrap) enter the separate Delta ledger.
No registry aliases, serving tables, replay approvals or forecast publication change.
The ledger is not a concurrency lock: callers must serialize this workflow.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from energywise.common.config import Settings
from energywise.common.logging import get_logger
from energywise.forecasting.live_policy import plan_live_evaluation
from energywise.jobs.data_governance import dataset_version
from energywise.jobs.live_audit import LiveAuditResult, build_lineage, evaluate_and_log
from energywise.jobs.spark_io import read_table, spark, write_table

log = get_logger(__name__)
LEDGER = "live_evaluation_successes"


def _load_ledger(settings: Settings) -> pd.DataFrame:  # pragma: no cover - Databricks
    if not spark().catalog.tableExists(settings.table(LEDGER)):
        return pd.DataFrame()
    return read_table(settings, LEDGER)


def _append_success(settings: Settings, row: dict) -> None:  # pragma: no cover - Databricks
    # No COMMENT operation after append: a later metadata failure must not make a
    # committed success look like an unconsumed retry to the caller.
    write_table(settings, LEDGER, pd.DataFrame([row]), mode="append")


def run_live_evaluation(
    settings: Settings,
    gold: pd.DataFrame,
    *,
    source_sha256: str,
    update_id: str,
    ingestion_run_id: str,
    version: str,
) -> str:
    """Consume the exact validated in-memory ingestion snapshot after registration.

    A corrected snapshot ending at the watermark is intentionally a no-op. Failed
    fits/artifacts/ledger writes propagate and remain retryable. An audit can finish
    before a ledger write fails; retry can create another MLflow run, not exactly-once.
    """
    ledger = _load_ledger(settings)
    prior = None if ledger.empty else pd.to_datetime(ledger.watermark).max()
    plan = plan_live_evaluation(gold, prior)
    if plan.status not in {"bootstrap", "eligible"}:
        log.info("Live evaluation skipped: %s (%s)", plan.status, plan.reason)
        return plan.status
    if not source_sha256 or not update_id or not ingestion_run_id:
        raise ValueError("Live evaluation requires complete ingestion lineage")
    if version != dataset_version(source_sha256, gold.period_month.max(), len(gold)):
        raise ValueError("Dataset version does not match the ingestion snapshot")
    lineage = build_lineage(
        gold,
        plan,
        source_sha256=source_sha256,
        update_id=update_id,
        ingestion_run_id=ingestion_run_id,
        version=version,
    )
    audit_fields = {"mlflow_run_id": ""}
    try:
        if plan.status == "eligible":
            summary = evaluate_and_log(gold, plan, lineage)
            if not isinstance(summary, LiveAuditResult):
                raise ValueError("Live evaluator must return a paired audit summary")
            audit_fields = summary.ledger_fields(
                len(gold[gold.period_month.isin(plan.test_months)])
            )
        _append_success(
            settings,
            {
                **lineage,
                "watermark": plan.next_watermark,
                "status": plan.status,
                **audit_fields,
                "completed_at_utc": pd.Timestamp(datetime.now(UTC)).tz_localize(None),
            },
        )
    except Exception:
        log.exception(
            "Live evaluation failed; watermark not acknowledged (update_id=%s)", update_id
        )
        raise
    return "evaluated" if plan.status == "eligible" else "bootstrap"
