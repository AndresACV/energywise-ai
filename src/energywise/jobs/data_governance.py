"""Dataset update tracking and approval gates for continuous learning.

Ingestion is automatic, but model analysis is approval-driven.  The tables created here
are the audit boundary between those two workflows.  They intentionally keep the source
snapshot, quality result and approval decision together so every model run can identify
which dataset it used.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import UTC, datetime

import pandas as pd

from energywise.common.config import Settings
from energywise.jobs.spark_io import read_table, write_table

DATA_UPDATES = "data_update_requests"
UPDATE_DTYPES: dict[str, str] = {
    "update_id": "object", "dataset_name": "object", "dataset_version": "object",
    "source_name": "object", "source_sha256": "object", "ingestion_run_id": "object",
    "data_through": "datetime64[ns]", "row_count": "int64", "quality_passed": "bool",
    "quality_error_count": "int64", "quality_warning_count": "int64",
    "detected_at_utc": "datetime64[ns]", "status": "object", "approved_by": "object",
    "approved_at_utc": "datetime64[ns]", "approval_reason": "object",
    "analysis_run_id": "object", "processed_at_utc": "datetime64[ns]",
    "failure_reason": "object",
}


def _now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(UTC)).tz_localize(None)


def dataset_version(source_sha256: str, data_through: pd.Timestamp, row_count: int) -> str:
    """Create a stable, non-secret identifier for an ingested dataset snapshot."""
    payload = f"{source_sha256}|{pd.Timestamp(data_through):%Y-%m-%d}|{int(row_count)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def update_record(
    *,
    source_sha256: str,
    run_id: str,
    data_through: pd.Timestamp,
    row_count: int,
    checks: pd.DataFrame,
    source_name: str = "cec_elec_county_monthly",
) -> dict[str, object]:
    """Build one auditable pending-review record from an ingestion result."""
    errors = checks[(~checks["passed"]) & (checks["severity"] == "error")]
    warnings = checks[(~checks["passed"]) & (checks["severity"] == "warning")]
    passed = errors.empty
    version = dataset_version(source_sha256, data_through, row_count)
    return {
        "update_id": f"upd_{uuid.uuid4().hex}",
        "dataset_name": "gold_county_monthly_consumption",
        "dataset_version": version,
        "source_name": source_name,
        "source_sha256": source_sha256,
        "ingestion_run_id": run_id,
        "data_through": pd.Timestamp(data_through),
        "row_count": int(row_count),
        "quality_passed": bool(passed),
        "quality_error_count": int(len(errors)),
        "quality_warning_count": int(len(warnings)),
        "detected_at_utc": _now(),
        "status": "PENDING_REVIEW" if passed else "BLOCKED_QUALITY",
        "approved_by": "",
        "approved_at_utc": pd.NaT,
        "approval_reason": "",
        "analysis_run_id": "",
        "processed_at_utc": pd.NaT,
        "failure_reason": "" if passed else "; ".join(errors["detail"].astype(str)),
    }


def update_frame(records: list[dict[str, object]]) -> pd.DataFrame:
    """Create a Spark-safe, explicitly typed update history frame."""
    frame = pd.DataFrame([{key: row.get(key) for key in UPDATE_DTYPES} for row in records])
    for column, dtype in UPDATE_DTYPES.items():
        if dtype.startswith("datetime"):
            frame[column] = pd.to_datetime(frame[column])
        elif dtype in {"int64", "bool"}:
            frame[column] = frame[column].astype(dtype)
        else:
            frame[column] = frame[column].astype(object)
    return frame


def register_update(
    settings: Settings,
    *,
    source_sha256: str,
    run_id: str,
    data_through: pd.Timestamp,
    row_count: int,
    checks: pd.DataFrame,
) -> str:
    """Append a new update request unless the same snapshot was already recorded."""
    version = dataset_version(source_sha256, data_through, row_count)
    if _table_exists(settings):
        existing = read_table(settings, DATA_UPDATES)
        match = existing[existing["dataset_version"] == version]
        if not match.empty:
            return str(match.iloc[-1]["update_id"])
    record = update_record(
        source_sha256=source_sha256,
        run_id=run_id,
        data_through=data_through,
        row_count=row_count,
        checks=checks,
    )
    write_table(
        settings,
        DATA_UPDATES,
        update_frame([record]),
        mode="append",
        comment=(
            "Dataset ingestion history and approval gate for EnergyWise continuous learning. "
            "One row per immutable source snapshot."
        ),
    )
    return str(record["update_id"])


def _table_exists(settings: Settings) -> bool:  # pragma: no cover - Databricks only
    from energywise.jobs.spark_io import spark

    return spark().catalog.tableExists(settings.table(DATA_UPDATES))


def approval_status(settings: Settings, update_id: str) -> str:  # pragma: no cover
    """Return the current status for a requested dataset update."""
    if not _table_exists(settings):
        return "MISSING"
    updates = read_table(settings, DATA_UPDATES)
    match = updates[updates["update_id"] == update_id]
    return "MISSING" if match.empty else str(match.iloc[-1]["status"])
