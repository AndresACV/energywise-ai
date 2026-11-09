"""Administrative data-update workflow for the continuous-learning page.

Actions are disabled unless explicitly enabled with ENERGYWISE_ADMIN_MODE=true.  The
Databricks App service principal must also have MODIFY on data_update_requests and CAN_RUN
on the continuous-learning job.  Workspace ACLs remain the real authorization boundary.
"""

from __future__ import annotations

import pandas as pd
from databricks.sdk import WorkspaceClient

from lib.data import _config, execute_statement, fq, try_table
from lib.settings import Settings

TABLE = "data_update_requests"


def update_history() -> pd.DataFrame | None:
    """Read the ingestion and approval history, newest first."""
    updates = try_table(TABLE)
    if updates is None or updates.empty:
        return updates
    if "detected_at_utc" in updates:
        updates = updates.sort_values("detected_at_utc", ascending=False)
    return updates


def _sql_text(value: str, limit: int = 1000) -> str:
    return value.strip()[:limit].replace("'", "''")


def decide_update(settings: Settings, update_id: str, decision: str, reason: str) -> None:
    """Approve or reject one pending update with an audit actor and reason."""
    if not settings.admin_mode:
        raise PermissionError("administrator actions are disabled")
    if decision not in {"APPROVED", "REJECTED"}:
        raise ValueError("decision must be APPROVED or REJECTED")
    execute_statement(
        f"""UPDATE {fq(TABLE)}
            SET status = '{decision}', approved_by = '{_sql_text(settings.admin_actor, 200)}',
                approved_at_utc = current_timestamp(),
                approval_reason = '{_sql_text(reason)}'
            WHERE update_id = '{_sql_text(update_id, 100)}'
              AND status = 'PENDING_REVIEW'"""
    )


def run_approved_analysis(settings: Settings, update_id: str):
    """Start one approval-gated continuous-learning run and return its run response."""
    if not settings.admin_mode:
        raise PermissionError("administrator actions are disabled")
    if not settings.continuous_job_id:
        raise ValueError("ENERGYWISE_CONTINUOUS_JOB_ID is not configured")
    client = WorkspaceClient(config=_config())
    return client.jobs.run_now(
        job_id=int(settings.continuous_job_id),
        job_parameters={
            "approval_id": update_id,
            "require_approval": "true",
            "ticks": "1",
            "reset": "false",
        },
    )
