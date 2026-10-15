"""Run SQL statements on a Databricks SQL warehouse (development utility).

    uv run python scripts/dbsql.py "SELECT 1"
    uv run python scripts/dbsql.py -f sql/genie_views.sql

Uses DATABRICKS_CONFIG_PROFILE (default 'dev') and ENERGYWISE_WAREHOUSE_ID, or the first
available warehouse. Multiple statements in a file are split on ';' at line ends.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState


def warehouse_id(w: WorkspaceClient) -> str:
    if wid := os.environ.get("ENERGYWISE_WAREHOUSE_ID"):
        return wid
    return next(iter(w.warehouses.list())).id


def run(w: WorkspaceClient, wid: str, sql: str, max_rows: int = 50) -> None:
    resp = w.statement_execution.execute_statement(
        warehouse_id=wid, statement=sql, wait_timeout="50s"
    )
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(2)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state != StatementState.SUCCEEDED:
        err = resp.status.error.message if resp.status.error else resp.status.state
        print(f"FAILED: {err}\n  SQL: {sql[:200]}", file=sys.stderr)
        raise SystemExit(1)
    if resp.manifest and resp.manifest.schema and resp.manifest.schema.columns:
        print(" | ".join(c.name for c in resp.manifest.schema.columns))
        for row in (resp.result.data_array or [])[:max_rows] if resp.result else []:
            print(" | ".join("" if v is None else str(v) for v in row))
    else:
        print("OK")


def split_statements(text: str) -> list[str]:
    parts, buf = [], []
    for line in text.splitlines():
        if line.strip().startswith("--"):
            continue
        buf.append(line)
        if line.rstrip().endswith(";"):
            parts.append("\n".join(buf).strip().rstrip(";"))
            buf = []
    if "".join(buf).strip():
        parts.append("\n".join(buf).strip())
    return [p for p in parts if p]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("sql", nargs="?")
    p.add_argument("-f", "--file")
    p.add_argument("--max-rows", type=int, default=50)
    a = p.parse_args()
    w = WorkspaceClient(profile=os.environ.get("DATABRICKS_CONFIG_PROFILE", "dev"))
    wid = warehouse_id(w)
    if a.file:
        with open(a.file, encoding="utf-8") as fh:
            text = fh.read()
        catalog = os.environ.get("ENERGYWISE_CATALOG", "workspace")
        schema = os.environ.get("ENERGYWISE_SCHEMA", "energywise_dev")
        text = text.replace("${catalog}", catalog).replace("${schema}", schema)
        statements = split_statements(text)
    else:
        statements = [a.sql]
    for s in statements:
        run(w, wid, s, a.max_rows)


if __name__ == "__main__":
    main()
