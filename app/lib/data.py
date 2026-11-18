"""Read-only data access for the app: Gold tables via a SQL warehouse, boundaries via UC volume.

In Databricks Apps the app's service principal credentials are injected automatically
(`Config()` picks them up). Locally, set DATABRICKS_CONFIG_PROFILE (default 'dev') and
DATABRICKS_WAREHOUSE_ID. The app never trains models; it only reads prepared tables.
Each query opens and closes its own connection, with a server-side statement timeout
and a row ceiling; there is no fallback to an arbitrary warehouse.
"""

from __future__ import annotations

import json
import os
import re
from functools import cache

import pandas as pd
import streamlit as st
from databricks import sql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config

from lib.settings import Settings, load

_IDENT = re.compile(r"^[A-Za-z0-9_]+$")


class ResultTooLarge(RuntimeError):
    """A query returned more rows than the configured ceiling."""


@cache
def settings() -> Settings:
    return load(os.environ)


def _config() -> Config:
    if os.environ.get("DATABRICKS_CLIENT_ID"):  # running as a Databricks App
        return Config()
    return Config(profile=os.environ.get("DATABRICKS_CONFIG_PROFILE", "dev"))


def fq(table: str) -> str:
    if not _IDENT.match(table):
        raise ValueError(f"Invalid table name {table!r}")
    cfg = settings()
    return f"{cfg.catalog}.{cfg.schema}.{table}"


def normalize_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    # Warehouse timestamps arrive tz-aware (UTC); all project data uses naive UTC months.
    for col in df.columns:
        if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = df[col].dt.tz_convert("UTC").dt.tz_localize(None)
    return df


def run_query(statement: str, cfg: Settings, cred: Config, connect=sql.connect) -> pd.DataFrame:
    with (
        connect(
            server_hostname=cred.host.replace("https://", ""),
            http_path=f"/sql/1.0/warehouses/{cfg.warehouse_id}",
            credentials_provider=lambda: cred.authenticate,
            session_configuration={"STATEMENT_TIMEOUT": str(cfg.query_timeout_s)},
        ) as connection,
        connection.cursor() as cur,
    ):
        cur.execute(statement)
        result = cur.fetchmany_arrow(cfg.max_rows + 1)
    if result.num_rows > cfg.max_rows:
        raise ResultTooLarge(f"Query returned more than {cfg.max_rows} rows")
    return normalize_timestamps(result.to_pandas())


def execute_statement(statement: str) -> None:
    """Execute a bounded admin mutation using the configured SQL warehouse."""
    cfg, cred = settings(), _config()
    with (
        sql.connect(
            server_hostname=cred.host.replace("https://", ""),
            http_path=f"/sql/1.0/warehouses/{cfg.warehouse_id}",
            credentials_provider=lambda: cred.authenticate,
            session_configuration={"STATEMENT_TIMEOUT": str(cfg.query_timeout_s)},
        ) as connection,
        connection.cursor() as cur,
    ):
        cur.execute(statement)


@st.cache_data(ttl=900, max_entries=128, show_spinner="Loading data...")
def query(statement: str) -> pd.DataFrame:
    return run_query(statement, settings(), _config())


def table(name: str, where: str | None = None, columns: str = "*") -> pd.DataFrame:
    stmt = f"SELECT {columns} FROM {fq(name)}" + (f" WHERE {where}" if where else "")
    return query(stmt)


def try_table(name: str, where: str | None = None, columns: str = "*") -> pd.DataFrame | None:
    """Like `table`, but returns None if the table does not exist yet (pipeline not run)."""
    try:
        return table(name, where, columns)
    except Exception as exc:  # noqa: BLE001 - surface as an empty state in the UI
        if "TABLE_OR_VIEW_NOT_FOUND" in str(exc) or "cannot be found" in str(exc):
            return None
        raise


@st.cache_data(ttl=86400, max_entries=1, show_spinner=False)
def county_geojson() -> dict:
    cfg = settings()
    path = f"/Volumes/{cfg.catalog}/{cfg.schema}/raw/ca_county_boundaries.geojson"
    resp = WorkspaceClient(config=_config()).files.download(path)
    return json.loads(resp.contents.read())


def latest_live_acknowledgement() -> pd.DataFrame:
    """Bounded legacy-compatible read; never reference newly added metric columns."""
    return query(
        f"SELECT * FROM {fq('live_evaluation_successes')} "
        "ORDER BY completed_at_utc DESC LIMIT 1"
    )
