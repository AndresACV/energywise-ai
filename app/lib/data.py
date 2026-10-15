"""Read-only data access for the app: Gold tables via a SQL warehouse, boundaries via UC volume.

In Databricks Apps the app's service principal credentials are injected automatically
(`Config()` picks them up). Locally, set DATABRICKS_CONFIG_PROFILE (default 'dev') and
DATABRICKS_WAREHOUSE_ID. The app never trains models; it only reads prepared tables.
"""

from __future__ import annotations

import json
import os
import re

import pandas as pd
import streamlit as st
from databricks import sql
from databricks.sdk import WorkspaceClient
from databricks.sdk.core import Config

CATALOG = os.environ.get("ENERGYWISE_CATALOG", "workspace")
SCHEMA = os.environ.get("ENERGYWISE_SCHEMA", "energywise_dev")
_IDENT = re.compile(r"^[A-Za-z0-9_]+$")


def _config() -> Config:
    if os.environ.get("DATABRICKS_CLIENT_ID"):  # running as a Databricks App
        return Config()
    return Config(profile=os.environ.get("DATABRICKS_CONFIG_PROFILE", "dev"))


def fq(table: str) -> str:
    if not _IDENT.match(table):
        raise ValueError(f"Invalid table name {table!r}")
    return f"{CATALOG}.{SCHEMA}.{table}"


@st.cache_resource(show_spinner=False)
def _connection():
    cfg = _config()
    warehouse = os.environ.get("DATABRICKS_WAREHOUSE_ID")
    if not warehouse:
        warehouse = next(iter(WorkspaceClient(config=cfg).warehouses.list())).id
    return sql.connect(
        server_hostname=cfg.host.replace("https://", ""),
        http_path=f"/sql/1.0/warehouses/{warehouse}",
        credentials_provider=lambda: cfg.authenticate,
    )


@st.cache_data(ttl=900, show_spinner="Loading data...")
def query(statement: str) -> pd.DataFrame:
    with _connection().cursor() as cur:
        cur.execute(statement)
        df = cur.fetchall_arrow().to_pandas()
    # Warehouse timestamps arrive tz-aware (UTC); all project data uses naive UTC months.
    for col in df.columns:
        if isinstance(df[col].dtype, pd.DatetimeTZDtype):
            df[col] = df[col].dt.tz_convert("UTC").dt.tz_localize(None)
    return df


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


@st.cache_data(ttl=86400, show_spinner=False)
def county_geojson() -> dict:
    path = f"/Volumes/{CATALOG}/{SCHEMA}/raw/ca_county_boundaries.geojson"
    resp = WorkspaceClient(config=_config()).files.download(path)
    return json.loads(resp.contents.read())
