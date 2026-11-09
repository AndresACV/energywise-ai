"""Validated, bounded runtime settings for the app.

Pure (no Streamlit or Databricks imports) so configuration fails closed before any
remote call. Limits are configurable safeguards, not promised service levels.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

_IDENT = re.compile(r"^[A-Za-z0-9_]{1,255}$")
_WAREHOUSE = re.compile(r"^[0-9a-f]{16}$")
_SPACE = re.compile(r"^[0-9a-f]{32}$")
_JOB_ID = re.compile(r"^[0-9]+$")

# variable: (default, maximum); every limit must be a positive integer.
LIMITS = {
    "ENERGYWISE_MAX_ROWS": (50_000, 500_000),
    "ENERGYWISE_QUERY_TIMEOUT_S": (120, 900),
    "ENERGYWISE_GENIE_TIMEOUT_S": (120, 600),
    "ENERGYWISE_MAX_QUESTION_CHARS": (500, 4_000),
    "ENERGYWISE_MAX_HISTORY": (20, 200),
}


class ConfigError(ValueError):
    """Invalid app configuration. Messages name the variable, never its value."""


@dataclass(frozen=True)
class Settings:
    catalog: str
    schema: str
    warehouse_id: str
    genie_space_id: str | None
    max_rows: int
    query_timeout_s: int
    genie_timeout_s: int
    max_question_chars: int
    max_history: int
    admin_mode: bool
    admin_actor: str
    continuous_job_id: str | None


def _match(env: Mapping[str, str], name: str, pattern: re.Pattern, default: str = "") -> str:
    value = env.get(name, default).strip()
    if not value:
        raise ConfigError(f"{name} is required")
    if not pattern.fullmatch(value):
        raise ConfigError(f"{name} has an invalid format")
    return value


def _limit(env: Mapping[str, str], name: str) -> int:
    default, maximum = LIMITS[name]
    raw = env.get(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or not 0 < int(raw) <= maximum:
        raise ConfigError(f"{name} must be an integer between 1 and {maximum}")
    return int(raw)


def load(env: Mapping[str, str]) -> Settings:
    space = env.get("ENERGYWISE_GENIE_SPACE_ID", "").strip()
    if space and not _SPACE.fullmatch(space):
        raise ConfigError("ENERGYWISE_GENIE_SPACE_ID has an invalid format")
    admin_mode = env.get("ENERGYWISE_ADMIN_MODE", "false").strip().lower() in (
        "1", "true", "yes"
    )
    actor = env.get("ENERGYWISE_ADMIN_ACTOR", "configured-admin").strip()
    if admin_mode and not actor:
        raise ConfigError("ENERGYWISE_ADMIN_ACTOR is required when ENERGYWISE_ADMIN_MODE is true")
    job_id = env.get("ENERGYWISE_CONTINUOUS_JOB_ID", "").strip()
    if job_id and not _JOB_ID.fullmatch(job_id):
        raise ConfigError("ENERGYWISE_CONTINUOUS_JOB_ID has an invalid format")
    return Settings(
        catalog=_match(env, "ENERGYWISE_CATALOG", _IDENT, "workspace"),
        schema=_match(env, "ENERGYWISE_SCHEMA", _IDENT, "energywise_dev"),
        warehouse_id=_match(env, "DATABRICKS_WAREHOUSE_ID", _WAREHOUSE),
        genie_space_id=space or None,
        max_rows=_limit(env, "ENERGYWISE_MAX_ROWS"),
        query_timeout_s=_limit(env, "ENERGYWISE_QUERY_TIMEOUT_S"),
        genie_timeout_s=_limit(env, "ENERGYWISE_GENIE_TIMEOUT_S"),
        max_question_chars=_limit(env, "ENERGYWISE_MAX_QUESTION_CHARS"),
        max_history=_limit(env, "ENERGYWISE_MAX_HISTORY"),
        admin_mode=admin_mode,
        admin_actor=actor,
        continuous_job_id=job_id or None,
    )
