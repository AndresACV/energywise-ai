"""Fail-closed, bounded app runtime regressions with fake SQL and Genie clients."""

import sys
import tomllib
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lib import data, genie, settings  # noqa: E402

WAREHOUSE = "0123456789abcdef"
SPACE = "01f1c83738801d06a6dd6892e0becfa2"
ENV = {"DATABRICKS_WAREHOUSE_ID": WAREHOUSE, "ENERGYWISE_GENIE_SPACE_ID": SPACE}


def load(**overrides):
    return settings.load({**ENV, **overrides})


def test_defaults_are_bounded_and_explicit():
    cfg = load()
    assert (cfg.catalog, cfg.schema, cfg.warehouse_id, cfg.genie_space_id) == (
        "workspace",
        "energywise_dev",
        WAREHOUSE,
        SPACE,
    )
    assert 0 < cfg.max_rows <= settings.LIMITS["ENERGYWISE_MAX_ROWS"][1]
    assert cfg.max_question_chars and cfg.max_history and cfg.genie_timeout_s


def test_missing_warehouse_never_falls_back_to_an_arbitrary_one():
    with pytest.raises(settings.ConfigError, match="DATABRICKS_WAREHOUSE_ID"):
        settings.load({})


@pytest.mark.parametrize(
    "overrides",
    [
        {"ENERGYWISE_CATALOG": "workspace; DROP TABLE x"},
        {"ENERGYWISE_SCHEMA": "energywise.dev"},
        {"DATABRICKS_WAREHOUSE_ID": "../warehouses/x"},
        {"ENERGYWISE_GENIE_SPACE_ID": "not-a-space"},
        {"ENERGYWISE_MAX_ROWS": "-5"},
        {"ENERGYWISE_MAX_ROWS": "ten"},
        {"ENERGYWISE_GENIE_TIMEOUT_S": "100000"},
    ],
)
def test_invalid_configuration_is_rejected_without_echoing_values(overrides):
    with pytest.raises(settings.ConfigError) as error:
        load(**overrides)
    assert all(value not in str(error.value) for value in overrides.values())


def test_genie_space_is_optional():
    assert load(ENERGYWISE_GENIE_SPACE_ID=" ").genie_space_id is None


def test_stale_admin_environment_cannot_enable_app_mutations():
    cfg = load(
        ENERGYWISE_ADMIN_MODE="true",
        ENERGYWISE_ADMIN_ACTOR=" ",
        ENERGYWISE_CONTINUOUS_JOB_ID="invalid-job-id",
    )
    assert not {"admin_mode", "admin_actor", "continuous_job_id"} & vars(cfg).keys()
    assert not hasattr(data, "execute_statement")
    assert not (ROOT / "app/lib/admin.py").exists()


def test_approval_controls_and_bundle_wiring_are_removed():
    app_source = (ROOT / "app/app.py").read_text(encoding="utf-8")
    for retired in (
        "Data update administration",
        "Approve dataset",
        "Reject dataset",
        "Run approved analysis",
        "admin.",
    ):
        assert retired not in app_source
    for path in ("databricks.yml", "resources/app.yml"):
        source = (ROOT / path).read_text(encoding="utf-8")
        for retired in (
            "admin_mode",
            "admin_actor",
            "continuous_job_id",
            "ENERGYWISE_ADMIN_",
            "ENERGYWISE_CONTINUOUS_JOB_ID",
        ):
            assert retired not in source


class FakeCursor:
    def __init__(self, rows, fail):
        self.rows, self.fail, self.closed, self.requested = rows, fail, False, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def execute(self, statement):
        if self.fail:
            raise RuntimeError("warehouse exploded")

    def fetchmany_arrow(self, size):
        self.requested = size
        return pa.table({"n": list(range(min(size, self.rows)))})


class FakeConnection:
    def __init__(self, rows=3, fail=False):
        self.cursor_obj, self.closed, self.kwargs = FakeCursor(rows, fail), False, None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def cursor(self):
        return self.cursor_obj


def run(connection, rows_limit=5):
    cfg = load(ENERGYWISE_MAX_ROWS=str(rows_limit))
    cred = SimpleNamespace(host="https://example.cloud.databricks.com", authenticate=None)
    return data.run_query("SELECT 1", cfg, cred, connect=connection)


def test_query_uses_configured_warehouse_timeout_and_closes_per_operation():
    connection = FakeConnection(rows=3)
    frame = run(connection)
    assert frame.n.tolist() == [0, 1, 2]
    assert connection.kwargs["http_path"] == f"/sql/1.0/warehouses/{WAREHOUSE}"
    assert connection.kwargs["server_hostname"] == "example.cloud.databricks.com"
    timeout = connection.kwargs["session_configuration"]["STATEMENT_TIMEOUT"]
    assert int(timeout) == load().query_timeout_s
    assert connection.closed and connection.cursor_obj.closed


def test_failed_query_still_closes_connection():
    connection = FakeConnection(fail=True)
    with pytest.raises(RuntimeError):
        run(connection)
    assert connection.closed and connection.cursor_obj.closed


def test_oversized_result_is_rejected_after_bounded_fetch():
    connection = FakeConnection(rows=50)
    with pytest.raises(data.ResultTooLarge):
        run(connection, rows_limit=5)
    assert connection.cursor_obj.requested == 6
    assert connection.closed


def test_timestamps_remain_naive_utc():
    stamp = pd.Timestamp("2024-01-01", tz="America/Los_Angeles")
    frame = data.normalize_timestamps(pd.DataFrame({"t": [stamp]}))
    assert frame.t.iloc[0] == pd.Timestamp("2024-01-01 08:00")


class FakeGenie:
    def __init__(self, message, rows=None):
        self.message, self.rows, self.calls = message, rows or [], []

    def start_conversation_and_wait(self, space, question, timeout):
        self.calls.append(("start", space, question, timeout))
        return self.message

    def create_message_and_wait(self, space, conversation, question, timeout):
        self.calls.append(("continue", space, question, timeout))
        return self.message

    def get_message_attachment_query_result(self, *_):
        schema = SimpleNamespace(columns=[SimpleNamespace(name="n")])
        result = SimpleNamespace(data_array=self.rows)
        return SimpleNamespace(
            statement_response=SimpleNamespace(
                result=result, manifest=SimpleNamespace(schema=schema)
            )
        )


def message(error=None, query=False):
    attachment = SimpleNamespace(
        attachment_id="a1",
        text=None,
        suggested_questions=None,
        query=SimpleNamespace(query="SELECT n", description=None) if query else None,
    )
    return SimpleNamespace(
        conversation_id="c1", message_id="m1", error=error, attachments=[attachment]
    )


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001])
def test_empty_or_oversized_questions_are_rejected(question):
    with pytest.raises(ValueError):
        genie.clean_question(question, load(ENERGYWISE_MAX_QUESTION_CHARS="2000"))


def test_genie_wait_is_bounded_and_question_trimmed():
    cfg = load(ENERGYWISE_GENIE_TIMEOUT_S="45")
    client = FakeGenie(message())
    genie.ask("  Which region?  ", None, cfg, client)
    genie.ask("Follow up", "c1", cfg, client)
    assert [c[0] for c in client.calls] == ["start", "continue"]
    assert client.calls[0][2] == "Which region?"
    assert all(c[3] == timedelta(seconds=45) for c in client.calls)


def test_genie_error_is_not_shown_raw():
    reply = genie.ask("q", None, load(), FakeGenie(message(error="secret internal trace")))
    assert "secret internal trace" not in genie.reply_text(reply)
    assert genie.reply_text(reply)


def test_genie_result_table_is_bounded():
    cfg = load(ENERGYWISE_MAX_ROWS="3")
    reply = genie.ask("q", None, cfg, FakeGenie(message(query=True), rows=[[i] for i in range(9)]))
    assert len(reply.table) == 3
    assert "first 3 rows" in genie.reply_text(reply)


def test_history_keeps_only_the_most_recent_turns():
    history = []
    for turn in range(7):
        history = genie.bounded_history(history, turn, limit=3)
    assert history == [4, 5, 6]


def test_unconfigured_app_stops_before_any_remote_call(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("DATABRICKS_WAREHOUSE_ID", raising=False)
    data.settings.cache_clear()
    calls = []
    monkeypatch.setattr(data, "run_query", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(data, "WorkspaceClient", lambda *a, **k: calls.append(a))
    app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)
    data.settings.cache_clear()
    assert [e.value for e in app.error] == [
        "EnergyWise is not configured correctly: DATABRICKS_WAREHOUSE_ID is required."
    ]
    assert not app.exception and not calls


def test_browser_never_receives_tracebacks():
    config = tomllib.loads((ROOT / "app/.streamlit/config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showErrorDetails"] == "none"


def test_genie_stored_notices_follow_current_locale(monkeypatch):
    from lib import i18n

    monkeypatch.setattr(i18n, "locale", lambda: "en")
    error = genie.ask("q", None, load(), FakeGenie(message(error="private")))
    limited = genie.ask(
        "q",
        None,
        load(ENERGYWISE_MAX_ROWS="3"),
        FakeGenie(message(query=True), rows=[[i] for i in range(9)]),
    )
    assert "could not answer" in genie.reply_text(error)
    assert "first 3 rows" in genie.reply_text(limited)
    monkeypatch.setattr(i18n, "locale", lambda: "es")
    assert "no pudo responder" in genie.reply_text(error)
    assert "primeras 3 filas" in genie.reply_text(limited)
    assert "private" not in genie.reply_text(error)
