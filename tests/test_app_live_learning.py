"""Offline live acknowledgement rendering, independent of replay availability."""

import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from lib import data  # noqa: E402


def acknowledgement(**overrides):
    return {"watermark": "2023-06-01", "completed_at_utc": "2026-11-17 12:00:00",
            "status": "eligible", "prior_watermark": "2023-04-01", "test_end": "2023-06-01",
            "mlflow_run_id": "audit-1", "candidate_mae_gwh": 1.0, "reference_mae_gwh": 2.0,
            "candidate_smape_pct": 3.0, "reference_smape_pct": 4.0, "n_obs": 116, **overrides}


@pytest.fixture
def render(monkeypatch):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    st.cache_data.clear()
    navigation = st.navigation
    monkeypatch.setattr(st, "navigation", lambda pages, **kw: navigation(
        [page for page in pages if page.title == "Continuous learning"], **kw))

    def run(frame=None, error=None):
        def query(statement):
            if "live_evaluation_successes" in statement:
                assert statement.endswith("ORDER BY completed_at_utc DESC LIMIT 1")
                assert "SELECT *" in statement
                if error:
                    raise RuntimeError(error)
                return pd.DataFrame() if frame is None else pd.DataFrame([frame])
            return None  # historical replay is deliberately absent
        monkeypatch.setattr(data, "query", query)
        monkeypatch.setattr(data, "try_table", lambda *a, **k: None)
        app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)
        assert not app.exception
        return app
    yield run
    st.cache_data.clear()
    data.settings.cache_clear()


def words(app):
    return " ".join(str(e.value) for e in [*app.markdown, *app.caption, *app.info,
                                          *app.subheader, *app.warning])


def test_paired_live_scores_render_before_missing_replay(render):
    app = render(acknowledgement())
    text = words(app)
    for phrase in ["New data", "Historical replay", "Jun 2023", "May 2023", "116",
                   "same month last year", "Lower is better", "not promote", "audit-1"]:
        assert phrase in text
    assert {m.value for m in app.metric} == {"1.00 GWh", "2.00 GWh", "3.00%", "4.00%"}


@pytest.mark.parametrize("frame, expected", [
    (None, "No live acknowledgement"),
    (acknowledgement(status="bootstrap"), "Bootstrap"),
    ({"watermark": "2023-06-01", "status": "eligible"}, "predates stored metrics"),
    (acknowledgement(candidate_mae_gwh=float("nan")), "unavailable"),
])
def test_missing_bootstrap_legacy_and_invalid_never_synthesize_scores(render, frame, expected):
    app = render(frame)
    assert expected in words(app)
    assert not app.metric


@pytest.mark.parametrize("error", ["TABLE_OR_VIEW_NOT_FOUND private_table",
                                  "INSUFFICIENT_PERMISSIONS secret_principal", "secret failure"])
def test_read_failure_is_scoped_and_sanitized(render, error):
    app = render(error=error)
    assert "unavailable" in words(app)
    assert error not in words(app)
    assert "gold_model_promotions" in words(app)
    assert not app.metric


def test_latest_read_uses_guarded_identifier_and_existing_bounded_query(monkeypatch):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    statements = []
    monkeypatch.setattr(data, "query", lambda statement: statements.append(statement))
    data.latest_live_acknowledgement()
    assert statements == [f"SELECT * FROM {data.fq('live_evaluation_successes')} "
                          "ORDER BY completed_at_utc DESC LIMIT 1"]
