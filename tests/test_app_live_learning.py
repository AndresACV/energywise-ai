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
    return {
        "watermark": "2023-06-01",
        "completed_at_utc": "2026-11-17 12:00:00",
        "status": "eligible",
        "prior_watermark": "2023-04-01",
        "test_end": "2023-06-01",
        "mlflow_run_id": "audit-1",
        "candidate_mae_gwh": 1.0,
        "reference_mae_gwh": 2.0,
        "candidate_smape_pct": 3.0,
        "reference_smape_pct": 4.0,
        "n_obs": 116,
        **overrides,
    }


@pytest.fixture
def render(monkeypatch):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    st.cache_data.clear()
    navigation = st.navigation
    monkeypatch.setattr(
        st,
        "navigation",
        lambda pages, **kw: navigation(
            [page for page in pages if page.url_path == "page_continuous"], **kw
        ),
    )

    def run(frame=None, error=None, replay=None, locale="en"):
        def query(statement):
            if "live_evaluation_successes" in statement:
                assert statement.endswith("ORDER BY completed_at_utc DESC LIMIT 1")
                assert "SELECT *" in statement
                if error:
                    raise RuntimeError(error)
                return pd.DataFrame() if frame is None else pd.DataFrame([frame])
            return None  # historical replay is deliberately absent

        monkeypatch.setattr(data, "query", query)

        def read_table(name, *args, **kwargs):
            assert name != "data_update_requests", "The app must not read an approval queue"
            return replay if name == "gold_model_promotions" else None

        monkeypatch.setattr(data, "try_table", read_table)
        app = AppTest.from_file(str(ROOT / "app/app.py"))
        app.session_state["app_locale"] = locale
        app.run(timeout=30)
        assert not app.exception
        return app

    yield run
    st.cache_data.clear()
    data.settings.cache_clear()


def words(app):
    return " ".join(
        str(e.value) for e in [*app.markdown, *app.caption, *app.info, *app.subheader, *app.warning]
    )


def test_paired_live_scores_render_before_missing_replay(render):
    app = render(acknowledgement())
    text = words(app)
    for phrase in [
        "New data",
        "Historical replay",
        "Jun 2023",
        "May 2023",
        "116",
        "same month last year",
        "Lower is better",
        "not promote",
        "audit-1",
    ]:
        assert phrase in text
    assert {m.value for m in app.metric} == {"1.00 GWh", "2.00 GWh", "3.00%", "4.00%"}


@pytest.mark.parametrize(
    "frame, expected",
    [
        (None, "No live acknowledgement"),
        (acknowledgement(status="bootstrap"), "Bootstrap"),
        ({"watermark": "2023-06-01", "status": "eligible"}, "predates stored metrics"),
        (acknowledgement(candidate_mae_gwh=float("nan")), "unavailable"),
    ],
)
def test_missing_bootstrap_legacy_and_invalid_never_synthesize_scores(render, frame, expected):
    app = render(frame)
    assert expected in words(app)
    assert not app.metric


@pytest.mark.parametrize(
    "error",
    [
        "TABLE_OR_VIEW_NOT_FOUND private_table",
        "INSUFFICIENT_PERMISSIONS secret_principal",
        "secret failure",
    ],
)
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
    assert statements == [
        f"SELECT * FROM {data.fq('live_evaluation_successes')} "
        "ORDER BY completed_at_utc DESC LIMIT 1"
    ]


def test_stored_replay_and_new_data_remain_read_only_with_stale_admin_env(render, monkeypatch):
    monkeypatch.setenv("ENERGYWISE_ADMIN_MODE", "true")
    monkeypatch.setenv("ENERGYWISE_ADMIN_ACTOR", "legacy-actor")
    monkeypatch.setenv("ENERGYWISE_CONTINUOUS_JOB_ID", "123")
    replay = pd.DataFrame(
        [
            {
                "tick": 1,
                "sim_clock": pd.Timestamp("2021-03-01"),
                "wall_clock_utc": pd.Timestamp("2026-11-17"),
                "new_months": 3,
                "retrained": True,
                "candidate_version": 2,
                "candidate_smape": 3.0,
                "champion_smape": 4.0,
                "seasonal_naive_smape": 5.0,
                "promoted": True,
                "champion_version_after": 2,
                "reason": "historical result",
                "data_update_id": "legacy-update",
            }
        ]
    )
    app = render(acknowledgement(), replay=replay)
    text = words(app)
    assert "New data" in text and "Historical replay" in text
    assert "paused" in text and "CLI approval safeguard" in text
    assert {m.value for m in app.metric} >= {"1.00 GWh", "2.00 GWh", "Mar 2021", "v2"}
    assert "legacy-update" in app.dataframe[0].value.data_update_id.tolist()
    assert not app.button and not app.text_area
    assert [widget.key for widget in app.selectbox] == ["app_locale"]
    for retired in ("Data update administration", "waiting for administrator", "Admin actions"):
        assert retired not in text


@pytest.mark.parametrize(
    "frame, error, expected",
    [
        (acknowledgement(), None, "Ventana de evaluación compartida"),
        (None, None, "Aún no se ha registrado"),
        (acknowledgement(status="bootstrap"), None, "Inicialización"),
        ({"watermark": "2023-06-01", "status": "eligible"}, None, "anterior al almacenamiento"),
        (acknowledgement(candidate_mae_gwh=float("nan")), None, "incompletas"),
        (None, "private failure", "Resultados en vivo no disponibles"),
    ],
)
def test_new_data_spanish_states(render, frame, error, expected):
    app = render(frame, error=error, locale="es")
    text = words(app)
    assert "Datos nuevos" in text and expected in text
    assert "private failure" not in text
    assert "New data" not in [e.value for e in app.subheader]
    assert "Last recorded acknowledgement" not in text
    if app.metric:
        assert "may 2023" in text and "jun 2023" in text
        assert "Última confirmación registrada: 2026-11-17 12:00:00 UTC" in text
        assert "audit-1" in text and "116" in text
        assert app.metric[0].label == "MAE del candidato"
        assert {m.value for m in app.metric} == {"1.00 GWh", "2.00 GWh", "3.00%", "4.00%"}
    else:
        assert not app.metric
