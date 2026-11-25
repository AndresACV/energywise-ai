"""Locale shell contracts without data access."""

import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from lib import data  # noqa: E402


def test_translation_defaults_validates_and_formats(monkeypatch):
    from lib import i18n

    state = {}
    monkeypatch.setattr(i18n.st, "session_state", state)
    assert i18n.tr("Hello {name}", "Hola {name}", name="Ana") == "Hello Ana"
    state[i18n.LOCALE_KEY] = "es"
    assert i18n.tr("Hello {name}", "Hola {name}", name="Ana") == "Hola Ana"
    assert i18n.month_label(pd.Timestamp("2023-01-01")) == "ene 2023"
    state[i18n.LOCALE_KEY] = "invalid"
    assert i18n.locale() == "en"
    assert i18n.month_label(pd.Timestamp("2023-01-01")) == "Jan 2023"


@pytest.fixture
def shell(monkeypatch):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    calls, pages_seen = [], []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Locale shell and explainability must not read data")

    def no_table(*args, **kwargs):
        return None

    monkeypatch.setattr(data, "try_table", no_table)
    monkeypatch.setattr(data, "run_query", forbidden)
    monkeypatch.setattr(data, "WorkspaceClient", forbidden)
    navigation = st.navigation

    def select(pages, **kwargs):
        pages_seen.append([(page.title, page.url_path) for page in pages])
        return navigation(
            [page for page in pages if page.url_path == "page_explainability"], **kwargs
        )

    monkeypatch.setattr(st, "navigation", select)
    yield AppTest.from_file(str(ROOT / "app/app.py")), pages_seen, calls
    data.settings.cache_clear()


def test_switch_preserves_page_urls_and_session(shell):
    app, pages, calls = shell
    app.run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Understanding forecasts"
    app.sidebar.selectbox(key="app_locale").set_value("es").run()
    assert not app.exception
    assert app.title[0].value == "Cómo entender los pronósticos"
    text = " ".join(e.value for e in app.markdown)
    assert "no son explicaciones causales" in text
    assert "2021–2022" in text and "FedAvg" in text and "supuestos sintéticos" in text
    assert [path for _, path in pages[0]] == [path for _, path in pages[-1]]
    assert [path for _, path in pages[-1]] == [
        "",
        "page_explainability",
        "page_forecasting",
        "page_federated",
        "page_continuous",
        "page_service_centers",
        "page_logistics",
        "page_genie",
    ]
    assert all(a != b for (a, _), (b, _) in zip(pages[0], pages[-1], strict=True))
    app.run()
    assert app.sidebar.selectbox(key="app_locale").value == "es"
    app.sidebar.selectbox(key="app_locale").set_value("en").run()
    assert app.title[0].value == "Understanding forecasts"
    assert not calls


def test_selector_works_before_configuration_error(monkeypatch):
    monkeypatch.delenv("DATABRICKS_WAREHOUSE_ID", raising=False)
    data.settings.cache_clear()
    app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)
    app.sidebar.selectbox(key="app_locale").set_value("es").run()
    assert not app.exception
    assert app.error[0].value == (
        "EnergyWise no está configurado correctamente: DATABRICKS_WAREHOUSE_ID es obligatorio."
    )
    data.settings.cache_clear()
