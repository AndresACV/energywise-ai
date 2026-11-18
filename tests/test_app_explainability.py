"""Offline rendering and navigation contract for forecast explanations."""

import sys
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lib import data  # noqa: E402


@pytest.fixture
def explanation(monkeypatch):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Explainability must not request remote data")

    monkeypatch.setattr(data, "run_query", forbidden)
    monkeypatch.setattr(data, "WorkspaceClient", forbidden)
    navigation = st.navigation
    registered = []

    def select_explanation(pages, **kwargs):
        registered.extend(page.title for page in pages)
        selected = [page for page in pages if page.title == "Understanding forecasts"]
        assert len(selected) == 1, "Explainability page must be registered exactly once"
        return navigation(selected, **kwargs)

    monkeypatch.setattr(st, "navigation", select_explanation)
    try:
        app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)
        assert not app.exception
        assert not calls
        yield app, registered
    finally:
        data.settings.cache_clear()


def test_explanation_is_a_standalone_navigation_page(explanation):
    app, registered = explanation
    assert "Overview" in registered and "Demand forecasting" in registered
    assert app.title[0].value == "Understanding forecasts"


@pytest.mark.parametrize(
    "expected",
    [
        ["monthly", "county", "GWh", "actual", "predicted", "1–12"],
        [
            "1, 2, 3, 6, 12, 13 and 24",
            "rolling",
            "year-over-year",
            "calendar",
            "same month last year",
            "MLP",
            "FedAvg",
            "not causal",
            "attribution",
        ],
        [
            "2020",
            "2021–2022",
            "2023–2024",
            "one-step",
            "recursive",
            "sMAPE",
            "WAPE",
            "MAE",
            "RMSE",
            "lower",
            "baseline",
        ],
        [
            "Historical replay",
            "simulation clock",
            "not live",
            "service-center",
            "inventory",
            "synthetic",
            "not dispatch",
        ],
    ],
)
def test_explanation_covers_scope_method_evaluation_and_value(explanation, expected):
    app, _ = explanation
    text = " ".join(element.value for element in [*app.markdown, *app.subheader]).lower()
    assert all(phrase.lower() in text for phrase in expected)
