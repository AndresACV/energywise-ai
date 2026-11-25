"""Rendering, bilingual data-walkthrough, and fallback tests for Understanding forecasts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from lib import data, explainability  # noqa: E402


def _sample_tables() -> dict[str, pd.DataFrame]:
    months = pd.date_range("2020-01-01", "2024-12-01", freq="MS")
    hist_rows = []
    for fips, name, base in [
        ("06037", "LOS ANGELES", 5000.0),
        ("06003", "ALPINE", 2.0),
    ]:
        for m in months:
            seasonal = 1.0 + 0.15 * np.sin(2 * np.pi * (m.month - 5) / 12.0)
            hist_rows.append(
                {
                    "county_fips": fips,
                    "county_name": name,
                    "period_month": m,
                    "year": m.year,
                    "month": m.month,
                    "total_gwh": round(base * seasonal, 2),
                }
            )
    gold = pd.DataFrame(hist_rows)

    test_months = pd.date_range("2023-01-01", "2024-12-01", freq="MS")
    bt_rows = []
    for m in test_months:
        actual = float(
            gold[(gold["county_name"] == "LOS ANGELES") & (gold["period_month"] == m)][
                "total_gwh"
            ].iloc[0]
        )
        bt_rows.append(
            {
                "county_fips": "06037",
                "county_name": "LOS ANGELES",
                "period_month": m,
                "model": "seasonal_naive",
                "split": "test",
                "actual_gwh": actual,
                "predicted_gwh": actual * 0.98,
            }
        )
        bt_rows.append(
            {
                "county_fips": "06037",
                "county_name": "LOS ANGELES",
                "period_month": m,
                "model": "federated",
                "split": "test",
                "actual_gwh": actual,
                "predicted_gwh": actual * 1.01,
            }
        )
    bt = pd.DataFrame(bt_rows)

    fc_months = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
    fc = pd.DataFrame(
        [
            {
                "county_fips": "06037",
                "county_name": "LOS ANGELES",
                "period_month": m,
                "model": "federated",
                "horizon_months": i + 1,
                "predicted_gwh": 5100.0 + i * 10.0,
            }
            for i, m in enumerate(fc_months)
        ]
    )
    return {
        "gold_county_monthly_consumption": gold,
        "gold_forecast_backtest": bt,
        "gold_county_forecasts": fc,
    }


def _run_explainability_page(monkeypatch, tables: dict[str, pd.DataFrame] | None):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()

    def fake_try_table(name: str, where: str | None = None, columns: str = "*"):
        if tables is None:
            return None
        return tables.get(name)

    monkeypatch.setattr(data, "try_table", fake_try_table)
    navigation = st.navigation
    registered: list[str] = []

    def select_explanation(pages, **kwargs):
        registered.extend(page.title for page in pages)
        selected = [page for page in pages if page.url_path == "page_explainability"]
        assert len(selected) == 1, "Explainability page must be registered exactly once"
        return navigation(selected, **kwargs)

    monkeypatch.setattr(st, "navigation", select_explanation)
    try:
        st.cache_data.clear()
        app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)
        assert not app.exception
        return app, registered
    finally:
        st.cache_data.clear()
        data.settings.cache_clear()


def test_explanation_with_real_shaped_data_renders_walkthrough_and_switches_spanish(monkeypatch):
    app, registered = _run_explainability_page(monkeypatch, _sample_tables())
    assert "Overview" in registered and "Demand forecasting" in registered
    assert app.title[0].value == "Understanding forecasts"
    assert len(app.selectbox) == 4  # County, Model, Test month + sidebar Language / Idioma
    assert len(app.metric) == 8  # 4 walkthrough KPIs + 4 test accuracy metrics
    assert len(app.dataframe) == 1  # Exact inputs table

    app.sidebar.selectbox(key="app_locale").set_value("es").run()
    assert not app.exception
    assert app.title[0].value == "Cómo entender los pronósticos"
    assert len(app.metric) == 8


def test_explanation_gracefully_falls_back_when_tables_missing(monkeypatch):
    app, _ = _run_explainability_page(monkeypatch, None)
    assert app.title[0].value == "Understanding forecasts"
    assert len(app.info) >= 1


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
def test_explanation_covers_scope_method_evaluation_and_value(monkeypatch, expected):
    app, _ = _run_explainability_page(monkeypatch, _sample_tables())
    text = " ".join(element.value for element in [*app.markdown, *app.subheader]).lower()
    assert all(phrase.lower() in text for phrase in expected)


def test_walkthrough_helper_extracts_all_seven_lags_and_adjustment():
    tables = _sample_tables()
    la = tables["gold_county_monthly_consumption"]
    la = la[la["county_name"] == "LOS ANGELES"]
    wt = explainability.build_walkthrough(
        la,
        pd.Timestamp("2024-08-01"),
        predicted_gwh=5600.0,
        actual_gwh=5500.0,
    )
    assert list(wt.lag_points["lag"]) == [1, 2, 3, 6, 12, 13, 24]
    assert wt.baseline_gwh is not None
    assert wt.adjustment_gwh == pytest.approx(5600.0 - wt.baseline_gwh)
    assert len(wt.feature_table) == 7
