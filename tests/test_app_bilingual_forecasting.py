"""Offline bilingual page rendering and chart presentation contracts."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from lib import charts, data, i18n  # noqa: E402


@pytest.mark.parametrize(
    ("path", "title"),
    [
        ("", "Demanda eléctrica de California"),
        ("page_forecasting", "Pronóstico de demanda"),
        ("page_federated", "Aprendizaje federado"),
    ],
)
def test_spanish_pages_missing_data(monkeypatch, path, title):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    monkeypatch.setattr(data, "try_table", lambda *a, **k: None)
    monkeypatch.setattr(data, "WorkspaceClient", lambda *a, **k: pytest.fail("No remote access"))
    navigation = st.navigation
    monkeypatch.setattr(
        st,
        "navigation",
        lambda pages, **kw: navigation([p for p in pages if p.url_path == path], **kw),
    )
    app = AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)
    app.sidebar.selectbox(key="app_locale").set_value("es").run()
    assert not app.exception
    assert app.title[0].value == title
    assert "aún no está disponible" in app.info[0].value
    st.cache_data.clear()
    data.settings.cache_clear()


def test_spanish_chart_labels_preserve_values(monkeypatch):
    monkeypatch.setattr(i18n.st, "session_state", {"app_locale": "es"})
    history = pd.DataFrame({"period_month": [pd.Timestamp("2024-01-01")], "value": [100]})
    forecast = history.assign(model="federated")
    fig = charts.history_forecast_lines(history, forecast)
    assert fig.data[0].name == "Histórico (CEC)"
    assert fig.data[1].name == "Predicción - Federado (FedAvg)"
    assert fig.layout.yaxis.title.text == "GWh / mes"
    assert list(fig.data[1].y) == [100]


@pytest.fixture
def offline_tables(monkeypatch):
    """Successful prepared-Gold flows; all data and geography stay in process."""
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    st.cache_data.clear()
    months = pd.date_range("2022-01-01", "2024-12-01", freq="MS")
    gold = pd.DataFrame(
        {
            "period_month": months,
            "county_fips": "06001",
            "county_name": "ALAMEDA",
            "year": months.year,
            "month": months.month,
            "total_gwh": 100.0,
            "residential_gwh": 40.0,
            "non_residential_gwh": 60.0,
        }
    )
    future = pd.date_range("2025-01-01", periods=12, freq="MS")
    forecasts = pd.DataFrame(
        [
            {
                "period_month": month,
                "county_fips": "06001",
                "county_name": "ALAMEDA",
                "horizon_months": horizon,
                "model": model,
                "predicted_gwh": 110.0,
            }
            for model in ("seasonal_naive", "local", "federated")
            for horizon, month in enumerate(future, 1)
        ]
    )
    backtest = forecasts.assign(
        period_month=lambda f: f.period_month - pd.DateOffset(years=1), actual_gwh=100.0
    )
    comparison = pd.DataFrame(
        [
            {
                "model": model,
                "region": "ALL",
                "smape_pct": 5.0,
                "mae_gwh": 2.0,
                "rmse_gwh": 3.0,
                "wape_pct": 4.0,
            }
            for model in ("seasonal_naive", "local", "federated")
        ]
    )
    tables = {
        "gold_county_monthly_consumption": gold,
        "ref_ca_county": pd.DataFrame(
            {"county_fips": ["06001"], "region": ["bay_area"], "region_label": ["Bay Area"]}
        ),
        "gold_county_forecasts": forecasts,
        "gold_live_forecasts": forecasts[forecasts.model == "federated"].assign(
            sim_clock=pd.Timestamp("2024-12-01")
        ),
        "gold_forecast_backtest": backtest,
        "gold_model_comparison": comparison,
        "gold_federated_rounds": pd.DataFrame(
            {
                "round": [1, 2],
                "train_loss": [0.2, 0.1],
                "val_loss": [0.3, 0.2],
                "is_best_round": [False, True],
                "num_clients": [5, 5],
                "model_bytes": [1024, 1024],
            }
        ),
        "gold_training_runs": pd.DataFrame(
            {
                "model": ["local", "federated"],
                "region": ["bay_area", "ALL"],
                "n_train_rows": [100, 100],
                "comm_bytes": [0, 10240],
                "duration_s": [1, 2],
            }
        ),
        "gold_h1_seed_robustness": comparison.assign(seed=42),
        "gold_h1_comparison": pd.DataFrame(
            {
                "model_a": ["federated"],
                "model_b": ["local"],
                "mean_diff": [-1.0],
                "ci95_low": [-2.0],
                "ci95_high": [0.1],
                "a_wins_counties": [1],
                "n_counties": [1],
            }
        ),
    }
    monkeypatch.setattr(data, "try_table", lambda name, **kw: tables[name].copy(deep=True))

    def forbidden(*args, **kwargs):
        pytest.fail("No remote access is authorized for fixture checks")

    monkeypatch.setattr(data, "WorkspaceClient", forbidden)
    monkeypatch.setattr(data, "run_query", forbidden)
    monkeypatch.setattr(
        data,
        "county_geojson",
        lambda: {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"CENSUS_GEOID": "06001"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-122, 37], [-121, 37], [-121, 38], [-122, 37]]],
                    },
                }
            ],
        },
    )
    yield tables
    st.cache_data.clear()
    data.settings.cache_clear()


def page_app(monkeypatch, path):
    navigation = st.navigation
    monkeypatch.setattr(
        st,
        "navigation",
        lambda pages, **kw: navigation([p for p in pages if p.url_path == path], **kw),
    )
    return AppTest.from_file(str(ROOT / "app/app.py")).run(timeout=30)


def test_overview_populated_spanish_and_stable_filters(monkeypatch, offline_tables):
    app = page_app(monkeypatch, "")
    assert not app.exception
    app.selectbox(key="overview_sector").set_value("residential_gwh").run()
    app.selectbox(key="overview_year").set_value(2023).run()
    app.multiselect(key="overview_regions").set_value(["bay_area"]).run()
    app.sidebar.selectbox(key="app_locale").set_value("es").run()
    assert not app.exception
    assert app.selectbox(key="overview_year").value == 2023
    assert app.selectbox(key="overview_sector").value == "residential_gwh"
    assert app.multiselect(key="overview_regions").value == ["bay_area"]
    assert app.selectbox(key="overview_sector").options == [
        "Total",
        "Residencial",
        "No residencial",
    ]
    assert "Condado" in app.dataframe[0].value.columns
    assert "ene 2022" in app.metric[2].value
    assert "datos reales previos" in app.metric[3].delta
    app.radio(key="overview_data_type").set_value("Historical replay forecast").run()
    assert not app.exception
    assert "reproducción histórica" in app.radio(key="overview_data_type").options[1]

    plots = [json.loads(element.proto.spec) for element in app.get("plotly_chart")]
    assert "Predicción de reproducción" in plots[0]["layout"]["title"]["text"]
    assert plots[1]["data"][0]["name"] == "Histórico (CEC)"
    app.sidebar.selectbox(key="app_locale").set_value("en").run()
    assert app.radio(key="overview_data_type").value == "Historical replay forecast"


def test_forecasting_populated_spanish_and_stable_filters(monkeypatch, offline_tables):
    app = page_app(monkeypatch, "page_forecasting")
    assert not app.exception
    app.selectbox(key="forecast_scope").set_value("Bay Area").run()
    app.multiselect(key="forecast_models").set_value(["local", "federated"]).run()
    app.slider(key="forecast_horizon").set_value(6).run()
    app.radio(key="forecast_metric").set_value("mae_gwh").run()
    app.sidebar.selectbox(key="app_locale").set_value("es").run()
    assert not app.exception
    assert app.selectbox(key="forecast_scope").value == "Bay Area"
    assert app.selectbox(key="forecast_scope").options[0] == "Toda California"
    assert app.slider(key="forecast_horizon").value == 6
    assert app.multiselect(key="forecast_models").value == ["local", "federated"]
    assert "Federado (FedAvg)" in app.multiselect(key="forecast_models").options
    assert app.radio(key="forecast_metric").value == "mae_gwh"

    plots = [json.loads(element.proto.spec) for element in app.get("plotly_chart")]
    assert plots[0]["layout"]["title"]["text"] == "Bay Area: historial y pronóstico a 6 meses"
    assert "Prueba retrospectiva" in plots[1]["layout"]["title"]["text"]
    assert "Federado (FedAvg)" in str(plots[2])
    assert "Todos los condados" in str(plots[2])
    app.sidebar.selectbox(key="app_locale").set_value("en").run()
    assert app.slider(key="forecast_horizon").value == 6
    assert app.multiselect(key="forecast_models").value == ["local", "federated"]


def test_federated_populated_spanish_tables_and_charts(monkeypatch, offline_tables):
    originals = {name: frame.copy(deep=True) for name, frame in offline_tables.items()}
    app = page_app(monkeypatch, "page_federated")
    app.sidebar.selectbox(key="app_locale").set_value("es").run()
    assert not app.exception
    assert app.title[0].value == "Aprendizaje federado"
    assert app.metric[0].label == "Clientes"
    assert "Modelo" in app.dataframe[0].value.columns
    assert "Federado (FedAvg)" in app.dataframe[0].value["Modelo"].tolist()
    assert ("sMAPE (%)", "Media") in app.dataframe[1].value.columns
    assert "Diferencia media" in app.dataframe[2].value.columns

    plots = [json.loads(element.proto.spec) for element in app.get("plotly_chart")]
    assert "Modelo global" in str(plots[0])
    assert plots[1]["layout"]["title"]["text"] == "Rondas de entrenamiento FedAvg"
    assert plots[1]["layout"]["xaxis"]["title"]["text"] == "Ronda de comunicación"
    for name, frame in originals.items():
        pd.testing.assert_frame_equal(frame, offline_tables[name])


def test_chart_hover_axes_and_table_copy_contract(monkeypatch):
    monkeypatch.setattr(i18n.st, "session_state", {"app_locale": "es"})
    comparison = pd.DataFrame({"model": ["federated"], "region": ["Bay Area"], "smape_pct": [5.0]})
    original = comparison.copy(deep=True)
    chart = charts.metric_bars(comparison, "region", "smape_pct", "model")
    assert chart.layout.yaxis.title.text == "sMAPE (%)"
    assert chart.layout.xaxis.title.text == "Región"
    assert chart.layout.legend.title.text == "Modelo"
    assert "Modelo=Federado (FedAvg)" in chart.data[0].hovertemplate
    assert "federated" not in chart.data[0].hovertemplate
    translated = charts.presentation_table(comparison)
    assert "Modelo" in translated.columns
    pd.testing.assert_frame_equal(comparison, original)
    i18n.st.session_state["app_locale"] = "en"
    pd.testing.assert_frame_equal(charts.presentation_table(comparison), original)
