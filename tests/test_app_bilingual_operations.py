"""Populated offline checks for bilingual operational pages."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from lib import data, genie, i18n  # noqa: E402


@pytest.fixture
def render(monkeypatch):
    monkeypatch.setenv("DATABRICKS_WAREHOUSE_ID", "0123456789abcdef")
    data.settings.cache_clear()
    st.cache_data.clear()
    monkeypatch.setattr(data, "WorkspaceClient", lambda *a, **k: pytest.fail("No remote access"))
    navigation = st.navigation

    def run(path, tables, language="es"):
        monkeypatch.setattr(data, "try_table", lambda name, **kw: tables.get(name))
        monkeypatch.setattr(data, "query", lambda sql: pd.DataFrame())
        monkeypatch.setattr(
            st,
            "navigation",
            lambda pages, **kw: navigation([p for p in pages if p.url_path == path], **kw),
        )
        app = AppTest.from_file(str(ROOT / "app/app.py"))
        app.session_state["app_locale"] = language
        return app.run(timeout=30)

    yield run
    st.cache_data.clear()
    data.settings.cache_clear()


@pytest.mark.parametrize(
    ("path", "title"),
    [
        ("page_continuous", "Aprendizaje continuo"),
        ("page_service_centers", "Planificación de centros de servicio"),
        ("page_logistics", "Materiales y logística"),
        ("page_genie", "Asistente Genie"),
    ],
)
def test_spanish_operational_titles(render, path, title):
    app = render(path, {})
    assert not app.exception
    assert app.title[0].value == title


def test_example_fallback_aliases(monkeypatch):
    monkeypatch.setattr(genie, "fq", lambda name: name)
    monkeypatch.setattr(i18n.st, "session_state", {"app_locale": "es"})
    monkeypatch.setattr(genie, "query", lambda sql: pd.DataFrame({"native_column": [1]}))
    for english, spanish in zip(genie.EXAMPLE_QUESTIONS, genie.EXAMPLE_QUESTIONS_ES, strict=True):
        assert genie.fallback(english).sql == genie.fallback(spanish).sql


@pytest.fixture
def populated(monkeypatch):
    """Native prepared rows cover successful presentation, never a warehouse."""
    monkeypatch.setattr(
        data, "county_geojson", lambda: {"type": "FeatureCollection", "features": []}
    )
    factors = [
        "forecast_demand",
        "demand_growth",
        "incident_frequency",
        "incident_severity",
        "coverage_gap",
        "capacity_pressure",
    ]
    rec = dict(
        rank=1,
        center_id="candidate-1",
        county_name="ALAMEDA",
        score=0.5,
        selected=True,
        nearest_existing_km=20.0,
        incidents_in_radius=5,
        forecast_growth_pct=2.0,
        explanation="Stored analytical explanation",
        forecast_source="gold_county_forecasts",
    )
    rec.update({f"contrib_{f}": 0.1 for f in factors})
    tables = {
        "gold_model_promotions": pd.DataFrame(
            [
                dict(
                    tick=1,
                    sim_clock=pd.Timestamp("2024-06-01"),
                    wall_clock_utc=pd.Timestamp("2026-01-01"),
                    new_months=3,
                    retrained=True,
                    candidate_version=2,
                    candidate_smape=3.0,
                    champion_smape=4.0,
                    seasonal_naive_smape=5.0,
                    promoted=True,
                    champion_version_after=2,
                    reason="improved",
                )
            ]
        ),
        "gold_live_forecasts": pd.DataFrame(
            [
                dict(
                    sim_clock=pd.Timestamp("2024-06-01"),
                    period_month=pd.Timestamp("2024-07-01"),
                    predicted_gwh=100.0,
                )
            ]
        ),
        "gold_county_monthly_consumption": pd.DataFrame(
            [dict(period_month=pd.Timestamp("2024-01-01"), total_gwh=90.0)]
        ),
        "gold_scenario_comparison": pd.DataFrame(
            [
                dict(metric=m, scenario=s, value=10.0)
                for m in [
                    "avg_response_min",
                    "pct_within_threshold",
                    "total_dispatch_distance_km",
                    "capacity_utilization_max",
                    "n_underserved_counties",
                ]
                for s in ["baseline_static", "sites_only", "forecast_informed"]
            ]
        ),
        "gold_county_coverage": pd.DataFrame(
            [
                dict(scenario=s, county_fips="06001", county_name="ALAMEDA", avg_response_min=10.0)
                for s in ["baseline_static", "sites_only", "forecast_informed"]
            ]
        ),
        "sim_service_centers": pd.DataFrame(
            [
                dict(
                    center_id="candidate-1",
                    county_name="ALAMEDA",
                    site_type="candidate",
                    selected=True,
                    lat=37.0,
                    lon=-122.0,
                )
            ]
        ),
        "gold_candidate_recommendations": pd.DataFrame([rec]),
        "gold_logistics_scenario_comparison": pd.DataFrame(
            [
                dict(metric=m, baseline=10.0, optimized=8.0, estimated_savings=2.0, unit="units")
                for m in [
                    "total_cost",
                    "shortage_units",
                    "overstock_units",
                    "on_time_material_coverage_pct",
                    "truckloads",
                ]
            ]
        ),
        "gold_inventory_recommendations": pd.DataFrame(
            [
                dict(
                    warehouse_id="wh-1",
                    material_id="mat-1",
                    material_name="Cable",
                    criticality="high",
                    forecast_horizon_units=10.0,
                    on_hand_units=5.0,
                    target_stock_units=10.0,
                    shortage_units=5.0,
                    overstock_units=0.0,
                    recommended_order_units=5.0,
                    estimated_inventory_savings=2.0,
                    status="SHORTAGE_RISK",
                )
            ]
        ),
        "gold_workforce_recommendations": pd.DataFrame(
            [
                dict(
                    county_name="ALAMEDA",
                    period_month=pd.Timestamp("2024-06-01"),
                    expected_jobs=10.0,
                    crew_hours=20.0,
                    recommended_crews_per_day=1.0,
                    recommended_trucks_per_day=1.0,
                )
            ]
        ),
        "gold_material_allocations": pd.DataFrame(
            [
                dict(
                    material_name="Cable",
                    forecast_units=10.0,
                    baseline_transport_cost=10.0,
                    optimized_transport_cost=8.0,
                )
            ]
        ),
        "sim_fleet": pd.DataFrame({"asset_type": ["truck", "driver"]}),
    }
    return tables


@pytest.mark.parametrize(
    ("path", "heading", "column"),
    [
        ("page_continuous", "Reproducción histórica", "Reloj de simulación"),
        ("page_service_centers", "Recomendaciones de sitios candidatos", "ID del centro"),
        ("page_logistics", "Recomendaciones de inventario", "Métrica"),
    ],
)
def test_populated_spanish_pages(render, populated, path, heading, column):
    originals = {key: frame.copy(deep=True) for key, frame in populated.items()}
    app = render(path, populated)
    assert not app.exception
    assert heading in [element.value for element in app.subheader]
    assert column in app.dataframe[0].value.columns
    if path == "page_continuous":
        figure = json.loads(app.get("plotly_chart")[0].proto.spec)
        assert figure["data"][0]["name"] == "Candidato"
        assert figure["layout"]["xaxis"]["tickformat"] == "%m/%Y"
        assert "jun 2024" in [metric.value for metric in app.metric]
    elif path == "page_service_centers":
        figure = json.loads(app.get("plotly_chart")[1].proto.spec)
        assert "Contribución" in figure["layout"]["xaxis"]["title"]["text"]
        assert app.radio(key="planning_scenario").value == "forecast_informed"
    elif path == "page_logistics":
        assert app.multiselect(key="inventory_status").value == ["SHORTAGE_RISK"]
        assert app.dataframe[1].value["Estado"].tolist() == ["Riesgo de faltantes"]
        assert app.dataframe[2].value["Mes"].tolist() == ["jun 2024"]
    for key, frame in originals.items():
        pd.testing.assert_frame_equal(populated[key], frame)
    app.sidebar.selectbox(key="app_locale").set_value("en").run()
    assert not app.exception
    assert column not in app.dataframe[0].value.columns


def test_genie_bilingual_fallback_and_history(render, monkeypatch):
    calls = []
    monkeypatch.setattr(genie, "space_id", lambda: None)
    monkeypatch.setattr(
        genie, "query", lambda sql: calls.append(sql) or pd.DataFrame({"native_column": [42]})
    )
    app = render("page_genie", {})
    app.button(key="genie_example_0").click().run()
    assert not app.exception
    assert len(calls) == 1
    assert any("consulta fija" in item.value for item in app.caption)
    assert list(app.dataframe[0].value.columns) == ["native_column"]
    query = app.code[0].value
    question = app.chat_message[0].markdown[0].value
    app.sidebar.selectbox(key="app_locale").set_value("en").run()
    assert not app.exception
    assert len(calls) == 1  # switching does not re-query stored history
    assert any("fixed, pre-written" in item.value for item in app.markdown)
    assert app.code[0].value == query
    assert app.chat_message[0].markdown[0].value == question
    app.button(key="genie_example_0").click().run()
    assert len(calls) == 2
    assert app.code[1].value == query


def test_genie_service_output_is_verbatim(render, monkeypatch):
    monkeypatch.setattr(genie, "space_id", lambda: "configured-space")
    reply = genie.GenieReply(
        text="Service text {untouched}",
        sql="SELECT native_column FROM curated_view",
        table=pd.DataFrame({"native_column": [1]}),
        conversation_id="conversation-1",
    )
    calls = []
    monkeypatch.setattr(
        genie, "ask", lambda question, conversation: calls.append((question, conversation)) or reply
    )
    app = render("page_genie", {})
    app.button(key="genie_example_0").click().run()
    assert not app.exception
    assert reply.text in [item.value for item in app.markdown]
    assert app.code[0].value == reply.sql
    assert list(app.dataframe[0].value.columns) == ["native_column"]
    app.button(key="genie_example_1").click().run()
    assert calls[1][1] == "conversation-1"
    app.button(key="genie_reset").click().run()
    assert not app.exception
    assert not app.chat_message
