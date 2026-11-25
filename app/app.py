"""EnergyWise AI - Databricks App (Streamlit + Plotly).

Reads prepared Gold tables only; all training runs as Databricks jobs.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from lib import charts, explainability, genie, live_learning, overview
from lib.data import county_geojson, settings, try_table
from lib.i18n import config_error, month_label, render_selector, sector_label, tr
from lib.settings import ConfigError

st.set_page_config(page_title="EnergyWise AI", page_icon="⚡", layout="wide")

render_selector()

try:
    settings()
except ConfigError as exc:  # fail closed before any warehouse or Genie call
    st.error(config_error(str(exc)))
    st.stop()

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1300px;}
      div[data-testid="stHorizontalBlock"] {align-items: stretch;}
      div[data-testid="stMetric"] {
        background: #F5F7FB;
        border: 1px solid #E8EDF5;
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
      }
      div[data-testid="stMetricLabel"] p {
        color: #64748B;
        font-size: 0.82rem;
        line-height: 1.3;
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
      }
      div[data-testid="stMetricValue"],
      div[data-testid="stMetricValue"] > div {
        font-size: clamp(1.2rem, 1.75vw, 1.75rem);
        line-height: 1.25;
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
        overflow-wrap: anywhere;
      }
      div[data-testid="stMetricDelta"],
      div[data-testid="stMetricDelta"] > div {
        font-size: 0.78rem;
        line-height: 1.3;
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
        height: auto;
      }
      .ew-note {background: #F3F0FB; border-left: 4px solid #B39DDB; padding: 10px 14px;
           border-radius: 8px; color: #475569; font-size: 0.9rem; margin: 6px 0 14px;}
      .ew-synthetic {background: #FFF7ED; border-left: 4px solid #F4B183; padding: 10px 14px;
           border-radius: 8px; color: #7C4A1E; font-size: 0.9rem; margin: 6px 0 14px;}
      h1, h2, h3 {color: #1E293B; font-weight: 600;}
    </style>
    """,
    unsafe_allow_html=True,
)

REGION_LABELS = {
    "bay_area": "Bay Area",
    "southern": "Southern California",
    "central_coast": "Central Coast",
    "central_valley": "Central Valley",
    "north_sierra": "North State & Sierra",
}


def note(text: str, kind: str = "note") -> None:
    st.markdown(f'<div class="ew-{kind}">{text}</div>', unsafe_allow_html=True)


def missing(table: str, job: str) -> None:
    st.info(
        tr(
            "`{table}` is not available yet. Run the `{job}` job to populate it.",
            "`{table}` aún no está disponible. Ejecute el trabajo `{job}` para completarla.",
            table=table,
            job=job,
        )
    )


@st.cache_data(ttl=900, show_spinner=False)
def consumption() -> pd.DataFrame:
    df = try_table("gold_county_monthly_consumption")
    ref = try_table("ref_ca_county", columns="county_fips, region, region_label")
    if df is None:
        return pd.DataFrame()
    df["period_month"] = pd.to_datetime(df["period_month"])
    return df.merge(ref, on="county_fips", how="left") if ref is not None else df


def live_forecasts() -> pd.DataFrame | None:
    df = try_table("gold_live_forecasts")
    if df is None or df.empty:
        return None
    df["period_month"] = pd.to_datetime(df["period_month"])
    df["sim_clock"] = pd.to_datetime(df["sim_clock"])
    return df


# --------------------------------------------------------------------------------------
def page_overview() -> None:
    st.title(tr("California electricity demand", "Demanda eléctrica de California"))
    st.caption(
        tr(
            "Monthly consumption by county from the California Energy Commission (real data) and "
            "federated-model forecasts (predicted).",
            "Consumo mensual por condado de la California Energy Commission (datos reales) y "
            "pronósticos del modelo federado (predicciones).",
        )
    )
    gold = consumption()
    if gold.empty:
        missing("gold_county_monthly_consumption", "energywise-ingest-medallion")
        return
    live = live_forecasts()
    latest_fc = None
    if live is not None:
        latest_fc = live[live.sim_clock == live.sim_clock.max()]

    years = sorted(gold.year.unique())
    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1.4])
    data_type = c1.radio(
        tr("Data type", "Tipo de datos"),
        ["Historical", "Historical replay forecast"],
        horizontal=False,
        key="overview_data_type",
        format_func={
            "Historical": tr("Historical", "Histórico"),
            "Historical replay forecast": tr(
                "Historical replay forecast", "Pronóstico de reproducción histórica"
            ),
        }.get,
        disabled=latest_fc is None,
    )
    sector = c2.selectbox(
        tr("Sector", "Sector"),
        ["total_gwh", "residential_gwh", "non_residential_gwh"],
        format_func={
            value: sector_label(value)
            for value in ("total_gwh", "residential_gwh", "non_residential_gwh")
        }.get,
        key="overview_sector",
        disabled=data_type != "Historical",
    )
    year = c3.selectbox(
        tr("Year", "Año"), years[::-1], key="overview_year", disabled=data_type != "Historical"
    )
    regions = c4.multiselect(
        tr("Regions", "Regiones"),
        list(REGION_LABELS),
        key="overview_regions",
        format_func=REGION_LABELS.get,
    )

    scope = gold if not regions else gold[gold.region.isin(regions)]
    if latest_fc is not None:
        latest_fc = latest_fc[latest_fc.county_fips.isin(scope.county_fips)]
        if latest_fc.empty:
            latest_fc = None
        elif not overview.complete_forecast(scope, latest_fc):
            st.warning(
                tr(
                    "Replay forecast unavailable: the selected counties require a complete "
                    "12-month horizon with unique, finite predictions. No partial totals or "
                    "prediction charts are shown.",
                    "Pronóstico de reproducción no disponible: los condados seleccionados "
                    "requieren un horizonte completo de 12 meses con predicciones únicas y "
                    "finitas. No se muestran totales parciales ni gráficos de predicción.",
                )
            )
            latest_fc = None
        else:
            origin = latest_fc.sim_clock.max()
            horizon = overview.period_label(
                latest_fc.period_month.min(), latest_fc.period_month.max()
            )
            st.caption(
                tr(
                    "Historical replay forecast issued at simulation clock {origin}; predicted "
                    "horizon: {horizon}. These are model outputs, not measurements or a forecast "
                    "from today's date. Forecast totals follow the Regions filter.",
                    "Pronóstico de reproducción histórica emitido en el reloj de simulación "
                    "{origin}; horizonte previsto: {horizon}. Son resultados del modelo, no "
                    "mediciones ni un pronóstico desde la fecha actual. Los totales siguen el "
                    "filtro de Regiones.",
                    origin=month_label(origin),
                    horizon=horizon,
                )
            )
    if data_type != "Historical" and latest_fc is None:
        st.info(
            tr(
                "No replay forecasts are available for the selected regions.",
                "No hay pronósticos de reproducción disponibles para las regiones seleccionadas.",
            )
        )
        return

    if data_type == "Historical":
        sel = gold[gold.year == year]
        if regions:
            sel = sel[sel.region.isin(regions)]
        values = sel.groupby(["county_fips", "county_name"], as_index=False)[sector].sum()
        values = values.rename(columns={sector: "value"})
        label, title = (
            tr("GWh / year", "GWh / año"),
            tr(
                "Historical consumption {year} ({sector})",
                "Consumo histórico {year} ({sector})",
                year=year,
                sector=tr(sector[:-4].replace("_", "-"), sector_label(sector)),
            ),
        )
    else:
        sel = latest_fc
        values = sel.groupby(["county_fips", "county_name"], as_index=False)["predicted_gwh"].sum()
        values = values.rename(columns={"predicted_gwh": "value"})
        start, end = sel.period_month.min(), sel.period_month.max()
        label = tr("GWh (replay prediction)", "GWh (predicción de reproducción)")
        title = tr(
            "Replay prediction {period} (issued {origin}, federated champion)",
            "Predicción de reproducción {period} (emitida {origin}, modelo federado seleccionado)",
            period=overview.period_label(start, end),
            origin=month_label(origin),
        )

    complete_years = [y for y in years if gold[gold.year == y].month.nunique() == 12]
    last_year = max(complete_years or years)
    state = gold.groupby("year").total_gwh.sum() / 1000
    k1, k2, k3, k4 = st.columns(4)
    previous = state.get(last_year - 1)
    annual_delta = (
        f"{100 * (state[last_year] / previous - 1):+.1f}% vs {last_year - 1}"
        if previous is not None
        and previous > 0
        and last_year - 1 in complete_years
        and last_year in complete_years
        else None
    )
    k1.metric(
        tr("Statewide {year}", "Total estatal {year}", year=last_year),
        f"{state[last_year]:,.1f} TWh",
        annual_delta,
    )
    k2.metric(tr("Counties", "Condados"), f"{gold.county_fips.nunique()}")
    k3.metric(
        tr("History", "Historial"),
        overview.period_label(gold.period_month.min(), gold.period_month.max()),
    )
    if latest_fc is not None:
        k4.metric(
            tr(
                "Replay forecast ({horizon})",
                "Pronóstico de reproducción ({horizon})",
                horizon=horizon,
            ),
            f"{latest_fc.predicted_gwh.sum() / 1000:,.1f} TWh",
            overview.replay_delta(scope, latest_fc),
        )
    elif live is not None:
        k4.metric(
            tr("Replay forecast", "Pronóstico de reproducción"), tr("Unavailable", "No disponible")
        )

    left, right = st.columns([1.35, 1])
    with left:
        st.plotly_chart(
            charts.county_choropleth(values, county_geojson(), "value", label, title=title),
            width="stretch",
        )
    with right:
        scope = gold if not regions else gold[gold.region.isin(regions)]
        hist = scope.groupby("period_month", as_index=False).total_gwh.sum()
        hist = hist[hist.period_month >= hist.period_month.max() - pd.DateOffset(years=5)]
        fc = None
        if latest_fc is not None:
            f = latest_fc
            fc = f.groupby(["period_month", "model"], as_index=False).predicted_gwh.sum()
            fc = fc.rename(columns={"predicted_gwh": "value"})
        st.plotly_chart(
            charts.history_forecast_lines(
                hist.rename(columns={"total_gwh": "value"}),
                fc,
                title=tr(
                    "Monthly total: CEC actuals vs. replay forecast",
                    "Total mensual: reales CEC frente a pronóstico simulado",
                ),
            ),
            width="stretch",
        )
        top = values.sort_values("value", ascending=False).head(8)
        st.dataframe(
            top.assign(county_name=top.county_name.str.title()).rename(
                columns={"county_name": tr("County", "Condado"), "value": label}
            )[[tr("County", "Condado"), label]],
            hide_index=True,
            width="stretch",
        )


# --------------------------------------------------------------------------------------
def page_explainability() -> None:
    st.title(tr("Understanding forecasts", "Cómo entender los pronósticos"))
    st.markdown(
        tr(
            "Use forecasts to compare planning scenarios before demand arrives, not as automatic "
            "operational instructions. EnergyWise predicts **monthly total electricity consumption "
            "per California county, in GWh**, for **1–12 months ahead**. This is energy over a "
            "month, not hourly peak power, outages or individual customer usage.",
            "Use los pronósticos para comparar escenarios de planificación antes de que llegue la "
            "demanda, no como instrucciones operativas automáticas. EnergyWise predice el **consumo"
            " eléctrico total mensual por condado de California, en GWh**, para **1–12 meses "
            "futuros**. Es energía consumida durante un mes, no potencia máxima horaria, apagones "
            "ni consumo individual.",
        )
    )

    gold = consumption()
    bt = try_table("gold_forecast_backtest", where="split = 'test'")
    fc = try_table("gold_county_forecasts")
    has_data = not gold.empty and bt is not None and not bt.empty

    if has_data:
        bt = bt.copy()
        bt["period_month"] = pd.to_datetime(bt["period_month"])
        if fc is not None and not fc.empty:
            fc = fc.copy()
            fc["period_month"] = pd.to_datetime(fc["period_month"])

        counties = sorted(bt["county_name"].unique())
        default_county = "LOS ANGELES" if "LOS ANGELES" in counties else counties[0]
        learned_models = [
            m
            for m in ["federated", "federated_ft", "local", "centralized"]
            if m in set(bt["model"].unique())
        ]
        if not learned_models:
            learned_models = sorted(bt["model"].unique())

        st.subheader(
            tr(
                "Follow one real forecast step by step",
                "Siga un pronóstico real paso a paso",
            )
        )
        c1, c2, c3 = st.columns([1.4, 1.4, 1.1])
        county = c1.selectbox(
            tr("County", "Condado"),
            counties,
            index=counties.index(default_county),
            format_func=str.title,
        )
        model = c2.selectbox(
            tr("Model", "Modelo"),
            learned_models,
            format_func=charts.model_label,
        )
        county_bt = bt[(bt["county_name"] == county) & (bt["model"] == model)].sort_values(
            "period_month"
        )
        months = list(county_bt["period_month"].unique())
        aug_idx = next(
            (i for i in range(len(months) - 1, -1, -1) if pd.Timestamp(months[i]).month == 8),
            len(months) - 1,
        )
        target_month = pd.Timestamp(
            c3.selectbox(
                tr("Test month (2023–2024)", "Mes de prueba (2023–2024)"),
                months,
                index=aug_idx,
                format_func=lambda d: month_label(pd.Timestamp(d)),
            )
        )

        row = county_bt[county_bt["period_month"] == target_month].iloc[0]
        county_hist = gold[gold["county_name"] == county].sort_values("period_month")
        wt = explainability.build_walkthrough(
            county_hist,
            target_month,
            predicted_gwh=float(row["predicted_gwh"]),
            actual_gwh=float(row["actual_gwh"]),
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            tr("Same month last year (t-12)", "Mismo mes año anterior (t-12)"),
            f"{wt.baseline_gwh:,.1f} GWh" if wt.baseline_gwh is not None else "—",
            tr("Seasonal-naive baseline", "Referencia estacional"),
            delta_color="off",
        )
        k2.metric(
            tr("Model YoY adjustment", "Ajuste interanual del modelo"),
            f"{wt.adjustment_gwh:+,.1f} GWh" if wt.adjustment_gwh is not None else "—",
            tr(
                "{pct:+.1f}% vs last year",
                "{pct:+.1f}% frente al año anterior",
                pct=wt.adjustment_pct,
            )
            if wt.adjustment_pct is not None
            else None,
            delta_color="off",
        )
        k3.metric(
            tr(
                "Predicted ({model})",
                "Predicción ({model})",
                model=charts.model_label(model),
            ),
            f"{wt.predicted_gwh:,.1f} GWh" if wt.predicted_gwh is not None else "—",
        )
        err_gwh = (
            wt.predicted_gwh - wt.actual_gwh
            if (wt.predicted_gwh is not None and wt.actual_gwh is not None)
            else None
        )
        err_pct = (
            (err_gwh / wt.actual_gwh) * 100.0
            if (err_gwh is not None and wt.actual_gwh and wt.actual_gwh > 0)
            else None
        )
        k4.metric(
            tr("Actual observed (CEC)", "Real observado (CEC)"),
            f"{wt.actual_gwh:,.1f} GWh" if wt.actual_gwh is not None else "—",
            tr(
                "Error: {gwh:+,.1f} GWh ({pct:+.1f}%)",
                "Error: {gwh:+,.1f} GWh ({pct:+.1f}%)",
                gwh=err_gwh,
                pct=err_pct,
            )
            if err_pct is not None
            else None,
            delta_color="off",
        )

        st.plotly_chart(
            charts.lag_inputs_chart(
                wt.window,
                wt.lag_points,
                target_month,
                model=model,
                baseline_gwh=wt.baseline_gwh,
                predicted_gwh=wt.predicted_gwh,
                actual_gwh=wt.actual_gwh,
                county_label=county.title(),
            ),
            width="stretch",
        )

        left, right = st.columns([1.25, 1])
        with left:
            m_lbl = month_label(target_month)
            st.markdown(
                tr(
                    "**Exact inputs read for {county} ({month})**",
                    "**Entradas exactas leídas para {county} ({month})**",
                    county=county.title(),
                    month=m_lbl,
                )
            )
            st.dataframe(wt.feature_table, hide_index=True, width="stretch")
        with right:
            st.subheader(
                tr("How the models form an estimate", "Cómo los modelos producen una estimación")
            )
            st.markdown(
                tr(
                    "The seasonal-naive **baseline** repeats the **same month last year**. The "
                    "learned models estimate a year-over-year change in log consumption and "
                    "convert it back to GWh. Inputs are past consumption at **1, 2, 3, 6, 12, "
                    "13 and 24** months, lagged year-over-year changes, 3- and 12-month rolling "
                    "averages and calendar month sine/cosine signals. Scaling uses training data "
                    "only; no weather or price inputs are used.\n\nLocal MLP (small neural "
                    "network) models train by region; the centralized MLP pools data. The "
                    "federated MLP combines five regional clients' weights using FedAvg; a "
                    "fine-tuned variant adapts those weights regionally. This is a single-cluster "
                    "simulation, not a formal privacy guarantee.\n\nThese are methodological "
                    "explanations, **not causal explanations or per-prediction feature "
                    "attribution**. This page does not compute SHAP values or feature "
                    "contributions.",
                    "La **referencia** estacional ingenua repite el **mismo mes del año "
                    "anterior**. Los modelos entrenados estiman el cambio interanual del "
                    "logaritmo del consumo y lo convierten a GWh. Las entradas incluyen consumo "
                    "de hace **1, 2, 3, 6, 12, 13 y 24** meses, cambios interanuales rezagados, "
                    "promedios móviles de 3 y 12 meses y señales seno/coseno del mes calendario. "
                    "El escalado usa solo datos de entrenamiento; no se usan variables "
                    "meteorológicas ni precios.\n\nLos modelos MLP locales (redes neuronales "
                    "pequeñas) se entrenan por región; el MLP centralizado agrupa los datos. El "
                    "MLP federado combina los pesos de cinco clientes regionales mediante "
                    "FedAvg; una variante ajustada adapta esos pesos a cada región. Es una "
                    "simulación en un solo clúster, no una garantía formal de privacidad.\n\n"
                    "Estas son explicaciones metodológicas: **no son explicaciones causales ni "
                    "atribuciones de variables por predicción**. Esta página no calcula valores "
                    "SHAP ni contribuciones de variables.",
                )
            )

        st.subheader(
            tr(
                "Why seasonality and log-change scaling matter",
                "Por qué importan la estacionalidad y la escala logarítmica",
            )
        )
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            prof = explainability.seasonality_profile(county_hist)
            st.plotly_chart(
                charts.seasonality_profile_chart(prof, county.title()),
                width="stretch",
            )
        with col_s2:
            scale_df = explainability.county_scale_sample(gold, county)
            st.plotly_chart(
                charts.county_scale_chart(scale_df),
                width="stretch",
            )

        st.subheader(tr("Actuals versus predictions", "Valores reales frente a predicciones"))
        st.markdown(
            tr(
                "**Actual** consumption comes from California Energy Commission (CEC) records. "
                "**Predicted** consumption is a model estimate, not a measurement. Compare the "
                "same county, month, units and forecast issue date; a future month has no actual "
                "yet. On Overview, solid lines show actuals and dashed lines show replay "
                "predictions. The replay total's percentage compares with trailing actual "
                "consumption at its origin: it is a demand-change indicator, not forecast "
                "accuracy.",
                "El consumo **real** proviene de registros de la California Energy Commission "
                "(CEC). El consumo **predicho** es una estimación del modelo, no una medición. "
                "Compare el mismo condado, mes, unidades y fecha de emisión del pronóstico; un "
                "mes futuro aún no tiene un valor real. En Resumen, las líneas continuas muestran "
                "valores reales y las discontinuas muestran predicciones de la simulación "
                "histórica. El porcentaje del total simulado se compara con el consumo real "
                "previo a su fecha de origen: indica cambios en la demanda, no la precisión del "
                "pronóstico.",
            )
        )
        county_fc = (
            fc[(fc["county_name"] == county) & (fc["model"] == model)]
            if (fc is not None and not fc.empty)
            else None
        )
        st.plotly_chart(
            charts.split_timeline_chart(
                county_hist,
                county_fc,
                county_label=county.title(),
                model=model,
            ),
            width="stretch",
        )

        st.subheader(
            tr(
                "What accuracy and the baseline tell you",
                "Qué indican la precisión y la referencia",
            )
        )
        residuals, m_stats, b_stats = explainability.county_test_residuals(bt, county, model)
        if not residuals.empty:
            st.plotly_chart(
                charts.residual_comparison_chart(
                    residuals, model=model, county_label=county.title()
                ),
                width="stretch",
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "MAE (GWh)",
                f"{m_stats['mae_gwh']:,.1f}",
                tr(
                    "{d:+,.1f} vs baseline",
                    "{d:+,.1f} frente a referencia",
                    d=m_stats["mae_gwh"] - b_stats["mae_gwh"],
                ),
                delta_color="inverse",
            )
            m2.metric(
                "RMSE (GWh)",
                f"{m_stats['rmse_gwh']:,.1f}",
                tr(
                    "{d:+,.1f} vs baseline",
                    "{d:+,.1f} frente a referencia",
                    d=m_stats["rmse_gwh"] - b_stats["rmse_gwh"],
                ),
                delta_color="inverse",
            )
            m3.metric(
                "sMAPE (%)",
                f"{m_stats['smape_pct']:.2f}%",
                tr(
                    "{d:+.2f} pp vs baseline",
                    "{d:+.2f} pp frente a referencia",
                    d=m_stats["smape_pct"] - b_stats["smape_pct"],
                ),
                delta_color="inverse",
            )
            m4.metric(
                "WAPE (%)",
                f"{m_stats['wape_pct']:.2f}%",
                tr(
                    "{d:+.2f} pp vs baseline",
                    "{d:+.2f} pp frente a referencia",
                    d=m_stats["wape_pct"] - b_stats["wape_pct"],
                ),
                delta_color="inverse",
            )
    else:
        st.info(
            tr(
                "Interactive data walkthroughs require `gold_county_monthly_consumption` and "
                "`gold_forecast_backtest`. Showing methodological guidance below.",
                "Los recorridos interactivos con datos requieren `gold_county_monthly_consumption` "
                "y `gold_forecast_backtest`. Se muestra la guía metodológica a continuación.",
            )
        )
        st.subheader(tr("Actuals versus predictions", "Valores reales frente a predicciones"))
        st.markdown(
            tr(
                "**Actual** consumption comes from California Energy Commission (CEC) records. "
                "**Predicted** consumption is a model estimate, not a measurement. Compare the "
                "same county, month, units and forecast issue date; a future month has no actual "
                "yet. On Overview, solid lines show actuals and dashed lines show replay "
                "predictions. The replay total's percentage compares with trailing actual "
                "consumption at its origin: it is a demand-change indicator, not forecast "
                "accuracy.",
                "El consumo **real** proviene de registros de la California Energy Commission "
                "(CEC). El consumo **predicho** es una estimación del modelo, no una medición. "
                "Compare el mismo condado, mes, unidades y fecha de emisión del pronóstico; un "
                "mes futuro aún no tiene un valor real. En Resumen, las líneas continuas muestran "
                "valores reales y las discontinuas muestran predicciones de la simulación "
                "histórica. El porcentaje del total simulado se compara con el consumo real "
                "previo a su fecha de origen: indica cambios en la demanda, no la precisión del "
                "pronóstico.",
            )
        )
        st.subheader(
            tr("How the models form an estimate", "Cómo los modelos producen una estimación")
        )
        st.markdown(
            tr(
                "The seasonal-naive **baseline** repeats the **same month last year**. The "
                "learned models estimate a year-over-year change in log consumption and convert "
                "it back to GWh. Inputs are past consumption at **1, 2, 3, 6, 12, 13 and 24** "
                "months, lagged year-over-year changes, 3- and 12-month rolling averages and "
                "calendar month sine/cosine signals. Scaling uses training data only; no weather "
                "or price inputs are used.\n\nLocal MLP (small neural network) models train by "
                "region; the centralized MLP pools data. The federated MLP combines five regional "
                "clients' weights using FedAvg; a fine-tuned variant adapts those weights "
                "regionally. This is a single-cluster simulation, not a formal privacy "
                "guarantee.\n\nThese are methodological explanations, **not causal explanations "
                "or per-prediction feature attribution**. A seasonal signal does not prove why a "
                "particular forecast rose; this page does not compute SHAP values or feature "
                "contributions.",
                "La **referencia** estacional ingenua repite el **mismo mes del año anterior**. "
                "Los modelos entrenados estiman el cambio interanual del logaritmo del consumo y "
                "lo convierten a GWh. Las entradas incluyen consumo de hace **1, 2, 3, 6, 12, 13 "
                "y 24** meses, cambios interanuales rezagados, promedios móviles de 3 y 12 meses "
                "y señales seno/coseno del mes calendario. El escalado usa solo datos de "
                "entrenamiento; no se usan variables meteorológicas ni precios.\n\nLos modelos "
                "MLP locales (redes neuronales pequeñas) se entrenan por región; el MLP "
                "centralizado agrupa los datos. El MLP federado combina los pesos de cinco "
                "clientes regionales mediante FedAvg; una variante ajustada adapta esos pesos a "
                "cada región. Es una simulación en un solo clúster, no una garantía formal de "
                "privacidad.\n\nEstas son explicaciones metodológicas: **no son explicaciones "
                "causales ni atribuciones de variables por predicción**. Una señal estacional no "
                "demuestra por qué aumentó un pronóstico particular; esta página no calcula "
                "valores SHAP ni contribuciones de variables.",
            )
        )
        st.subheader(
            tr(
                "What accuracy and the baseline tell you",
                "Qué indican la precisión y la referencia",
            )
        )
    st.markdown(
        tr(
            "The default research backtest trains through **2020**, selects models on **2021–2022**"
            " validation data and reports **2023–2024** test results separately. Its one-step "
            "predictions use observed prior months. A 1–12 month forecast is recursive: earlier "
            "predictions become inputs, so one-step scores do not establish 12-month accuracy.\n\n"
            "**MAE** is average absolute error in GWh; **RMSE** penalizes larger errors more. "
            "**sMAPE** compares error with actual/predicted magnitudes as a percentage; **WAPE** "
            "divides total absolute error by total actual consumption. All are better when lower. "
            "GWh errors and WAPE give more influence to large-demand counties. Compare models with "
            "the seasonal baseline on the same counties and held-out months; complexity alone does "
            "not make a model better. Past scores are not guarantees.",
            "La evaluación histórica de investigación predeterminada entrena hasta **2020**, "
            "selecciona modelos con validación de **2021–2022** e informa por separado los "
            "resultados de prueba de **2023–2024**. Sus predicciones de un paso usan meses previos "
            "observados. Un pronóstico de 1–12 meses es recursivo: las predicciones anteriores se "
            "convierten en entradas, por lo que las métricas de un paso no establecen la precisión "
            "a 12 meses.\n\n**MAE** es el error absoluto promedio en GWh; "
            "**RMSE** penaliza más los "
            "errores grandes. **sMAPE** compara el error con las magnitudes reales y predichas como"
            " porcentaje; **WAPE** divide el error absoluto total por el consumo real total. En "
            "todos los casos, un valor menor es mejor. Los errores en GWh y WAPE dan más peso a "
            "condados de mayor demanda. Compare modelos con la referencia estacional usando los "
            "mismos condados y meses reservados; la complejidad no mejora un modelo por sí sola. "
            "Las métricas pasadas no son garantías.",
        )
    )
    st.subheader(
        tr(
            "Historical replay is not live learning",
            "La simulación histórica no es aprendizaje en vivo",
        )
    )
    st.markdown(
        tr(
            "Historical replay releases already-known CEC history using a **simulation clock**. Its"
            " forecasts start at that historical origin, not today. Wall-clock execution time does "
            "not make those data newly published. Replay improvements do not prove performance on "
            "genuinely new releases; live learning requires new validated data and separate "
            "out-of-sample evaluation.",
            "La simulación histórica libera registros CEC ya conocidos mediante un **reloj de "
            "simulación**. Sus pronósticos comienzan en ese origen histórico, no hoy. La hora real "
            "de ejecución no convierte esos datos en nuevas publicaciones. Las mejoras en la "
            "simulación no demuestran rendimiento ante publicaciones genuinamente nuevas; el "
            "aprendizaje en vivo requiere datos nuevos validados y una evaluación independiente "
            "fuera de muestra.",
        )
    )
    st.subheader(
        tr(
            "Turn an estimate into a planning question",
            "Convierta una estimación en una pregunta de planificación",
        )
    )
    st.markdown(
        tr(
            "- **Service-center capacity:** if a county's forecast rises, compare staffing and "
            "center-location scenarios before deciding; consumption does not directly measure "
            "repair incidents.\n- **Inventory:** compare expected material "
            "demand and replenishment "
            "scenarios before committing stock. Operational inputs, incidents, costs and savings in"
            " these planning demonstrations are **synthetic assumptions**, not"
            " measured outcomes.\n\n"
            "These outputs are decision support, **not dispatch or purchase instructions**. "
            "Validate local constraints and real operational data before taking action.",
            "- **Capacidad de centros de servicio:** si aumenta el pronóstico de un condado, "
            "compare escenarios de personal y ubicación antes de decidir; el consumo no mide "
            "directamente los incidentes de reparación.\n- **Inventario:** compare la demanda de "
            "materiales esperada y escenarios de reposición antes de comprometer existencias. Las "
            "entradas operativas, incidentes, costos y ahorros de estas demostraciones son "
            "**supuestos sintéticos**, no resultados medidos.\n\nEstos "
            "resultados apoyan decisiones: "
            "**no son instrucciones de despacho ni de compra**. Valide las restricciones locales y "
            "los datos operativos reales antes de actuar.",
        )
    )


def page_forecasting() -> None:
    st.title(tr("Demand forecasting", "Pronóstico de demanda"))
    note(
        tr(
            "Forecasts are monthly, matching the CEC data. Horizons are 1-12 months ahead "
            "(recursive). Backtests show one-step-ahead predictions on the 2023-2024 test "
            "window, which no model saw during training or model selection.",
            "Los pronósticos son mensuales, como los datos de CEC. Los horizontes son de 1 a 12 "
            "meses (recursivos). Las pruebas retrospectivas muestran predicciones a un mes en el "
            "período de prueba 2023-2024, que ningún modelo utilizó para entrenamiento ni "
            "selección.",
        )
    )
    gold = consumption()
    fc = try_table("gold_county_forecasts")
    bt = try_table("gold_forecast_backtest", where="split = 'test'")
    mc = try_table("gold_model_comparison", where="split = 'test'")
    if gold.empty or fc is None or bt is None or mc is None:
        missing("gold_county_forecasts", "energywise-train-forecasting")
        return
    fc["period_month"] = pd.to_datetime(fc["period_month"])
    bt["period_month"] = pd.to_datetime(bt["period_month"])

    counties = sorted(gold.county_name.unique())
    c1, c2, c3 = st.columns([1.2, 2, 1])
    scope = c1.selectbox(
        tr("County or region", "Condado o región"),
        ["All California", *REGION_LABELS.values(), *[c.title() for c in counties]],
        key="forecast_scope",
        format_func={
            value: tr("All California", "Toda California") if value == "All California" else value
            for value in ["All California", *REGION_LABELS.values(), *[c.title() for c in counties]]
        }.get,
    )
    all_models = list(charts.MODEL_LABELS)[:5]
    models = c2.multiselect(
        tr("Models", "Modelos"),
        all_models,
        default=["seasonal_naive", "local", "federated"],
        format_func={model: charts.model_label(model) for model in all_models}.get,
        key="forecast_models",
    )
    horizon = c3.slider(
        tr("Forecast horizon (months)", "Horizonte del pronóstico (meses)"),
        1,
        int(fc.horizon_months.max()),
        12,
        key="forecast_horizon",
    )

    def subset(df: pd.DataFrame) -> pd.DataFrame:
        if scope == "All California":
            return df
        if scope in REGION_LABELS.values():
            key = next(k for k, v in REGION_LABELS.items() if v == scope)
            fips = gold.loc[gold.region == key, "county_fips"].unique()
            return df[df.county_fips.isin(fips)]
        return df[df.county_name == scope.upper()]

    hist = subset(gold).groupby("period_month", as_index=False).total_gwh.sum()
    hist = hist[hist.period_month >= pd.Timestamp("2020-01-01")].rename(
        columns={"total_gwh": "value"}
    )
    f = subset(fc[(fc.horizon_months <= horizon) & fc.model.isin(models)])
    f = f.groupby(["model", "period_month"], as_index=False).predicted_gwh.sum()
    st.plotly_chart(
        charts.history_forecast_lines(
            hist,
            f.rename(columns={"predicted_gwh": "value"}),
            title=tr(
                "{scope}: history and {horizon}-month forecast",
                "{scope}: historial y pronóstico a {horizon} meses",
                scope=tr("All California", "Toda California")
                if scope == "All California"
                else scope,
                horizon=horizon,
            ),
        ),
        width="stretch",
    )

    b = subset(bt[bt.model.isin(models)])
    b = b.groupby(["model", "period_month"], as_index=False)[["actual_gwh", "predicted_gwh"]].sum()
    st.plotly_chart(
        charts.backtest_lines(
            b,
            models,
            tr(
                "Backtest on the test window (2023-2024)",
                "Prueba retrospectiva en el período de prueba (2023-2024)",
            ),
        ),
        width="stretch",
    )

    st.subheader(
        tr(
            "Forecast accuracy by region (test window)",
            "Precisión del pronóstico por región (período de prueba)",
        )
    )
    metric = st.radio(
        tr("Metric", "Métrica"),
        ["smape_pct", "mae_gwh", "rmse_gwh", "wape_pct"],
        horizontal=True,
        format_func=lambda m: m.split("_")[0].upper(),
        key="forecast_metric",
    )
    reg = mc[mc.model.isin(models)].copy()
    reg["region"] = reg.region.map(
        lambda r: REGION_LABELS.get(r, tr("All counties", "Todos los condados"))
    )
    st.plotly_chart(charts.metric_bars(reg, "region", metric, "model"), width="stretch")
    note(
        tr(
            "sMAPE and WAPE are scale-free (%); WAPE weights errors by overall consumption, not "
            "equally by county. MAE and RMSE are in GWh and dominated by large counties such as "
            "Los Angeles.",
            "sMAPE y WAPE son independientes de la escala (%); WAPE pondera los errores por "
            "consumo total, no por igual para cada condado. MAE y RMSE se expresan en GWh y "
            "están dominados por condados grandes como Los Angeles.",
        )
    )


# --------------------------------------------------------------------------------------
def page_federated() -> None:
    st.title(tr("Federated learning", "Aprendizaje federado"))
    note(
        tr(
            "Five regional clients each train the same small MLP on their own counties. Only "
            "model weights travel to the coordinator, which averages them with FedAvg (Flower). "
            "This is a <b>simulated</b> federation on one cluster: it demonstrates the algorithm "
            "and message flow, not network isolation or formal privacy guarantees.",
            "Cinco clientes regionales entrenan el mismo MLP pequeño con sus propios condados. "
            "Solo los pesos del modelo viajan al coordinador, que los promedia con FedAvg "
            "(Flower). Es una federación <b>simulada</b> en un único clúster: demuestra el "
            "algoritmo y el flujo de mensajes, no el aislamiento de red ni garantías formales de "
            "privacidad.",
        )
    )
    rounds = try_table("gold_federated_rounds")
    training = try_table("gold_training_runs")
    mc = try_table("gold_model_comparison", where="split = 'test' AND region = 'ALL'")
    h1 = try_table("gold_h1_comparison")
    seeds = try_table("gold_h1_seed_robustness", where="region = 'ALL'")
    if rounds is None or training is None or mc is None:
        missing("gold_federated_rounds", "energywise-train-forecasting")
        return

    local = training[training.model == "local"].copy()
    local["region_label"] = local.region.map(REGION_LABELS)
    best = rounds.loc[rounds.is_best_round, "round"]
    left, right = st.columns([1, 1.2])
    with left:
        st.plotly_chart(
            charts.federation_diagram(local, int(best.iloc[0]) if len(best) else None),
            width="stretch",
        )
    with right:
        st.plotly_chart(charts.rounds_chart(rounds.sort_values("round")), width="stretch")

    fed = training[training.model == "federated"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(tr("Clients", "Clientes"), int(rounds.num_clients.iloc[0]))
    k2.metric(
        tr("Rounds run / selected", "Rondas ejecutadas / seleccionada"),
        f"{len(rounds)} / {int(best.iloc[0]) if len(best) else '-'}",
    )
    k3.metric(
        tr("Model size", "Tamaño del modelo"), f"{int(rounds.model_bytes.iloc[0]) / 1024:.1f} KiB"
    )
    if len(fed):
        k4.metric(
            tr("Total bytes exchanged", "Total de bytes intercambiados"),
            f"{fed.comm_bytes.iloc[0] / 1e6:.2f} MB",
            tr(
                "{seconds:.0f} s training",
                "{seconds:.0f} s de entrenamiento",
                seconds=fed.duration_s.iloc[0],
            ),
            delta_color="off",
        )

    st.subheader(
        tr(
            "Model comparison (test window, all 58 counties)",
            "Comparación de modelos (período de prueba, los 58 condados)",
        )
    )
    show = mc[["model", "smape_pct", "mae_gwh", "rmse_gwh", "wape_pct"]].copy()
    show["model"] = show.model.map(charts.model_label)
    st.dataframe(
        charts.presentation_table(show.sort_values("smape_pct").round(3)),
        hide_index=True,
        width="stretch",
    )
    if seeds is not None and len(seeds):
        agg = seeds.groupby("model")[["smape_pct", "mae_gwh", "rmse_gwh"]].agg(["mean", "std"])
        agg.index = agg.index.map(charts.model_label)
        st.caption(
            tr(
                "Robustness across {count} random seeds (mean / std)",
                "Robustez con {count} semillas aleatorias (media / desviación estándar)",
                count=seeds.seed.nunique(),
            )
        )
        st.dataframe(charts.presentation_table(agg.round(3)), width="stretch")
    if h1 is not None:
        st.subheader(
            tr(
                "H1: pooled paired per-county comparison (sMAPE, percentage points)",
                "H1: comparación pareada agrupada por condado (sMAPE, puntos porcentuales)",
            )
        )
        h = h1[
            [
                "model_a",
                "model_b",
                "mean_diff",
                "ci95_low",
                "ci95_high",
                "a_wins_counties",
                "n_counties",
            ]
        ].copy()
        for c in ("model_a", "model_b"):
            h[c] = h[c].map(charts.model_label)
        st.dataframe(charts.presentation_table(h.round(3)), hide_index=True, width="stretch")
        note(
            tr(
                "Negative mean_diff means model A has lower error than model B. The 95% interval "
                "is a bootstrap over counties; intervals that include 0 are inconclusive, not "
                "proof of equivalence. Pooled results do not establish performance in every "
                "region.",
                "Una diferencia media negativa indica que el modelo A tiene menor error que el "
                "B. El intervalo del 95% se calcula mediante bootstrap sobre los condados; si "
                "incluye 0, el resultado es inconcluso, no una prueba de equivalencia. Los "
                "resultados agrupados no demuestran el rendimiento en cada región.",
            )
        )


# --------------------------------------------------------------------------------------
def page_continuous() -> None:
    st.title(tr("Continuous learning", "Aprendizaje continuo"))
    live_learning.render()
    st.subheader(tr("Historical replay", "Reproducción histórica"))
    note(
        tr(
            "Stored historical replay results (separate from automatic New data audits): each "
            "tick releases the next 3 months of real CEC data (<b>simulation clock</b>), "
            "ingests them into Delta, retrains a federated candidate, and promotes it only if "
            "it beats the current champion on the same recent window. Wall-clock time is shown"
            " separately. The replay job remains paused with its existing CLI approval "
            "safeguard; this page only reads stored results.",
            "Resultados almacenados de reproducción histórica (separados de las auditorías "
            "automáticas de Nuevos datos): cada paso libera los siguientes 3 meses de datos "
            "reales de CEC (<b>reloj de simulación</b>), los incorpora a Delta, reentrena un "
            "candidato federado y lo promueve solo si supera al modelo vigente en la misma "
            "ventana reciente. La hora real se muestra por separado. El trabajo de "
            "reproducción permanece pausado con su protección de aprobación por CLI; esta "
            "página solo lee resultados almacenados.",
        )
    )
    promos = try_table("gold_model_promotions")
    live = live_forecasts()
    if promos is None or promos.empty:
        missing("gold_model_promotions", "energywise-continuous-learning")
        return
    promos = promos.sort_values("tick")
    learning_cols = [
        "tick",
        "sim_clock",
        "wall_clock_utc",
        "new_months",
        "retrained",
        "candidate_version",
        "candidate_smape",
        "champion_smape",
        "seasonal_naive_smape",
        "promoted",
        "champion_version_after",
        "reason",
    ]
    if "data_update_id" in promos:
        learning_cols.insert(-1, "data_update_id")
    view = promos[learning_cols]
    k1, k2, k3 = st.columns(3)
    k1.metric(
        tr("Simulation clock", "Reloj de simulación"),
        month_label(pd.Timestamp(promos.sim_clock.max())),
    )
    k2.metric(
        tr("Candidates trained / promoted", "Candidatos entrenados / promovidos"),
        f"{int(promos.retrained.sum())} / {int(promos.promoted.sum())}",
    )
    k3.metric(
        tr("Current champion", "Modelo vigente"),
        f"v{int(promos.champion_version_after.dropna().iloc[-1])}",
    )

    import plotly.graph_objects as go

    fig = go.Figure()
    for col, name, color in (
        ("candidate_smape", tr("Candidate", "Candidato"), charts.BLUE),
        (
            "champion_smape",
            tr("Champion (same window)", "Modelo vigente (misma ventana)"),
            charts.LAVENDER,
        ),
        ("seasonal_naive_smape", tr("Seasonal naive", "Ingenuo estacional"), charts.GRAY),
    ):
        fig.add_trace(
            go.Scatter(
                x=promos.sim_clock,
                y=promos[col],
                name=name,
                hovertemplate=tr("Month", "Mes")
                + ": %{x|%m/%Y}<br>sMAPE: %{y}<extra>%{fullData.name}</extra>",
                mode="lines+markers",
                line={"color": color},
            )
        )
    pr = promos[promos.promoted]
    fig.add_trace(
        go.Scatter(
            x=pr.sim_clock,
            y=pr.candidate_smape,
            mode="markers",
            name=tr("Promoted", "Promovido"),
            marker={"size": 14, "symbol": "star", "color": charts.GREEN},
        )
    )
    fig.update_traces(
        hovertemplate=tr("Month", "Mes")
        + ": %{x|%m/%Y}<br>sMAPE: %{y}<extra>%{fullData.name}</extra>"
    )
    fig.update_xaxes(
        title_text=tr("Simulation clock (data month)", "Reloj de simulación (mes de datos)"),
        tickformat="%m/%Y",
    )
    fig.update_yaxes(
        title_text=tr("sMAPE % on most recent 12 months", "sMAPE % de los últimos 12 meses")
    )
    st.plotly_chart(
        charts.layout(
            fig,
            tr(
                "Candidate vs champion at each tick",
                "Candidato frente al modelo vigente en cada paso",
            ),
        ),
        width="stretch",
    )
    st.dataframe(charts.presentation_table(view), hide_index=True, width="stretch")

    if live is not None:
        gold = consumption()
        st.subheader(
            tr(
                "Published champion forecasts vs actuals that arrived later",
                "Pronósticos publicados del modelo vigente frente a datos reales posteriores",
            )
        )
        clocks = sorted(live.sim_clock.unique())
        pick = st.select_slider(
            tr(
                "Forecast published at simulation clock",
                "Pronóstico publicado en el reloj de simulación",
            ),
            clocks,
            value=clocks[max(0, len(clocks) - 4)],
            format_func=lambda t: month_label(pd.Timestamp(t)),
            key="replay_clock",
        )
        f = live[live.sim_clock == pick].groupby("period_month", as_index=False).predicted_gwh.sum()
        hist = gold.groupby("period_month", as_index=False).total_gwh.sum()
        hist = hist[hist.period_month >= pd.Timestamp(pick) - pd.DateOffset(years=3)]
        st.plotly_chart(
            charts.history_forecast_lines(
                hist.rename(columns={"total_gwh": "value"}),
                f.assign(model="federated_champion").rename(columns={"predicted_gwh": "value"}),
                title=tr(
                    "Statewide: actuals (solid) vs forecast published at the selected clock",
                    "Estatal: datos reales (línea continua) frente al pronóstico publicado en "
                    "el momento seleccionado",
                ),
            ),
            width="stretch",
        )


# --------------------------------------------------------------------------------------
def page_service_centers() -> None:
    st.title(tr("Service center planning", "Planificación de centros de servicio"))
    note(
        tr(
            "<b>All operational data on this page is synthetic</b> (seeded simulation): "
            "service centers, crews, incidents and response times are not real utility data. "
            "Travel time is a straight-line distance approximation (x1.3 detour, 60 km/h), not"
            " a road network. Demand forecasts are real model outputs, used as one of several "
            "weighted planning factors.",
            "<b>Todos los datos operativos de esta página son sintéticos</b> (simulación con "
            "semilla fija): los centros, equipos, incidentes y tiempos de respuesta no son "
            "datos reales de una empresa eléctrica. El tiempo de viaje aproxima la distancia "
            "en línea recta (desvío x1.3, 60 km/h), no una red vial. Los pronósticos de "
            "demanda son resultados reales del modelo, usados como uno de varios factores "
            "ponderados de planificación.",
        ),
        "synthetic",
    )
    comp = try_table("gold_scenario_comparison")
    cov = try_table("gold_county_coverage")
    centers = try_table("sim_service_centers")
    recs = try_table("gold_candidate_recommendations")
    if comp is None or cov is None or centers is None or recs is None:
        missing("gold_scenario_comparison", "energywise-optimize-service-centers")
        return
    labels = {
        "baseline_static": tr("Baseline (static)", "Base (estático)"),
        "sites_only": tr("New sites only", "Solo sitios nuevos"),
        "forecast_informed": tr("Forecast-informed", "Basado en pronósticos"),
    }
    scenario = st.radio(
        tr("Scenario", "Escenario"),
        list(labels),
        index=2,
        horizontal=True,
        format_func=labels.get,
        key="planning_scenario",
    )
    wide = comp.pivot_table(index="metric", columns="scenario", values="value")

    def kpi(col, metric, label, fmt, better="lower"):
        base, cur = wide.loc[metric, "baseline_static"], wide.loc[metric, scenario]
        delta = cur - base
        col.metric(
            label,
            fmt.format(cur),
            None if scenario == "baseline_static" else fmt.format(delta),
            delta_color="inverse" if better == "lower" else "normal",
        )

    k = st.columns(5)
    kpi(k[0], "avg_response_min", tr("Avg response", "Respuesta media"), "{:,.0f} min")
    kpi(
        k[1],
        "pct_within_threshold",
        tr("Within 90 min", "Dentro de 90 min"),
        "{:.1f}%",
        better="higher",
    )
    kpi(
        k[2],
        "total_dispatch_distance_km",
        tr("Dispatch distance", "Distancia de despacho"),
        "{:,.0f} km",
    )
    kpi(k[3], "capacity_utilization_max", tr("Peak utilization", "Utilización máxima"), "{:.2f}")
    kpi(
        k[4],
        "n_underserved_counties",
        tr("Underserved counties", "Condados con cobertura insuficiente"),
        "{:.0f}",
    )

    c = centers.copy()
    c["marker_kind"] = "candidate"
    c.loc[c.site_type == "existing", "marker_kind"] = "existing"
    c.loc[c.selected & (scenario != "baseline_static"), "marker_kind"] = "selected"
    c["hover"] = (
        c.center_id
        + " - "
        + c.county_name.str.title()
        + c.marker_kind.map(
            {
                "existing": tr(" (existing)", " (existente)"),
                "candidate": tr(" (candidate)", " (candidato)"),
                "selected": tr(" (recommended)", " (recomendado)"),
            }
        )
    )
    incidents = try_table(
        "sim_incidents", where="incident_set = 'holdout' AND rand() < 0.08", columns="lat, lon"
    )
    st.plotly_chart(
        charts.scenario_map(
            cov[cov.scenario == scenario],
            county_geojson(),
            c,
            incidents,
            title=tr(
                "{scenario}: simulated response time by county",
                "{scenario}: tiempo de respuesta simulado por condado",
                scenario=labels[scenario],
            ),
        ),
        width="stretch",
    )

    st.subheader(tr("Candidate site recommendations", "Recomendaciones de sitios candidatos"))
    factors = [
        "forecast_demand",
        "demand_growth",
        "incident_frequency",
        "incident_severity",
        "coverage_gap",
        "capacity_pressure",
    ]
    r = recs.sort_values("rank")
    table = r[
        [
            "rank",
            "center_id",
            "county_name",
            "score",
            "selected",
            "nearest_existing_km",
            "incidents_in_radius",
            "forecast_growth_pct",
        ]
    ].copy()
    table["county_name"] = table.county_name.str.title()
    st.dataframe(
        charts.presentation_table(table.round(3)), hide_index=True, width="stretch", height=280
    )
    pick = st.selectbox(
        tr("Explain a candidate", "Explicar un candidato"),
        r.center_id,
        key="service_candidate",
        format_func=lambda cid: (
            f"{cid} - {r.set_index('center_id').loc[cid, 'county_name'].title()}"
        ),
    )
    rec = r.set_index("center_id").loc[pick].copy()
    rec["center_id"] = pick
    left, right = st.columns([1.2, 1])
    with left:
        st.plotly_chart(charts.contribution_bars(rec, factors), width="stretch")
    with right:
        st.markdown(tr("**Explanation**", "**Explicación**"))
        st.markdown(
            tr(
                "{explanation}",
                "Posición {rank}, puntuación {score:.2f}. Factores principales: {factors}.",
                explanation=rec["explanation"],
                rank=int(rec["rank"]),
                score=float(rec["score"]),
                factors=", ".join(
                    charts.value_label(factor)
                    for factor in sorted(factors, key=lambda factor: -rec[f"contrib_{factor}"])[:3]
                    if rec[f"contrib_{factor}"] > 0
                )
                or tr("none above the minimum", "ninguno por encima del mínimo"),
            )
        )
        st.caption(
            tr(
                "Forecast source: {source}",
                "Fuente del pronóstico: {source}",
                source=rec["forecast_source"],
            )
        )


# --------------------------------------------------------------------------------------
def page_logistics() -> None:
    st.title(tr("Materials & logistics", "Materiales y logística"))
    note(
        tr(
            "Forecast-informed prototype for work demand, material replenishment and field "
            "logistics. Inventory, work types, warehouses and fleet movements are synthetic "
            "until operational data is connected. Savings are estimates, not approved purchase"
            " or dispatch orders.",
            "Prototipo basado en pronósticos para demanda de trabajo, reposición de materiales"
            " y logística de campo. El inventario, los tipos de trabajo, almacenes y "
            "movimientos de flota son sintéticos hasta conectar datos operativos. Los ahorros "
            "son estimaciones, no órdenes de compra ni de despacho aprobadas.",
        ),
        "synthetic",
    )
    comparison = try_table("gold_logistics_scenario_comparison")
    inventory = try_table("gold_inventory_recommendations")
    workforce = try_table("gold_workforce_recommendations")
    allocations = try_table("gold_material_allocations")
    fleet = try_table("sim_fleet")
    if comparison is None or inventory is None:
        missing("gold_logistics_scenario_comparison", "energywise-optimize-service-centers")
        return

    metrics = comparison.set_index("metric")

    def value(metric: str, column: str) -> float:
        return float(metrics.loc[metric, column]) if metric in metrics.index else 0.0

    k = st.columns(5)
    k[0].metric(
        tr("Estimated savings", "Ahorro estimado"),
        f"${value('total_cost', 'estimated_savings'):,.0f}",
    )
    k[1].metric(
        tr("Shortage risk", "Riesgo de faltantes"),
        tr(
            "{value:,.0f} units", "{value:,.0f} unidades", value=value("shortage_units", "baseline")
        ),
    )
    k[2].metric(
        tr("Overstock", "Exceso de inventario"),
        tr(
            "{value:,.0f} units",
            "{value:,.0f} unidades",
            value=value("overstock_units", "baseline"),
        ),
    )
    k[3].metric(
        tr("Material coverage", "Cobertura de materiales"),
        f"{value('on_time_material_coverage_pct', 'optimized'):.1f}%",
    )
    k[4].metric(
        tr("Truckloads", "Cargas de camión"),
        f"{value('truckloads', 'optimized'):,.0f}",
        f"{value('truckloads', 'optimized') - value('truckloads', 'baseline'):+,.0f}",
        delta_color="inverse",
    )

    st.subheader(
        tr("Baseline vs. forecast-informed plan", "Plan base frente al plan basado en pronósticos")
    )
    display = comparison[["metric", "baseline", "optimized", "estimated_savings", "unit"]].copy()
    st.dataframe(charts.presentation_table(display.round(2)), hide_index=True, width="stretch")

    st.subheader(tr("Inventory recommendations", "Recomendaciones de inventario"))
    status = st.multiselect(
        tr("Inventory status", "Estado del inventario"),
        sorted(inventory.status.dropna().unique()),
        default=sorted(inventory.status.dropna().unique()),
        format_func=charts.value_label,
        key="inventory_status",
    )
    inv = inventory[inventory.status.isin(status)].copy()
    inv = inv.sort_values(["status", "estimated_inventory_savings"], ascending=[True, False])
    inv_cols = [
        "warehouse_id",
        "material_id",
        "material_name",
        "criticality",
        "forecast_horizon_units",
        "on_hand_units",
        "target_stock_units",
        "shortage_units",
        "overstock_units",
        "recommended_order_units",
        "estimated_inventory_savings",
        "status",
    ]
    st.dataframe(
        charts.presentation_table(inv[inv_cols].round(2)),
        hide_index=True,
        width="stretch",
        height=360,
    )

    left, right = st.columns(2)
    with left:
        st.subheader(tr("Recommended workforce by location", "Personal recomendado por ubicación"))
        if workforce is not None and not workforce.empty:
            wf = workforce.sort_values(
                ["period_month", "recommended_crews_per_day"], ascending=[False, False]
            ).head(40)
            st.dataframe(
                charts.presentation_table(
                    wf[
                        [
                            "county_name",
                            "period_month",
                            "expected_jobs",
                            "crew_hours",
                            "recommended_crews_per_day",
                            "recommended_trucks_per_day",
                        ]
                    ].round(2)
                ),
                hide_index=True,
                width="stretch",
                height=320,
            )
        else:
            st.info(
                tr(
                    "Workforce recommendations are not available yet.",
                    "Las recomendaciones de personal aún no están disponibles.",
                )
            )
    with right:
        st.subheader(tr("Material movement", "Movimiento de materiales"))
        if fleet is not None and not fleet.empty:
            trucks = int((fleet.asset_type == "truck").sum())
            drivers = int((fleet.asset_type == "driver").sum())
            st.caption(
                tr(
                    "Synthetic fleet available: {trucks} trucks / {drivers} drivers",
                    "Flota sintética disponible: {trucks} camiones / {drivers} conductores",
                    trucks=trucks,
                    drivers=drivers,
                )
            )
        if allocations is not None and not allocations.empty:
            movement = (
                allocations.groupby("material_name", as_index=False)[
                    ["forecast_units", "baseline_transport_cost", "optimized_transport_cost"]
                ]
                .sum()
                .sort_values("forecast_units", ascending=False)
            )
            st.dataframe(
                charts.presentation_table(movement.round(2)),
                hide_index=True,
                width="stretch",
                height=320,
            )
        else:
            st.info(
                tr(
                    "Material allocation recommendations are not available yet.",
                    "Las recomendaciones de asignación de materiales aún no están disponibles.",
                )
            )


# --------------------------------------------------------------------------------------
def page_genie() -> None:
    st.title(tr("Genie assistant", "Asistente Genie"))
    note(
        tr(
            "Ask questions in natural language. Genie answers by writing SQL over curated "
            "Unity Catalog views of this project's results. Check the generated SQL behind "
            "each answer.",
            "Haga preguntas en lenguaje natural. Genie responde mediante consultas SQL sobre "
            "vistas preparadas de Unity Catalog con los resultados de este proyecto. Revise el"
            " SQL generado detrás de cada respuesta.",
        )
    )
    sid = genie.space_id()
    if not sid:
        st.warning(
            tr(
                "No Genie space is configured for this app (ENERGYWISE_GENIE_SPACE_ID). "
                "Example questions below use fixed fallback queries instead.",
                "No hay un espacio Genie configurado para esta aplicación "
                "(ENERGYWISE_GENIE_SPACE_ID). Las preguntas de ejemplo siguientes usan "
                "consultas alternativas fijas.",
            )
        )
    st.session_state.setdefault("genie_history", [])
    st.session_state.setdefault("genie_conversation", None)

    cols = st.columns(len(genie.EXAMPLE_QUESTIONS))
    clicked = None
    for col, q in zip(cols, genie.EXAMPLE_QUESTIONS, strict=True):
        if col.button(
            genie.example_label(q),
            width="stretch",
            key=f"genie_example_{genie.EXAMPLE_QUESTIONS.index(q)}",
        ):
            clicked = genie.example_label(q)
    typed = st.chat_input(
        tr(
            "Ask about consumption, forecasts, models or service coverage",
            "Pregunte sobre consumo, pronósticos, modelos o cobertura de servicio",
        ),
        max_chars=settings().max_question_chars,
        key="genie_question",
    )
    question = typed or clicked
    if question:
        try:
            question = genie.clean_question(question, settings())
        except ValueError as exc:
            st.warning(str(exc))
            question = None
    if st.session_state.genie_history and st.button(
        tr("New conversation", "Nueva conversación"), key="genie_reset"
    ):
        st.session_state.genie_history, st.session_state.genie_conversation = [], None
        st.rerun()

    if question:
        reply = None
        if sid:
            try:
                with st.spinner(tr("Genie is thinking...", "Genie está procesando la pregunta...")):
                    reply = genie.ask(question, st.session_state.genie_conversation)
                st.session_state.genie_conversation = reply.conversation_id
            except Exception as exc:  # noqa: BLE001 - show a clear fallback instead
                st.error(
                    tr(
                        "Genie is unavailable right now ({kind}).",
                        "Genie no está disponible en este momento ({kind}).",
                        kind=type(exc).__name__,
                    )
                )
        if reply is None:
            reply = genie.fallback(question)
            if reply is None:
                reply = genie.GenieReply(
                    text=tr(
                        "Genie is unavailable, and fallback answers exist only for the example"
                        " questions. No answer was generated.",
                        "Genie no está disponible y solo existen respuestas alternativas para "
                        "las preguntas de ejemplo. No se generó ninguna respuesta.",
                    ),
                    source="fallback",
                )
        st.session_state.genie_history = genie.bounded_history(
            st.session_state.genie_history, (question, reply), settings().max_history
        )

    for q, r in st.session_state.genie_history:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            if r.source == "fallback":
                st.caption(
                    tr(
                        "Fallback (fixed query, not Genie)",
                        "Respuesta alternativa (consulta fija, no Genie)",
                    )
                )
            if r.text:
                st.markdown(genie.reply_text(r))
            if r.table is not None:
                st.dataframe(r.table, hide_index=True, width="stretch")
            if r.sql:
                with st.expander("SQL"):
                    st.code(r.sql, language="sql")


PAGES = [
    st.Page(
        page_overview,
        url_path="page_overview",
        title=tr("Overview", "Resumen"),
        icon=":material/map:",
        default=True,
    ),
    st.Page(
        page_explainability,
        url_path="page_explainability",
        title=tr("Understanding forecasts", "Cómo entender los pronósticos"),
        icon=":material/info:",
    ),
    st.Page(
        page_forecasting,
        url_path="page_forecasting",
        title=tr("Demand forecasting", "Pronóstico de demanda"),
        icon=":material/show_chart:",
    ),
    st.Page(
        page_federated,
        url_path="page_federated",
        title=tr("Federated learning", "Aprendizaje federado"),
        icon=":material/hub:",
    ),
    st.Page(
        page_continuous,
        url_path="page_continuous",
        title=tr("Continuous learning", "Aprendizaje continuo"),
        icon=":material/autorenew:",
    ),
    st.Page(
        page_service_centers,
        url_path="page_service_centers",
        title=tr("Service center planning", "Planificación de centros de servicio"),
        icon=":material/home_repair_service:",
    ),
    st.Page(
        page_logistics,
        url_path="page_logistics",
        title=tr("Materials & logistics", "Materiales y logística"),
        icon=":material/local_shipping:",
    ),
    st.Page(
        page_genie,
        url_path="page_genie",
        title=tr("Genie assistant", "Asistente Genie"),
        icon=":material/forum:",
    ),
]
with st.sidebar:
    st.markdown("### ⚡ EnergyWise AI")
    st.caption(
        tr(
            "Federated demand forecasting, service-center planning and inventory logistics "
            "for California. Research prototype.",
            "Pronósticos federados de demanda, planificación de centros de servicio y logística "
            "de inventario para California. Prototipo de investigación.",
        )
    )
st.navigation(PAGES).run()
