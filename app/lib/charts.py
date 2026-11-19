"""Plotly figure builders (DataFrame-based presentation; locale-aware labels, unit-testable)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from lib.i18n import locale, tr

# Soft pastel palette on white.
BLUE, GREEN, LAVENDER, SLATE, GRAY = "#6FA8DC", "#8CCB9E", "#B39DDB", "#334155", "#B0B7C3"
TEAL, PEACH = "#76C7C0", "#F4B183"
MAP_SCALE = ["#F7FBFF", "#D6E6F7", "#AFCBEF", "#B9B2E6", "#8F86CF"]
COVERAGE_SCALE = ["#E3F4E8", "#C8E6D0", "#F3E6C4", "#F4C7B0", "#E9A3A3"]
MODEL_COLORS = {
    "actual": SLATE,
    "seasonal_naive": GRAY,
    "local": GREEN,
    "centralized": LAVENDER,
    "federated": BLUE,
    "federated_ft": TEAL,
    "federated_champion": BLUE,
}
MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "local": "Local (per region)",
    "centralized": "Centralized",
    "federated": "Federated (FedAvg)",
    "federated_ft": "Federated + local fine-tune",
    "federated_champion": "Federated champion",
}
FONT = {"family": "Inter, Segoe UI, Helvetica, Arial, sans-serif", "color": SLATE, "size": 13}


_MODEL_ES = {
    "seasonal_naive": "Ingenuo estacional",
    "local": "Local (por región)",
    "centralized": "Centralizado",
    "federated": "Federado (FedAvg)",
    "federated_ft": "Federado + ajuste local",
    "federated_champion": "Modelo federado seleccionado",
}


def model_label(value: str) -> str:
    """Translate model presentation without changing its data identifier."""
    return tr(MODEL_LABELS.get(value, value), _MODEL_ES.get(value, value))


_OPERATION_LABELS = {
    "tick": "Paso",
    "sim_clock": "Reloj de simulación",
    "wall_clock_utc": "Hora real (UTC)",
    "new_months": "Meses nuevos",
    "retrained": "Reentrenado",
    "candidate_version": "Versión candidata",
    "candidate_smape": "sMAPE del candidato",
    "champion_smape": "sMAPE del modelo vigente",
    "seasonal_naive_smape": "sMAPE ingenuo estacional",
    "promoted": "Promovido",
    "champion_version_after": "Versión vigente posterior",
    "reason": "Motivo",
    "data_update_id": "ID de actualización",
    "rank": "Posición",
    "center_id": "ID del centro",
    "county_name": "Condado",
    "score": "Puntuación",
    "selected": "Seleccionado",
    "nearest_existing_km": "Centro existente más cercano (km)",
    "incidents_in_radius": "Incidentes en el radio",
    "forecast_growth_pct": "Crecimiento previsto (%)",
    "metric": "Métrica",
    "baseline": "Base",
    "optimized": "Optimizado",
    "estimated_savings": "Ahorro estimado",
    "unit": "Unidad",
    "warehouse_id": "ID del almacén",
    "material_id": "ID del material",
    "material_name": "Material",
    "criticality": "Criticidad",
    "forecast_horizon_units": "Unidades previstas",
    "on_hand_units": "Unidades disponibles",
    "target_stock_units": "Inventario objetivo (unidades)",
    "shortage_units": "Unidades faltantes",
    "overstock_units": "Unidades excedentes",
    "recommended_order_units": "Unidades de pedido recomendadas",
    "estimated_inventory_savings": "Ahorro de inventario estimado",
    "status": "Estado",
    "period_month": "Mes",
    "expected_jobs": "Trabajos previstos",
    "crew_hours": "Horas de equipo",
    "recommended_crews_per_day": "Equipos recomendados por día",
    "recommended_trucks_per_day": "Camiones recomendados por día",
    "forecast_units": "Unidades previstas",
    "baseline_transport_cost": "Costo base de transporte",
    "optimized_transport_cost": "Costo optimizado de transporte",
    "forecast_demand": "Demanda prevista",
    "demand_growth": "Crecimiento de demanda",
    "incident_frequency": "Frecuencia de incidentes",
    "incident_severity": "Gravedad de incidentes",
    "coverage_gap": "Brecha de cobertura",
    "capacity_pressure": "Presión de capacidad",
    "SHORTAGE_RISK": "Riesgo de faltantes",
    "OVERSTOCK": "Exceso de inventario",
    "BALANCED": "Equilibrado",
    "high": "Alta",
    "medium": "Media",
    "low": "Baja",
    "units": "unidades",
    "total_cost": "Costo total",
    "truckloads": "Cargas de camión",
    "on_time_material_coverage_pct": "Cobertura oportuna de materiales (%)",
    "forecast_material_units": "Unidades de materiales previstas",
    "inventory_cost": "Costo de inventario",
    "purchase_cost": "Costo de compra",
    "holding_cost": "Costo de almacenamiento",
    "transport_cost": "Costo de transporte",
    "workforce_cost": "Costo de personal",
}


def value_label(value: str) -> str:
    """Translate known operational enums; unknown/native values remain intact."""
    if locale() != "es":
        return value
    if value == "no existing champion":
        return "sin modelo vigente"
    if value.startswith("candidate sMAPE "):
        return (
            value.replace("candidate sMAPE", "sMAPE del candidato")
            .replace("threshold", "umbral")
            .replace("champion kept", "se conserva el modelo vigente")
            .replace("champion", "modelo vigente")
        )
    if value.startswith("only ") and value.endswith(": no retraining"):
        return (
            value.replace("only ", "solo ")
            .replace("new month(s)", "meses nuevos")
            .replace("no retraining", "sin reentrenamiento")
        )
    return _OPERATION_LABELS.get(value, value)


def presentation_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return localized headings on a copy, including multi-level aggregate headings."""
    labels = {
        "model": "Modelo",
        "smape_pct": "sMAPE (%)",
        "mae_gwh": "MAE (GWh)",
        "rmse_gwh": "RMSE (GWh)",
        "wape_pct": "WAPE (%)",
        "model_a": "Modelo A",
        "model_b": "Modelo B",
        "mean_diff": "Diferencia media",
        "ci95_low": "IC 95% inferior",
        "ci95_high": "IC 95% superior",
        "a_wins_counties": "Condados ganados por A",
        "n_counties": "Número de condados",
        "mean": "Media",
        "std": "Desviación estándar",
    }
    if locale() != "es":
        return frame.copy()
    result = frame.copy()
    for column in ("status", "criticality", "metric", "unit", "reason"):
        if column in result:
            result[column] = result[column].map(
                lambda value: value_label(value) if isinstance(value, str) else value
            )
    if "period_month" in result:
        from lib.i18n import month_label

        result["period_month"] = result["period_month"].map(
            lambda value: month_label(pd.Timestamp(value))
        )
    result = result.rename(columns={**labels, **_OPERATION_LABELS})
    result.index = result.index.rename(labels.get(result.index.name, result.index.name))
    return result


def layout(fig: go.Figure, title: str | None = None, height: int = 420) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 15}} if title else None,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=FONT,
        height=height,
        margin={"l": 10, "r": 10, "t": 50 if title else 10, "b": 10},
        legend={"orientation": "h", "y": -0.15, "x": 0},
        hoverlabel={"bgcolor": "white"},
        separators=",." if locale() == "es" else ".,",
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False)
    return fig


def county_choropleth(
    values: pd.DataFrame,
    geojson: dict,
    value_col: str,
    label: str,
    *,
    log_scale: bool = True,
    scale: list[str] | None = None,
    title: str | None = None,
) -> go.Figure:
    """2D county map; `values` needs county_fips, county_name and `value_col`."""
    df = values.copy()
    color = value_col
    if log_scale:
        df["_log"] = np.log10(df[value_col].clip(lower=1e-3))
        color = "_log"
    fig = px.choropleth(
        df,
        geojson=geojson,
        locations="county_fips",
        featureidkey="properties.CENSUS_GEOID",
        color=color,
        color_continuous_scale=scale or MAP_SCALE,
        hover_name="county_name",
        hover_data={value_col: ":,.1f", "county_fips": False, color: False},
        labels={value_col: label},
    )
    if log_scale:
        lo, hi = np.floor(df["_log"].min()), np.ceil(df["_log"].max())
        ticks = np.arange(lo, hi + 1)
        fig.update_coloraxes(
            colorbar_tickvals=ticks,
            colorbar_ticktext=[f"{10**t:,.0f}" for t in ticks],
            colorbar_title_text=f"{label}<br>(log)",
        )
    else:
        fig.update_coloraxes(colorbar_title_text=label)
    fig.update_geos(fitbounds="locations", visible=False, bgcolor="white")
    fig.update_traces(marker_line_color="white", marker_line_width=0.7)
    return layout(fig, title, height=560)


def _monthly_hover(fig: go.Figure) -> None:
    """Use numeric month ticks and localized hover nouns to avoid English date names."""
    fig.update_xaxes(title_text=tr("Month", "Mes"), tickformat="%m/%Y")
    for trace in fig.data:
        trace.hovertemplate = (
            tr("Month", "Mes")
            + ": %{x|%m/%Y}<br>"
            + tr("Demand", "Demanda")
            + ": %{y:,.1f} GWh<extra>%{fullData.name}</extra>"
        )


def history_forecast_lines(
    history: pd.DataFrame,
    forecasts: pd.DataFrame | None,
    *,
    title: str | None = None,
    y_label: str = "GWh / month",
) -> go.Figure:
    """Solid line for actuals; dashed lines per model for predictions (clearly distinct)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history["period_month"],
            y=history["value"],
            name=tr("Historical (CEC)", "Histórico (CEC)"),
            mode="lines",
            line={"color": SLATE, "width": 2},
        )
    )
    if forecasts is not None and len(forecasts):
        for model, grp in forecasts.groupby("model", sort=False):
            grp = grp.sort_values("period_month")
            fig.add_trace(
                go.Scatter(
                    x=grp["period_month"],
                    y=grp["value"],
                    mode="lines+markers",
                    name=tr(
                        "Predicted - {model}", "Predicción - {model}", model=model_label(model)
                    ),
                    line={"color": MODEL_COLORS.get(model, PEACH), "width": 2, "dash": "dash"},
                    marker={"size": 5},
                )
            )
    fig.update_yaxes(
        title_text=tr("GWh / month", "GWh / mes") if y_label == "GWh / month" else y_label
    )
    _monthly_hover(fig)
    return layout(fig, title)


def backtest_lines(backtest: pd.DataFrame, models: list[str], title: str | None = None):
    """Test-period one-step-ahead predictions vs actuals for one series."""
    fig = go.Figure()
    actual = backtest.drop_duplicates("period_month").sort_values("period_month")
    fig.add_trace(
        go.Scatter(
            x=actual["period_month"],
            y=actual["actual_gwh"],
            name=tr("Actual", "Real"),
            line={"color": SLATE, "width": 2},
        )
    )
    for m in models:
        grp = backtest[backtest.model == m].sort_values("period_month")
        fig.add_trace(
            go.Scatter(
                x=grp["period_month"],
                y=grp["predicted_gwh"],
                name=model_label(m),
                line={"color": MODEL_COLORS.get(m, PEACH), "dash": "dot"},
            )
        )
    fig.update_yaxes(title_text=tr("GWh / month", "GWh / mes"))
    _monthly_hover(fig)
    return layout(fig, title, height=360)


def metric_bars(df: pd.DataFrame, x: str, y: str, color: str, title: str | None = None):
    fig = px.bar(
        df,
        x=x,
        y=y,
        color=color,
        barmode="group",
        color_discrete_map={k: MODEL_COLORS.get(k, PEACH) for k in df[color].unique()},
        labels={
            y: tr(
                y.replace("_", " "),
                {
                    "smape_pct": "sMAPE (%)",
                    "mae_gwh": "MAE (GWh)",
                    "rmse_gwh": "RMSE (GWh)",
                    "wape_pct": "WAPE (%)",
                }.get(y, y.replace("_", " ")),
            ),
            x: tr("", "Región") if x == "region" else "",
            color: tr("Model", "Modelo"),
        },
    )
    for trace in fig.data:
        original = trace.name
        trace.name = model_label(original)
        if trace.hovertemplate:
            trace.hovertemplate = trace.hovertemplate.replace(f"{original}<", f"{trace.name}<")
    return layout(fig, title, height=380)


def federation_diagram(clients: pd.DataFrame, best_round: int | None = None) -> go.Figure:
    """Hub-and-spoke view: regional clients around the FedAvg coordinator.

    `clients` needs region_label and n_train_rows.
    """
    n = len(clients)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
    xs, ys = np.cos(angles), np.sin(angles)
    fig = go.Figure()
    for x, y in zip(xs, ys, strict=True):
        fig.add_trace(
            go.Scatter(
                x=[0, x],
                y=[0, y],
                mode="lines",
                hoverinfo="skip",
                line={"color": "#C9D8EE", "width": 3},
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            showlegend=False,
            marker={"size": 46, "color": GREEN, "line": {"color": "white", "width": 2}},
            text=clients["region_label"],
            textposition="bottom center",
            customdata=clients["n_train_rows"],
            hovertemplate=tr(
                "%{text}<br>%{customdata:,} local training rows<extra></extra>",
                "%{text}<br>%{customdata:,} filas de entrenamiento local<extra></extra>",
            ),
        )
    )
    label = tr("Global model<br>(FedAvg)", "Modelo global<br>(FedAvg)") + (
        tr("<br>best round {round}", "<br>mejor ronda {round}", round=best_round)
        if best_round
        else ""
    )
    fig.add_trace(
        go.Scatter(
            x=[0],
            y=[0],
            mode="markers+text",
            showlegend=False,
            text=[label],
            textposition="middle center",
            textfont={"size": 11},
            marker={"size": 110, "color": "#DCE8F8", "line": {"color": BLUE, "width": 2}},
            hoverinfo="skip",
        )
    )
    fig.update_xaxes(visible=False, range=[-1.6, 1.6])
    fig.update_yaxes(visible=False, range=[-1.6, 1.5], scaleanchor="x")
    return layout(fig, None, height=430)


def rounds_chart(rounds: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rounds["round"],
            y=rounds["train_loss"],
            name=tr("Client train loss", "Pérdida de entrenamiento de clientes"),
            line={"color": LAVENDER},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rounds["round"],
            y=rounds["val_loss"],
            name=tr(
                "Client validation loss (aggregated)",
                "Pérdida de validación de clientes (agregada)",
            ),
            line={"color": BLUE},
        )
    )
    best = rounds[rounds["is_best_round"]]
    if len(best):
        fig.add_trace(
            go.Scatter(
                x=best["round"],
                y=best["val_loss"],
                mode="markers",
                name=tr("Selected round", "Ronda seleccionada"),
                marker={"size": 12, "color": GREEN, "symbol": "star"},
            )
        )
    for trace in fig.data:
        trace.hovertemplate = (
            tr("Round", "Ronda")
            + ": %{x}<br>"
            + tr("Loss", "Pérdida")
            + ": %{y}<extra>%{fullData.name}</extra>"
        )
    fig.update_xaxes(title_text=tr("Communication round", "Ronda de comunicación"))
    fig.update_yaxes(
        title_text=tr("MSE (log-change target)", "MSE (objetivo de cambio logarítmico)"), type="log"
    )
    return layout(fig, tr("FedAvg training rounds", "Rondas de entrenamiento FedAvg"), height=380)


def scenario_map(
    coverage: pd.DataFrame,
    geojson: dict,
    centers: pd.DataFrame,
    incidents: pd.DataFrame | None = None,
    title: str | None = None,
) -> go.Figure:
    """County response-time choropleth with incidents and service-center markers."""
    fig = county_choropleth(
        coverage,
        geojson,
        "avg_response_min",
        tr("Avg response (min)", "Respuesta media (min)"),
        log_scale=False,
        scale=COVERAGE_SCALE,
        title=title,
    )
    if incidents is not None and len(incidents):
        fig.add_trace(
            go.Scattergeo(
                lat=incidents["lat"],
                lon=incidents["lon"],
                mode="markers",
                name=tr("Incidents (sample)", "Incidentes (muestra)"),
                marker={"size": 3, "color": "#94A3B8", "opacity": 0.35},
                hoverinfo="skip",
            )
        )
    styles = {
        "existing": (tr("Existing center", "Centro existente"), "#475569", "square", 9),
        "candidate": (tr("Candidate site", "Sitio candidato"), "#C4B5FD", "circle-open", 8),
        "selected": (
            tr("Recommended new center", "Nuevo centro recomendado"),
            "#16A34A",
            "star",
            15,
        ),
    }
    for kind, (name, color, symbol, size) in styles.items():
        sub = centers[centers["marker_kind"] == kind]
        if len(sub):
            fig.add_trace(
                go.Scattergeo(
                    lat=sub["lat"],
                    lon=sub["lon"],
                    mode="markers",
                    name=name,
                    marker={
                        "size": size,
                        "color": color,
                        "symbol": symbol,
                        "line": {"color": "white", "width": 1},
                    },
                    text=sub["hover"],
                    hoverinfo="text",
                )
            )
    fig.update_layout(legend={"orientation": "h", "y": -0.05})
    return fig


def contribution_bars(rec: pd.Series, factors: list[str]) -> go.Figure:
    vals = [float(rec[f"contrib_{f}"]) for f in factors]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=[tr(f.replace("_", " "), _OPERATION_LABELS.get(f, f)) for f in factors],
            orientation="h",
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            marker_color=[BLUE, TEAL, LAVENDER, PEACH, GREEN, GRAY][: len(factors)],
        )
    )
    fig.update_xaxes(
        title_text=tr("Weighted contribution to score", "Contribución ponderada a la puntuación")
    )
    return layout(
        fig,
        tr(
            "Why {center} ({county})",
            "Motivos: {center} ({county})",
            center=rec["center_id"],
            county=rec["county_name"].title(),
        ),
        height=320,
    )
