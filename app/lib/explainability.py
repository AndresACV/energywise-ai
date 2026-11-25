"""Pure data helpers for the Understanding forecasts (explainability) page.

All functions operate on DataFrames read from existing Gold tables without training
models or making remote calls, so they are fast and directly unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lib.i18n import locale, tr

LAGS: tuple[int, ...] = (1, 2, 3, 6, 12, 13, 24)
MONTH_NAMES = {
    "en": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "es": ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"),
}


@dataclass(frozen=True)
class ForecastWalkthrough:
    """Real historical inputs and target-month outputs for one county and month."""

    window: pd.DataFrame  # period_month, total_gwh, roll_mean12
    lag_points: pd.DataFrame  # lag, label, period_month, total_gwh
    feature_table: pd.DataFrame  # localized Input / Value / Role columns
    baseline_gwh: float | None
    predicted_gwh: float | None
    actual_gwh: float | None
    adjustment_gwh: float | None
    adjustment_pct: float | None


def build_walkthrough(
    county_history: pd.DataFrame,
    target_month: pd.Timestamp,
    *,
    predicted_gwh: float | None,
    actual_gwh: float | None,
) -> ForecastWalkthrough:
    """Extract the exact 24-month history window and model inputs before `target_month`."""
    hist = (
        county_history[["period_month", "total_gwh"]]
        .copy()
        .assign(period_month=lambda d: pd.to_datetime(d["period_month"]))
        .sort_values("period_month")
        .drop_duplicates("period_month")
        .reset_index(drop=True)
    )
    hist["roll_mean12"] = hist["total_gwh"].rolling(12, min_periods=3).mean()

    start = target_month - pd.DateOffset(months=24)
    prior = hist[(hist["period_month"] >= start) & (hist["period_month"] < target_month)].copy()
    by_month = hist.set_index("period_month")["total_gwh"]

    lag_rows = []
    for lag in LAGS:
        lag_date = target_month - pd.DateOffset(months=lag)
        if lag_date in by_month.index:
            lag_rows.append(
                {
                    "lag": lag,
                    "label": f"t-{lag}"
                    + (tr(" (baseline)", " (base)") if lag == 12 else ""),
                    "period_month": lag_date,
                    "total_gwh": float(by_month.loc[lag_date]),
                }
            )
    lag_points = pd.DataFrame(lag_rows)

    def _lag_val(lag: int) -> float | None:
        d = target_month - pd.DateOffset(months=lag)
        return float(by_month.loc[d]) if d in by_month.index else None

    lag1 = _lag_val(1)
    lag12 = _lag_val(12)
    lag13 = _lag_val(13)
    lag24 = _lag_val(24)

    last3 = prior.tail(3)["total_gwh"]
    last12 = prior.tail(12)["total_gwh"]
    roll3 = float(last3.mean()) if len(last3) else None
    roll12 = float(last12.mean()) if len(last12) else None
    yoy_lag1_pct = (
        ((lag1 - lag13) / lag13) * 100.0 if (lag1 is not None and lag13 and lag13 > 0) else None
    )
    prev_yoy_pct = (
        ((lag12 - lag24) / lag24) * 100.0 if (lag12 is not None and lag24 and lag24 > 0) else None
    )
    m_num = target_month.month
    month_sin = float(np.sin(2.0 * np.pi * m_num / 12.0))
    month_cos = float(np.cos(2.0 * np.pi * m_num / 12.0))
    m_name = MONTH_NAMES[locale()][m_num - 1]

    def _fmt_gwh(v: float | None) -> str:
        return f"{v:,.1f} GWh" if v is not None else "—"

    def _fmt_pct(v: float | None) -> str:
        return f"{v:+.1f}%" if v is not None else "—"

    col_in = tr("Input", "Entrada")
    col_val = tr("Value", "Valor")
    col_role = tr("Role", "Función")
    feature_rows = [
        {
            col_in: tr("Same month last year (t-12)", "Mismo mes año anterior (t-12)"),
            col_val: _fmt_gwh(lag12),
            col_role: tr("Seasonal-naive anchor", "Base estacional ingenua"),
        },
        {
            col_in: tr("Previous month (t-1)", "Mes anterior (t-1)"),
            col_val: _fmt_gwh(lag1),
            col_role: tr("Most recent demand level", "Nivel de demanda más reciente"),
        },
        {
            col_in: tr(
                "Recent YoY change (t-1 vs t-13)",
                "Cambio interanual reciente (t-1 vs t-13)",
            ),
            col_val: _fmt_pct(yoy_lag1_pct),
            col_role: tr("Short-term growth/drop momentum", "Impulso reciente de subida o baja"),
        },
        {
            col_in: tr(
                "Prior-year YoY change (t-12 vs t-24)",
                "Cambio interanual previo (t-12 vs t-24)",
            ),
            col_val: _fmt_pct(prev_yoy_pct),
            col_role: tr(
                "Last year's trend for this month",
                "Tendencia del año pasado en este mes",
            ),
        },
        {
            col_in: tr("3-month rolling average", "Promedio móvil de 3 meses"),
            col_val: _fmt_gwh(roll3),
            col_role: tr("Recent seasonal quarter level", "Nivel del trimestre reciente"),
        },
        {
            col_in: tr("12-month rolling average", "Promedio móvil de 12 meses"),
            col_val: _fmt_gwh(roll12),
            col_role: tr("Full-year demand baseline", "Nivel anual de demanda"),
        },
        {
            col_in: tr(
                "Calendar encoding ({month})",
                "Codificación del mes ({month})",
                month=m_name,
            ),
            col_val: f"sin={month_sin:+.2f}, cos={month_cos:+.2f}",
            col_role: tr("Cyclical month-of-year position", "Posición cíclica dentro del año"),
        },
    ]

    adj_gwh = predicted_gwh - lag12 if (predicted_gwh is not None and lag12 is not None) else None
    adj_pct = (adj_gwh / lag12) * 100.0 if (adj_gwh is not None and lag12 and lag12 > 0) else None

    return ForecastWalkthrough(
        window=prior,
        lag_points=lag_points,
        feature_table=pd.DataFrame(feature_rows),
        baseline_gwh=lag12,
        predicted_gwh=predicted_gwh,
        actual_gwh=actual_gwh,
        adjustment_gwh=adj_gwh,
        adjustment_pct=adj_pct,
    )


def seasonality_profile(county_history: pd.DataFrame) -> pd.DataFrame:
    """Average, min and max monthly consumption by calendar month (Jan-Dec)."""
    df = county_history.copy()
    df["period_month"] = pd.to_datetime(df["period_month"])
    df["month_num"] = df["period_month"].dt.month
    agg = (
        df.groupby("month_num", as_index=False)["total_gwh"]
        .agg(mean_gwh="mean", min_gwh="min", max_gwh="max")
        .sort_values("month_num")
    )
    names = MONTH_NAMES[locale()]
    agg["month_label"] = agg["month_num"].map(lambda m: names[int(m) - 1])
    return agg


def county_scale_sample(all_history: pd.DataFrame, selected_county: str) -> pd.DataFrame:
    """Top 3 largest + selected county + 3 smallest counties in the latest full year."""
    df = all_history.copy()
    latest_year = int(df["year"].max())
    annual = (
        df[df["year"] == latest_year]
        .groupby("county_name", as_index=False)["total_gwh"]
        .sum()
        .sort_values("total_gwh", ascending=False)
    )
    top3 = annual.head(3)
    bot3 = annual.tail(3)
    sel = annual[annual["county_name"] == selected_county]
    sample = (
        pd.concat([top3, sel, bot3], ignore_index=True)
        .drop_duplicates("county_name")
        .sort_values("total_gwh", ascending=True)
        .reset_index(drop=True)
    )
    sample["label"] = sample["county_name"].str.title()
    sample["is_selected"] = sample["county_name"] == selected_county
    sample["year"] = latest_year
    return sample


def error_summary(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, sMAPE (%) and WAPE (%) for one series."""
    err = predicted - actual
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = np.abs(actual) + np.abs(predicted)
    smape = float(np.mean(np.where(denom > 0, 200.0 * abs_err / denom, 0.0)))
    total_actual = float(np.sum(np.abs(actual)))
    wape = float(100.0 * np.sum(abs_err) / total_actual) if total_actual > 0 else 0.0
    return {"mae_gwh": mae, "rmse_gwh": rmse, "smape_pct": smape, "wape_pct": wape}


def county_test_residuals(
    backtest: pd.DataFrame, county_name: str, model: str
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    """Monthly signed errors (predicted - actual) for `model` vs `seasonal_naive`."""
    sub = backtest[backtest["county_name"] == county_name].copy()
    sub["period_month"] = pd.to_datetime(sub["period_month"])
    m_df = sub[sub["model"] == model].sort_values("period_month")
    b_df = sub[sub["model"] == "seasonal_naive"].sort_values("period_month")
    merged = m_df[["period_month", "actual_gwh", "predicted_gwh"]].rename(
        columns={"predicted_gwh": "model_pred"}
    )
    merged = merged.merge(
        b_df[["period_month", "predicted_gwh"]].rename(columns={"predicted_gwh": "baseline_pred"}),
        on="period_month",
        how="inner",
    )
    merged["model_err"] = merged["model_pred"] - merged["actual_gwh"]
    merged["baseline_err"] = merged["baseline_pred"] - merged["actual_gwh"]
    if merged.empty:
        empty = {"mae_gwh": 0.0, "rmse_gwh": 0.0, "smape_pct": 0.0, "wape_pct": 0.0}
        return merged, empty, empty
    m_stats = error_summary(merged["actual_gwh"].to_numpy(), merged["model_pred"].to_numpy())
    b_stats = error_summary(merged["actual_gwh"].to_numpy(), merged["baseline_pred"].to_numpy())
    return merged, m_stats, b_stats
