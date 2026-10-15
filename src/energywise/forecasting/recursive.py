"""Recursive multi-step forecasting on monthly data (horizons 1..H months)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from energywise.forecasting.features import build_feature_frame, to_gwh

PredictFn = Callable[[pd.DataFrame], np.ndarray]  # feature frame -> predicted target


def recursive_forecast(
    gold: pd.DataFrame,
    levels: pd.Series,
    predict_target: PredictFn,
    horizon: int = 12,
) -> pd.DataFrame:
    """Forecast `horizon` months past each county's last observed month.

    Each step appends the previous step's predictions to the history, so horizon h uses
    h-1 predicted values as lags (standard recursive strategy; errors compound with h).
    """
    hist = gold.loc[:, ["county_fips", "county_name", "period_month", "total_gwh"]].copy()
    hist["period_month"] = pd.to_datetime(hist["period_month"])
    origin = hist.groupby("county_fips")["period_month"].max().rename("forecast_origin")
    out = []
    for h in range(1, horizon + 1):
        nxt = origin.reset_index()
        nxt["period_month"] = nxt["forecast_origin"] + pd.DateOffset(months=h)
        names = hist.drop_duplicates("county_fips").set_index("county_fips")["county_name"]
        nxt["county_name"] = nxt["county_fips"].map(names)
        nxt["total_gwh"] = np.nan
        frame = build_feature_frame(
            pd.concat([hist, nxt.drop(columns="forecast_origin")], ignore_index=True),
            levels,
            require_target=False,
        )
        step = frame[frame["period_month"].isin(nxt["period_month"]) & frame["target"].isna()]
        step = step.merge(nxt[["county_fips", "period_month"]], on=["county_fips", "period_month"])
        pred = to_gwh(step, predict_target(step))
        res = step[["county_fips", "county_name", "region", "period_month"]].copy()
        res["predicted_gwh"] = pred
        res["horizon_months"] = h
        out.append(res)
        hist = pd.concat(
            [hist, res[["county_fips", "county_name", "period_month"]].assign(total_gwh=pred)],
            ignore_index=True,
        )
    result = pd.concat(out, ignore_index=True)
    return result.merge(origin.reset_index(), on="county_fips")
