"""Forecast accuracy metrics on the original GWh scale."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def smape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Symmetric MAPE in percent (0-200). Pairs where both values are 0 count as 0 error."""
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    denom = np.abs(y) + np.abs(yhat)
    ratio = np.divide(2.0 * np.abs(y - yhat), denom, out=np.zeros_like(denom), where=denom > 0)
    return float(100.0 * np.mean(ratio))


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error (sum |e| / sum |y|), percent."""
    y, yhat = np.asarray(y, dtype=float), np.asarray(yhat, dtype=float)
    return float(100.0 * np.sum(np.abs(y - yhat)) / np.sum(np.abs(y)))


def metric_row(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    return {
        "mae_gwh": mae(y, yhat),
        "rmse_gwh": rmse(y, yhat),
        "smape_pct": smape(y, yhat),
        "wape_pct": wape(y, yhat),
        "n_obs": int(len(y)),
    }


def metrics_by_group(
    predictions: pd.DataFrame,
    group_cols: list[str],
    actual_col: str = "actual_gwh",
    pred_col: str = "predicted_gwh",
) -> pd.DataFrame:
    rows = []
    for key, grp in predictions.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(
            {**dict(zip(group_cols, key, strict=True)),
             **metric_row(grp[actual_col].to_numpy(), grp[pred_col].to_numpy())}
        )  # fmt: skip
    return pd.DataFrame(rows)
