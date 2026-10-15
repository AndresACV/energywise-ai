"""Supervised monthly features for one-step-ahead county demand forecasting.

Target and scaling (all per county, fitted on the training window only):

    z_t      = log(total_gwh_t) - level_c       level_c = mean log(total_gwh) in training months
    target_t = z_t - z_{t-12}                   seasonal (year-over-year) log change

The model therefore learns *deviations from same-month-last-year*, which makes the
seasonal-naive forecast (target = 0) its natural reference point and keeps inputs on a
common scale across counties whose consumption differs by ~4 orders of magnitude. That
common scale is what lets FedAvg average parameters across very different regions.

Only lagged values are used as inputs, so a row for month t never sees data from t.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energywise.common.regions import REGION_OF_COUNTY

LAGS: tuple[int, ...] = (1, 2, 3, 6, 12, 13, 24)

FEATURE_COLUMNS: tuple[str, ...] = (
    "lag1",
    "lag2",
    "lag3",
    "lag6",
    "lag12",
    "lag13",
    "lag24",
    "yoy_lag1",  # z_{t-1} - z_{t-13}: most recent observed year-over-year change
    "yoy_mean3",  # mean year-over-year change over the last 3 observed months
    "seasonal_prev_yoy",  # z_{t-12} - z_{t-24}: last year's change for the target month
    "roll_mean3",
    "roll_mean12",
    "month_sin",
    "month_cos",
)


@dataclass(frozen=True)
class SplitConfig:
    """Chronological split on the *target* month (inclusive bounds)."""

    train_end: str = "2020-12-01"
    val_end: str = "2022-12-01"
    test_end: str = "2024-12-01"

    def label(self, month: pd.Series) -> pd.Series:
        m = pd.to_datetime(month)
        out = pd.Series("excluded", index=m.index, dtype=object)
        out[m <= pd.Timestamp(self.test_end)] = "test"
        out[m <= pd.Timestamp(self.val_end)] = "val"
        out[m <= pd.Timestamp(self.train_end)] = "train"
        return out


def county_levels(gold: pd.DataFrame, train_end: str) -> pd.Series:
    """Per-county mean log consumption over months <= train_end (no future leakage)."""
    hist = gold[pd.to_datetime(gold["period_month"]) <= pd.Timestamp(train_end)]
    return np.log(hist.groupby("county_fips")["total_gwh"].mean()).rename("level")


def build_feature_frame(
    gold: pd.DataFrame, levels: pd.Series, *, require_target: bool = True
) -> pd.DataFrame:
    """One row per county x target month with lag features, target and identifiers.

    Rows whose lags are unavailable (first 24 months per county) are dropped. With
    `require_target=False`, future rows (unknown consumption) are kept for forecasting.
    """
    df = gold.loc[:, ["county_fips", "county_name", "period_month", "total_gwh"]].copy()
    df["period_month"] = pd.to_datetime(df["period_month"])
    df = df.sort_values(["county_fips", "period_month"]).reset_index(drop=True)
    missing = sorted(set(df["county_fips"]) - set(levels.index))
    if missing:
        raise ValueError(f"No training level for counties {missing}")
    df["level"] = df["county_fips"].map(levels)
    df["z"] = np.log(df["total_gwh"]) - df["level"]

    g = df.groupby("county_fips", sort=False)["z"]
    for lag in LAGS:
        df[f"lag{lag}"] = g.shift(lag)
    df["yoy_lag1"] = df["lag1"] - df["lag13"]
    lag14 = g.shift(14)
    lag15 = g.shift(15)
    df["yoy_mean3"] = (df["yoy_lag1"] + (df["lag2"] - lag14) + (df["lag3"] - lag15)) / 3.0
    df["seasonal_prev_yoy"] = df["lag12"] - df["lag24"]
    df["roll_mean3"] = df[["lag1", "lag2", "lag3"]].mean(axis=1)
    df["roll_mean12"] = g.transform(lambda s: s.shift(1).rolling(12).mean())
    month = df["period_month"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    df["target"] = df["z"] - df["lag12"]
    df["region"] = df["county_name"].map(REGION_OF_COUNTY)
    needed = list(FEATURE_COLUMNS) + (["target"] if require_target else [])
    return df.dropna(subset=needed).reset_index(drop=True)


def to_gwh(frame: pd.DataFrame, predicted_target: np.ndarray) -> np.ndarray:
    """Invert the target transform: GWh = exp(level + lag12 + predicted target)."""
    return np.exp(frame["level"].to_numpy() + frame["lag12"].to_numpy() + predicted_target)


def feature_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = frame.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    y = frame["target"].to_numpy(dtype=np.float32)
    return x, y
