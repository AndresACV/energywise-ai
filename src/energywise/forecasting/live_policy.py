"""Pure eligibility policy for reconstructed live Gold snapshots.

This module never fits a model or acknowledges an evaluation. Callers persist
``next_watermark`` on bootstrap, or only after successful eligible evaluation.
Incomplete snapshots (including incomplete tails) are rejected in their entirety.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd

from energywise.common.counties import COUNTY_FIPS
from energywise.forecasting.features import LAGS, SplitConfig

LiveStatus = Literal[
    "invalid", "incomplete", "bootstrap", "unchanged", "insufficient_history", "eligible"
]


@dataclass(frozen=True)
class LiveEvaluationPlan:
    """Typed decision; no split means no candidate fitting is authorized.

    ``acknowledged_watermark`` is the unchanged caller-provided state, not a
    claim that this snapshot was processed. ``next_watermark`` is a proposal.
    The split holds out ALL incoming complete months, without a truncation cap.
    Both candidate and seasonal-naive must score the same one-step test rows:
    lagged actual observations may include earlier test months, but fitting and
    model selection must use only train and validation respectively. This is
    rolling one-step evaluation, not recursive multi-step forecasting or refitting.
    """

    status: LiveStatus
    reason: str
    acknowledged_watermark: pd.Timestamp | None
    next_watermark: pd.Timestamp | None
    split: SplitConfig | None = None
    test_months: tuple[pd.Timestamp, ...] = ()


def _month(value: object) -> pd.Timestamp:
    if not isinstance(value, (str, date, datetime, np.datetime64, pd.Timestamp)):
        raise ValueError("Month must be a date or timestamp")
    month = pd.Timestamp(value)
    if pd.isna(month) or month.tzinfo is not None:
        raise ValueError("Month must be timezone-naive and non-null")
    if month.day != 1 or month != month.normalize():
        raise ValueError("Month must be a canonical month start")
    return month


def plan_live_evaluation(
    gold: pd.DataFrame, prior_watermark: str | pd.Timestamp | None
) -> LiveEvaluationPlan:
    """Validate a complete 58-county history and plan a leakage-safe split.

    Every observed month must contain exactly the canonical 58 distinct FIPS,
    with matching names, unique keys and finite positive consumption. History
    must be contiguous. No rows are repaired, aggregated, dropped or mutated.
    The first accepted snapshot bootstraps even with short history, without fit.
    A later snapshot needs at least 24 warmup months, one usable train month,
    and the 12 validation months ending at the prior watermark. All history
    earlier than validation remains available to the existing feature builder.
    """
    try:
        prior = None if prior_watermark is None else _month(prior_watermark)
    except (TypeError, ValueError, OverflowError):
        return LiveEvaluationPlan("invalid", "Invalid prior watermark", None, None)

    def reject(status: LiveStatus, reason: str) -> LiveEvaluationPlan:
        return LiveEvaluationPlan(status, reason, prior, prior)

    required = {"county_fips", "county_name", "period_month", "total_gwh"}
    if not required.issubset(gold.columns) or gold.empty or not gold.columns.is_unique:
        return reject("invalid", "Empty snapshot or missing/duplicate required columns")
    frame = gold.loc[:, sorted(required)].copy()
    try:
        frame["period_month"] = frame.period_month.map(_month)
        dtype = frame.total_gwh.dtype
        if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            return reject("invalid", "Consumption must have a numeric dtype")
        values = frame.total_gwh.to_numpy()
        if np.iscomplexobj(values) or not np.isfinite(values).all() or not (values > 0).all():
            return reject("invalid", "Consumption must be finite and positive")
    except (TypeError, ValueError, OverflowError):
        return reject("invalid", "Invalid month or consumption value")
    expected = set(COUNTY_FIPS.values())
    if not frame.county_fips.isin(expected).all():
        return reject("invalid", "Unknown county FIPS")
    if not frame.county_name.map(COUNTY_FIPS).eq(frame.county_fips).all():
        return reject("invalid", "County name and FIPS disagree")
    if frame.duplicated(["county_fips", "period_month"]).any():
        return reject("invalid", "Duplicate county-month key")
    months = pd.DatetimeIndex(frame.period_month.unique()).sort_values()
    if not frame.groupby("period_month").county_fips.nunique().eq(len(expected)).all():
        return reject("incomplete", "Every month must include all 58 counties")
    if not months.equals(pd.date_range(months[0], months[-1], freq="MS")):
        return reject("incomplete", "History contains a missing month")
    latest = months[-1]
    if prior is None:
        return LiveEvaluationPlan("bootstrap", "Initial complete snapshot; no fit", None, latest)
    if latest <= prior:
        return reject("unchanged", "No complete month newer than the watermark")
    incoming = tuple(months[months > prior])
    if prior not in months or len(months[months <= prior]) < max(LAGS) + 1 + 12:
        return reject(
            "insufficient_history", "Need feature warmup, train rows and 12 validation months"
        )
    split = SplitConfig(
        train_end=(prior - pd.DateOffset(months=12)).strftime("%Y-%m-%d"),
        val_end=prior.strftime("%Y-%m-%d"),
        test_end=latest.strftime("%Y-%m-%d"),
    )
    return LiveEvaluationPlan(
        "eligible",
        "New complete months available for rolling one-step evaluation",
        prior,
        latest,
        split,
        incoming,
    )
