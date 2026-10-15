"""Historical-replay simulation of newly arriving monthly measurements.

Two clocks are kept explicitly separate:

* **simulation clock** (`sim_clock`): the latest *data month* that has "arrived".
  Advancing it by `step_months` releases those months of real CEC history.
* **wall clock** (`wall_clock_utc`): when the job actually ran.

A tick therefore means "pretend `step_months` more months of meter data were published",
not that any real time passed. The source values are real; only their arrival is simulated.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from energywise.forecasting.features import SplitConfig


@dataclass(frozen=True)
class ReplayConfig:
    start_clock: str = "2022-12-01"  # data available before the first tick
    step_months: int = 3  # months released per tick
    retrain_min_new_months: int = 3  # retrain once this many unseen months have arrived
    eval_window_months: int = 12  # most recent months used to compare candidate vs champion
    min_improvement_pct: float = 0.0  # relative sMAPE improvement a candidate needs


def advance(clock: pd.Timestamp, months: int) -> pd.Timestamp:
    return pd.Timestamp(clock) + pd.DateOffset(months=months)


def release(gold: pd.DataFrame, after: pd.Timestamp | None, upto: pd.Timestamp) -> pd.DataFrame:
    """Rows with `after < period_month <= upto` (all history up to `upto` if after is None)."""
    m = pd.to_datetime(gold["period_month"])
    mask = m <= pd.Timestamp(upto)
    if after is not None:
        mask &= m > pd.Timestamp(after)
    return gold.loc[mask].copy()


def merge_arrivals(stream: pd.DataFrame, arrivals: pd.DataFrame) -> pd.DataFrame:
    """Idempotent upsert on (county_fips, period_month): replaying a tick changes nothing."""
    combined = pd.concat([stream, arrivals], ignore_index=True)
    return combined.drop_duplicates(["county_fips", "period_month"], keep="last").sort_values(
        ["county_fips", "period_month"], ignore_index=True
    )


def new_months_since(stream: pd.DataFrame, trained_through: pd.Timestamp | None) -> int:
    """Number of distinct data months in `stream` newer than the champion's training data."""
    months = pd.to_datetime(stream["period_month"]).drop_duplicates()
    if trained_through is None:
        return int(len(months))
    return int((months > pd.Timestamp(trained_through)).sum())


def cycle_split(clock: pd.Timestamp, eval_window_months: int = 12) -> SplitConfig:
    """Chronological split relative to the simulation clock.

    test = the most recent `eval_window_months`, val = the 12 months before that, train = all
    earlier months. The test window is never used for fitting or model selection.
    """
    clock = pd.Timestamp(clock)
    val_end = advance(clock, -eval_window_months)
    train_end = advance(val_end, -12)
    fmt = "%Y-%m-%d"
    return SplitConfig(train_end.strftime(fmt), val_end.strftime(fmt), clock.strftime(fmt))


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    reason: str


def promotion_decision(
    candidate_smape: float, champion_smape: float | None, min_improvement_pct: float = 0.0
) -> PromotionDecision:
    """Promote only if the candidate beats the champion on the same evaluation window."""
    if champion_smape is None:
        return PromotionDecision(True, "no existing champion")
    threshold = champion_smape * (1.0 - min_improvement_pct / 100.0)
    if candidate_smape < threshold:
        return PromotionDecision(
            True, f"candidate sMAPE {candidate_smape:.3f}% < threshold {threshold:.3f}%"
        )
    return PromotionDecision(
        False,
        f"candidate sMAPE {candidate_smape:.3f}% >= threshold {threshold:.3f}% "
        f"(champion {champion_smape:.3f}%): champion kept",
    )
