"""Pure period comparisons for the historical-replay overview."""

import pandas as pd


def period_label(start: pd.Timestamp, end: pd.Timestamp) -> str:
    return f"{start:%b %Y} - {end:%b %Y}"


def _complete_window(frame: pd.DataFrame, expected: pd.MultiIndex, column: str) -> bool:
    indexed = frame.set_index(["county_fips", "period_month"])[column]
    return bool(
        len(expected) > 0
        and indexed.index.is_unique
        and len(indexed) == len(expected)
        and expected.isin(indexed.index).all()
        and indexed.notna().all()
        and indexed.abs().lt(float("inf")).all()
    )


def complete_forecast(history: pd.DataFrame, forecasts: pd.DataFrame) -> bool:
    """Require twelve finite predictions per county in the selected historical scope.

    Deriving the population from history prevents a missing county's predictions
    from silently shrinking a statewide or regional forecast total.
    """
    if forecasts.empty or forecasts.sim_clock.isna().any() or forecasts.sim_clock.nunique() != 1:
        return False
    origin = forecasts.sim_clock.iloc[0]
    after = pd.date_range(start=origin + pd.DateOffset(months=1), periods=12, freq="MS")
    expected = pd.MultiIndex.from_product([history.county_fips.unique(), after])
    return _complete_window(forecasts, expected, "predicted_gwh")


def replay_delta(history: pd.DataFrame, forecasts: pd.DataFrame) -> str | None:
    """Compare a complete replay horizon with the selected counties' trailing actuals.

    Missing, duplicated, nonfinite, zero-baseline or partial windows produce no
    percentage rather than silently treating unavailable measurements as zero.
    """
    if not complete_forecast(history, forecasts):
        return None
    origin = forecasts.sim_clock.iloc[0]
    before = pd.date_range(end=origin, periods=12, freq="MS")
    baseline = history[history.period_month.isin(before)]
    expected = pd.MultiIndex.from_product([history.county_fips.unique(), before])
    if not _complete_window(baseline, expected, "total_gwh"):
        return None
    total = baseline.total_gwh.sum()
    if total <= 0:
        return None
    delta = 100 * (forecasts.predicted_gwh.sum() / total - 1)
    return f"{delta:+.1f}% vs trailing actuals ({period_label(before[0], before[-1])})"
