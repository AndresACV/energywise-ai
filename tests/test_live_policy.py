"""Complete-snapshot eligibility and chronological evaluation partition contracts."""

import numpy as np
import pandas as pd
import pytest

from energywise.common.counties import COUNTY_FIPS
from energywise.forecasting.baselines import seasonal_naive
from energywise.forecasting.features import build_feature_frame, county_levels
from energywise.forecasting.live_policy import plan_live_evaluation


def gold(months=40):
    return pd.DataFrame(
        [
            (fips, name, month, float(100 + i))
            for name, fips in COUNTY_FIPS.items()
            for i, month in enumerate(pd.date_range("2020-01-01", periods=months, freq="MS"))
        ],
        columns=["county_fips", "county_name", "period_month", "total_gwh"],
    )


def test_bootstrap_acknowledges_without_fitting_and_preserves_input():
    snapshot = gold(2).sample(frac=1, random_state=0)
    original = snapshot.copy(deep=True)
    plan = plan_live_evaluation(snapshot, None)
    assert plan.status == "bootstrap"
    assert plan.acknowledged_watermark is None
    assert plan.next_watermark == pd.Timestamp("2020-02-01")
    assert plan.split is None
    assert plan.test_months == ()
    pd.testing.assert_frame_equal(snapshot, original)


@pytest.mark.parametrize("watermark", ["2023-04-01", "2023-05-01"])
def test_same_or_older_end_never_retrains(watermark):
    plan = plan_live_evaluation(gold(), watermark)
    assert plan.status == "unchanged"
    assert plan.next_watermark == pd.Timestamp(watermark)
    assert plan.split is None


def test_all_incoming_months_held_out_with_earlier_year_validation():
    snapshot = gold(52)
    plan = plan_live_evaluation(snapshot, "2023-01-01")
    assert plan.status == "eligible"
    assert plan.acknowledged_watermark == pd.Timestamp("2023-01-01")
    assert plan.next_watermark == pd.Timestamp("2024-04-01")
    assert plan.test_months == tuple(pd.date_range("2023-02-01", "2024-04-01", freq="MS"))
    assert plan.split.train_end == "2022-01-01"
    assert plan.split.val_end == "2023-01-01"
    assert plan.split.test_end == "2024-04-01"
    frame = build_feature_frame(snapshot, county_levels(snapshot, plan.split.train_end))
    labels = plan.split.label(frame.period_month)
    assert (labels == "train").sum() == 58
    assert (labels == "val").sum() == 12 * 58
    assert (labels == "test").sum() == 15 * 58
    test = frame[labels == "test"]
    history = snapshot.set_index(["county_fips", "period_month"]).total_gwh
    expected = [
        history[(row.county_fips, row.period_month - pd.DateOffset(months=12))]
        for row in test.itertuples()
    ]
    np.testing.assert_allclose(seasonal_naive(test), expected)


def test_minimum_feature_history_boundary():
    short = plan_live_evaluation(gold(37), "2022-12-01")
    assert short.status == "insufficient_history"
    assert short.next_watermark == pd.Timestamp("2022-12-01")
    assert short.split is None
    assert plan_live_evaluation(gold(38), "2023-01-01").status == "eligible"


@pytest.mark.parametrize("location", ["2020-01-01", "2021-06-01", "2023-04-01"])
def test_incomplete_month_rejects_entire_snapshot_without_acknowledgment(location):
    snapshot = gold()
    index = snapshot.index[snapshot.period_month.eq(location)][0]
    plan = plan_live_evaluation(snapshot.drop(index), "2023-01-01")
    assert plan.status == "incomplete"
    assert plan.next_watermark == pd.Timestamp("2023-01-01")
    assert plan.split is None


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf, "bad"])
def test_invalid_values_do_not_advance_watermark(value):
    snapshot = gold().astype({"total_gwh": object})
    snapshot.loc[0, "total_gwh"] = value
    plan = plan_live_evaluation(snapshot, "2023-01-01")
    assert plan.status == "invalid"
    assert plan.next_watermark == pd.Timestamp("2023-01-01")


def test_duplicate_county_month_is_invalid_even_with_58_distinct_fips():
    snapshot = gold()
    plan = plan_live_evaluation(pd.concat([snapshot, snapshot.iloc[[0]]]), None)
    assert plan.status == "invalid"
    assert plan.next_watermark is None


@pytest.mark.parametrize(
    "month", ["2020-01-02", "2020-01-01 01:00", "bad", None, "2020-01-01T00:00:00Z"]
)
def test_only_timezone_naive_canonical_month_starts_are_accepted(month):
    snapshot = gold().astype({"period_month": object})
    snapshot.loc[0, "period_month"] = month
    assert plan_live_evaluation(snapshot, None).status == "invalid"


def test_missing_whole_month_is_incomplete():
    snapshot = gold()
    snapshot = snapshot[~snapshot.period_month.eq("2021-06-01")]
    assert plan_live_evaluation(snapshot, None).status == "incomplete"


def test_foreign_county_or_inconsistent_name_is_invalid():
    snapshot = gold()
    snapshot.loc[0, "county_fips"] = "99999"
    assert plan_live_evaluation(snapshot, None).status == "invalid"
    snapshot = gold()
    snapshot.loc[0, "county_name"] = "WRONG"
    assert plan_live_evaluation(snapshot, None).status == "invalid"


@pytest.mark.parametrize("watermark", ["bad", "2023-01-02", "2023-01-01T00:00:00Z"])
def test_invalid_watermark_is_not_silently_bootstrapped(watermark):
    assert plan_live_evaluation(gold(), watermark).status == "invalid"


def test_reconstructed_history_must_include_prior_watermark():
    plan = plan_live_evaluation(gold(), "2019-12-01")
    assert plan.status == "insufficient_history"
    assert plan.next_watermark == pd.Timestamp("2019-12-01")


@pytest.mark.parametrize(
    "snapshot", [pd.DataFrame(), gold().iloc[:0], gold().drop(columns="total_gwh")]
)
def test_empty_or_missing_schema_is_invalid(snapshot):
    assert plan_live_evaluation(snapshot, None).status == "invalid"


def test_numeric_strings_are_not_valid_model_inputs():
    snapshot = gold()
    snapshot["total_gwh"] = snapshot.total_gwh.astype(str)
    assert plan_live_evaluation(snapshot, None).status == "invalid"
