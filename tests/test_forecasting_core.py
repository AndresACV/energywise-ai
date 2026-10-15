import numpy as np
import pandas as pd
import pytest

from energywise.common.counties import CA_COUNTIES
from energywise.common.regions import REGION_COUNTIES, REGION_OF_COUNTY, REGIONS
from energywise.forecasting.baselines import seasonal_naive
from energywise.forecasting.evaluation import h1_comparisons, metrics_table, paired_bootstrap
from energywise.forecasting.features import (
    FEATURE_COLUMNS,
    SplitConfig,
    build_feature_frame,
    county_levels,
    to_gwh,
)
from energywise.forecasting.metrics import mae, rmse, smape, wape
from energywise.forecasting.recursive import recursive_forecast


def make_gold(counties=("ALAMEDA", "ALPINE", "LOS ANGELES"), start="2008-01-01", months=72):
    rng = np.random.default_rng(0)
    rows = []
    for ci, name in enumerate(counties):
        scale = 10.0 ** (ci + 1)
        for m in pd.date_range(start, periods=months, freq="MS"):
            seasonal = 1 + 0.2 * np.sin(2 * np.pi * m.month / 12)
            rows.append((f"06{ci:03d}", name, m, scale * seasonal * (1 + 0.01 * rng.normal())))
    return pd.DataFrame(rows, columns=["county_fips", "county_name", "period_month", "total_gwh"])


def test_regions_partition_all_counties():
    assert len(REGIONS) == 5
    assert sum(len(c) for c in REGION_COUNTIES.values()) == 58
    assert set(REGION_OF_COUNTY) == set(CA_COUNTIES)


def test_metrics_known_values():
    y, yhat = np.array([10.0, 20.0]), np.array([12.0, 18.0])
    assert mae(y, yhat) == 2.0
    assert rmse(y, yhat) == 2.0
    assert smape(y, yhat) == pytest.approx(100 * np.mean([4 / 22, 4 / 38]))
    assert wape(y, yhat) == pytest.approx(100 * 4 / 30)
    assert smape(np.array([0.0]), np.array([0.0])) == 0.0


def test_levels_use_training_window_only():
    gold = make_gold()
    levels = county_levels(gold, "2009-12-01")
    first2y = gold[gold.period_month <= "2009-12-01"].groupby("county_fips").total_gwh.mean()
    np.testing.assert_allclose(levels.sort_index(), np.log(first2y.sort_index()))


def test_features_only_use_past_values():
    gold = make_gold()
    levels = county_levels(gold, "2010-12-01")
    base = build_feature_frame(gold, levels)
    # Perturb the target month value: features for that row must not change.
    target_month = pd.Timestamp("2012-06-01")
    bumped = gold.copy()
    bumped.loc[bumped.period_month == target_month, "total_gwh"] *= 5
    after = build_feature_frame(bumped, levels)
    key = base.period_month == target_month
    pd.testing.assert_frame_equal(
        base.loc[key, list(FEATURE_COLUMNS)].reset_index(drop=True),
        after.loc[key, list(FEATURE_COLUMNS)].reset_index(drop=True),
    )
    assert not np.allclose(base.loc[key, "target"], after.loc[key, "target"])


def test_first_rows_dropped_and_target_inverts():
    gold = make_gold()
    frame = build_feature_frame(gold, county_levels(gold, "2010-12-01"))
    assert frame.period_month.min() == pd.Timestamp("2010-01-01")  # 24 lags required
    np.testing.assert_allclose(to_gwh(frame, frame["target"].to_numpy()), frame["total_gwh"])
    lag12 = gold.set_index(["county_fips", "period_month"]).total_gwh
    expected = [lag12[(f, m - pd.DateOffset(months=12))] for f, m in
                zip(frame.county_fips, frame.period_month, strict=True)]  # fmt: skip
    np.testing.assert_allclose(seasonal_naive(frame), expected)


def test_split_labels():
    s = SplitConfig(train_end="2010-12-01", val_end="2011-12-01", test_end="2012-06-01")
    months = pd.Series(pd.to_datetime(["2010-12-01", "2011-01-01", "2012-06-01", "2012-07-01"]))
    assert s.label(months).tolist() == ["train", "val", "test", "excluded"]


def test_recursive_seasonal_naive_repeats_last_year():
    gold = make_gold()
    levels = county_levels(gold, "2010-12-01")
    fc = recursive_forecast(gold, levels, lambda f: np.zeros(len(f)), horizon=14)
    assert fc.groupby("county_fips").horizon_months.max().eq(14).all()
    hist = gold.set_index(["county_fips", "period_month"]).total_gwh
    row = fc[(fc.county_fips == "06001") & (fc.horizon_months == 3)].iloc[0]
    assert row.period_month == pd.Timestamp("2014-03-01")
    assert row.predicted_gwh == pytest.approx(hist[("06001", pd.Timestamp("2013-03-01"))])
    # h=14 reuses the h=2 prediction (recursive), which equals Feb of the last year.
    row14 = fc[(fc.county_fips == "06001") & (fc.horizon_months == 14)].iloc[0]
    assert row14.predicted_gwh == pytest.approx(hist[("06001", pd.Timestamp("2013-02-01"))])


def test_paired_bootstrap_ci_contains_mean():
    mean, lo, hi = paired_bootstrap(np.array([-1.0, -2.0, -1.5, -0.5, -1.2]))
    assert lo <= mean <= hi < 0


def test_metrics_table_and_h1():
    rows = []
    for c in range(6):
        for m in pd.date_range("2023-01-01", periods=3, freq="MS"):
            for model, err in (("federated", 1.0), ("local", 2.0)):
                rows.append((f"06{c:03d}", "X", "bay_area", m, "test", model, 100.0, 100.0 + err))
    cols = ["county_fips", "county_name", "region", "period_month",
            "split", "model", "actual_gwh", "predicted_gwh"]  # fmt: skip
    preds = pd.DataFrame(rows, columns=cols)
    mt = metrics_table(preds)
    assert set(mt.region) == {"bay_area", "ALL"}
    h1 = h1_comparisons(preds, pairs=(("federated", "local"),))
    row = h1.iloc[0]
    assert row.a_wins_counties == 6 and row.a_better_significant and row.mean_diff < 0
