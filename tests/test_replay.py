import pandas as pd

from energywise.simulation.replay import (
    advance,
    cycle_split,
    merge_arrivals,
    new_months_since,
    promotion_decision,
    release,
)


def _gold():
    months = pd.date_range("2022-01-01", periods=12, freq="MS")
    return pd.DataFrame(
        [(f, m, 1.0) for f in ("06001", "06003") for m in months],
        columns=["county_fips", "period_month", "total_gwh"],
    )


def test_release_windows_are_disjoint_and_complete():
    gold = _gold()
    first = release(gold, None, pd.Timestamp("2022-06-01"))
    second = release(gold, pd.Timestamp("2022-06-01"), pd.Timestamp("2022-09-01"))
    assert first.period_month.max() == pd.Timestamp("2022-06-01")
    assert set(second.period_month.dt.month) == {7, 8, 9}
    assert len(first) + len(second) == len(release(gold, None, pd.Timestamp("2022-09-01")))


def test_merge_arrivals_is_idempotent():
    gold = _gold()
    stream = release(gold, None, pd.Timestamp("2022-03-01"))
    arr = release(gold, pd.Timestamp("2022-03-01"), pd.Timestamp("2022-06-01"))
    once = merge_arrivals(stream, arr)
    twice = merge_arrivals(once, arr)
    pd.testing.assert_frame_equal(once, twice)
    assert len(once) == 2 * 6


def test_new_months_detection():
    stream = release(_gold(), None, pd.Timestamp("2022-09-01"))
    assert new_months_since(stream, None) == 9
    assert new_months_since(stream, pd.Timestamp("2022-06-01")) == 3
    assert new_months_since(stream, pd.Timestamp("2022-09-01")) == 0


def test_cycle_split_relative_to_clock():
    s = cycle_split(pd.Timestamp("2023-06-01"), eval_window_months=12)
    assert (s.train_end, s.val_end, s.test_end) == ("2021-06-01", "2022-06-01", "2023-06-01")
    assert advance(pd.Timestamp("2023-11-01"), 3) == pd.Timestamp("2024-02-01")


def test_promotion_never_accepts_worse_candidate():
    assert promotion_decision(5.0, None).promote
    assert promotion_decision(4.0, 5.0).promote
    assert not promotion_decision(5.0, 5.0).promote
    assert not promotion_decision(6.0, 5.0).promote
    # Requiring a 10% relative improvement rejects a 5% one.
    assert not promotion_decision(4.75, 5.0, min_improvement_pct=10).promote
    assert promotion_decision(4.4, 5.0, min_improvement_pct=10).promote


def test_promotion_frame_types_first_tick_without_champion():
    from energywise.jobs.continuous_learning import PROMOTION_DTYPES, promotion_frame

    row = {"tick": 0, "sim_clock": pd.Timestamp("2022-12-01"), "new_months": 156,
           "retrained": True, "promoted": True, "reason": "no existing champion",
           "candidate_version": 1, "candidate_smape": 3.2}  # fmt: skip
    df = promotion_frame(row)
    assert list(df.columns) == list(PROMOTION_DTYPES)
    assert str(df["champion_version_before"].dtype) == "Int64"
    assert df["champion_version_before"].isna().all()
    assert df["champion_smape"].dtype == "float64"
    assert df["candidate_version"].iloc[0] == 1
    assert df["data_update_id"].isna().all()
