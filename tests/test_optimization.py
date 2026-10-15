from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energywise.optimization.allocation import (
    forecast_informed_crews,
    greedy_site_selection,
    largest_remainder_allocation,
)
from energywise.optimization.evaluation import (
    DispatchConfig,
    county_coverage,
    scenario_metrics,
    simulate_dispatch,
)
from energywise.optimization.pipeline import (
    OUTPUT_TABLES,
    SEASONAL_NAIVE,
    OptimizationConfig,
    resolve_forecasts,
    run_optimization,
)
from energywise.optimization.scoring import FACTORS, ScoringWeights, minmax, score_candidates
from energywise.simulation.synthetic_ops import SyntheticOpsConfig
from tests.ops_fixtures import mini_geojson, mini_gold

KM_PER_DEG_EQUATOR = 111.19508  # 2 * pi * 6371.0088 / 360

# ---------------------------------------------------------------- scoring


def _factors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "center_id": ["A", "B", "C"],
            "forecast_gwh_in_radius": [100.0, 200.0, 300.0],
            "forecast_growth_pct": [0.0, 1.0, 2.0],
            "incidents_in_radius": [10, 20, 30],
            "severe_incidents_in_radius": [1, 2, 3],
            "nearest_existing_km": [300.0, 20.0, 10.0],
            "nearest_existing_id": ["EX01", "EX01", "EX02"],
            "nearest_existing_utilization": [0.5, 0.5, 0.5],
        }
    )


def test_minmax_scales_and_handles_constants():
    assert minmax([2.0, 4.0, 6.0]).tolist() == [0.0, 0.5, 1.0]
    assert minmax([5.0, 5.0]).tolist() == [0.0, 0.0]


def test_scores_are_weighted_sums_of_normalized_factors():
    out = score_candidates(_factors()).set_index("center_id")
    w = ScoringWeights().as_dict()
    for f in FACTORS:
        assert out[f"norm_{f}"].between(0, 1).all()
        assert np.allclose(out[f"contrib_{f}"], w[f] * out[f"norm_{f}"])
    assert np.allclose(out["score"], out[[f"contrib_{f}" for f in FACTORS]].sum(axis=1))
    # Constant utilization cannot discriminate -> zero contribution everywhere.
    assert (out["contrib_capacity_pressure"] == 0).all()
    assert out.loc["A", "norm_coverage_gap"] == 1.0
    assert out["rank"].tolist() == [1, 2, 3]


def test_zero_weight_removes_factor_and_changes_ranking():
    only_gap = ScoringWeights(0, 0, 0, 0, 1.0, 0)
    out = score_candidates(_factors(), only_gap)
    assert out.iloc[0]["center_id"] == "A"
    for f in FACTORS:
        if f != "coverage_gap":
            assert (out[f"contrib_{f}"] == 0).all()
    no_gap = ScoringWeights(coverage_gap=0.0)
    out = score_candidates(_factors(), no_gap)
    assert (out["contrib_coverage_gap"] == 0).all()
    assert out.iloc[0]["center_id"] == "C"


def test_explanations_are_non_empty_and_name_the_rank():
    out = score_candidates(_factors())
    assert out["explanation"].str.len().gt(20).all()
    assert out.iloc[0]["explanation"].startswith("Ranked #1")
    assert (
        "coverage gap (nearest existing center 300 km)"
        in out.set_index("center_id").loc["A", "explanation"]
    )


def test_negative_weight_rejected():
    with pytest.raises(ValueError):
        ScoringWeights(coverage_gap=-1.0).as_dict()


# ---------------------------------------------------------------- allocation


def _pts(ids, lons, severity=None, lat=0.0):
    df = pd.DataFrame({"center_id": ids, "lat": lat, "lon": lons})
    if severity is not None:
        df = df.rename(columns={"center_id": "incident_id"}).assign(severity=severity)
    return df


def test_greedy_picks_highest_severity_weighted_gain_then_breaks_ties():
    existing = _pts(["EX01"], [0.0])
    # 3 x severity 1 near lon 2 (gain 3), 1 x severity 3 near lon 4 (gain 4), one already
    # covered by EX01. X and Z cover the same lon-2 cluster -> tie on step 2.
    incidents = _pts(["i1", "i2", "i3", "i4", "i5"], [2.0, 2.01, 1.99, 4.0, 0.1], [1, 1, 1, 3, 3])
    candidates = _pts(["X", "Y", "Z"], [2.0, 4.0, 2.02])
    picks = greedy_site_selection(candidates, existing, incidents, k=2)
    assert picks["center_id"].tolist() == ["Y", "X"]  # tie X/Z -> smaller id
    assert picks["marginal_covered_weight"].tolist() == [4.0, 3.0]
    assert picks["covered_weight_pct_after"].iloc[-1] == pytest.approx(100.0)

    scores = pd.Series({"X": 0.1, "Y": 0.5, "Z": 0.9})
    picks = greedy_site_selection(candidates, existing, incidents, 2, tie_break_score=scores)
    assert picks["center_id"].tolist() == ["Y", "Z"]  # tie -> higher score


def test_largest_remainder_sums_to_budget_with_floor():
    alloc = largest_remainder_allocation([1, 1, 1], 10)
    assert alloc.tolist() == [4, 3, 3]
    alloc = largest_remainder_allocation([100.0, 0.0, 0.0], 5)
    assert alloc.tolist() == [3, 1, 1]
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.exponential(size=7) ** 3
        total = int(rng.integers(7, 60))
        alloc = largest_remainder_allocation(w, total)
        assert alloc.sum() == total and alloc.min() >= 1
    with pytest.raises(ValueError):
        largest_remainder_allocation([1, 1, 1], 2)


def test_forecast_informed_crews_follow_load():
    centers = _pts(["A", "B"], [0.0, 5.0])
    incidents = _pts([f"i{i}" for i in range(4)], [0.0, 0.1, 0.2, 5.0], [1, 1, 1, 1])
    incidents["county_fips"] = ["06001", "06001", "06001", "06003"]
    # County 06003 forecast to double -> weight 1 + 1.0 * (2 - 1) = 2 vs 3 for A.
    index = pd.Series({"06001": 1.0, "06003": 2.0})
    out = forecast_informed_crews(centers, incidents, index, total_crews=5, demand_elasticity=1.0)
    assert out["expected_load"].tolist() == [3.0, 2.0]
    assert out["n_crews"].tolist() == [3, 2]


# ---------------------------------------------------------------- evaluation


def _incidents(lons, times, severity=1, county="06001"):
    return pd.DataFrame(
        {
            "incident_id": [f"i{k}" for k in range(len(lons))],
            "county_fips": county,
            "severity": severity,
            "reported_at": pd.to_datetime(times),
            "lat": 0.0,
            "lon": lons,
        }
    )


def _crews(ids, n, cap):
    return pd.DataFrame({"center_id": ids, "n_crews": n, "capacity_per_crew_per_day": cap})


def test_dispatch_hand_computed_response_times_and_reroute():
    centers = _pts(["A", "B"], [0.0, 1.0])
    crews = _crews(["A", "B"], [1, 1], [1.0, 1.0])
    inc = _incidents([0.1, 0.1], ["2024-01-01 08:00", "2024-01-01 09:00"])
    out = simulate_dispatch(inc, centers, crews, DispatchConfig()).set_index("incident_id")
    # i0 -> A: 0.1 deg = 11.12 km * 1.3 / 60 km/h * 60 = 14.455 min.
    assert out.loc["i0", "center_id"] == "A"
    assert out.loc["i0", "response_min"] == pytest.approx(0.1 * KM_PER_DEG_EQUATOR * 1.3, 1e-4)
    # i1: A full today -> rerouted to B, 0.9 deg away.
    assert out.loc["i1", "center_id"] == "B" and out.loc["i1", "rerouted"]
    assert out.loc["i1", "travel_min"] == pytest.approx(0.9 * KM_PER_DEG_EQUATOR * 1.3, 1e-4)
    assert out["queue_delay_min"].eq(0).all()
    assert out.loc["i0", "within_threshold"] and not out.loc["i1", "within_threshold"]


def test_capacity_overflow_produces_queue_delay():
    centers = _pts(["A"], [0.0])
    crews = _crews(["A"], [2], [1.0])  # 2 crews x 1/day -> 2 per day; job cycle 1440 min
    times = ["2024-01-01 01:00", "2024-01-01 02:00", "2024-01-01 03:00", "2024-01-01 04:00",
             "2024-01-01 05:00", "2024-01-02 01:00"]  # fmt: skip
    out = simulate_dispatch(_incidents([0.0] * 6, times), centers, crews)
    # Overflow 1,2 -> ceil(o/2)=1 cycle; overflow 3 -> 2 cycles; next day resets.
    assert out["queue_delay_min"].tolist() == [0, 0, 1440, 1440, 2880, 0]
    assert out["queued"].tolist() == [False, False, True, True, True, False]
    assert out["response_min"].tolist() == pytest.approx(out["queue_delay_min"].tolist())


def test_scenario_metrics_and_coverage():
    centers = _pts(["A"], [0.0])
    crews = _crews(["A"], [1], [10.0])
    inc = _incidents([0.0, 0.1, 2.0], ["2024-01-01"] * 3, county=["06001", "06001", "06003"])
    d = simulate_dispatch(inc, centers, crews)
    ref = pd.DataFrame({"county_fips": ["06001", "06003", "06005"], "county_name": list("ABC")})
    cov = county_coverage(d, ref, "s")
    assert cov["n_incidents"].tolist() == [2, 1, 0]
    assert cov["underserved"].tolist() == [False, True, False]
    m = scenario_metrics(d, crews, cov, "s", n_days=1).set_index("metric")["value"]
    assert m["pct_within_threshold"] == pytest.approx(200 / 3)
    assert m["n_underserved_counties"] == 1
    assert m["capacity_utilization_max"] == pytest.approx(0.3)
    assert m["total_dispatch_distance_km"] == pytest.approx(2.1 * KM_PER_DEG_EQUATOR * 1.3, 1e-4)


# ---------------------------------------------------------------- pipeline


def test_seasonal_naive_fallback_and_provided_forecasts():
    gold = mini_gold()
    demand, source = resolve_forecasts(gold, None)
    assert source == SEASONAL_NAIVE
    assert np.allclose(demand["demand_index"], 1.0)

    fc = gold[gold["year"] == 2024][["county_fips", "period_month", "total_gwh"]]
    fc = fc.assign(
        period_month=fc["period_month"] + pd.DateOffset(years=1),
        predicted_gwh=fc["total_gwh"] * 1.1,
    )
    demand, source = resolve_forecasts(gold, fc)
    assert source == "provided_forecast"
    assert np.allclose(demand["demand_index"], 1.1)
    with pytest.raises(ValueError):
        resolve_forecasts(gold, fc.assign(period_month=pd.Timestamp("2020-01-01")))


def test_run_optimization_on_mini_geography():
    cfg = OptimizationConfig(
        synthetic=SyntheticOpsConfig(
            seed=3, n_existing_centers=1, n_candidate_sites=3, incident_end="2024-03-31"
        ),
        k_new_sites=1,
    )
    out = run_optimization(mini_geojson(), mini_gold(), None, cfg)
    assert set(out) == set(OUTPUT_TABLES)
    assert out["gold_candidate_recommendations"]["selected"].sum() == 1


REPO = Path(__file__).resolve().parents[1]
GEOJSON = REPO / "data" / "raw" / "ca_county_boundaries.geojson"
GOLD = REPO / "data" / "tables" / "gold_county_monthly_consumption.parquet"


@pytest.fixture(scope="module")
def real_tables():
    if not (GEOJSON.exists() and GOLD.exists()):
        pytest.skip("local real data files not present (run scripts/run_local_pipeline.py)")
    from energywise.ingestion.boundaries import load_geojson

    return run_optimization(load_geojson(GEOJSON), pd.read_parquet(GOLD))


def test_end_to_end_on_real_local_data(real_tables):
    t = real_tables
    assert list(t) == list(OUTPUT_TABLES)
    for name, df in t.items():
        assert len(df) > 0, name
        assert df["is_synthetic"].all(), name
        assert df["source_name"].str.startswith("energywise_synthetic_").all(), name
        assert "generator_seed" in df.columns, name

    centers = t["sim_service_centers"]
    assert set(centers["site_type"]) == {"existing", "candidate"}
    assert (centers["site_type"] == "existing").sum() == 12
    assert centers["selected"].sum() == 3

    crews = t["sim_crews"].groupby("scenario")["n_crews"]
    assert crews.sum()["baseline_static"] == crews.sum()["forecast_informed"]
    assert crews.sum()["sites_only"] == crews.sum()["forecast_informed"]  # same budget
    assert crews.min()["forecast_informed"] >= 1

    inc = t["sim_incidents"]
    assert set(inc["incident_set"]) == {"history", "holdout"}
    assert inc["incident_id"].is_unique
    assert set(t["sim_dispatches"]["incident_id"]) <= set(
        inc.loc[inc["incident_set"] == "history", "incident_id"]
    )

    recs = t["gold_candidate_recommendations"]
    assert recs["rank"].tolist() == list(range(1, len(recs) + 1))
    assert recs["explanation"].str.len().gt(0).all()
    assert (recs["forecast_source"] == SEASONAL_NAIVE).all()

    comp = t["gold_scenario_comparison"]
    assert set(comp["scenario"]) == {"baseline_static", "sites_only", "forecast_informed"}
    assert {"scenario", "metric", "value", "unit"} <= set(comp.columns)
    cov = t["gold_county_coverage"]
    assert len(cov) == 3 * 58
