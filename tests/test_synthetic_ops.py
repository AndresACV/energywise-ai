import numpy as np
import pandas as pd
import pytest

from energywise.common.geo import county_geometries, points_in_geometry
from energywise.simulation.synthetic_ops import (
    SyntheticOpsConfig,
    generate_candidate_sites,
    generate_crews,
    generate_existing_centers,
    generate_historical_dispatches,
    generate_incidents,
    monthly_incident_rates,
)
from tests.ops_fixtures import mini_geojson, mini_gold

CFG = SyntheticOpsConfig(
    seed=7,
    n_existing_centers=2,
    n_candidate_sites=3,
    incident_start="2024-01-01",
    incident_end="2024-06-30",
)


def _all_frames(cfg: SyntheticOpsConfig) -> dict[str, pd.DataFrame]:
    geo, gold = mini_geojson(), mini_gold()
    existing = generate_existing_centers(geo, gold, cfg)
    crews = generate_crews(existing, cfg)
    incidents = generate_incidents(geo, gold, cfg)
    return {
        "existing": existing,
        "candidates": generate_candidate_sites(geo, cfg),
        "crews": crews,
        "incidents": incidents,
        "dispatches": generate_historical_dispatches(incidents, existing, crews, cfg),
    }


def test_same_seed_is_reproducible():
    a, b = _all_frames(CFG), _all_frames(CFG)
    for name in a:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_different_seed_changes_outputs():
    a = _all_frames(CFG)
    b = _all_frames(SyntheticOpsConfig(**{**CFG.__dict__, "seed": 8}))
    assert not a["incidents"][["lat", "lon"]].equals(b["incidents"][["lat", "lon"]])
    assert not a["candidates"][["lat", "lon"]].equals(b["candidates"][["lat", "lon"]])


def test_holdout_offset_is_an_independent_draw():
    geo, gold = mini_geojson(), mini_gold()
    hist = generate_incidents(geo, gold, CFG, 0, "history")
    hold = generate_incidents(geo, gold, CFG, 1000, "holdout")
    assert hold["generator_seed"].iloc[0] == CFG.seed + 1000
    assert hold["incident_id"].str.startswith("INC-V-").all()
    assert not hist[["lat", "lon"]].head(50).equals(hold[["lat", "lon"]].head(50))


@pytest.mark.parametrize("name", ["existing", "candidates", "crews", "incidents", "dispatches"])
def test_synthetic_flags_present(name):
    df = _all_frames(CFG)[name]
    assert df["is_synthetic"].all()
    assert df["source_name"].str.startswith("energywise_synthetic_").all()
    assert (df["generator_seed"] == CFG.seed).all()


def test_sites_and_incidents_fall_inside_their_county():
    frames = _all_frames(CFG)
    geoms = county_geometries(mini_geojson())
    for df in (frames["existing"], frames["candidates"], frames["incidents"]):
        for fips, g in df.groupby("county_fips"):
            assert points_in_geometry(g["lon"], g["lat"], geoms[fips]).all()


def test_incidents_within_period_and_valid_severity():
    inc = _all_frames(CFG)["incidents"]
    assert inc["reported_at"].min() >= pd.Timestamp("2024-01-01")
    assert inc["reported_at"].max() < pd.Timestamp("2024-07-01")
    assert set(inc["severity"].unique()) <= {1, 2, 3}
    assert inc["incident_id"].is_unique


def test_rate_formula_factors():
    rates = monthly_incident_rates(mini_geojson(), mini_gold(), CFG)
    # area 3400 sq mi * 8 / 1000 = 27.2 expected per month before other factors.
    assert rates["area_exposure"].unique().tolist() == pytest.approx([27.2])
    jan = rates[rates["period_month"] == "2024-01-01"].iloc[0]
    # Gold mean ratio for a non-summer month: 1 / mean(9*1 + 3*1.2)/12 = 1/1.05.
    assert jan["demand_ratio"] == pytest.approx(1 / 1.05)
    assert jan["demand_factor"] == pytest.approx(1 + 0.3 * (1 / 1.05 - 1))
    expected = 27.2 * jan["demand_factor"] * CFG.seasonal_factors[0]
    assert jan["expected_incidents"] == pytest.approx(expected)


def test_demand_weight_zero_removes_demand_link():
    cfg = SyntheticOpsConfig(**{**CFG.__dict__, "demand_weight": 0.0})
    rates = monthly_incident_rates(mini_geojson(), mini_gold(), cfg)
    assert np.allclose(rates["demand_factor"], 1.0)


def test_legacy_centers_are_biased_to_high_load_counties():
    # Gamma has 25x Alpha's load; with a strong bias the single legacy center lands there.
    cfg = SyntheticOpsConfig(**{**CFG.__dict__, "n_existing_centers": 1, "legacy_bias_exponent": 4})
    picks = [
        generate_existing_centers(
            mini_geojson(), mini_gold(), SyntheticOpsConfig(**{**cfg.__dict__, "seed": s})
        )["county_fips"].iloc[0]
        for s in range(20)
    ]
    assert picks.count("06005") >= 18
