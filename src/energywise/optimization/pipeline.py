"""End-to-end service-center optimization on synthetic operations (Milestone 6, H2).

Steps:
1. Generate synthetic legacy centers, candidate sites, static crews and two INDEPENDENT
   incident sets from the same assumptions: `history` (seed) and `holdout`
   (seed + holdout_seed_offset).
2. Replay `history` through the static network -> historical dispatches + utilization.
3. Score candidates and greedily select k new sites using `history` only.
4. Allocate the SAME total crew budget across existing + new centers by forecast load.
5. Evaluate the scenarios on `holdout`, which played no part in steps 2-4, so the
   proposed plan is not graded on the incidents it was fitted to. A third, ablation
   scenario (`sites_only`: new sites, crews split evenly) separates the effect of new
   sites from the effect of forecast-informed crew allocation.

Forecasts: DataFrame[county_fips, period_month, predicted_gwh] for months after the last
Gold month. If None, a seasonal-naive forecast (same month last year) is used and the
`forecast_source` column says so.

All outputs are derived from synthetic data and are flagged `is_synthetic=True`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from energywise.common.geo import county_centroids
from energywise.ingestion.boundaries import county_reference
from energywise.optimization.allocation import (
    DEFAULT_SEVERITY_WEIGHTS,
    forecast_informed_crews,
    greedy_site_selection,
    largest_remainder_allocation,
)
from energywise.optimization.evaluation import (
    DispatchConfig,
    center_utilization,
    county_coverage,
    period_days,
    scenario_metrics,
    simulate_dispatch,
)
from energywise.optimization.logistics import (
    LogisticsConfig,
    forecast_rows,
    run_logistics_planning,
)
from energywise.optimization.scoring import ScoringWeights, candidate_factors, score_candidates
from energywise.simulation.synthetic_ops import (
    SyntheticOpsConfig,
    crews_frame,
    generate_candidate_sites,
    generate_crews,
    generate_existing_centers,
    generate_historical_dispatches,
    generate_incidents,
    stamp_synthetic,
)

BASELINE = "baseline_static"
PROPOSED = "forecast_informed"
SITES_ONLY = "sites_only"  # ablation: proposed sites, crews split evenly
FORECAST_COLUMNS = ("county_fips", "period_month", "predicted_gwh")
SEASONAL_NAIVE = "seasonal_naive_fallback"

OUTPUT_TABLES: tuple[str, ...] = (
    "sim_service_centers",
    "sim_crews",
    "sim_incidents",
    "sim_dispatches",
    "gold_candidate_recommendations",
    "gold_scenario_comparison",
    "gold_county_coverage",
    "sim_work_types",
    "sim_materials",
    "sim_bill_of_materials",
    "sim_fleet",
    "sim_warehouses",
    "sim_inventory",
    "gold_workforce_recommendations",
    "gold_material_allocations",
    "gold_inventory_recommendations",
    "gold_logistics_scenario_comparison",
)


@dataclass(frozen=True)
class OptimizationConfig:
    synthetic: SyntheticOpsConfig = field(default_factory=SyntheticOpsConfig)
    dispatch: DispatchConfig = field(default_factory=DispatchConfig)
    weights: ScoringWeights = field(default_factory=ScoringWeights)
    k_new_sites: int = 3
    holdout_seed_offset: int = 1000
    severity_weights: tuple[float, float, float] = DEFAULT_SEVERITY_WEIGHTS
    demand_elasticity: float = 0.3  # planner's assumed incident response to demand change
    logistics: LogisticsConfig = field(default_factory=LogisticsConfig)


def resolve_forecasts(
    gold_consumption: pd.DataFrame, forecasts: pd.DataFrame | None
) -> tuple[pd.DataFrame, str]:
    """Per-county forecast totals vs the last 12 months of actuals.

    Returns (frame[county_fips, forecast_gwh, n_forecast_months, forecast_annual_gwh,
    last12_gwh, demand_index], forecast_source).
    """
    last = gold_consumption["period_month"].max()
    first12 = last - pd.DateOffset(months=11)
    recent = gold_consumption[gold_consumption["period_month"] >= first12]
    last12 = recent.groupby("county_fips")["total_gwh"].sum().rename("last12_gwh")

    if forecasts is None:
        fc = recent[["county_fips", "period_month", "total_gwh"]].rename(
            columns={"total_gwh": "predicted_gwh"}
        )
        fc = fc.assign(period_month=fc["period_month"] + pd.DateOffset(years=1))
        source = SEASONAL_NAIVE
    else:
        missing = set(FORECAST_COLUMNS) - set(forecasts.columns)
        if missing:
            raise ValueError(f"forecasts is missing columns: {sorted(missing)}")
        fc = forecasts.loc[:, list(FORECAST_COLUMNS)].copy()
        fc["period_month"] = pd.to_datetime(fc["period_month"])
        fc = fc[fc["period_month"] > last]
        if fc.empty:
            raise ValueError(f"forecasts contain no months after the last actual ({last:%Y-%m})")
        source = "provided_forecast"

    agg = fc.groupby("county_fips").agg(
        forecast_gwh=("predicted_gwh", "sum"), n_forecast_months=("period_month", "nunique")
    )
    out = agg.join(last12, how="inner").reset_index()
    # Annualize so a horizon shorter than 12 months is comparable with last12 (this
    # ignores seasonality within a partial horizon; prefer a 12-month horizon).
    out["forecast_annual_gwh"] = out["forecast_gwh"] * 12.0 / out["n_forecast_months"]
    out["demand_index"] = out["forecast_annual_gwh"] / out["last12_gwh"]
    return out, source


def run_optimization(
    geojson: dict[str, Any],
    gold_consumption: pd.DataFrame,
    forecasts: pd.DataFrame | None = None,
    config: OptimizationConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Run the full synthetic experiment; returns the tables named in OUTPUT_TABLES."""
    cfg = config or OptimizationConfig()
    syn, disp = cfg.synthetic, cfg.dispatch
    county_ref = county_reference(geojson)[["county_fips", "county_name"]]

    # 1. Synthetic operations.
    existing = generate_existing_centers(geojson, gold_consumption, syn)
    candidates = generate_candidate_sites(geojson, syn)
    history = generate_incidents(geojson, gold_consumption, syn, 0, "history")
    holdout = generate_incidents(geojson, gold_consumption, syn, cfg.holdout_seed_offset, "holdout")
    baseline_crews = generate_crews(existing, syn)

    # 2. Historical replay through the static network.
    hist_dispatch = generate_historical_dispatches(history, existing, baseline_crews, syn, disp)
    util = center_utilization(hist_dispatch, baseline_crews, period_days(history))

    # 3. Scoring and greedy selection (history only).
    demand, forecast_source = resolve_forecasts(gold_consumption, forecasts)
    demand = demand.merge(county_centroids(geojson), on="county_fips", how="inner")
    radius = disp.coverage_radius_km
    factors = candidate_factors(candidates, existing, demand, history, util, radius)
    scored = score_candidates(factors, cfg.weights, radius)
    picks = greedy_site_selection(
        candidates,
        existing,
        history,
        cfg.k_new_sites,
        disp,
        cfg.severity_weights,
        tie_break_score=scored.set_index("center_id")["score"],
    )
    recs = scored.merge(picks, on="center_id", how="left")
    recs["selected"] = recs["selection_order"].notna()
    recs["selection_order"] = recs["selection_order"].astype("Int64")
    recs["explanation"] = [
        f"{e[:-1]}. Selected (pick {int(o)}): adds {g:,.0f} severity-weighted incidents "
        f"within {disp.response_threshold_min:.0f} min."
        if s
        else e
        for e, s, o, g in zip(
            recs["explanation"],
            recs["selected"],
            recs["selection_order"].fillna(0),
            recs["marginal_covered_weight"].fillna(0.0),
            strict=True,
        )
    ]
    recs["forecast_source"] = forecast_source
    recs = stamp_synthetic(recs, "optimization", syn.seed)

    # 4. Forecast-informed staffing with the same crew budget.
    selected_ids = picks["center_id"].tolist() if len(picks) else []
    new_sites = candidates.set_index("center_id").loc[selected_ids].reset_index()
    proposed_centers = pd.concat([existing, new_sites], ignore_index=True)
    total_crews = int(baseline_crews["n_crews"].sum())
    alloc = forecast_informed_crews(
        proposed_centers,
        history,
        demand.set_index("county_fips")["demand_index"],
        total_crews,
        cfg.demand_elasticity,
    )
    proposed_crews = crews_frame(
        alloc["center_id"], alloc["n_crews"], PROPOSED, "forecast_largest_remainder", syn
    )
    proposed_crews["expected_load"] = alloc["expected_load"].to_numpy()
    baseline_crews = baseline_crews.assign(expected_load=np.nan)
    even = largest_remainder_allocation(np.ones(len(proposed_centers)), total_crews)
    sites_only_crews = crews_frame(
        proposed_centers["center_id"], even, SITES_ONLY, "even_largest_remainder", syn
    ).assign(expected_load=np.nan)

    # 5. Holdout evaluation of both scenarios.
    n_days = period_days(holdout)
    comparison, coverage = [], []
    for scenario, centers, crews in (
        (BASELINE, existing, baseline_crews),
        (SITES_ONLY, proposed_centers, sites_only_crews),
        (PROPOSED, proposed_centers, proposed_crews),
    ):
        dispatched = simulate_dispatch(holdout, centers, crews, disp)
        cov = county_coverage(dispatched, county_ref, scenario, disp)
        coverage.append(cov)
        comparison.append(scenario_metrics(dispatched, crews, cov, scenario, n_days, disp))

    comp = pd.concat(comparison, ignore_index=True)
    comp["incident_set"] = "holdout"
    comp["forecast_source"] = forecast_source

    centers_out = pd.concat([existing, candidates], ignore_index=True)
    centers_out["selected"] = centers_out["center_id"].isin(selected_ids)

    # 6. Inventory and field-logistics recommendations.  These tables intentionally
    # remain synthetic until work-order, BOM, inventory and fleet data are connected.
    fc_rows = forecast_rows(gold_consumption, forecasts)
    locations = county_ref.merge(county_centroids(geojson), on="county_fips", validate="1:1")
    fc_rows = fc_rows.drop(columns=["county_name", "lat", "lon"], errors="ignore").merge(
        locations, on="county_fips", how="left", validate="many_to_one"
    )
    logistics = run_logistics_planning(proposed_centers, fc_rows, cfg.logistics)

    return {
        "sim_service_centers": centers_out,
        "sim_crews": pd.concat(
            [baseline_crews, sites_only_crews, proposed_crews], ignore_index=True
        ),
        "sim_incidents": pd.concat([history, holdout], ignore_index=True),
        "sim_dispatches": hist_dispatch,
        "gold_candidate_recommendations": recs,
        "gold_scenario_comparison": stamp_synthetic(comp, "optimization", syn.seed),
        "gold_county_coverage": stamp_synthetic(
            pd.concat(coverage, ignore_index=True), "optimization", syn.seed
        ),
        **logistics,
    }
