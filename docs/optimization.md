# Service-center optimization on synthetic operations (Milestone 6, H2)

> **Everything operational in this milestone is synthetic.** Service centers, candidate
> sites, crews, incidents, dispatches and response times are generated with fixed seeds.
> They are not PG&E or any utility's data. Results demonstrate the *method* under stated
> assumptions; they are not evidence of real-world utility impact.

The only real inputs are the CEC county-monthly consumption (Gold) and the official
county boundaries. Every output table carries `is_synthetic = true`,
`source_name = 'energywise_synthetic_<generator>'` and `generator_seed`.

Code: `src/energywise/common/geo.py`, `src/energywise/simulation/synthetic_ops.py`,
`src/energywise/optimization/{scoring,allocation,evaluation,pipeline}.py`.

```python
from energywise.optimization.pipeline import OptimizationConfig, run_optimization

tables = run_optimization(geojson, gold_consumption, forecasts=None, config=OptimizationConfig())
```

## 1. Geography

- County centroid: area-weighted planar (shoelace) centroid on lon/lat degrees; holes
  subtracted, multipolygon parts weighted by area. Planar on degrees is acceptable at
  county scale (< ~2° across); it is not a geodesic centroid.
- Distances: haversine great-circle km (R = 6371.0088 km).
- Points "inside a county" use even-odd ray casting against the (simplified, ~500 m)
  boundary polygon.

## 2. Synthetic data generation (`SyntheticOpsConfig`)

| Generator | Assumption | Default |
|---|---|---|
| Existing centers | Static/legacy pattern: counties drawn without replacement with p ∝ mean_gwh^`legacy_bias_exponent`, i.e. biased to big metros; location Gaussian-jittered (`center_jitter_km`) and kept inside the county | 12 centers, exponent 1.0, 10 km |
| Candidate sites | Counties drawn uniformly (no replacement), jittered around the centroid inside the county | 36 sites, 20 km |
| Crews (baseline) | Equal crews per existing center; each crew starts `capacity_per_crew_per_day` incidents/day | 3 crews/center (36 total), 2/day |
| Incidents | Poisson per county-month, see formula below | 2023-01-01 → 2024-12-31 |
| Severity | 1/2/3 with fixed probabilities | 0.6 / 0.3 / 0.1 |
| Timestamps | Uniform within the month (minute resolution) | |
| Location | Gaussian around the county centroid, sd = `incident_spread_frac` · √(area km²), resampled until inside the county | 0.25 |
| Dispatches | Historical replay of the `history` incidents through the static network (§4) | |

Incident rate per county *c* and month *m*:

```
expected(c, m) = area_exposure(c) · demand_factor(c, m) · seasonal(m) · month_overlap(m)

area_exposure(c)  = incidents_per_1000_sqmi_month · area_sq_mi(c) / 1000        (default 8.0)
demand_factor     = max(0.1, 1 + demand_weight · (gwh(c, m) / mean_gwh(c) − 1))  (default weight 0.3)
seasonal(m)       = Jan 1.30, Feb 1.20, Mar 1.00, Apr 0.90, May 0.90, Jun 1.05,
                    Jul 1.35, Aug 1.40, Sep 1.25, Oct 1.00, Nov 0.95, Dec 1.25
n(c, m) ~ Poisson(expected(c, m))
```

- **Area** is a crude proxy for distribution line-miles (exposed equipment). Real exposure
  depends on network topology, vegetation, asset age, weather, etc., which we do not have.
- **Demand term**: months whose consumption is above the county's own long-run mean get
  proportionally (weight 0.3) more incidents. This is *one configurable synthetic
  assumption*. **We do not claim electricity consumption predicts equipment failures**;
  `demand_weight = 0` removes the link. Months outside Gold use the county's average
  ratio for that calendar month.
- **Seasonality**: summer heat (Jul–Sep) and winter storms (Dec–Feb) peaks.

Two independent incident sets are drawn from the same assumptions:
`history` (seed) and `holdout` (seed + `holdout_seed_offset`, default 1000).

## 3. Candidate scoring (`ScoringWeights`)

Service radius = straight-line km reachable within the response threshold:
`r = threshold_min / 60 · speed_kmh / detour = 90/60 · 60/1.3 ≈ 69.2 km`.

| Factor | Raw measure (per candidate, from `history`) | Weight |
|---|---|---|
| `forecast_demand` | Σ forecast GWh over the horizon of counties whose centroid is within *r* (plus the candidate's own county) | 0.15 |
| `demand_growth` | annualized forecast / last-12-months actual − 1 over the same counties (%) | 0.10 |
| `incident_frequency` | incidents within *r* | 0.20 |
| `incident_severity` | severity-3 incidents within *r* | 0.20 |
| `coverage_gap` | distance to nearest existing center (km) | 0.25 |
| `capacity_pressure` | historical utilization of the nearest existing center | 0.10 |

`norm_f = (x_f − min_f)/(max_f − min_f)` across candidates (constant → 0);
`contrib_f = weight_f · norm_f`; `score = Σ contrib_f` (∈ [0, 1] with default weights).
The `explanation` lists the top three contributing factors with their raw values,
e.g. *"Ranked #1 (score 0.65): high severe-incident density (175 severity-3 incidents
within 69 km), high incident frequency (…), moderate coverage gap (nearest existing
center 146 km)."* Setting a weight to 0 removes that factor entirely.

## 4. Selection, staffing and dispatch

**Site selection (greedy maximal covering).** An incident is covered if some open center
reaches it within the threshold. Starting from existing centers, add the candidate with
the largest severity-weighted gain (weights 1/2/4 for severity 1/2/3) in newly covered
`history` incidents, `k_new_sites` (default 3) times. Ties → higher score → smaller
`center_id`. The score ranking and the greedy pick are deliberately separate: the score
is an explainable multi-criteria view, the greedy pick optimizes a single objective and
accounts for overlap between sites (two high-scoring neighbours are rarely both chosen).
Selected candidates' explanations say which pick they were and the gain they added.

**Forecast-informed crews.** The proposed scenario uses the **same total crew budget** as
the baseline (36). Each `history` incident is attributed to its nearest center in the new
network and weighted by `max(0.1, 1 + demand_elasticity · (demand_index − 1))`, where
`demand_index = annualized forecast / last-12-months actual` for its county
(`demand_elasticity` default 0.3, a planner assumption mirroring the generator). Crews
are split proportionally with largest-remainder rounding and a floor of 1 crew/center
(centers whose quota falls below 1 are pinned at 1 and the rest re-split).

**Forecasts.** Input `DataFrame[county_fips, period_month, predicted_gwh]` for months after
the last Gold month. If `None`, a seasonal-naive forecast (same month last year) is used
and `forecast_source = 'seasonal_naive_fallback'` (else `'provided_forecast'`). Under the
fallback every demand index is 1.0, so staffing reduces to historical incident load.

**Dispatch simulation (straight-line approximation, no road network).**

```
route_km   = haversine_km · detour_factor            (1.3)
travel_min = route_km / avg_speed_kmh · 60           (60 km/h)
```

Incidents are processed chronologically. Each goes to the nearest center that still has
daily capacity (`n_crews · capacity_per_crew_per_day`) among its `max_reroute_options`
(3) nearest centers. If none has, it queues at the nearest center: the *o*-th overflow
incident of that day waits `ceil(o / n_crews) · 1440 / capacity_per_crew_per_day` min.
`response_min = travel_min + queue_delay_min`.

## 5. Evaluation protocol

Both scenarios are evaluated on the **holdout** incidents, which were not used for
scoring, site selection or staffing (those use `history`). This avoids grading the
proposed plan on the data it was fitted to. Note that both sets share the same
generating assumptions, so this is an in-distribution holdout, not a test of
robustness to a different incident process.

| Scenario | Centers | Crews |
|---|---|---|
| `baseline_static` | 12 existing | 3 per center (36) |
| `forecast_informed` | 12 existing + k selected | 36, forecast-informed |

Metrics (`gold_scenario_comparison`, long format `scenario, metric, value, unit`):
`avg_response_min`, `p90_response_min`, `avg_travel_min`, `pct_within_threshold`
(default 90 min), `total_dispatch_distance_km` (detour-adjusted), `pct_queued`,
`pct_rerouted`, `capacity_utilization_mean/max` (dispatches / (daily capacity · days)),
`n_underserved_counties` (county mean response > threshold), `n_incidents`, `n_centers`,
`total_crews`. Per-county results are in `gold_county_coverage`.

## 6. Output tables

| Table | Grain | Notes |
|---|---|---|
| `sim_service_centers` | center | existing + candidate, `site_type`, `selected` |
| `sim_crews` | scenario × center | `n_crews`, capacity, `allocation_method`, `expected_load` |
| `sim_incidents` | incident | `incident_set` = `history` / `holdout` |
| `sim_dispatches` | history incident | baseline replay with response components |
| `gold_candidate_recommendations` | candidate | rank, score, raw/normalized factors, contributions, explanation, selection |
| `gold_scenario_comparison` | scenario × metric | holdout metrics, `forecast_source` |
| `gold_county_coverage` | scenario × county | n, avg response, % within threshold, `underserved` |

## 7. Limitations

### Inventory and field-logistics prototype

The first logistics extension uses the forecast as a demand signal and adds synthetic
work types (`repair`, `inspection`, `maintenance`), a bill of materials, warehouses,
inventory positions, workforce recommendations and material movement estimates. It
computes target stock, shortage risk, overstock, replenishment quantities and an
estimated baseline-vs-optimized cost comparison. Shipment consolidation is represented
by truckload estimates; it is not a vehicle-routing or purchase-order system.

All logistics outputs are marked `is_synthetic = true`. The forecast does not by itself
prove that electricity consumption causes work orders or material consumption. Real
inventory savings require historical work orders, material usage/BOMs, inventory
snapshots, lead times, warehouse locations, fleet constraints and procurement costs.

- **No road network**: straight-line distance × 1.3 at 60 km/h. Mountains, bridges,
  traffic and closures are ignored; absolute minutes are indicative only.
- **Synthetic incidents**: the rate model (area, modest demand term, seasonality) is an
  assumption, not an estimate from utility data. The baseline's metro-biased placement
  combined with area-driven incidents makes the baseline intentionally poor, so the size
  of the improvement mostly reflects these assumptions.
- The proposed scenario changes sites *and* staffing at once; the comparison does not
  separate the two effects.
- The daily-capacity queue is a coarse model (no shift patterns, priorities by severity,
  multi-day jobs or mutual aid).
- With the seasonal-naive fallback the "forecast-informed" staffing carries no forecast
  signal (all indices are 1.0); plugging in the M3–M5 forecasts is what makes it
  forecast-informed.
- Greedy covering is near-optimal for the coverage objective but not for average
  response time, and it ignores site costs.
