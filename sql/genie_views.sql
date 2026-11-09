-- Curated views for the Genie space and the app.
-- Apply with: uv run python scripts/dbsql.py -f sql/genie_views.sql
-- ${catalog} / ${schema} are substituted from ENERGYWISE_CATALOG / ENERGYWISE_SCHEMA.

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_county_consumption_annual
COMMENT 'REAL historical annual electricity consumption (GWh) per California county and year, from the California Energy Commission. Includes the federated-learning region of each county. Only complete years (12 months).'
AS
SELECT c.county_fips, c.county_name, r.region, r.region_label, c.year,
       SUM(c.residential_gwh) AS residential_gwh,
       SUM(c.non_residential_gwh) AS non_residential_gwh,
       SUM(c.total_gwh) AS total_gwh
FROM ${catalog}.${schema}.gold_county_monthly_consumption c
JOIN ${catalog}.${schema}.ref_ca_county r USING (county_fips)
GROUP BY c.county_fips, c.county_name, r.region, r.region_label, c.year
HAVING COUNT(*) = 12;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_county_consumption_monthly
COMMENT 'REAL historical monthly electricity consumption (GWh) per county with region labels. data_type is always historical.'
AS
SELECT c.county_fips, c.county_name, r.region, r.region_label, c.period_month, c.year, c.month,
       c.residential_gwh, c.non_residential_gwh, c.total_gwh, c.data_type
FROM ${catalog}.${schema}.gold_county_monthly_consumption c
JOIN ${catalog}.${schema}.ref_ca_county r USING (county_fips);

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_forecast_summary
COMMENT 'Per county: actual consumption in the last 12 observed months vs the PREDICTED next 12 months from the current federated champion model (continuous-learning pipeline). pct_change > 0 means demand is forecast to increase. Forecasts are model outputs, not measurements.'
AS
WITH latest AS (
  SELECT MAX(sim_clock) AS clock FROM ${catalog}.${schema}.gold_live_forecasts
),
fc AS (
  SELECT f.county_fips, SUM(f.predicted_gwh) AS next_12m_forecast_gwh,
         MIN(f.period_month) AS forecast_start, MAX(f.period_month) AS forecast_end,
         MAX(f.champion_version) AS champion_version
  FROM ${catalog}.${schema}.gold_live_forecasts f JOIN latest l ON f.sim_clock = l.clock
  GROUP BY f.county_fips
),
act AS (
  SELECT c.county_fips, SUM(c.total_gwh) AS last_12m_actual_gwh
  FROM ${catalog}.${schema}.gold_county_monthly_consumption c, latest l
  WHERE c.period_month > add_months(l.clock, -12) AND c.period_month <= l.clock
  GROUP BY c.county_fips
)
SELECT r.county_fips, r.county_name, r.region, r.region_label,
       a.last_12m_actual_gwh, f.next_12m_forecast_gwh,
       ROUND(100 * (f.next_12m_forecast_gwh / a.last_12m_actual_gwh - 1), 2) AS pct_change,
       f.forecast_start, f.forecast_end, f.champion_version
FROM fc f
JOIN act a USING (county_fips)
JOIN ${catalog}.${schema}.ref_ca_county r USING (county_fips);

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_model_accuracy_test
COMMENT 'Forecast accuracy on the held-out test window (2023-01 to 2024-12) per model and region. Models: seasonal_naive (same month last year), local (one model per region, trained only on that region), centralized (all data pooled), federated (Flower FedAvg over 5 regional clients), federated_ft (federated model fine-tuned locally per region). region = ALL pools all 58 counties. Lower is better for all metrics. sMAPE and WAPE are percentages; MAE and RMSE are GWh per county-month.'
AS
SELECT model, region, smape_pct, wape_pct, mae_gwh, rmse_gwh, n_obs
FROM ${catalog}.${schema}.gold_model_comparison
WHERE split = 'test';

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_h1_federated_vs_local
COMMENT 'Hypothesis H1 test: paired per-county sMAPE differences on the test window, model_a minus model_b, in percentage points. Negative mean_diff = model_a more accurate. ci95_low/ci95_high are bootstrap 95% intervals over counties; if the interval contains 0 the difference is not statistically clear.'
AS
SELECT model_a, model_b, mean_diff, ci95_low, ci95_high, a_wins_counties, n_counties,
       a_better_significant
FROM ${catalog}.${schema}.gold_h1_comparison;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_scenario_comparison
COMMENT 'Hypothesis H2: SIMULATED service-center scenarios evaluated on a synthetic holdout incident set. baseline_static = existing synthetic centers with equal crews; sites_only = plus recommended new sites with crews split evenly; forecast_informed = new sites plus crews allocated by forecast-weighted expected load (same total crew budget). Travel time uses straight-line distance x1.3 at 60 km/h. Lower is better except pct_within_threshold. All operational data is synthetic, not real utility data.'
AS
SELECT metric, unit,
       MAX(CASE WHEN scenario = 'baseline_static' THEN value END) AS baseline_static,
       MAX(CASE WHEN scenario = 'sites_only' THEN value END) AS sites_only,
       MAX(CASE WHEN scenario = 'forecast_informed' THEN value END) AS forecast_informed
FROM ${catalog}.${schema}.gold_scenario_comparison
GROUP BY metric, unit;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_county_service_coverage
COMMENT 'SIMULATED per-county average response time (minutes) and share of incidents reached within 90 minutes, by scenario. underserved = average response above 90 minutes. Synthetic operational data.'
AS
SELECT scenario, county_fips, county_name, n_incidents, avg_response_min, pct_within_threshold,
       underserved
FROM ${catalog}.${schema}.gold_county_coverage;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_candidate_sites
COMMENT 'Ranked SYNTHETIC candidate service-center sites with weighted scoring factors (forecast demand, demand growth, incident frequency, incident severity, coverage gap, capacity pressure) and a plain-language explanation. selected = chosen by greedy coverage optimization.'
AS
SELECT `rank`, center_id, county_name, score, selected, selection_order, nearest_existing_km,
       incidents_in_radius, severe_incidents_in_radius, forecast_gwh_in_radius,
       forecast_growth_pct, explanation
FROM ${catalog}.${schema}.gold_candidate_recommendations;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_continuous_learning
COMMENT 'Continuous-learning replay log. sim_clock = simulated data month (historical replay of real CEC data), wall_clock_utc = when the job actually ran. Each tick may retrain a federated candidate; promoted = candidate replaced the champion because its sMAPE on the most recent 12 months was lower.'
AS
SELECT tick, sim_clock, wall_clock_utc, new_months, retrained, candidate_version,
       candidate_smape, champion_smape, seasonal_naive_smape, promoted, champion_version_after,
       reason
FROM ${catalog}.${schema}.gold_model_promotions;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_inventory_recommendations
COMMENT 'SYNTHETIC forecast-informed inventory recommendations by warehouse and material. Shows target stock, shortage risk, overstock, replenishment quantity and estimated savings. Not a purchase order or real utility inventory position.'
AS
SELECT warehouse_id, material_id, material_name, criticality,
       forecast_horizon_units, on_hand_units, target_stock_units,
       shortage_units, overstock_units, recommended_order_units,
       estimated_inventory_savings, status
FROM ${catalog}.${schema}.gold_inventory_recommendations;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_logistics_scenario_comparison
COMMENT 'SYNTHETIC baseline versus optimized inventory and field-logistics scenario KPIs. Savings, truckloads and service coverage are estimates under prototype assumptions, not actual PG&E results.'
AS
SELECT metric, baseline, optimized, estimated_savings, unit
FROM ${catalog}.${schema}.gold_logistics_scenario_comparison;

CREATE OR REPLACE VIEW ${catalog}.${schema}.v_data_update_history
COMMENT 'Dataset ingestion and approval history for EnergyWise continuous learning. Shows immutable source snapshot version, quality results, administrator decision and analysis run lineage.'
AS
SELECT update_id, dataset_name, dataset_version, source_name, source_sha256,
       ingestion_run_id, data_through, row_count, quality_passed,
       quality_error_count, quality_warning_count, detected_at_utc, status,
       approved_by, approved_at_utc, approval_reason, analysis_run_id,
       processed_at_utc, failure_reason
FROM ${catalog}.${schema}.data_update_requests;
