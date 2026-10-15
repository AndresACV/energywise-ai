# Data sources, schemas and provenance

All facts below were verified by downloading and profiling the files on **2026-10-14**.
Every Bronze record carries `source_name`, `source_url`, `source_sha256`,
`source_row_number`, `ingested_at_utc` and `is_synthetic`.

## A. CEC — Electricity Consumption by County, Monthly (PRIMARY, real)

| Item | Value |
|---|---|
| Landing page | https://www.energy.ca.gov/files/energy-consumption-data-files |
| File | `AGG_CONSUMPTION_ELEC_COUNTY_TBL_MONTHLY_ada.xlsx` (single sheet `AGG_CONSUMPTION_ELEC_COUNTY_TBL`, ~3.3 MB) |
| Download URL | `https://www.energy.ca.gov/filebrowser/download/9968?fid=9968` (configurable: `ENERGYWISE_CEC_ELEC_COUNTY_MONTHLY_URL`) |
| Columns | `YEAR` (int), `MONTH` (English month name), `COUNTY_NUM` (int 1–58), `COUNTY_NAME` (upper case), `RNR` (`Residential` / `Non-Residential`), `GWH` (float) |
| Unit | GWh |
| Frequency | Calendar month |
| Coverage | 2008-01 → 2024-12 (204 months), all 58 counties, no gaps |
| Rows | 82,558; no nulls |
| Statewide totals | 273–287 TWh/yr (consistent with published CEC totals) |
| License | Public California state data; no explicit license on the page. Cite the California Energy Commission. |

Observed quirks (handled in `processing/silver.py`, covered by tests):

1. **Unlabeled sub-rows.** Each county-month has exactly one `Residential` row and 1–6
   `Non-Residential` rows (sub-sector column dropped in the `_ada` export). Silver sums them.
2. **`COUNTY_NUM` defect.** In 2024, 24 rows for IMPERIAL and SAN DIEGO carry
   `COUNTY_NUM = 33` (RIVERSIDE's number). Geography is therefore keyed on the normalized
   **county name → Census FIPS**, never on `COUNTY_NUM`.
3. **Negative values.** 50 sub-rows are negative (min −75.7 GWh), all Non-Residential,
   spread over 2008–2024 — most likely billing/net adjustments. They are kept in sums;
   `n_negative_source_rows` / `has_negative_component` flag them. No county-month total
   is ≤ 0.
4. Scale: county annual totals span ~4 orders of magnitude (Alpine ≈ 18 GWh/yr vs Los
   Angeles ≈ 67,600 GWh/yr). Maps use a log color scale; models should use
   per-county normalization or log targets.

Other CEC files on the same page (not yet used): annual county electricity, utility-level
monthly/annual electricity, natural-gas equivalents, statewide totals.

## B. California county boundaries (real)

| Item | Value |
|---|---|
| Landing page | https://publish.data.ca.gov/dataset/california-county-boundaries-and-identifiers |
| Publisher | California Department of Technology via CA Open Data |
| Rights | "No restrictions on public use" |
| Access used | ArcGIS FeatureServer query → GeoJSON (EPSG:4326), geometry simplified with `maxAllowableOffset=0.005` (~500 m) |
| Why not the Hub "GeoJSON" link | It is generated asynchronously and returned HTTP 202 `"Pending"` during testing |
| Features | 58 (51 Polygon, 7 MultiPolygon) |
| Key properties | `CENSUS_GEOID` (5-digit FIPS, e.g. `06001`), `CDT_NAME_SHORT` (e.g. `Alameda`), `CDT_COUNTY_ABBR`, `AREA_SQMI` |

The boundary layer is validated against the static FIPS table in
`src/energywise/common/counties.py`; any disagreement fails the pipeline.

## C. CAISO OASIS (optional, not used for county forecasting)

Verified: `https://oasis.caiso.com/oasisapi/SingleZip?queryname=SLD_FCST&market_run_id=ACTUAL&...&resultformat=6`
returns a zipped CSV of **hourly** load (MW) by **TAC / balancing-authority area**
(e.g. `AVA`, `BANC`, `BANCSMUD`, …), columns include `INTERVALSTARTTIME_GMT`,
`TAC_AREA_NAME`, `LABEL`, `MW`.

There is no defensible mapping from TAC areas to counties, so CAISO data will **not** be
disaggregated to counties. It may be used later as a separate hourly-forecasting
experiment at its native granularity.

## D. Synthetic operational data (planned, Milestone 6)

Service centers, crews, incidents, dispatches and response times will be **generated**
with fixed seeds, stored in separate tables with `is_synthetic = true` and
`source_name = 'energywise_synthetic_<generator>'`. They are not PG&E or any utility's
operational data.

## Unity Catalog tables (Milestone 2)

Default location `workspace.energywise_dev` (`ENERGYWISE_CATALOG` / `ENERGYWISE_SCHEMA`).

| Table | Grain | Write mode |
|---|---|---|
| `bronze_cec_elec_county_monthly` | source row | append, skipped if `source_sha256` already present |
| `silver_cec_elec_county_monthly` | county × month × sector | overwrite |
| `gold_county_monthly_consumption` | county × month | overwrite |
| `ref_ca_county` | county | overwrite |
| `data_quality_checks` | check × run | append |
| Volume `raw` | raw files + `*.manifest.json` | overwrite by file name |

### `gold_county_monthly_consumption`

| Column | Type | Notes |
|---|---|---|
| `county_fips` | string | `06001` … `06115` |
| `county_name` | string | upper case, e.g. `LOS ANGELES` |
| `period_month` | timestamp | first day of month |
| `year`, `month` | int | |
| `residential_gwh` | double | |
| `non_residential_gwh` | double | sum of sub-rows |
| `total_gwh` | double | null if either sector missing |
| `has_negative_component` | boolean | any negative source sub-row |
| `data_type` | string | `historical` (forecasts will use `predicted`) |
| `source_name` | string | provenance |
