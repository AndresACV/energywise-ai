"""Run the Bronze -> Silver -> Gold consumption pipeline locally (no Databricks needed).

Downloads real CEC + county boundary data into ENERGYWISE_DATA_DIR (default ./data),
writes Parquet tables to data/tables and a county choropleth to data/outputs.

    uv run python scripts/run_local_pipeline.py [--force-download] [--no-map]
"""

from __future__ import annotations

import argparse
import json

from energywise.common.config import load_settings
from energywise.common.logging import get_logger
from energywise.ingestion.boundaries import (
    county_reference,
    load_geojson,
    validate_against_static_reference,
)
from energywise.ingestion.cec import read_cec_workbook, to_bronze
from energywise.ingestion.download import download
from energywise.ingestion.sources import CA_COUNTY_BOUNDARIES, CEC_ELEC_COUNTY_MONTHLY
from energywise.processing.pipeline import build_medallion
from energywise.processing.validation import results_frame

log = get_logger("run_local_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--no-map", action="store_true")
    args = parser.parse_args()

    s = load_settings()
    cec_file = download(
        CEC_ELEC_COUNTY_MONTHLY.name,
        s.cec_elec_county_monthly_url,
        s.raw_dir / "cec_elec_county_monthly.xlsx",
        timeout_seconds=s.http_timeout_seconds,
        force=args.force_download,
    )
    geo_file = download(
        CA_COUNTY_BOUNDARIES.name,
        s.county_boundaries_url,
        s.raw_dir / "ca_county_boundaries.geojson",
        timeout_seconds=s.http_timeout_seconds,
        force=args.force_download,
    )

    geojson = load_geojson(geo_file.path)
    ref = county_reference(geojson)
    validate_against_static_reference(ref)
    log.info("County boundaries OK: %d features match static FIPS reference", len(ref))

    bronze = to_bronze(read_cec_workbook(cec_file.path), cec_file)
    tables = build_medallion(bronze)

    out = s.local_tables_dir
    out.mkdir(parents=True, exist_ok=True)
    bronze.to_parquet(out / "bronze_cec_elec_county_monthly.parquet", index=False)
    tables.silver.to_parquet(out / "silver_cec_elec_county_monthly.parquet", index=False)
    tables.gold_consumption.to_parquet(out / "gold_county_monthly_consumption.parquet", index=False)
    ref.to_parquet(out / "ref_ca_county.parquet", index=False)
    checks = results_frame(tables.checks)
    checks.to_csv(out / "data_quality_checks.csv", index=False)

    g = tables.gold_consumption
    log.info(
        "bronze=%d rows, silver=%d rows, gold=%d rows, counties=%d, months %s..%s",
        len(bronze), len(tables.silver), len(g), g["county_fips"].nunique(),
        g["period_month"].min().date(), g["period_month"].max().date(),
    )  # fmt: skip
    print(checks.to_string(index=False))

    if not args.no_map:
        from energywise.visualization.maps import county_demand_map

        s.outputs_dir.mkdir(parents=True, exist_ok=True)
        fig = county_demand_map(g, json.loads(geo_file.path.read_text(encoding="utf-8")))
        html = s.outputs_dir / "county_demand_map.html"
        fig.write_html(html, include_plotlyjs="cdn")
        log.info("Map written to %s", html)


if __name__ == "__main__":
    main()
