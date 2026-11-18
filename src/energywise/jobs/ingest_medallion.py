"""Databricks job: ingest real CEC + boundary data and build Delta medallion tables in UC.

Idempotency:
* Raw files are copied to the UC volume `<catalog>.<schema>.raw`.
* Bronze is append-only, keyed by the source file SHA-256: re-running with an unchanged
  source file does not duplicate rows.
* Silver/Gold/reference tables are deterministically rebuilt (overwrite) from the
  current source snapshot.
* Data-quality check results are appended per run for auditability.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from energywise.common.config import Settings, load_settings
from energywise.common.logging import get_logger
from energywise.ingestion.boundaries import (
    county_reference,
    load_geojson,
    validate_against_static_reference,
)
from energywise.ingestion.cec import read_cec_workbook, to_bronze
from energywise.ingestion.download import DownloadedFile, download
from energywise.ingestion.sources import CA_COUNTY_BOUNDARIES, CEC_ELEC_COUNTY_MONTHLY
from energywise.jobs.data_governance import dataset_version, register_update
from energywise.jobs.spark_io import spark as _spark
from energywise.jobs.spark_io import to_spark_safe as _to_spark_safe
from energywise.processing.pipeline import build_medallion
from energywise.processing.validation import results_frame

log = get_logger(__name__)

TABLE_COMMENTS = {
    "bronze_cec_elec_county_monthly": (
        "Bronze: raw CEC monthly county electricity records (GWh) as delivered, with "
        "provenance columns. REAL public data (California Energy Commission)."
    ),
    "silver_cec_elec_county_monthly": (
        "Silver: CEC consumption standardized to one row per county (Census FIPS) x month "
        "x sector (residential / non_residential), GWh. REAL data."
    ),
    "gold_county_monthly_consumption": (
        "Gold: historical monthly electricity consumption per California county in GWh "
        "(residential, non-residential, total). data_type='historical'. REAL CEC data."
    ),
    "ref_ca_county": "Reference: California counties from official CA Open Data boundaries.",
    "data_quality_checks": "Validation results per ingestion run.",
}


def _stage_to_volume(f: DownloadedFile, volume_dir: Path) -> None:
    volume_dir.mkdir(parents=True, exist_ok=True)
    for p in (f.path, f.path.with_suffix(f.path.suffix + ".manifest.json")):
        shutil.copyfile(p, volume_dir / p.name)


def run(
    settings: Settings, *, force_download: bool = False, evaluate_live: bool = False
) -> None:  # pragma: no cover
    spark = _spark()
    cat, sch = settings.catalog, settings.schema
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cat}.{sch}")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {cat}.{sch}.raw")
    volume_dir = Path(f"/Volumes/{cat}/{sch}/raw")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        cec = download(
            CEC_ELEC_COUNTY_MONTHLY.name, settings.cec_elec_county_monthly_url,
            tmp_dir / "cec_elec_county_monthly.xlsx",
            timeout_seconds=settings.http_timeout_seconds, force=force_download,
        )  # fmt: skip
        geo = download(
            CA_COUNTY_BOUNDARIES.name, settings.county_boundaries_url,
            tmp_dir / "ca_county_boundaries.geojson",
            timeout_seconds=settings.http_timeout_seconds, force=force_download,
        )  # fmt: skip
        _stage_to_volume(cec, volume_dir)
        _stage_to_volume(geo, volume_dir)

        ref = county_reference(load_geojson(geo.path))
        validate_against_static_reference(ref)
        bronze = to_bronze(read_cec_workbook(cec.path), cec)

    tables = build_medallion(bronze)

    bronze_table = settings.table("bronze_cec_elec_county_monthly")
    already_loaded = spark.catalog.tableExists(bronze_table) and (
        spark.table(bronze_table).where(f"source_sha256 = '{cec.sha256}'").limit(1).count() > 0
    )
    if already_loaded:
        log.info("Bronze already contains source snapshot %s; skipping append", cec.sha256[:12])
    else:
        spark.createDataFrame(_to_spark_safe(bronze)).write.format("delta").mode(
            "append"
        ).saveAsTable(bronze_table)
        log.info("Appended %d bronze rows to %s", len(bronze), bronze_table)

    run_id = uuid.uuid4().hex
    checks = results_frame(tables.checks).assign(
        run_id=run_id,
        source_sha256=cec.sha256,
        checked_at_utc=pd.Timestamp(datetime.now(UTC)).tz_localize(None),
    )
    overwrite = {
        "silver_cec_elec_county_monthly": tables.silver,
        "gold_county_monthly_consumption": tables.gold_consumption,
        "ref_ca_county": ref,
    }
    for name, df in overwrite.items():
        spark.createDataFrame(_to_spark_safe(df)).write.format("delta").mode("overwrite").option(
            "overwriteSchema", "true"
        ).saveAsTable(settings.table(name))
        log.info("Wrote %d rows to %s", len(df), settings.table(name))
    spark.createDataFrame(_to_spark_safe(checks)).write.format("delta").mode("append").option(
        "mergeSchema", "true"
    ).saveAsTable(settings.table("data_quality_checks"))

    update_id = register_update(
        settings,
        source_sha256=cec.sha256,
        run_id=run_id,
        data_through=pd.Timestamp(tables.gold_consumption["period_month"].max()),
        row_count=len(tables.gold_consumption),
        checks=checks,
    )

    for name, comment in TABLE_COMMENTS.items():
        escaped = comment.replace("'", "\\'")
        spark.sql(f"COMMENT ON TABLE {settings.table(name)} IS '{escaped}'")
    log.info("Medallion build complete (run_id=%s, update_id=%s)", run_id, update_id)
    if evaluate_live:
        from energywise.jobs.live_learning import run_live_evaluation

        run_live_evaluation(
            settings,
            tables.gold_consumption,
            source_sha256=cec.sha256,
            update_id=update_id,
            ingestion_run_id=run_id,
            version=dataset_version(
                cec.sha256,
                tables.gold_consumption["period_month"].max(),
                len(tables.gold_consumption),
            ),
        )


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="EnergyWise medallion ingestion")
    parser.add_argument("--catalog", default=None)
    parser.add_argument("--schema", default=None)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--evaluate-live",
        action="store_true",
        help="Evaluate new complete data; audit only, no promotion",
    )
    args = parser.parse_args()
    overrides = {k: v for k, v in {"catalog": args.catalog, "schema": args.schema}.items() if v}
    run(
        load_settings(**overrides),
        force_download=args.force_download,
        evaluate_live=args.evaluate_live,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
