import pandas as pd

from energywise.jobs.data_governance import (
    UPDATE_DTYPES,
    dataset_version,
    update_frame,
    update_record,
)


def _checks(*, failed_error: bool = False) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "check_name": "row_count",
                "passed": not failed_error,
                "severity": "error",
                "detail": "row count is valid" if not failed_error else "row count is invalid",
            },
            {"check_name": "freshness", "passed": False, "severity": "warning", "detail": "late"},
        ]
    )


def test_dataset_version_is_stable_for_one_source_snapshot():
    args = ("abc123", pd.Timestamp("2024-12-01"), 58 * 204)
    assert dataset_version(*args) == dataset_version(*args)
    assert dataset_version(*args) != dataset_version("different", args[1], args[2])


def test_update_record_records_quality_without_human_review():
    row = update_record(
        source_sha256="abc123",
        run_id="run-1",
        data_through=pd.Timestamp("2024-12-01"),
        row_count=10,
        checks=_checks(),
    )
    assert row["status"] == "QUALITY_PASSED"
    assert row["quality_passed"] is True
    assert row["quality_warning_count"] == 1
    assert row["quality_error_count"] == 0


def test_update_record_blocks_analysis_on_quality_error():
    row = update_record(
        source_sha256="abc123",
        run_id="run-1",
        data_through=pd.Timestamp("2024-12-01"),
        row_count=10,
        checks=_checks(failed_error=True),
    )
    assert row["status"] == "BLOCKED_QUALITY"
    assert row["quality_passed"] is False
    assert "row count is invalid" in row["failure_reason"]


def test_update_frame_has_all_spark_safe_columns_and_types():
    row = update_record(
        source_sha256="abc123",
        run_id="run-1",
        data_through=pd.Timestamp("2024-12-01"),
        row_count=10,
        checks=_checks(),
    )
    frame = update_frame([row])
    assert list(frame.columns) == list(UPDATE_DTYPES)
    assert frame.row_count.dtype == "int64"
    assert frame.quality_passed.dtype == "bool"
    assert pd.isna(frame.approved_at_utc.iloc[0])


def test_existing_legacy_snapshot_is_reused_without_rewriting(monkeypatch):
    from energywise.jobs import data_governance as governance

    version = dataset_version("abc123", pd.Timestamp("2024-12-01"), 10)
    legacy = pd.DataFrame([{"dataset_version": version, "update_id": "legacy-1",
                            "status": "PENDING_REVIEW", "analysis_run_id": "historic-run"}])
    before = legacy.copy(deep=True)
    monkeypatch.setattr(governance, "_table_exists", lambda _: True)
    monkeypatch.setattr(governance, "read_table", lambda *_: legacy)
    def forbidden(*args, **kwargs):
        raise AssertionError("An existing snapshot must never be rewritten")
    monkeypatch.setattr(governance, "write_table", forbidden)
    assert governance.register_update(None, source_sha256="abc123", run_id="new-run",
        data_through=pd.Timestamp("2024-12-01"), row_count=10, checks=_checks()) == "legacy-1"
    pd.testing.assert_frame_equal(legacy, before)
