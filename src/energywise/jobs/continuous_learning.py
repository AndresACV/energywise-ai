"""Databricks job: one or more continuous-learning ticks over replayed CEC history.

Per tick (see `energywise.simulation.replay` for the two clocks):

1. **Release** the next `step_months` of real history (simulation clock advances).
2. **Ingest** them into `sim_stream_county_monthly` with a Delta MERGE (idempotent).
3. **Detect** how many data months are newer than the champion's `data_through` tag.
4. If enough, **retrain** a federated candidate (Flower FedAvg, 5 regional clients) with a
   chronological split relative to the clock.
5. **Evaluate** candidate and current champion on the *same* most recent window.
6. **Register** the candidate in Unity Catalog; **promote** (alias `champion`) only if
   it is better - an inferior model never replaces a working champion.
7. **Publish** the champion's 1-12 month forecasts to `gold_live_forecasts` for the app.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime

import pandas as pd

from energywise.common.config import Settings, load_settings
from energywise.common.logging import get_logger
from energywise.federated.simulation import FederatedConfig
from energywise.forecasting.experiment import ExperimentConfig, run_experiment
from energywise.forecasting.features import build_feature_frame, feature_matrix, to_gwh
from energywise.forecasting.metrics import smape
from energywise.forecasting.recursive import recursive_forecast
from energywise.jobs.data_governance import DATA_UPDATES
from energywise.jobs.spark_io import read_table, spark, to_spark_safe, write_table
from energywise.simulation.replay import (
    ReplayConfig,
    advance,
    cycle_split,
    new_months_since,
    promotion_decision,
    release,
)

log = get_logger(__name__)

STREAM = "sim_stream_county_monthly"
TICKS = "sim_replay_ticks"
PROMOTIONS = "gold_model_promotions"
LIVE = "gold_live_forecasts"
MODEL = "demand_forecaster"
ALIAS = "champion"


# Explicit schema for decision records: the first tick has no champion, and Spark cannot
# infer a column type from all-null values.
PROMOTION_DTYPES: dict[str, str] = {
    "tick": "int64", "sim_clock": "datetime64[ns]", "wall_clock_utc": "datetime64[ns]",
    "new_months": "int64", "retrained": "bool", "promoted": "bool", "reason": "object",
    "champion_version_before": "Int64", "candidate_version": "Int64",
    "champion_version_after": "Int64", "candidate_smape": "float64",
    "champion_smape": "float64", "seasonal_naive_smape": "float64",
    "eval_window_start": "datetime64[ns]", "eval_window_end": "datetime64[ns]",
    "fl_rounds": "Int64",
    "data_update_id": "object",
}  # fmt: skip


def promotion_frame(row: dict[str, object]) -> pd.DataFrame:
    """One-row DataFrame with every promotion column present and explicitly typed."""
    full = {col: row.get(col) for col in PROMOTION_DTYPES}
    df = pd.DataFrame([full])
    for col, dtype in PROMOTION_DTYPES.items():
        if dtype.startswith("datetime"):
            df[col] = pd.to_datetime(df[col])
        elif dtype == "float64":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        else:
            df[col] = df[col].astype(dtype)
    return df


def _now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(UTC)).tz_localize(None)


def _table_exists(settings: Settings, name: str) -> bool:  # pragma: no cover
    return spark().catalog.tableExists(settings.table(name))


def _merge_arrivals(settings: Settings, arrivals: pd.DataFrame) -> None:  # pragma: no cover
    """Delta MERGE on (county_fips, period_month): re-running a tick is a no-op."""
    target = settings.table(STREAM)
    sdf = spark().createDataFrame(to_spark_safe(arrivals))
    if not _table_exists(settings, STREAM):
        sdf.write.format("delta").saveAsTable(target)
        return
    sdf.createOrReplaceTempView("ew_arrivals")
    spark().sql(
        f"""MERGE INTO {target} t USING ew_arrivals s
            ON t.county_fips = s.county_fips AND t.period_month = s.period_month
            WHEN MATCHED THEN UPDATE SET *
            WHEN NOT MATCHED THEN INSERT *"""
    )


def _approval_row(settings: Settings, approval_id: str) -> pd.Series:  # pragma: no cover
    if not spark().catalog.tableExists(settings.table(DATA_UPDATES)):
        raise RuntimeError(
            f"{settings.table(DATA_UPDATES)} does not exist; run ingestion before analysis"
        )
    updates = read_table(settings, DATA_UPDATES)
    match = updates[updates["update_id"] == approval_id]
    if match.empty:
        raise RuntimeError(f"dataset update {approval_id!r} was not found")
    row = match.sort_values("detected_at_utc").iloc[-1]
    if str(row["status"]) != "APPROVED":
        raise RuntimeError(
            f"dataset update {approval_id!r} is {row['status']}, expected APPROVED"
        )
    return row


def _set_approval_status(
    settings: Settings,
    approval_id: str,
    status: str,
    analysis_run_id: str,
    failure_reason: str = "",
) -> None:  # pragma: no cover
    allowed = {"PROCESSING", "PROCESSED", "FAILED"}
    if status not in allowed:
        raise ValueError(f"unsupported analysis status: {status}")
    safe_id = approval_id.replace("'", "''")
    safe_run = analysis_run_id.replace("'", "''")
    safe_reason = failure_reason.replace("'", "''")
    timestamp = _now().strftime("%Y-%m-%d %H:%M:%S")
    processed = f", processed_at_utc = TIMESTAMP '{timestamp}'" if status != "PROCESSING" else ""
    spark().sql(
        f"""UPDATE {settings.table(DATA_UPDATES)}
            SET status = '{status}', analysis_run_id = '{safe_run}',
                failure_reason = '{safe_reason}'{processed}
            WHERE update_id = '{safe_id}'"""
    )


def _champion(client, name: str):  # pragma: no cover
    try:
        return client.get_model_version_by_alias(name, ALIAS)
    except Exception:  # noqa: BLE001 - MLflow raises RestException when alias is absent
        return None


def _load_version(name: str, mv):  # pragma: no cover
    import mlflow

    model = mlflow.pytorch.load_model(f"models:/{name}/{mv.version}")
    levels = pd.Series(mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/levels.json"))
    return model, levels


def _window_smape(model, levels: pd.Series, stream: pd.DataFrame, split) -> float:
    """One-step-ahead sMAPE of `model` on the split's test window."""
    from energywise.forecasting.model import predict

    frame = build_feature_frame(stream, levels)
    m = frame["period_month"]
    win = frame[(m > pd.Timestamp(split.val_end)) & (m <= pd.Timestamp(split.test_end))]
    yhat = to_gwh(win, predict(model, feature_matrix(win)[0]))
    return smape(win["total_gwh"].to_numpy(), yhat)


def run_tick(
    settings: Settings, cfg: ReplayConfig, fl: FederatedConfig, reset: bool,
    data_update_id: str | None = None,
) -> bool:  # pragma: no cover
    """Execute one tick. Returns False when the replay has consumed all history."""
    import mlflow
    from mlflow import MlflowClient

    from energywise.forecasting.tracking import configure_mlflow, log_torch_model

    configure_mlflow()
    client = MlflowClient()
    model_name = settings.table(MODEL)
    gold = read_table(settings, "gold_county_monthly_consumption")
    gold["period_month"] = pd.to_datetime(gold["period_month"])
    last_available = gold["period_month"].max()

    ticks = None if reset or not _table_exists(settings, TICKS) else read_table(settings, TICKS)
    if ticks is None or ticks.empty:
        tick, prev_clock, clock = 0, None, pd.Timestamp(cfg.start_clock)
        for name in (STREAM, TICKS, PROMOTIONS, LIVE):
            spark().sql(f"DROP TABLE IF EXISTS {settings.table(name)}")
        if _champion(client, model_name) is not None:
            client.delete_registered_model_alias(model_name, ALIAS)
        log.info("Replay reset: initial backfill through %s", clock.date())
    else:
        last = ticks.sort_values("tick").iloc[-1]
        tick, prev_clock = int(last["tick"]) + 1, pd.Timestamp(last["sim_clock"])
        clock = advance(prev_clock, cfg.step_months)
        if prev_clock >= last_available:
            log.info("Replay complete: simulation clock already at %s", prev_clock.date())
            return False
        clock = min(clock, last_available)

    # 1-2. Release and ingest new measurements.
    arrivals = release(gold, prev_clock, clock)
    arrivals = arrivals[["county_fips", "county_name", "period_month", "total_gwh"]].assign(
        sim_clock=clock, ingested_at_utc=_now(), source_name=gold["source_name"].iloc[0]
    )
    _merge_arrivals(settings, arrivals)
    stream = read_table(settings, STREAM)
    stream["period_month"] = pd.to_datetime(stream["period_month"])
    log.info("Tick %d: sim clock %s, released %d rows", tick, clock.date(), len(arrivals))

    # 3. Detect new data relative to the champion.
    champ = _champion(client, model_name)
    data_through = pd.Timestamp(champ.tags["data_through"]) if champ else None
    n_new = new_months_since(stream, data_through)
    decision_row: dict[str, object] = {
        "tick": tick, "sim_clock": clock, "wall_clock_utc": _now(), "new_months": n_new,
        "champion_version_before": int(champ.version) if champ else None,
        "data_update_id": data_update_id,
    }  # fmt: skip
    retrain = n_new >= cfg.retrain_min_new_months

    champion_model, champion_levels = (None, None)
    if champ:
        champion_model, champion_levels = _load_version(model_name, champ)

    if retrain:
        # 4. Retrain a federated candidate.
        split = cycle_split(clock, cfg.eval_window_months)
        exp_cfg = ExperimentConfig(split=split, federated=fl, learned_models=("federated",))
        result = run_experiment(stream, exp_cfg)
        test = result.metrics[(result.metrics.split == "test") & (result.metrics.region == "ALL")]
        cand_smape = float(test.loc[test.model == "federated", "smape_pct"].iloc[0])
        naive_smape = float(test.loc[test.model == "seasonal_naive", "smape_pct"].iloc[0])
        # 5. Evaluate the champion on the same window.
        champ_smape = (
            _window_smape(champion_model, champion_levels, stream, split) if champ else None
        )
        # 6. Register candidate; promote only if better.
        with mlflow.start_run(run_name=f"continuous_learning_tick_{tick}"):
            mlflow.log_params({**exp_cfg.params(), "sim_clock": str(clock.date()), "tick": tick})
            mlflow.log_metrics(
                {"candidate_test_smape": cand_smape, "naive_test_smape": naive_smape}
            )
            if champ_smape is not None:
                mlflow.log_metric("champion_test_smape", champ_smape)
            mlflow.log_dict({k: float(v) for k, v in result.levels.items()}, "levels.json")
            info = log_torch_model(
                result.models["federated"], result.x_example, registered_model_name=model_name
            )
        version = str(info.registered_model_version)
        decision = promotion_decision(cand_smape, champ_smape, cfg.min_improvement_pct)
        client.set_model_version_tag(model_name, version, "data_through", str(clock.date()))
        client.set_model_version_tag(model_name, version, "sim_clock", str(clock.date()))
        client.set_model_version_tag(model_name, version, "eval_window_smape", f"{cand_smape:.4f}")
        client.set_model_version_tag(
            model_name, version, "status", "promoted" if decision.promote else "rejected"
        )
        if decision.promote:
            client.set_registered_model_alias(model_name, ALIAS, version)
            champion_model, champion_levels = result.models["federated"], result.levels
        decision_row.update(
            retrained=True, candidate_version=int(version), candidate_smape=cand_smape,
            champion_smape=champ_smape, seasonal_naive_smape=naive_smape,
            promoted=decision.promote, reason=decision.reason,
            eval_window_start=advance(pd.Timestamp(split.val_end), 1),
            eval_window_end=pd.Timestamp(split.test_end), fl_rounds=fl.num_rounds,
        )  # fmt: skip
        log.info("Tick %d decision: %s", tick, decision.reason)
    else:
        decision_row.update(
            retrained=False, promoted=False,
            reason=f"only {n_new} new month(s) < {cfg.retrain_min_new_months}: no retraining",
        )  # fmt: skip

    champ_after = _champion(client, model_name)
    decision_row["champion_version_after"] = int(champ_after.version) if champ_after else None
    promo = promotion_frame(decision_row)
    write_table(settings, PROMOTIONS, promo, mode="append",
                comment="Continuous-learning model decisions per simulation tick.")  # fmt: skip
    write_table(
        settings, TICKS,
        promo[["tick", "sim_clock", "wall_clock_utc", "new_months", "retrained", "promoted"]],
        mode="append", comment="Replay simulation state: one row per tick.",
    )  # fmt: skip

    # 7. Publish the champion's forecasts beyond the simulation clock.
    if champion_model is not None:
        from energywise.forecasting.model import predict

        fc = recursive_forecast(
            stream, champion_levels,
            lambda f: predict(champion_model, feature_matrix(f)[0]), horizon=12,
        )  # fmt: skip
        fc = fc.assign(
            sim_clock=clock, champion_version=decision_row["champion_version_after"],
            model="federated_champion", data_type="predicted", published_at_utc=_now(),
        )  # fmt: skip
        write_table(settings, LIVE, fc, mode="append",
                    comment="Champion model forecasts published at each simulation tick "
                    "(1-12 months after sim_clock). Replay of real CEC history.")  # fmt: skip
        log.info("Published %d forecast rows at sim clock %s", len(fc), clock.date())
    return True


def main() -> None:  # pragma: no cover
    p = argparse.ArgumentParser(description="EnergyWise continuous-learning replay")
    p.add_argument("--catalog")
    p.add_argument("--schema")
    p.add_argument("--ticks", type=int, default=1, help="ticks to execute in this run")
    p.add_argument("--reset", default="false", help="'true' restarts the replay from start-clock")
    p.add_argument("--start-clock", default=ReplayConfig.start_clock)
    p.add_argument("--step-months", type=int, default=ReplayConfig.step_months)
    p.add_argument(
        "--retrain-min-new-months", type=int, default=ReplayConfig.retrain_min_new_months
    )
    p.add_argument("--min-improvement-pct", type=float, default=0.0)
    p.add_argument("--fl-rounds", type=int, default=30)
    p.add_argument("--fl-local-epochs", type=int, default=5)
    p.add_argument("--approval-id", default="")
    p.add_argument("--require-approval", default="false")
    a = p.parse_args()
    overrides = {k: v for k, v in {"catalog": a.catalog, "schema": a.schema}.items() if v}
    settings = load_settings(**overrides)
    cfg = ReplayConfig(a.start_clock, a.step_months, a.retrain_min_new_months, 12,
                       a.min_improvement_pct)  # fmt: skip
    fl = FederatedConfig(num_rounds=a.fl_rounds, local_epochs=a.fl_local_epochs)
    log.info("Replay config: %s", json.dumps(cfg.__dict__))
    require_approval = a.require_approval.strip().lower() in ("1", "true", "yes")
    approval_id = a.approval_id.strip() or None
    analysis_run_id = f"analysis_{uuid.uuid4().hex}"
    if require_approval:
        if not approval_id:
            raise RuntimeError("--approval-id is required when --require-approval is enabled")
        _approval_row(settings, approval_id)
        _set_approval_status(settings, approval_id, "PROCESSING", analysis_run_id)
    try:
        for i in range(a.ticks):
            reset = a.reset.strip().lower() in ("1", "true", "yes")
            if not run_tick(
                settings, cfg, fl, reset=reset and i == 0, data_update_id=approval_id
            ):
                break
        if require_approval:
            _set_approval_status(settings, approval_id, "PROCESSED", analysis_run_id)
    except Exception as exc:
        if require_approval:
            _set_approval_status(settings, approval_id, "FAILED", analysis_run_id, str(exc))
        raise


if __name__ == "__main__":  # pragma: no cover
    main()
