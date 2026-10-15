"""H1 experiment: seasonal-naive vs local vs centralized vs federated (FedAvg) forecasters.

All learned models share the same features, architecture and optimizer; they differ
only in which data they may train on:

* local        - one model per region, trained only on that region's counties
* centralized  - one model trained on all counties pooled (upper-bound reference;
                 requires sharing raw data, which federation avoids)
* federated    - one global model trained by FedAvg over regional clients (Flower)
* federated_ft - the FedAvg global model fine-tuned by each client on its own data
                 (personalization; still no raw-data sharing). Added after the first
                 results as an exploratory, standard remedy for client heterogeneity.

Model selection uses the validation window only; reported results use the test window.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import torch

from energywise.common.logging import get_logger
from energywise.common.regions import REGIONS
from energywise.federated.simulation import ClientData, FederatedConfig, run_federated
from energywise.forecasting.baselines import seasonal_naive
from energywise.forecasting.evaluation import h1_comparisons, metrics_table
from energywise.forecasting.features import (
    FEATURE_COLUMNS,
    SplitConfig,
    build_feature_frame,
    county_levels,
    feature_matrix,
    to_gwh,
)
from energywise.forecasting.model import (
    DemandMLP,
    ModelConfig,
    fit_early_stopping,
    make_model,
    predict,
    state_dict_bytes,
)
from energywise.forecasting.recursive import recursive_forecast

log = get_logger(__name__)

MODELS = ("seasonal_naive", "local", "centralized", "federated", "federated_ft")


@dataclass(frozen=True)
class ExperimentConfig:
    split: SplitConfig = field(default_factory=SplitConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    forecast_horizon: int = 12
    learned_models: tuple[str, ...] = ("local", "centralized", "federated", "federated_ft")
    finetune_lr_factor: float = 0.3  # fine-tuning uses lr * factor
    finetune_max_epochs: int = 100

    def params(self) -> dict[str, object]:
        return {
            "train_end": self.split.train_end,
            "val_end": self.split.val_end,
            "test_end": self.split.test_end,
            "hidden": "x".join(map(str, self.model.hidden)),
            "lr": self.model.lr,
            "weight_decay": self.model.weight_decay,
            "batch_size": self.model.batch_size,
            "max_epochs": self.model.max_epochs,
            "patience": self.model.patience,
            "seed": self.model.seed,
            "fl_rounds": self.federated.num_rounds,
            "fl_local_epochs": self.federated.local_epochs,
            "n_features": len(FEATURE_COLUMNS),
            "regions": ",".join(REGIONS),
            "forecast_horizon": self.forecast_horizon,
            "learned_models": ",".join(self.learned_models),
            "finetune_lr_factor": self.finetune_lr_factor,
            "finetune_max_epochs": self.finetune_max_epochs,
        }


@dataclass
class ExperimentResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    h1: pd.DataFrame
    training: pd.DataFrame
    fl_rounds: pd.DataFrame
    forecasts: pd.DataFrame
    models: dict[str, DemandMLP]
    levels: pd.Series
    config: ExperimentConfig
    x_example: np.ndarray  # a few training feature rows (MLflow signature / input example)


def _xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return feature_matrix(frame)


def _predict_fn(model: DemandMLP):
    return lambda frame: predict(model, feature_matrix(frame)[0])


def run_experiment(gold: pd.DataFrame, cfg: ExperimentConfig | None = None) -> ExperimentResult:
    cfg = cfg or ExperimentConfig()
    levels = county_levels(gold, cfg.split.train_end)
    frame = build_feature_frame(gold, levels)
    frame["split"] = cfg.split.label(frame["period_month"])
    frame = frame[frame["split"] != "excluded"].reset_index(drop=True)
    train, val = frame[frame.split == "train"], frame[frame.split == "val"]
    log.info(
        "Rows: train=%d val=%d test=%d", len(train), len(val), int((frame.split == "test").sum())
    )

    preds: dict[str, np.ndarray] = {"seasonal_naive": seasonal_naive(frame)}
    training: list[dict] = []
    models: dict[str, DemandMLP] = {}

    if "local" in cfg.learned_models:
        _train_local(frame, train, val, cfg, preds, models, training)
    if "centralized" in cfg.learned_models:
        _train_centralized(frame, train, val, cfg, preds, models, training)

    fl_rounds = pd.DataFrame()
    if "federated" in cfg.learned_models or "federated_ft" in cfg.learned_models:
        fl_rounds = _train_federated(frame, train, val, cfg, preds, models, training)
    if "federated_ft" in cfg.learned_models:
        _finetune_federated(frame, train, val, cfg, preds, models, training)

    ident = frame[["county_fips", "county_name", "region", "period_month", "split"]]
    predictions = pd.concat(
        [
            ident.assign(model=name, actual_gwh=frame["total_gwh"].to_numpy(), predicted_gwh=p)
            for name, p in preds.items()
        ],
        ignore_index=True,
    )
    metrics = metrics_table(predictions)
    h1 = h1_comparisons(predictions)
    training_df = pd.DataFrame(training)
    if models:
        training_df["model_param_bytes"] = state_dict_bytes(next(iter(models.values())))

    forecasts = (
        _future_forecasts(gold, levels, models, cfg) if cfg.forecast_horizon > 0 else pd.DataFrame()
    )
    return ExperimentResult(
        predictions=predictions, metrics=metrics, h1=h1, training=training_df,
        fl_rounds=fl_rounds, forecasts=forecasts, models=models, levels=levels, config=cfg,
        x_example=_xy(train.head(20))[0],
    )  # fmt: skip


def _train_local(frame, train, val, cfg, preds, models, training) -> None:
    """One model per region, trained and early-stopped on its own data only."""
    local_pred = np.full(len(frame), np.nan)
    rows = []
    t0 = time.perf_counter()
    for region in REGIONS:
        tr, va = train[train.region == region], val[val.region == region]
        fit = fit_early_stopping(*_xy(tr), *_xy(va), cfg.model)
        models[f"local_{region}"] = fit.model
        mask = (frame.region == region).to_numpy()
        local_pred[mask] = to_gwh(frame[mask], predict(fit.model, _xy(frame[mask])[0]))
        rows.append(
            {"model": "local", "region": region, "epochs_or_rounds": fit.best_epoch,
             "n_train_rows": len(tr), "best_val_loss": fit.best_val_loss,
             "comm_bytes": 0}
        )  # fmt: skip
    local_s = time.perf_counter() - t0
    for row in rows:
        row["duration_s"] = local_s / len(REGIONS)
    training.extend(rows)
    preds["local"] = local_pred


def _train_centralized(frame, train, val, cfg, preds, models, training) -> None:
    """Pooled data: reference upper bound that requires sharing raw data."""
    t0 = time.perf_counter()
    fit = fit_early_stopping(*_xy(train), *_xy(val), cfg.model)
    models["centralized"] = fit.model
    preds["centralized"] = to_gwh(frame, predict(fit.model, _xy(frame)[0]))
    training.append(
        {"model": "centralized", "region": "ALL", "epochs_or_rounds": fit.best_epoch,
         "n_train_rows": len(train), "best_val_loss": fit.best_val_loss,
         "comm_bytes": int(train[list(FEATURE_COLUMNS)].to_numpy(np.float32).nbytes),
         "duration_s": time.perf_counter() - t0}
    )  # fmt: skip


def _train_federated(frame, train, val, cfg, preds, models, training) -> pd.DataFrame:
    """FedAvg over regional clients; only model weights leave each client."""
    clients = [
        ClientData(region, *_xy(train[train.region == region]), *_xy(val[val.region == region]))
        for region in REGIONS
    ]
    fed = run_federated(clients, cfg.federated)
    model = make_model(len(FEATURE_COLUMNS), cfg.model)
    model.load_state_dict({k: torch.as_tensor(v) for k, v in fed.best_state.items()})
    models["federated"] = model
    preds["federated"] = to_gwh(frame, predict(model, _xy(frame)[0]))
    fl_rounds = pd.DataFrame(fed.rounds).assign(
        num_clients=fed.num_clients, model_bytes=fed.model_bytes,
        is_best_round=lambda d: d["round"] == fed.best_round,
    )  # fmt: skip
    training.append(
        {"model": "federated", "region": "ALL", "epochs_or_rounds": fed.best_round,
         "n_train_rows": len(train), "best_val_loss": float(fl_rounds.val_loss.min()),
         "comm_bytes": fed.total_bytes,  # all rounds actually run
         "duration_s": fed.duration_s}
    )  # fmt: skip
    return fl_rounds


def _finetune_federated(frame, train, val, cfg, preds, models, training) -> None:
    """Each client fine-tunes the global FedAvg model on its own data (early-stopped)."""
    ft_cfg = replace(
        cfg.model, lr=cfg.model.lr * cfg.finetune_lr_factor, max_epochs=cfg.finetune_max_epochs
    )
    global_state = models["federated"].state_dict()
    out = np.full(len(frame), np.nan)
    for region in REGIONS:
        tr, va = train[train.region == region], val[val.region == region]
        t0 = time.perf_counter()
        fit = fit_early_stopping(*_xy(tr), *_xy(va), ft_cfg, init_state=global_state)
        models[f"federated_ft_{region}"] = fit.model
        mask = (frame.region == region).to_numpy()
        out[mask] = to_gwh(frame[mask], predict(fit.model, _xy(frame[mask])[0]))
        training.append(
            {"model": "federated_ft", "region": region, "epochs_or_rounds": fit.best_epoch,
             "n_train_rows": len(tr), "best_val_loss": fit.best_val_loss, "comm_bytes": 0,
             "duration_s": time.perf_counter() - t0}
        )  # fmt: skip
    preds["federated_ft"] = out


def _future_forecasts(
    gold: pd.DataFrame, levels: pd.Series, models: dict[str, DemandMLP], cfg: ExperimentConfig
) -> pd.DataFrame:
    """Recursive 1..H month forecasts beyond the last observation, for every model."""

    def regional_fn(prefix: str):
        def fn(frame: pd.DataFrame) -> np.ndarray:
            out = np.zeros(len(frame))
            for region in REGIONS:
                mask = (frame.region == region).to_numpy()
                if mask.any():
                    x = feature_matrix(frame[mask])[0]
                    out[mask] = predict(models[f"{prefix}_{region}"], x)
            return out

        return fn

    fns = {"seasonal_naive": lambda f: np.zeros(len(f))}
    for prefix in ("local", "federated_ft"):
        if all(f"{prefix}_{r}" in models for r in REGIONS):
            fns[prefix] = regional_fn(prefix)
    for name in ("centralized", "federated"):
        if name in models:
            fns[name] = _predict_fn(models[name])
    parts = [
        recursive_forecast(gold, levels, fn, cfg.forecast_horizon).assign(model=name)
        for name, fn in fns.items()
    ]
    return pd.concat(parts, ignore_index=True).assign(data_type="predicted")


def seed_robustness(
    gold: pd.DataFrame, cfg: ExperimentConfig, seeds: tuple[int, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-run the experiment with different seeds (init, shuffling, client training).

    Returns (test metrics per seed x model x region, H1 comparisons per seed). Differences
    between models smaller than the seed-to-seed spread should not be interpreted.
    """
    metrics, h1 = [], []
    for seed in seeds:
        model_cfg = replace(cfg.model, seed=seed)
        run_cfg = replace(
            cfg, model=model_cfg, federated=replace(cfg.federated, model=model_cfg),
            forecast_horizon=0,
        )  # fmt: skip
        res = run_experiment(gold, run_cfg)
        metrics.append(res.metrics[res.metrics.split == "test"].assign(seed=seed))
        h1.append(res.h1.assign(seed=seed))
        log.info("Seed %d done", seed)
    return pd.concat(metrics, ignore_index=True), pd.concat(h1, ignore_index=True)
