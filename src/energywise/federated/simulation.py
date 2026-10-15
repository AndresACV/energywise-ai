"""Flower (>=1.20 Message API) federated training of the demand MLP with FedAvg.

Each regional client holds only its own counties' training/validation rows. Per round:

1. The ServerApp (coordinator) sends the global weights plus a config record
   (learning rate, local epochs) to every client.
2. Each ClientApp loads the weights, trains locally for `local_epochs`, and replies with
   updated weights plus metadata (`num-examples`, train loss).
3. FedAvg averages the weights, weighted by `num-examples`.
4. Clients evaluate the new global model on their *local* validation split; the
   aggregated validation loss selects the best round (no pooled validation data).

This runs in Flower's simulation engine (Ray backend) on a single machine, so it
demonstrates the algorithm and message flow, not network-isolated infrastructure.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from energywise.common.logging import get_logger
from energywise.forecasting.model import ModelConfig, make_model, mse, train_epochs

log = get_logger(__name__)


@dataclass(frozen=True)
class ClientData:
    region: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray


@dataclass(frozen=True)
class FederatedConfig:
    num_rounds: int = 40
    local_epochs: int = 5
    model: ModelConfig = field(default_factory=ModelConfig)


@dataclass
class FederatedResult:
    best_round: int
    best_state: dict
    rounds: list[dict]  # per-round metrics (train/val loss, bytes)
    model_bytes: int
    total_bytes: int
    duration_s: float
    num_clients: int


def run_federated(clients: list[ClientData], cfg: FederatedConfig) -> FederatedResult:
    import torch
    from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
    from flwr.clientapp import ClientApp
    from flwr.serverapp import Grid, ServerApp
    from flwr.serverapp.strategy import FedAvg
    from flwr.simulation import run_simulation

    n_features = clients[0].x_train.shape[1]
    mcfg = cfg.model

    client_app = ClientApp()

    @client_app.train()
    def train(msg: Message, context: Context) -> Message:
        data = clients[int(context.node_config["partition-id"])]
        model = make_model(n_features, mcfg)
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
        conf = msg.content["config"]
        rnd = int(conf.get("server-round", 0))
        loss = train_epochs(
            model, data.x_train, data.y_train,
            epochs=int(conf["local-epochs"]), cfg=mcfg,
            seed=mcfg.seed + 1000 * rnd + int(context.node_config["partition-id"]),
        )  # fmt: skip
        metrics = MetricRecord({"train_loss": loss, "num-examples": len(data.y_train)})
        content = RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics})
        return Message(content=content, reply_to=msg)

    @client_app.evaluate()
    def evaluate(msg: Message, context: Context) -> Message:
        data = clients[int(context.node_config["partition-id"])]
        model = make_model(n_features, mcfg)
        model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
        metrics = MetricRecord(
            {"val_loss": mse(model, data.x_val, data.y_val), "num-examples": len(data.y_val)}
        )
        return Message(content=RecordDict({"metrics": metrics}), reply_to=msg)

    snapshots: dict[int, dict] = {}
    outcome: dict[str, object] = {}
    server_app = ServerApp()

    @server_app.main()
    def main(grid: Grid, context: Context) -> None:
        n = len(clients)
        strategy = FedAvg(
            fraction_train=1.0, fraction_evaluate=1.0,
            min_train_nodes=n, min_evaluate_nodes=n, min_available_nodes=n,
        )  # fmt: skip

        def snapshot(server_round: int, arrays: ArrayRecord) -> None:
            # Server-side hook used only to keep each round's global weights (no data access).
            snapshots[server_round] = {
                k: v.clone() for k, v in arrays.to_torch_state_dict().items()
            }
            return None

        initial = ArrayRecord(make_model(n_features, mcfg).state_dict())
        outcome["model_bytes"] = int(initial.count_bytes())
        outcome["result"] = strategy.start(
            grid=grid,
            initial_arrays=initial,
            num_rounds=cfg.num_rounds,
            train_config=ConfigRecord({"lr": mcfg.lr, "local-epochs": cfg.local_epochs}),
            evaluate_fn=snapshot,
        )

    t0 = time.perf_counter()
    torch.set_num_threads(1)  # one CPU per simulated client
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=len(clients),
        backend_config={"client_resources": {"num_cpus": 1, "num_gpus": 0.0}},
    )
    duration = time.perf_counter() - t0
    if "result" not in outcome:
        raise RuntimeError("Flower simulation finished without a result (see Flower logs)")
    result = outcome["result"]

    rounds = []
    for rnd in range(1, cfg.num_rounds + 1):
        tr = result.train_metrics_clientapp.get(rnd)
        ev = result.evaluate_metrics_clientapp.get(rnd)
        rounds.append(
            {
                "round": rnd,
                "train_loss": float(tr["train_loss"]) if tr else float("nan"),
                "val_loss": float(ev["val_loss"]) if ev else float("nan"),
            }
        )
    valid = [r for r in rounds if np.isfinite(r["val_loss"]) and r["round"] in snapshots]
    if not valid:
        raise RuntimeError("No evaluated rounds with weight snapshots")
    best = min(valid, key=lambda r: r["val_loss"])
    model_bytes = int(outcome["model_bytes"])
    per_round = 2 * len(clients) * model_bytes  # broadcast + client updates
    for r in rounds:
        r["bytes_exchanged"] = per_round
        r["cumulative_bytes"] = per_round * r["round"]
    log.info(
        "Federated training: %d clients, %d rounds, best round %d (val %.5f), %.1fs",
        len(clients), cfg.num_rounds, best["round"], best["val_loss"], duration,
    )  # fmt: skip
    return FederatedResult(
        best_round=int(best["round"]),
        best_state=snapshots[best["round"]],
        rounds=rounds,
        model_bytes=model_bytes,
        total_bytes=per_round * cfg.num_rounds,
        duration_s=duration,
        num_clients=len(clients),
    )
