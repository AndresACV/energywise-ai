"""Small PyTorch MLP shared by the local, centralized and federated forecasters.

Every training regime uses this exact architecture and optimizer so that differences in
results come from *who trains on which data*, not from model capacity.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    hidden: tuple[int, ...] = (32, 16)
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 300
    patience: int = 30
    seed: int = 42


class DemandMLP(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...] = (32, 16)):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_features
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_model(n_features: int, cfg: ModelConfig) -> DemandMLP:
    set_seed(cfg.seed)
    return DemandMLP(n_features, cfg.hidden)


def train_epochs(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int,
    cfg: ModelConfig,
    seed: int,
) -> float:
    """Run `epochs` passes of mini-batch Adam; returns the mean loss of the last epoch.

    A fresh optimizer per call mirrors what a federated client does each round.
    """
    # torch.tensor copies: arrays arriving via Ray's object store are read-only.
    xt, yt = torch.tensor(x), torch.tensor(y)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    model.train()
    last = float("nan")
    for _ in range(epochs):
        perm = torch.randperm(len(xt), generator=gen)
        total, n = 0.0, 0
        for i in range(0, len(xt), cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)
        last = total / max(n, 1)
    return last


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.tensor(x)).numpy().astype(np.float64)


def mse(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((predict(model, x) - y) ** 2))


@dataclass
class FitResult:
    model: DemandMLP
    best_epoch: int
    best_val_loss: float
    epochs_run: int
    history: list[tuple[int, float, float]]  # (epoch, train_loss, val_loss)


def fit_early_stopping(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    cfg: ModelConfig,
    init_state: dict | None = None,
) -> FitResult:
    """Train with early stopping on validation MSE; restores the best weights.

    With `init_state`, training starts from those weights (local fine-tuning) and epoch 0
    (the unmodified initial weights) is a valid outcome if fine-tuning never helps.
    """
    model = make_model(x_train.shape[1], cfg)
    best_state, best_loss, best_epoch, waited = None, float("inf"), 0, 0
    if init_state is not None:
        model.load_state_dict(init_state)
        best_state, best_loss = copy.deepcopy(model.state_dict()), mse(model, x_val, y_val)
    history: list[tuple[int, float, float]] = []
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        tr = train_epochs(model, x_train, y_train, epochs=1, cfg=cfg, seed=cfg.seed + epoch)
        val = mse(model, x_val, y_val)
        history.append((epoch, tr, val))
        if val < best_loss - 1e-7:
            best_state, best_loss, best_epoch, waited = (
                copy.deepcopy(model.state_dict()), val, epoch, 0
            )  # fmt: skip
        else:
            waited += 1
            if waited >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FitResult(model, best_epoch, best_loss, epoch, history)


def state_dict_bytes(model: nn.Module) -> int:
    return int(sum(t.numel() * t.element_size() for t in model.state_dict().values()))
