"""Model / Flower tests. Skipped where torch cannot load (e.g. Windows App Control);
they run on Databricks via the `energywise_tests` job."""

import numpy as np
import pandas as pd
import pytest

try:
    import torch  # noqa: F401
except (ImportError, OSError) as exc:  # OSError: DLL blocked by OS policy
    pytest.skip(f"torch unavailable: {exc}", allow_module_level=True)

from energywise.common.counties import CA_COUNTIES, COUNTY_FIPS
from energywise.federated.simulation import FederatedConfig
from energywise.forecasting.experiment import ExperimentConfig, run_experiment
from energywise.forecasting.features import SplitConfig
from energywise.forecasting.model import ModelConfig, fit_early_stopping, make_model, mse


def test_mlp_learns_a_linear_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 4)).astype(np.float32)
    y = (x @ np.array([0.5, -0.2, 0.1, 0.0], dtype=np.float32)).astype(np.float32)
    cfg = ModelConfig(max_epochs=80, patience=10)
    untrained = mse(make_model(4, cfg), x[500:], y[500:])
    fit = fit_early_stopping(x[:400], y[:400], x[400:500], y[400:500], cfg)
    assert mse(fit.model, x[500:], y[500:]) < 0.2 * untrained
    assert 1 <= fit.best_epoch <= fit.epochs_run


def test_seeded_model_init_is_reproducible():
    a, b = make_model(5, ModelConfig(seed=3)), make_model(5, ModelConfig(seed=3))
    for ta, tb in zip(a.state_dict().values(), b.state_dict().values(), strict=True):
        assert torch.equal(ta, tb)


def _synthetic_gold(months: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for i, name in enumerate(CA_COUNTIES):
        scale = 5.0 + 50 * (i % 7)
        for m in pd.date_range("2015-01-01", periods=months, freq="MS"):
            v = scale * (1 + 0.25 * np.sin(2 * np.pi * m.month / 12)) * (1 + 0.02 * rng.normal())
            rows.append((COUNTY_FIPS[name], name, m, v))
    return pd.DataFrame(rows, columns=["county_fips", "county_name", "period_month", "total_gwh"])


def test_experiment_end_to_end_with_flower():
    cfg = ExperimentConfig(
        split=SplitConfig("2017-12-01", "2018-12-01", "2019-12-01"),
        model=ModelConfig(max_epochs=5, patience=3),
        federated=FederatedConfig(num_rounds=3, local_epochs=1, model=ModelConfig(max_epochs=5)),
        forecast_horizon=3,
    )
    result = run_experiment(_synthetic_gold(), cfg)
    assert set(result.predictions.model) == {
        "seasonal_naive", "local", "centralized", "federated", "federated_ft"
    }  # fmt: skip
    assert len(result.fl_rounds) == 3 and result.fl_rounds.is_best_round.sum() == 1
    assert (result.fl_rounds.bytes_exchanged == 2 * 5 * result.fl_rounds.model_bytes).all()
    test = result.metrics[(result.metrics.split == "test") & (result.metrics.region == "ALL")]
    assert len(test) == 5 and test.smape_pct.notna().all()
    assert set(result.forecasts.model) == set(result.predictions.model)
    assert result.forecasts.horizon_months.max() == 3
    assert result.forecasts.predicted_gwh.gt(0).all()


def test_finetuning_never_worse_than_start_on_validation():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 3)).astype(np.float32)
    y = (x[:, 0] * 0.3).astype(np.float32)
    cfg = ModelConfig(max_epochs=30, patience=5)
    base = fit_early_stopping(x[:200], y[:200], x[200:], y[200:], cfg)
    start = mse(base.model, x[200:], y[200:])
    ft = fit_early_stopping(x[:200], y[:200], x[200:], y[200:], cfg,
                            init_state=base.model.state_dict())  # fmt: skip
    assert ft.best_val_loss <= start + 1e-9
