"""Torch-free evaluation helpers: metric tables and paired comparisons for H1."""

from __future__ import annotations

import numpy as np
import pandas as pd

from energywise.forecasting.metrics import metrics_by_group


def metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Metrics per model x split x region, plus region='ALL' (all counties pooled)."""
    by_region = metrics_by_group(predictions, ["model", "split", "region"])
    overall = metrics_by_group(predictions, ["model", "split"]).assign(region="ALL")
    return pd.concat([by_region, overall], ignore_index=True)


def paired_bootstrap(
    diff: np.ndarray, *, n_boot: int = 5000, seed: int = 7, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Mean of paired differences with a percentile bootstrap confidence interval."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(diff.mean()), float(lo), float(hi)


def h1_comparisons(
    predictions: pd.DataFrame,
    pairs: tuple[tuple[str, str], ...] = (
        ("federated", "local"),
        ("federated_ft", "local"),
        ("federated_ft", "federated"),
        ("federated", "seasonal_naive"),
        ("centralized", "local"),
        ("federated", "centralized"),
        ("local", "seasonal_naive"),
    ),
    split: str = "test",
) -> pd.DataFrame:
    """Per-county paired comparison of sMAPE on `split`.

    `mean_diff` < 0 means `model_a` has lower error than `model_b`. The 95% CI comes from
    a bootstrap over counties (the unit of analysis), so it reflects cross-county
    variability, not month-level noise.
    """
    test = predictions[predictions["split"] == split]
    per_county = metrics_by_group(test, ["model", "county_fips"]).pivot(
        index="county_fips", columns="model", values="smape_pct"
    )
    rows = []
    for a, b in pairs:
        if a not in per_county or b not in per_county:
            continue
        d = (per_county[a] - per_county[b]).dropna().to_numpy()
        mean, lo, hi = paired_bootstrap(d)
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "metric": "smape_pct",
                "split": split,
                "n_counties": len(d),
                "mean_diff": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "a_wins_counties": int((d < 0).sum()),
                "a_better_significant": bool(hi < 0),
            }
        )
    return pd.DataFrame(rows)
