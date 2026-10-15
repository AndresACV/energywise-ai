"""Site selection (greedy maximal covering) and forecast-informed crew allocation.

Site selection is the classic maximal covering location problem solved greedily: an
incident is "covered" when some open center can reach it within the response threshold
(straight-line travel model, see `evaluation`). Starting from the existing centers, add
the candidate with the largest severity-weighted gain in newly covered incidents, k
times. Greedy is within (1 - 1/e) of optimal for this submodular objective and is easy
to explain; ties are broken by candidate score, then center_id, so it is deterministic.

Crew allocation keeps the total crew budget fixed (fair comparison with the static
plan) and splits it proportionally to each center's forecast-weighted expected incident
load, using largest-remainder rounding with a floor of one crew per center.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from energywise.common.geo import distance_matrix_km
from energywise.optimization.evaluation import DispatchConfig

DEFAULT_SEVERITY_WEIGHTS: tuple[float, float, float] = (1.0, 2.0, 4.0)


def severity_weight(severity: pd.Series | np.ndarray, weights=DEFAULT_SEVERITY_WEIGHTS):
    """Map severity 1..3 to its weight."""
    return np.asarray(weights, dtype=float)[np.asarray(severity, dtype=int) - 1]


def greedy_site_selection(
    candidates: pd.DataFrame,
    existing: pd.DataFrame,
    incidents: pd.DataFrame,
    k: int,
    dispatch_config: DispatchConfig | None = None,
    severity_weights: tuple[float, float, float] = DEFAULT_SEVERITY_WEIGHTS,
    tie_break_score: pd.Series | None = None,
) -> pd.DataFrame:
    """Choose k candidates; returns one row per pick in selection order.

    tie_break_score: optional Series indexed by center_id (higher wins on equal gain).
    """
    cfg = dispatch_config or DispatchConfig()
    w = severity_weight(incidents["severity"], severity_weights)
    total = w.sum()

    def reach(centers: pd.DataFrame) -> np.ndarray:
        d = distance_matrix_km(incidents["lat"], incidents["lon"], centers["lat"], centers["lon"])
        return cfg.travel_minutes(d) <= cfg.response_threshold_min

    covered = reach(existing).any(axis=1) if len(existing) else np.zeros(len(w), dtype=bool)
    cover = reach(candidates)
    ids = candidates["center_id"].to_numpy()
    _, id_rank = np.unique(ids.astype(str), return_inverse=True)
    tb = (
        tie_break_score.reindex(ids).fillna(0.0).to_numpy()
        if tie_break_score is not None
        else np.zeros(len(ids))
    )

    picks = []
    remaining = np.ones(len(ids), dtype=bool)
    base_pct = w[covered].sum() / total * 100.0 if total else 0.0
    for step in range(1, min(k, len(ids)) + 1):
        gains = (w * ~covered) @ cover
        # lexsort: last key is primary -> max gain, then max score, then smallest id.
        order = np.lexsort((id_rank, -tb, -gains))
        j = next(i for i in order if remaining[i])
        remaining[j] = False
        covered |= cover[:, j]
        picks.append(
            {
                "center_id": ids[j],
                "selection_order": step,
                "marginal_covered_weight": float(gains[j]),
                "covered_weight_pct_before": base_pct,
                "covered_weight_pct_after": w[covered].sum() / total * 100.0 if total else 0.0,
            }
        )
        base_pct = picks[-1]["covered_weight_pct_after"]
    return pd.DataFrame(picks)


def largest_remainder_allocation(weights, total: int, min_per_item: int = 1) -> np.ndarray:
    """Integer split of `total` proportional to weights, each item >= min_per_item.

    Items whose proportional quota falls below the floor are pinned to the floor and the
    rest is re-split among the others (repeated until stable); the leftover units after
    flooring go to the largest fractional remainders (ties -> lower index).
    """
    w = np.asarray(weights, dtype=float)
    n = len(w)
    if n == 0:
        return np.zeros(0, dtype=int)
    if (w < 0).any() or not np.isfinite(w).all():
        raise ValueError("weights must be finite and non-negative")
    if total < n * min_per_item:
        raise ValueError(f"total={total} cannot give {n} items at least {min_per_item} each")

    pinned = np.zeros(n, dtype=bool)
    while True:
        free = ~pinned
        budget = total - min_per_item * pinned.sum()
        wf = w[free]
        share = wf / wf.sum() if wf.sum() > 0 else np.full(free.sum(), 1.0 / free.sum())
        quotas = np.zeros(n)
        quotas[free] = budget * share
        low = free & (quotas < min_per_item)
        if not low.any():
            break
        pinned |= low

    alloc = np.where(pinned, min_per_item, np.floor(quotas)).astype(int)
    leftover = total - alloc.sum()
    remainders = np.where(pinned, -1.0, quotas - np.floor(quotas))
    for i in np.argsort(-remainders, kind="stable")[:leftover]:
        alloc[i] += 1
    return alloc


def forecast_informed_crews(
    centers: pd.DataFrame,
    incidents: pd.DataFrame,
    county_demand_index: pd.Series,
    total_crews: int,
    demand_elasticity: float = 0.3,
) -> pd.DataFrame:
    """Split total_crews across centers by forecast-adjusted expected incidents.

    Each historical incident is attributed to its nearest center in the new network
    (Voronoi catchment) and weighted by 1 + elasticity * (index - 1), where index is the
    county's forecast demand over the horizon relative to the last 12 months of actuals.
    Elasticity mirrors the generator's demand_weight; it is a planner assumption.
    """
    d = distance_matrix_km(incidents["lat"], incidents["lon"], centers["lat"], centers["lon"])
    nearest = np.argmin(d, axis=1)
    index = incidents["county_fips"].map(county_demand_index).fillna(1.0).to_numpy(dtype=float)
    weight = np.maximum(0.1, 1.0 + demand_elasticity * (index - 1.0))
    load = np.bincount(nearest, weights=weight, minlength=len(centers))
    out = centers[["center_id"]].copy()
    out["expected_load"] = load
    out["n_crews"] = largest_remainder_allocation(load, total_crews, min_per_item=1)
    return out.reset_index(drop=True)
