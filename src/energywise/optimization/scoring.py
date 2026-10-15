"""Explainable multi-factor scoring of candidate service-center sites.

Each factor is measured within the candidate's service radius (the straight-line distance
reachable within the response threshold, see `DispatchConfig.coverage_radius_km`),
min-max normalized across candidates to [0, 1], multiplied by its weight and summed:

    score(j) = sum_f weight_f * (x_fj - min_f) / (max_f - min_f)

A factor that is constant across candidates normalizes to 0 (it cannot discriminate).
With the default weights summing to 1 the score lies in [0, 1]. Per-factor contributions
are returned so the ranking can be explained rather than taken on trust.

Demand-in-radius uses county-level totals: a county counts toward a candidate when its
centroid is within the radius, or when the candidate lies in that county.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from energywise.common.geo import distance_matrix_km
from energywise.optimization.evaluation import DispatchConfig

FACTORS: tuple[str, ...] = (
    "forecast_demand",
    "demand_growth",
    "incident_frequency",
    "incident_severity",
    "coverage_gap",
    "capacity_pressure",
)

# Raw measurement column behind each factor.
RAW_COLUMNS: dict[str, str] = {
    "forecast_demand": "forecast_gwh_in_radius",
    "demand_growth": "forecast_growth_pct",
    "incident_frequency": "incidents_in_radius",
    "incident_severity": "severe_incidents_in_radius",
    "coverage_gap": "nearest_existing_km",
    "capacity_pressure": "nearest_existing_utilization",
}


@dataclass(frozen=True)
class ScoringWeights:
    """Relative importance of each factor (defaults sum to 1.0).

    Coverage gap and incident risk dominate because the operational goal is response
    time; demand and growth matter for future workload; capacity pressure is a
    tie-breaker-sized signal because it is itself an output of the static crew plan.
    """

    forecast_demand: float = 0.15
    demand_growth: float = 0.10
    incident_frequency: float = 0.20
    incident_severity: float = 0.20
    coverage_gap: float = 0.25
    capacity_pressure: float = 0.10

    def as_dict(self) -> dict[str, float]:
        weights = asdict(self)
        if any(w < 0 for w in weights.values()):
            raise ValueError("Scoring weights must be non-negative")
        return weights


def minmax(values: pd.Series | np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; a constant (or empty) vector maps to zeros."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return x
    lo, hi = np.nanmin(x), np.nanmax(x)
    if not np.isfinite(hi - lo) or hi - lo == 0:
        return np.zeros_like(x)
    return np.nan_to_num((x - lo) / (hi - lo))


def candidate_factors(
    candidates: pd.DataFrame,
    existing: pd.DataFrame,
    county_demand: pd.DataFrame,
    incidents: pd.DataFrame,
    existing_utilization: pd.DataFrame,
    radius_km: float,
) -> pd.DataFrame:
    """Raw factor measurements per candidate.

    county_demand: county_fips, lat, lon (centroid), forecast_gwh, forecast_annual_gwh,
        last12_gwh
    existing_utilization: center_id, utilization
    """
    out = candidates[["center_id", "county_fips", "county_name", "lat", "lon"]].copy()

    d_cty = distance_matrix_km(out["lat"], out["lon"], county_demand["lat"], county_demand["lon"])
    in_radius = (d_cty <= radius_km) | (
        out["county_fips"].to_numpy()[:, None] == county_demand["county_fips"].to_numpy()[None, :]
    )
    out["forecast_gwh_in_radius"] = in_radius @ county_demand["forecast_gwh"].to_numpy()
    annual = in_radius @ county_demand["forecast_annual_gwh"].to_numpy()
    last12 = in_radius @ county_demand["last12_gwh"].to_numpy()
    out["forecast_growth_pct"] = np.where(last12 > 0, (annual / last12 - 1.0) * 100.0, 0.0)

    d_inc = distance_matrix_km(out["lat"], out["lon"], incidents["lat"], incidents["lon"])
    near = d_inc <= radius_km
    out["incidents_in_radius"] = near.sum(axis=1)
    out["severe_incidents_in_radius"] = (near & (incidents["severity"].to_numpy() == 3)).sum(axis=1)

    d_ex = distance_matrix_km(out["lat"], out["lon"], existing["lat"], existing["lon"])
    nearest = d_ex.argmin(axis=1)
    out["nearest_existing_id"] = existing["center_id"].to_numpy()[nearest]
    out["nearest_existing_km"] = d_ex.min(axis=1)
    util = existing_utilization.set_index("center_id")["utilization"]
    out["nearest_existing_utilization"] = out["nearest_existing_id"].map(util).astype(float)
    return out


_LEVELS = {"coverage_gap": ("large", "moderate", "small")}


def _level(factor: str, norm: float) -> str:
    high, mid, low = _LEVELS.get(factor, ("high", "moderate", "low"))
    return high if norm >= 2 / 3 else mid if norm >= 1 / 3 else low


def _phrase(factor: str, row: pd.Series, radius_km: float) -> str:
    lvl = _level(factor, row[f"norm_{factor}"])
    r = f"{radius_km:.0f} km"
    if factor == "forecast_demand":
        return f"{lvl} forecast demand nearby ({row.forecast_gwh_in_radius:,.0f} GWh in {r})"
    if factor == "demand_growth":
        return f"{lvl} forecast growth ({row.forecast_growth_pct:+.1f}% vs last 12 months)"
    if factor == "incident_frequency":
        return f"{lvl} incident frequency ({row.incidents_in_radius:,.0f} incidents within {r})"
    if factor == "incident_severity":
        n = row.severe_incidents_in_radius
        return f"{lvl} severe-incident density ({n:,.0f} severity-3 incidents within {r})"
    if factor == "coverage_gap":
        return f"{lvl} coverage gap (nearest existing center {row.nearest_existing_km:.0f} km)"
    util = row.nearest_existing_utilization
    return f"{lvl} capacity pressure (nearest center {row.nearest_existing_id} at {util:.0%})"


def score_candidates(
    factors: pd.DataFrame,
    weights: ScoringWeights | None = None,
    radius_km: float | None = None,
    top_n_reasons: int = 3,
) -> pd.DataFrame:
    """Normalize, weight and rank candidates; adds contributions and an explanation.

    radius_km is only used to word the explanation (default: the dispatch coverage radius).
    """
    w = (weights or ScoringWeights()).as_dict()
    radius_km = DispatchConfig().coverage_radius_km if radius_km is None else radius_km
    out = factors.copy()
    for f in FACTORS:
        out[f"norm_{f}"] = minmax(out[RAW_COLUMNS[f]])
        out[f"contrib_{f}"] = w[f] * out[f"norm_{f}"]
    out["score"] = out[[f"contrib_{f}" for f in FACTORS]].sum(axis=1)
    out = out.sort_values(["score", "center_id"], ascending=[False, True], kind="stable")
    out = out.reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))

    explanations = []
    for _, row in out.iterrows():
        contribs = sorted(
            ((row[f"contrib_{f}"], f) for f in FACTORS if row[f"contrib_{f}"] > 0),
            key=lambda t: (-t[0], FACTORS.index(t[1])),
        )
        reasons = [_phrase(f, row, radius_km) for _, f in contribs[:top_n_reasons]]
        body = ", ".join(reasons) if reasons else "no factor above the candidate minimum"
        explanations.append(f"Ranked #{row['rank']} (score {row['score']:.2f}): {body}.")
    out["explanation"] = explanations
    return out
