"""Dispatch simulation and scenario metrics for service-center configurations.

Travel model (STRAIGHT-LINE APPROXIMATION, no road network):
    route_km   = haversine_km(incident, center) * detour_factor      (default 1.3)
    travel_min = route_km / avg_speed_kmh * 60                       (default 60 km/h)
The detour factor is a common rule of thumb for road vs straight-line distance; it does
not know about mountains, bridges, closures or traffic, so absolute minutes are only
indicative. Comparisons between scenarios use the same model and are therefore fairer
than the absolute values.

Capacity / queue model: each center can start `n_crews * capacity_per_crew_per_day`
incidents per calendar day. Incidents are processed chronologically; each goes to the
nearest center with spare capacity today among its `max_reroute_options` nearest
centers. If all of those are full, it queues at the nearest center: the o-th overflow
incident of that day waits ceil(o / n_crews) job cycles, one cycle being
1440 / capacity_per_crew_per_day minutes (a crew finishing a job frees a slot).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from energywise.common.geo import distance_matrix_km

MINUTES_PER_DAY = 1440.0


@dataclass(frozen=True)
class DispatchConfig:
    detour_factor: float = 1.3
    avg_speed_kmh: float = 60.0
    response_threshold_min: float = 90.0
    max_reroute_options: int = 3  # nearest + 2 alternates before queueing

    @property
    def coverage_radius_km(self) -> float:
        """Straight-line radius reachable within the response threshold (~69 km default)."""
        return self.response_threshold_min / 60.0 * self.avg_speed_kmh / self.detour_factor

    def travel_minutes(self, straight_km: np.ndarray) -> np.ndarray:
        return np.asarray(straight_km) * self.detour_factor / self.avg_speed_kmh * 60.0


DISPATCH_COLUMNS: tuple[str, ...] = (
    "incident_id",
    "county_fips",
    "severity",
    "reported_at",
    "center_id",
    "nearest_center_id",
    "rerouted",
    "queued",
    "straight_km",
    "route_km",
    "travel_min",
    "queue_delay_min",
    "response_min",
    "within_threshold",
)


def simulate_dispatch(
    incidents: pd.DataFrame,
    centers: pd.DataFrame,
    crews: pd.DataFrame,
    config: DispatchConfig | None = None,
) -> pd.DataFrame:
    """Assign incidents to centers chronologically and estimate response times.

    incidents: incident_id, county_fips, severity, reported_at, lat, lon
    centers:   center_id, lat, lon
    crews:     center_id, n_crews, capacity_per_crew_per_day
    """
    cfg = config or DispatchConfig()
    staffed = centers.merge(
        crews[["center_id", "n_crews", "capacity_per_crew_per_day"]],
        on="center_id",
        how="inner",
        validate="1:1",
    )
    staffed = staffed[staffed["n_crews"] > 0].reset_index(drop=True)
    if staffed.empty:
        raise ValueError("No staffed centers: at least one center needs n_crews > 0")

    inc = incidents.sort_values(["reported_at", "incident_id"]).reset_index(drop=True)
    dist = distance_matrix_km(inc["lat"], inc["lon"], staffed["lat"], staffed["lon"])
    # Stable argsort -> ties go to the center listed first (deterministic).
    order = np.argsort(dist, axis=1, kind="stable")
    day_codes, _ = pd.factorize(inc["reported_at"].dt.normalize(), sort=True)

    n_crews = staffed["n_crews"].to_numpy(dtype=int)
    per_crew = staffed["capacity_per_crew_per_day"].to_numpy(dtype=float)
    daily_cap = np.floor(n_crews * per_crew).astype(int)
    used = np.zeros((int(day_codes.max()) + 1 if len(inc) else 0, len(staffed)), dtype=int)

    n_opts = max(1, min(cfg.max_reroute_options, len(staffed)))
    chosen = np.empty(len(inc), dtype=int)
    delay = np.zeros(len(inc), dtype=float)
    queued = np.zeros(len(inc), dtype=bool)
    for i in range(len(inc)):
        d = day_codes[i]
        pick = -1
        for j in order[i, :n_opts]:
            if used[d, j] < daily_cap[j]:
                pick = j
                break
        if pick < 0:
            pick = order[i, 0]
            overflow = used[d, pick] - daily_cap[pick] + 1
            delay[i] = math.ceil(overflow / n_crews[pick]) * (MINUTES_PER_DAY / per_crew[pick])
            queued[i] = True
        used[d, pick] += 1
        chosen[i] = pick

    straight = dist[np.arange(len(inc)), chosen]
    travel = cfg.travel_minutes(straight)
    out = pd.DataFrame(
        {
            "incident_id": inc["incident_id"].to_numpy(),
            "county_fips": inc["county_fips"].to_numpy(),
            "severity": inc["severity"].to_numpy(),
            "reported_at": inc["reported_at"].to_numpy(),
            "center_id": staffed["center_id"].to_numpy()[chosen],
            "nearest_center_id": staffed["center_id"].to_numpy()[order[:, 0]],
            "queued": queued,
            "straight_km": straight,
            "route_km": straight * cfg.detour_factor,
            "travel_min": travel,
            "queue_delay_min": delay,
            "response_min": travel + delay,
        }
    )
    out["rerouted"] = out["center_id"] != out["nearest_center_id"]
    out["within_threshold"] = out["response_min"] <= cfg.response_threshold_min
    return out.loc[:, list(DISPATCH_COLUMNS)]


def center_utilization(dispatches: pd.DataFrame, crews: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Share of each center's capacity over the period that was used (can exceed 1)."""
    counts = dispatches.groupby("center_id").size().rename("n_dispatches")
    util = crews[["center_id", "n_crews", "capacity_per_crew_per_day"]].copy()
    util["n_dispatches"] = util["center_id"].map(counts).fillna(0).astype(int)
    capacity = util["n_crews"] * util["capacity_per_crew_per_day"] * n_days
    util["utilization"] = np.where(capacity > 0, util["n_dispatches"] / capacity, np.nan)
    return util


def period_days(incidents: pd.DataFrame) -> int:
    """Calendar days spanned by the incidents (inclusive)."""
    days = incidents["reported_at"].dt.normalize()
    return int((days.max() - days.min()).days) + 1


def county_coverage(
    dispatches: pd.DataFrame,
    county_ref: pd.DataFrame,
    scenario: str,
    config: DispatchConfig | None = None,
) -> pd.DataFrame:
    """Per-county response summary; counties with no incidents get NaN and are not flagged."""
    cfg = config or DispatchConfig()
    agg = dispatches.groupby("county_fips").agg(
        n_incidents=("incident_id", "size"),
        avg_response_min=("response_min", "mean"),
        pct_within_threshold=("within_threshold", "mean"),
    )
    out = county_ref[["county_fips", "county_name"]].merge(
        agg, left_on="county_fips", right_index=True, how="left"
    )
    out["n_incidents"] = out["n_incidents"].fillna(0).astype(int)
    out["pct_within_threshold"] = out["pct_within_threshold"] * 100.0
    out["underserved"] = out["avg_response_min"].gt(cfg.response_threshold_min)
    out.insert(0, "scenario", scenario)
    return out.sort_values("county_fips").reset_index(drop=True)


def scenario_metrics(
    dispatches: pd.DataFrame,
    crews: pd.DataFrame,
    coverage: pd.DataFrame,
    scenario: str,
    n_days: int,
    config: DispatchConfig | None = None,
) -> pd.DataFrame:
    """Long-format metrics (scenario, metric, value, unit) for one scenario."""
    cfg = config or DispatchConfig()
    util = center_utilization(dispatches, crews, n_days)["utilization"]
    rows = [
        ("n_incidents", len(dispatches), "count"),
        ("n_centers", int((crews["n_crews"] > 0).sum()), "count"),
        ("total_crews", int(crews["n_crews"].sum()), "count"),
        ("avg_response_min", dispatches["response_min"].mean(), "min"),
        ("p90_response_min", dispatches["response_min"].quantile(0.9), "min"),
        ("avg_travel_min", dispatches["travel_min"].mean(), "min"),
        ("pct_within_threshold", dispatches["within_threshold"].mean() * 100.0, "%"),
        ("response_threshold_min", cfg.response_threshold_min, "min"),
        ("total_dispatch_distance_km", dispatches["route_km"].sum(), "km"),
        ("pct_queued", dispatches["queued"].mean() * 100.0, "%"),
        ("pct_rerouted", dispatches["rerouted"].mean() * 100.0, "%"),
        ("capacity_utilization_mean", util.mean(), "ratio"),
        ("capacity_utilization_max", util.max(), "ratio"),
        ("n_underserved_counties", int(coverage["underserved"].sum()), "count"),
    ]
    out = pd.DataFrame(rows, columns=["metric", "value", "unit"])
    out["value"] = out["value"].astype(float)
    out.insert(0, "scenario", scenario)
    return out
