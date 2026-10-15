"""Seeded generators for SYNTHETIC utility operational data (Milestone 6).

Nothing here is real utility data. Service centers, candidate sites, crews, incidents and
dispatches are invented with a fixed-seed numpy Generator so experiments are
reproducible. Every output frame carries `is_synthetic=True`,
`source_name='energywise_synthetic_<generator>'` and the `generator_seed` used.

Synthetic incident-rate assumptions (all configurable in `SyntheticOpsConfig`):

    expected(c, m) = area_exposure(c) * demand_factor(c, m) * seasonal(m) * month_overlap

    area_exposure(c) = incidents_per_1000_sqmi_month * area_sq_mi(c) / 1000
        County land area is a crude proxy for distribution line-miles: more territory,
        more exposed equipment. Real exposure depends on network topology, vegetation,
        asset age, etc., none of which we have.
    demand_factor(c, m) = max(0.1, 1 + demand_weight * (gwh(c, m) / mean_gwh(c) - 1))
        A modest (default weight 0.3) load term: months with higher consumption than the
        county's own long-run mean get proportionally more incidents. This is ONE
        configurable synthetic assumption. We do NOT assert that electricity consumption
        predicts equipment failures; set demand_weight=0 to remove the link entirely.
    seasonal(m): fixed month multipliers with a summer heat peak (Jul-Sep) and a winter
        storm peak (Dec-Feb).

    n_incidents(c, m) ~ Poisson(expected(c, m)); severity in {1, 2, 3} with fixed
    probabilities; timestamps uniform within the month; locations Gaussian-jittered
    around the county centroid and rejected until they fall inside the county polygon.

Existing centers are deliberately placed in a static/legacy pattern: counties are drawn
without replacement with probability proportional to mean consumption^legacy_bias, i.e.
biased toward the largest metro areas regardless of where incidents occur. That makes
the baseline intentionally sub-optimal, so results show what the method can do under
these assumptions, not the quality of any real utility's network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from energywise.common.geo import county_centroids, county_geometries, offset_km, points_in_geometry
from energywise.ingestion.boundaries import county_reference
from energywise.optimization.evaluation import DispatchConfig, simulate_dispatch

SOURCE_PREFIX = "energywise_synthetic_"
SQ_KM_PER_SQ_MI = 2.589988

# Independent random streams per generator so changing one does not shift the others.
_STREAM_EXISTING, _STREAM_CANDIDATES, _STREAM_INCIDENTS = 1, 2, 3


@dataclass(frozen=True)
class SyntheticOpsConfig:
    seed: int = 20261015
    n_existing_centers: int = 12
    n_candidate_sites: int = 36
    legacy_bias_exponent: float = 1.0  # >0 biases legacy centers toward high-load counties
    center_jitter_km: float = 10.0
    candidate_jitter_km: float = 20.0
    incident_start: str = "2023-01-01"
    incident_end: str = "2024-12-31"
    incidents_per_1000_sqmi_month: float = 8.0
    demand_weight: float = 0.3
    # Jan..Dec. Winter storms (Dec-Feb) and summer heat (Jul-Sep) peaks.
    seasonal_factors: tuple[float, ...] = (
        1.30, 1.20, 1.00, 0.90, 0.90, 1.05, 1.35, 1.40, 1.25, 1.00, 0.95, 1.25,
    )  # fmt: skip
    severity_probs: tuple[float, float, float] = (0.6, 0.3, 0.1)
    # Incident jitter sd as a fraction of sqrt(county area in km^2).
    incident_spread_frac: float = 0.25
    crews_per_existing_center: int = 3
    capacity_per_crew_per_day: float = 2.0

    def __post_init__(self) -> None:
        if len(self.seasonal_factors) != 12:
            raise ValueError("seasonal_factors needs 12 values (Jan..Dec)")
        if not np.isclose(sum(self.severity_probs), 1.0):
            raise ValueError("severity_probs must sum to 1")


def stamp_synthetic(df: pd.DataFrame, generator: str, seed: int) -> pd.DataFrame:
    """Add the mandatory synthetic provenance columns."""
    out = df.copy()
    out["is_synthetic"] = True
    out["source_name"] = f"{SOURCE_PREFIX}{generator}"
    out["generator_seed"] = int(seed)
    return out


def _county_frame(geojson: dict[str, Any]) -> pd.DataFrame:
    ref = county_reference(geojson)[["county_fips", "county_name", "area_sq_mi"]]
    return ref.merge(county_centroids(geojson), on="county_fips", validate="1:1")


def _sample_in_county(
    rng: np.random.Generator,
    geometry: dict[str, Any],
    lat0: float,
    lon0: float,
    sd_km: float,
    n: int,
    max_rounds: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian jitter around (lat0, lon0), resampled until inside the county polygon.

    Points still outside after max_rounds fall back to the anchor point (rare; only for
    very thin or concave counties).
    """
    lat = np.full(n, lat0)
    lon = np.full(n, lon0)
    todo = np.arange(n)
    for _ in range(max_rounds):
        if todo.size == 0:
            break
        dy, dx = rng.normal(0.0, sd_km, size=(2, todo.size))
        cand_lat, cand_lon = offset_km(np.full(todo.size, lat0), np.full(todo.size, lon0), dy, dx)
        ok = points_in_geometry(cand_lon, cand_lat, geometry)
        lat[todo[ok]], lon[todo[ok]] = cand_lat[ok], cand_lon[ok]
        todo = todo[~ok]
    return lat, lon


def _place_sites(
    rng: np.random.Generator,
    geojson: dict[str, Any],
    counties: pd.DataFrame,
    chosen_fips: np.ndarray,
    jitter_km: float,
    id_prefix: str,
    site_type: str,
) -> pd.DataFrame:
    geoms = county_geometries(geojson)
    by_fips = counties.set_index("county_fips")
    rows = []
    for i, fips in enumerate(chosen_fips, start=1):
        c = by_fips.loc[fips]
        lat, lon = _sample_in_county(rng, geoms[fips], c["lat"], c["lon"], jitter_km, 1)
        rows.append(
            {
                "center_id": f"{id_prefix}{i:02d}",
                "site_type": site_type,
                "county_fips": fips,
                "county_name": c["county_name"],
                "lat": float(lat[0]),
                "lon": float(lon[0]),
            }
        )
    return pd.DataFrame(rows)


def generate_existing_centers(
    geojson: dict[str, Any], gold_consumption: pd.DataFrame, config: SyntheticOpsConfig
) -> pd.DataFrame:
    """Legacy service centers biased toward the highest-consumption (metro) counties."""
    rng = np.random.default_rng([config.seed, _STREAM_EXISTING])
    counties = _county_frame(geojson)
    load = gold_consumption.groupby("county_fips")["total_gwh"].mean()
    weights = (
        counties["county_fips"].map(load).fillna(0.0).to_numpy() ** config.legacy_bias_exponent
    )
    chosen = rng.choice(
        counties["county_fips"].to_numpy(),
        size=config.n_existing_centers,
        replace=False,
        p=weights / weights.sum(),
    )
    sites = _place_sites(rng, geojson, counties, chosen, config.center_jitter_km, "EX", "existing")
    return stamp_synthetic(sites, "service_centers", config.seed)


def generate_candidate_sites(geojson: dict[str, Any], config: SyntheticOpsConfig) -> pd.DataFrame:
    """Candidate sites in uniformly drawn counties, jittered around the county centroid."""
    rng = np.random.default_rng([config.seed, _STREAM_CANDIDATES])
    counties = _county_frame(geojson)
    fips = counties["county_fips"].to_numpy()
    n = config.n_candidate_sites
    chosen = np.sort(rng.choice(fips, size=n, replace=n > len(fips)))
    sites = _place_sites(
        rng, geojson, counties, chosen, config.candidate_jitter_km, "CS", "candidate"
    )
    return stamp_synthetic(sites, "candidate_sites", config.seed)


def crews_frame(
    center_ids: list[str] | pd.Series,
    n_crews: list[int] | np.ndarray,
    scenario: str,
    allocation_method: str,
    config: SyntheticOpsConfig,
) -> pd.DataFrame:
    """Crew table: one row per center for a scenario."""
    out = pd.DataFrame({"center_id": list(center_ids), "n_crews": np.asarray(n_crews, dtype=int)})
    out.insert(0, "scenario", scenario)
    out["capacity_per_crew_per_day"] = float(config.capacity_per_crew_per_day)
    out["daily_capacity"] = out["n_crews"] * out["capacity_per_crew_per_day"]
    out["allocation_method"] = allocation_method
    return stamp_synthetic(out, "crews", config.seed)


def generate_crews(centers: pd.DataFrame, config: SyntheticOpsConfig) -> pd.DataFrame:
    """Static baseline staffing: the same number of crews at every existing center."""
    ids = centers.loc[centers["site_type"] == "existing", "center_id"]
    return crews_frame(
        ids,
        [config.crews_per_existing_center] * len(ids),
        "baseline_static",
        "equal_per_center",
        config,
    )


def demand_factor(demand_ratio: np.ndarray | pd.Series, weight: float) -> np.ndarray:
    """Synthetic load term: 1 + weight * (ratio - 1), floored at 0.1."""
    return np.maximum(0.1, 1.0 + weight * (np.asarray(demand_ratio, dtype=float) - 1.0))


def monthly_demand_ratio(gold_consumption: pd.DataFrame, months: pd.DatetimeIndex) -> pd.DataFrame:
    """gwh(c, m) / mean_gwh(c) for the requested months.

    Months not present in Gold (e.g. a period extending past the data) use the county's
    average ratio for that calendar month, so the generator never invents new demand.
    """
    g = gold_consumption[["county_fips", "period_month", "month", "total_gwh"]].copy()
    g["demand_ratio"] = g["total_gwh"] / g.groupby("county_fips")["total_gwh"].transform("mean")
    by_cal = g.groupby(["county_fips", "month"])["demand_ratio"].mean()
    grid = pd.MultiIndex.from_product(
        [sorted(g["county_fips"].unique()), months], names=["county_fips", "period_month"]
    ).to_frame(index=False)
    grid = grid.merge(g[["county_fips", "period_month", "demand_ratio"]], how="left")
    missing = grid["demand_ratio"].isna()
    keys = pd.MultiIndex.from_arrays(
        [grid.loc[missing, "county_fips"], grid.loc[missing, "period_month"].dt.month]
    )
    grid.loc[missing, "demand_ratio"] = by_cal.reindex(keys).to_numpy()
    return grid


def monthly_incident_rates(
    geojson: dict[str, Any], gold_consumption: pd.DataFrame, config: SyntheticOpsConfig
) -> pd.DataFrame:
    """Expected incidents per county-month with every factor exposed (see module doc)."""
    start, end = pd.Timestamp(config.incident_start), pd.Timestamp(config.incident_end)
    months = pd.date_range(start.to_period("M").to_timestamp(), end, freq="MS")
    counties = _county_frame(geojson)
    rates = monthly_demand_ratio(gold_consumption, months).merge(
        counties[["county_fips", "county_name", "area_sq_mi"]], on="county_fips", how="inner"
    )
    rates["area_exposure"] = (
        config.incidents_per_1000_sqmi_month * rates["area_sq_mi"].astype(float) / 1000.0
    )
    rates["demand_factor"] = demand_factor(rates["demand_ratio"].fillna(1.0), config.demand_weight)
    rates["seasonal_factor"] = (
        rates["period_month"].dt.month.map(lambda m: config.seasonal_factors[m - 1]).astype(float)
    )
    # Fraction of each month inside [start, end] (period may start/end mid-month).
    month_end = rates["period_month"] + pd.offsets.MonthBegin(1)
    lo = rates["period_month"].clip(lower=start)
    hi = month_end.clip(upper=end + pd.Timedelta(days=1))
    rates["window_start"] = lo
    rates["window_end"] = hi
    rates["month_overlap"] = (hi - lo) / (month_end - rates["period_month"])
    rates["expected_incidents"] = (
        rates["area_exposure"]
        * rates["demand_factor"]
        * rates["seasonal_factor"]
        * rates["month_overlap"]
    )
    return rates.sort_values(["county_fips", "period_month"]).reset_index(drop=True)


def generate_incidents(
    geojson: dict[str, Any],
    gold_consumption: pd.DataFrame,
    config: SyntheticOpsConfig,
    seed_offset: int = 0,
    incident_set: str = "history",
) -> pd.DataFrame:
    """Poisson incidents per county-month with severity, timestamp and location.

    `seed_offset` yields an independent draw from the same assumptions (used for the
    holdout evaluation set).
    """
    seed = config.seed + seed_offset
    rng = np.random.default_rng([seed, _STREAM_INCIDENTS])
    rates = monthly_incident_rates(geojson, gold_consumption, config)
    geoms = county_geometries(geojson)
    centroids = county_centroids(geojson).set_index("county_fips")
    counts = rng.poisson(rates["expected_incidents"].to_numpy())

    parts = []
    for row, n in zip(rates.itertuples(index=False), counts, strict=True):
        if n == 0:
            continue
        span_s = (row.window_end - row.window_start).total_seconds()
        offsets = np.sort(rng.uniform(0.0, span_s, size=n))
        ts = (row.window_start + pd.to_timedelta(offsets, unit="s")).floor("min")
        c = centroids.loc[row.county_fips]
        sd_km = config.incident_spread_frac * np.sqrt(row.area_sq_mi * SQ_KM_PER_SQ_MI)
        lat, lon = _sample_in_county(rng, geoms[row.county_fips], c["lat"], c["lon"], sd_km, n)
        parts.append(
            pd.DataFrame(
                {
                    "county_fips": row.county_fips,
                    "county_name": row.county_name,
                    "reported_at": ts,
                    "period_month": row.period_month,
                    "severity": rng.choice([1, 2, 3], size=n, p=list(config.severity_probs)),
                    "lat": lat,
                    "lon": lon,
                }
            )
        )
    inc = pd.concat(parts, ignore_index=True).sort_values(
        ["reported_at", "county_fips"], kind="stable"
    )
    inc = inc.reset_index(drop=True)
    tag = "H" if incident_set == "history" else "V"
    inc.insert(0, "incident_id", [f"INC-{tag}-{i:06d}" for i in range(1, len(inc) + 1)])
    inc.insert(1, "incident_set", incident_set)
    inc["severity"] = inc["severity"].astype(int)
    return stamp_synthetic(inc, "incidents", seed)


def generate_historical_dispatches(
    incidents: pd.DataFrame,
    centers: pd.DataFrame,
    crews: pd.DataFrame,
    config: SyntheticOpsConfig,
    dispatch_config: DispatchConfig | None = None,
    scenario: str = "baseline_static",
) -> pd.DataFrame:
    """What the static legacy network 'did' with the historical incidents."""
    out = simulate_dispatch(incidents, centers, crews, dispatch_config)
    out.insert(0, "scenario", scenario)
    return stamp_synthetic(out, "dispatches", config.seed)
