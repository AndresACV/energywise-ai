"""Registry of data sources with provenance metadata.

Every record written to Bronze carries the `name` of its source so real and synthetic
data can always be told apart downstream.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataSource:
    name: str
    title: str
    publisher: str
    landing_page: str
    license_note: str
    granularity: str
    is_synthetic: bool = False


CEC_ELEC_COUNTY_MONTHLY = DataSource(
    name="cec_elec_county_monthly",
    title="Electricity Consumption by County, Monthly (AGG_CONSUMPTION_ELEC_COUNTY_TBL_MONTHLY)",
    publisher="California Energy Commission (CEC), Energy Almanac / ECDMS",
    landing_page="https://www.energy.ca.gov/files/energy-consumption-data-files",
    license_note=(
        "Public California state government data. No explicit license is stated on the "
        "download page; cite the California Energy Commission as the source."
    ),
    granularity="county x calendar month x sector (Residential / Non-Residential), GWh",
)

CA_COUNTY_BOUNDARIES = DataSource(
    name="ca_county_boundaries",
    title="California County Boundaries and Identifiers",
    publisher="California Department of Technology / CA Open Data (data.ca.gov)",
    landing_page=(
        "https://publish.data.ca.gov/dataset/california-county-boundaries-and-identifiers"
    ),
    license_note="Rights: 'No restrictions on public use' (per the CA Open Data listing).",
    granularity="58 county polygons, EPSG:4326, Census GEOID (FIPS) identifiers",
)

SOURCES: dict[str, DataSource] = {
    s.name: s for s in (CEC_ELEC_COUNTY_MONTHLY, CA_COUNTY_BOUNDARIES)
}
