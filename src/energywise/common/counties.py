"""Static reference of California's 58 counties and their Census FIPS codes.

This lets Silver processing join consumption records to geography without a network
call. The official boundaries file (CENSUS_GEOID) is validated against this table in
`energywise.ingestion.boundaries`.

California county FIPS codes are the odd numbers 001..115 assigned alphabetically.
"""

from __future__ import annotations

import re

CA_STATE_FIPS = "06"

CA_COUNTIES: tuple[str, ...] = (
    "ALAMEDA", "ALPINE", "AMADOR", "BUTTE", "CALAVERAS", "COLUSA", "CONTRA COSTA",
    "DEL NORTE", "EL DORADO", "FRESNO", "GLENN", "HUMBOLDT", "IMPERIAL", "INYO", "KERN",
    "KINGS", "LAKE", "LASSEN", "LOS ANGELES", "MADERA", "MARIN", "MARIPOSA", "MENDOCINO",
    "MERCED", "MODOC", "MONO", "MONTEREY", "NAPA", "NEVADA", "ORANGE", "PLACER", "PLUMAS",
    "RIVERSIDE", "SACRAMENTO", "SAN BENITO", "SAN BERNARDINO", "SAN DIEGO",
    "SAN FRANCISCO", "SAN JOAQUIN", "SAN LUIS OBISPO", "SAN MATEO", "SANTA BARBARA",
    "SANTA CLARA", "SANTA CRUZ", "SHASTA", "SIERRA", "SISKIYOU", "SOLANO", "SONOMA",
    "STANISLAUS", "SUTTER", "TEHAMA", "TRINITY", "TULARE", "TUOLUMNE", "VENTURA", "YOLO",
    "YUBA",
)  # fmt: skip

COUNTY_FIPS: dict[str, str] = {
    name: f"{CA_STATE_FIPS}{2 * i + 1:03d}" for i, name in enumerate(CA_COUNTIES)
}


def normalize_county_name(raw: str) -> str:
    """Normalize a county label to the canonical upper-case form used in CA_COUNTIES.

    Handles case, surrounding/duplicated whitespace and a trailing "County" suffix,
    e.g. "  Los Angeles County " -> "LOS ANGELES".
    """
    name = re.sub(r"\s+", " ", str(raw)).strip().upper()
    name = re.sub(r"\s+COUNTY$", "", name)
    return name


def county_fips(raw_name: str) -> str | None:
    """Return the 5-digit FIPS code for a county label, or None if unknown."""
    return COUNTY_FIPS.get(normalize_county_name(raw_name))
