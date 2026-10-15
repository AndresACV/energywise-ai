"""Geographic partition of California's counties into simulated federated clients.

Regions follow California's regional planning bodies (councils of governments /
metropolitan planning organizations), simplified to five contiguous groups:

* bay_area           - ABAG's nine counties
* southern           - SCAG + SANDAG (Los Angeles basin, Inland Empire, San Diego, Imperial)
* central_coast      - AMBAG + SLOCOG + SBCAG
* central_valley     - SACOG + the eight San Joaquin Valley counties
* north_sierra       - remaining rural northern, mountain and eastern-Sierra counties

Each region acts as one Flower client holding only its counties' data. This is a
*simulated* partition of one public dataset, not physically separate infrastructure.
"""

from __future__ import annotations

from energywise.common.counties import CA_COUNTIES

REGION_COUNTIES: dict[str, tuple[str, ...]] = {
    "bay_area": (
        "ALAMEDA", "CONTRA COSTA", "MARIN", "NAPA", "SAN FRANCISCO", "SAN MATEO",
        "SANTA CLARA", "SOLANO", "SONOMA",
    ),
    "southern": (
        "IMPERIAL", "LOS ANGELES", "ORANGE", "RIVERSIDE", "SAN BERNARDINO", "SAN DIEGO",
        "VENTURA",
    ),
    "central_coast": ("MONTEREY", "SAN BENITO", "SAN LUIS OBISPO", "SANTA BARBARA", "SANTA CRUZ"),
    "central_valley": (
        "EL DORADO", "PLACER", "SACRAMENTO", "SUTTER", "YOLO", "YUBA", "FRESNO", "KERN",
        "KINGS", "MADERA", "MERCED", "SAN JOAQUIN", "STANISLAUS", "TULARE",
    ),
    "north_sierra": (
        "ALPINE", "AMADOR", "BUTTE", "CALAVERAS", "COLUSA", "DEL NORTE", "GLENN", "HUMBOLDT",
        "INYO", "LAKE", "LASSEN", "MARIPOSA", "MENDOCINO", "MODOC", "MONO", "NEVADA", "PLUMAS",
        "SHASTA", "SIERRA", "SISKIYOU", "TEHAMA", "TRINITY", "TUOLUMNE",
    ),
}  # fmt: skip

REGIONS: tuple[str, ...] = tuple(REGION_COUNTIES)

REGION_LABELS: dict[str, str] = {
    "bay_area": "Bay Area",
    "southern": "Southern California",
    "central_coast": "Central Coast",
    "central_valley": "Central Valley",
    "north_sierra": "North State & Sierra",
}

REGION_OF_COUNTY: dict[str, str] = {
    county: region for region, counties in REGION_COUNTIES.items() for county in counties
}

_assigned = sorted(REGION_OF_COUNTY)
if _assigned != sorted(CA_COUNTIES) or len(_assigned) != len(CA_COUNTIES):
    raise RuntimeError("Region partition must assign each of the 58 counties exactly once")
