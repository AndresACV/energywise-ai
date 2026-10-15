"""Environment-driven, non-secret configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CEC_ELEC_COUNTY_MONTHLY_URL = "https://www.energy.ca.gov/filebrowser/download/9968?fid=9968"
# The ArcGIS Hub GeoJSON download is generated asynchronously (HTTP 202 while pending),
# so we query the published FeatureServer layer directly. maxAllowableOffset simplifies
# geometries (~500 m) which is sufficient for a statewide 2D choropleth.
DEFAULT_COUNTY_BOUNDARIES_URL = (
    "https://services3.arcgis.com/uknczv4rpevve42E/arcgis/rest/services/"
    "California_County_Boundaries_and_Identifiers_Blue_Version_view/FeatureServer/1/query"
    "?where=1%3D1&outFields=*&outSR=4326&f=geojson&maxAllowableOffset=0.005"
)


@dataclass(frozen=True)
class Settings:
    catalog: str
    schema: str
    data_dir: Path
    cec_elec_county_monthly_url: str
    county_boundaries_url: str
    http_timeout_seconds: int

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def local_tables_dir(self) -> Path:
        return self.data_dir / "tables"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    def table(self, name: str) -> str:
        """Fully qualified Unity Catalog table name."""
        return f"{self.catalog}.{self.schema}.{name}"


def load_settings(**overrides: str) -> Settings:
    """Build settings from environment variables, with optional explicit overrides."""

    def get(key: str, default: str) -> str:
        return overrides.get(key) or os.environ.get(f"ENERGYWISE_{key.upper()}", default)

    return Settings(
        catalog=get("catalog", "workspace"),
        schema=get("schema", "energywise_dev"),
        data_dir=Path(get("data_dir", "data")),
        cec_elec_county_monthly_url=get(
            "cec_elec_county_monthly_url", DEFAULT_CEC_ELEC_COUNTY_MONTHLY_URL
        ),
        county_boundaries_url=get("county_boundaries_url", DEFAULT_COUNTY_BOUNDARIES_URL),
        http_timeout_seconds=int(get("http_timeout_seconds", "120")),
    )
