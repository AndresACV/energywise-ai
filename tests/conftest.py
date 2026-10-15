from __future__ import annotations

import pandas as pd
import pytest

from energywise.common.counties import CA_COUNTIES
from energywise.ingestion.download import DownloadedFile

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
]  # fmt: skip


def make_raw_cec(
    counties: tuple[str, ...] = CA_COUNTIES,
    years: tuple[int, ...] = (2023, 2024),
) -> pd.DataFrame:
    """Raw CEC-shaped frame mimicking the real file: one Residential row and two
    Non-Residential sub-rows per county-month (values are deterministic, not real)."""
    rows = []
    for ci, county in enumerate(counties):
        for year in years:
            for mi, month in enumerate(MONTH_NAMES, start=1):
                base = 100.0 + ci + mi
                rows.append((year, month, ci + 1, county, "Residential", base))
                rows.append((year, month, ci + 1, county, "Non-Residential", base * 0.5))
                rows.append((year, month, ci + 1, county, "Non-Residential", base * 0.25))
    return pd.DataFrame(rows, columns=["YEAR", "MONTH", "COUNTY_NUM", "COUNTY_NAME", "RNR", "GWH"])


@pytest.fixture
def downloaded_stub(tmp_path) -> DownloadedFile:
    return DownloadedFile(
        source_name="cec_elec_county_monthly",
        url="https://example.invalid/cec.xlsx",
        path=tmp_path / "cec.xlsx",
        sha256="0" * 64,
        size_bytes=0,
        retrieved_at_utc="2026-10-14T00:00:00+00:00",
    )


@pytest.fixture
def raw_cec() -> pd.DataFrame:
    return make_raw_cec()
