"""2D county choropleth maps (Plotly, no basemap tiles -> works offline)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import plotly.graph_objects as go

# Soft pastel sequential scale (white -> pastel blue -> lavender) per the design direction.
PASTEL_SCALE = ["#f7fbff", "#cfe3f7", "#a9c9ee", "#b9b2e6", "#8f86cf"]


def county_demand_map(
    gold: pd.DataFrame,
    geojson: dict[str, Any],
    *,
    year: int | None = None,
    value_column: str = "total_gwh",
) -> go.Figure:
    """Choropleth of annual consumption per county for `year` (latest complete year by default)."""
    import plotly.express as px

    months_per_year = gold.groupby("year")["month"].nunique()
    complete_years = months_per_year[months_per_year == 12].index
    year = int(year if year is not None else complete_years.max())

    annual = (
        gold[gold["year"] == year]
        .groupby(["county_fips", "county_name"], as_index=False)[value_column]
        .sum()
    )
    # County consumption spans ~4 orders of magnitude (Alpine ~20 GWh vs Los Angeles
    # ~67,000 GWh per year), so color on log10 while hover shows the real value.
    annual["log10_gwh"] = np.log10(annual[value_column].clip(lower=1e-3))
    ticks = [10.0**k for k in range(0, 6)]
    fig = px.choropleth(
        annual,
        geojson=geojson,
        locations="county_fips",
        featureidkey="properties.CENSUS_GEOID",
        color="log10_gwh",
        color_continuous_scale=PASTEL_SCALE,
        hover_name="county_name",
        hover_data={value_column: ":,.0f", "county_fips": True, "log10_gwh": False},
        labels={value_column: "GWh / year"},
    )
    fig.update_coloraxes(
        colorbar_title_text="GWh / year<br>(log scale)",
        colorbar_tickvals=np.log10(ticks),
        colorbar_ticktext=[f"{t:,.0f}" for t in ticks],
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=0.6)
    fig.update_layout(
        title=f"California electricity consumption by county, {year} (historical, CEC)",
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin={"l": 0, "r": 0, "t": 48, "b": 0},
        font={"family": "Inter, Segoe UI, Helvetica, Arial, sans-serif", "color": "#334155"},
    )
    return fig
