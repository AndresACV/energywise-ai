"""Deterministic overview rendering regressions, without Streamlit or warehouse access."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from lib.i18n import month_label, sector_label, tr  # noqa: E402


class UI:
    def __init__(self, predicted=False, regions=(), year=2024, sector="total_gwh"):
        self.predicted, self.regions, self.year, self.sector = predicted, regions, year, sector
        self.metrics, self.text = {}, []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def columns(self, count):
        return [self] * (count if isinstance(count, int) else len(count))

    def radio(self, _, choices, **kwargs):
        return choices[int(self.predicted)]

    def selectbox(self, label, choices, **kwargs):
        return self.year if kwargs.get("key") == "overview_year" else self.sector

    def multiselect(self, *args, **kwargs):
        return self.regions

    def metric(self, label, value, delta=None):
        self.metrics[label] = (value, delta)

    def __getattr__(self, _):
        return lambda *args, **kwargs: self.text.extend(str(a) for a in args)


@pytest.fixture
def frames():
    rows = []
    for month in pd.date_range("2022-01-01", "2024-12-01", freq="MS"):
        for county, region, value in (("001", "bay_area", 100), ("003", "southern", 200)):
            value *= 10 if month.year == 2024 else 1
            rows.append(
                dict(
                    period_month=month,
                    county_fips=county,
                    county_name=county,
                    region=region,
                    year=month.year,
                    month=month.month,
                    total_gwh=value,
                    residential_gwh=value / 2,
                )
            )
    gold = pd.DataFrame(rows)
    live = (
        gold[gold.year == 2023]
        .copy()
        .assign(
            sim_clock=pd.Timestamp("2022-12-01"),
            predicted_gwh=lambda f: f.total_gwh * 1.1,
            model="federated_champion",
        )
    )
    return gold, live


def render(gold, live, **options):
    ui = UI(**options)
    plots = []
    tree = ast.parse((ROOT / "app/app.py").read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "page_overview"
    )
    scope = dict(
        pd=pd,
        tr=tr,
        month_label=month_label,
        sector_label=sector_label,
        st=ui,
        consumption=lambda: gold,
        live_forecasts=lambda: live,
        missing=lambda *args: None,
        note=ui.caption,
        REGION_LABELS={"bay_area": "Bay Area", "southern": "Southern California"},
        county_geojson=lambda: {},
        charts=SimpleNamespace(
            county_choropleth=lambda *a, **k: plots.append((a, k)),
            history_forecast_lines=lambda *a, **k: plots.append((a, k)),
        ),
    )
    helper = ROOT / "app/lib/overview.py"
    if helper.exists():
        spec = importlib.util.spec_from_file_location("overview", helper)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        scope["overview"] = module
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(ROOT / "app/app.py"), "exec"), scope)
    scope["page_overview"]()
    return ui, plots


def forecast_metric(ui):
    return next(value for label, value in ui.metrics.items() if "forecast" in label.lower())


def test_replay_labels_identify_origin_and_actual_horizon(frames):
    ui, plots = render(*frames, predicted=True)
    text = " ".join([*ui.text, *ui.metrics, plots[0][1]["title"]])
    assert "next 12 months" not in text
    assert "Dec 2022" in text
    assert "Jan 2023 - Dec 2023" in text
    assert "replay" in text.lower()


def test_forecast_compares_to_trailing_actuals_at_origin_not_latest_year(frames):
    ui, _ = render(*frames)
    _, delta = forecast_metric(ui)
    assert delta.startswith("+10.0%")
    assert "Jan 2022 - Dec 2022" in delta


def test_region_filters_forecast_metric_and_map(frames):
    ui, plots = render(*frames, predicted=True, regions=["bay_area"])
    assert forecast_metric(ui)[0] == "1.3 TWh"
    assert plots[0][0][0].county_fips.tolist() == ["001"]


def test_history_filters_keep_selected_year_sector_and_region(frames):
    _, plots = render(*frames, year=2023, sector="residential_gwh", regions=["bay_area"])
    assert plots[0][0][0].value.tolist() == [600]


@pytest.mark.parametrize("missing_baseline", ["zero", "missing_month", "missing_county_month"])
def test_no_delta_when_origin_baseline_is_zero_or_incomplete(frames, missing_baseline):
    gold, live = frames
    if missing_baseline == "zero":
        gold.loc[gold.year == 2022, "total_gwh"] = 0
    elif missing_baseline == "missing_month":
        gold = gold[gold.period_month != pd.Timestamp("2022-03-01")]
    else:
        gold = gold[
            ~((gold.period_month == pd.Timestamp("2022-03-01")) & (gold.county_fips == "001"))
        ]
    ui, _ = render(gold, live)
    assert forecast_metric(ui)[1] is None


def test_single_historical_year_does_not_require_previous_year(frames):
    gold, _ = frames
    ui, _ = render(gold[gold.year == 2024], None)
    assert ui.metrics


def test_absent_forecasts_do_not_create_predictions(frames):
    ui, plots = render(frames[0], None)
    assert not any("forecast" in label.lower() for label in ui.metrics)
    assert plots[1][0][1] is None


@pytest.mark.parametrize("invalid", ["partial", "duplicate", "null", "infinite"])
def test_unusable_forecast_window_has_no_percentage(frames, invalid):
    gold, live = frames
    if invalid == "partial":
        live = live.iloc[1:]
    elif invalid == "duplicate":
        live = pd.concat([live, live.iloc[:1]])
    else:
        live.loc[live.index[0], "predicted_gwh"] = (
            float("nan") if invalid == "null" else float("inf")
        )
    ui, _ = render(gold, live)
    assert forecast_metric(ui)[1] is None


def test_latest_replay_origin_is_selected_without_adding_older_predictions(frames):
    gold, live = frames
    older = live.assign(sim_clock=pd.Timestamp("2021-12-01"), predicted_gwh=9999)
    ui, _ = render(gold, pd.concat([live, older]))
    assert forecast_metric(ui)[0] == "4.0 TWh"
    assert forecast_metric(ui)[1].startswith("+10.0%")


def test_missing_region_forecast_reports_unavailable_not_zero(frames):
    gold, live = frames
    live = live[live.county_fips == "003"]
    ui, plots = render(gold, live, predicted=True, regions=["bay_area"])
    assert "No replay forecasts" in " ".join(ui.text)
    assert plots == []


@pytest.mark.parametrize("invalid", ["partial", "duplicate", "null", "infinite", "whole_county"])
def test_invalid_forecast_has_no_numeric_total_or_plotted_predictions(frames, invalid):
    gold, live = frames
    if invalid == "partial":
        live = live.iloc[1:]
    elif invalid == "whole_county":
        live = live[live.county_fips == "001"]
    elif invalid == "duplicate":
        live = pd.concat([live, live.iloc[:1]])
    else:
        live.loc[live.index[0], "predicted_gwh"] = (
            float("nan") if invalid == "null" else float("inf")
        )
    ui, plots = render(gold, live)
    assert forecast_metric(ui) == ("Unavailable", None)
    assert plots[1][0][1] is None
    ui, plots = render(gold, live, predicted=True)
    assert "unavailable" in " ".join(ui.text).lower()
    assert plots == []


def test_missing_entire_county_cannot_shrink_comparison_population(frames):
    gold, live = frames
    live = live[live.county_fips == "001"]
    ui, _ = render(gold, live)
    assert forecast_metric(ui)[1] is None
    # A genuinely selected region has a different expected population and stays valid.
    ui, _ = render(gold, live, regions=["bay_area"])
    assert forecast_metric(ui)[0] == "1.3 TWh"
    assert forecast_metric(ui)[1].startswith("+10.0%")
