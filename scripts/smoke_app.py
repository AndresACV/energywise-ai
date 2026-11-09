"""Headless smoke test of every app page against real Databricks data (Streamlit AppTest).

    DATABRICKS_CONFIG_PROFILE=dev uv run --extra app python scripts/smoke_app.py

Runs each page function in a fresh AppTest and fails if any page raises an exception.
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1] / "app"
PAGES = (
    "page_overview",
    "page_forecasting",
    "page_federated",
    "page_continuous",
    "page_service_centers",
    "page_logistics",
    "page_genie",
)

TEMPLATE = """
import sys
sys.path.insert(0, {app_dir!r})
import os
os.chdir({app_dir!r})
import streamlit as st
st.navigation = lambda pages: type("N", (), {{"run": lambda self: None}})()
import app
app.{page}()
"""


def main() -> None:
    failures = 0
    for page in PAGES:
        script = TEMPLATE.format(app_dir=str(APP_DIR), page=page)
        at = AppTest.from_string(script, default_timeout=240)
        at.run()
        errors = [e.value for e in at.exception]
        status = "FAIL" if errors else "ok"
        failures += bool(errors)
        n_charts = len(at.get("plotly_chart"))
        n_tables = len(at.dataframe)
        infos = [i.value for i in at.info] + [w.value for w in at.warning]
        print(f"[{status}] {page}: {n_charts} charts, {n_tables} tables {infos if infos else ''}")
        for e in errors:
            print("   ", e[:2000])
        if page == "page_genie" and not errors:
            at.button[0].click().run()  # first example question
            errors = [e.value for e in at.exception]
            answered = len(at.chat_message) >= 2 and len(at.dataframe) >= 1
            caption = [c.value for c in at.caption]
            ok = answered and not errors
            failures += not ok
            source = "fallback" if any("Fallback" in c for c in caption) else "genie"
            print(f"[{'ok' if ok else 'FAIL'}] genie example question answered via {source}: "
                  f"{len(at.dataframe)} table(s) {errors}")  # fmt: skip
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
