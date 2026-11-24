"""Smoke test: every page renders without an exception."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = [
    "app_pages/0_overview.py",
    "app_pages/1_flight_board.py",
    "app_pages/2_crew_staffing.py",
    "app_pages/3_dispatch.py",
    "app_pages/4_airfield_map.py",
    "app_pages/5_what_if.py",
    "app_pages/6_kpis.py",
]


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["n_turns"] = 120  # smaller day keeps the test quick
    at.run()
    assert not at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(app, page):
    app.switch_page(page)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
