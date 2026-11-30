"""Every page renders, and settings survive moving between pages."""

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


WHAT_IF, KPIS, STAFFING = "app_pages/5_what_if.py", "app_pages/6_kpis.py", "app_pages/2_crew_staffing.py"


@pytest.fixture
def fresh_app():
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["n_turns"] = 60
    at.run()
    assert not at.exception
    return at


def open_page(at, page):
    at.switch_page(page)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_what_if_settings_survive_leaving_the_page(fresh_app):
    at = fresh_app
    open_page(at, WHAT_IF)
    at.slider(key="wi_crew").set_value(60)
    at.slider(key="wi_fuel").set_value(5)
    at.toggle(key="wi_lightning").set_value(True).run()
    open_page(at, KPIS)
    assert any("5 fuel" in c.value and "crew 60%" in c.value and "lightning" in c.value for c in at.caption)
    at.run()  # a second rerun away from the page must not drop them either
    open_page(at, WHAT_IF)
    assert at.slider(key="wi_crew").value == 60
    assert at.slider(key="wi_fuel").value == 5
    assert at.toggle(key="wi_lightning").value is True


def test_what_if_trucks_follow_the_sidebar_until_changed(fresh_app):
    at = fresh_app
    open_page(at, WHAT_IF)
    at.number_input(key="fleet_fueling").set_value(6).run()
    assert at.slider(key="wi_fuel").value == 6

    # Also from another page, where the KPIs use the same scenario.
    open_page(at, KPIS)
    at.number_input(key="fleet_fueling").set_value(7).run()
    assert any("7 fuel" in c.value for c in at.caption)
    open_page(at, WHAT_IF)
    assert at.slider(key="wi_fuel").value == 7

    # A truck count picked for the scenario stays put.
    at.slider(key="wi_fuel").set_value(3).run()
    at.number_input(key="fleet_fueling").set_value(9).run()
    assert at.slider(key="wi_fuel").value == 3


def test_what_if_accepts_the_largest_sidebar_fleet(fresh_app):
    at = fresh_app
    open_page(at, WHAT_IF)
    biggest = int(at.number_input(key="fleet_fueling").max)
    at.number_input(key="fleet_fueling").set_value(biggest).run()
    assert not at.exception
    assert at.slider(key="wi_fuel").value == biggest


def test_roster_edits_survive_leaving_the_page(fresh_app):
    at = fresh_app
    open_page(at, STAFFING)
    # AppTest can't type into the table, so store what an edit would leave.
    edited = at.session_state["roster_draft"].copy()
    edited["headcount"] = 3
    at.session_state["roster_draft"] = edited
    at.session_state["roster"] = edited
    open_page(at, KPIS)
    open_page(at, STAFFING)
    assert set(at.session_state["roster"]["headcount"]) == {3}
    at.run()
    assert set(at.session_state["roster"]["headcount"]) == {3}


def test_staffing_page_has_no_stray_output(fresh_app):
    # Streamlit prints any bare expression in a page script, such as `270` `780`.
    at = fresh_app
    open_page(at, STAFFING)
    assert [m.value for m in at.markdown if m.value.startswith("`")] == []
