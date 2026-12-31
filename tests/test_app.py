"""Every page renders, and settings survive moving between pages."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ui.state
from core.config import CONFIG_DIR
from core.schedule import generate_schedule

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


def test_roster_editor_ignores_impossible_shifts(fresh_app):
    at = fresh_app
    open_page(at, STAFFING)
    # AppTest can't type into the table, so store what the edit would leave: the first
    # shift ending when it starts, which would otherwise count as 24 hours on duty.
    edited = at.session_state["roster_draft"].copy()
    edited.loc[0, "end"] = edited.loc[0, "start"]
    at.session_state["roster_draft"] = edited
    open_page(at, KPIS)
    open_page(at, STAFFING)
    errors = [e.value for e in at.error]
    assert any(edited.loc[0, "shift"] in e and "starts and ends at the same time" in e for e in errors), errors
    assert len(at.session_state["roster"]) == len(edited) - 1


def test_staffing_page_has_no_stray_output(fresh_app):
    # Streamlit prints any bare expression in a page script, such as `270` `780`.
    at = fresh_app
    open_page(at, STAFFING)
    assert [m.value for m in at.markdown if m.value.startswith("`")] == []


@pytest.fixture
def live_config(tmp_path, monkeypatch):
    """A copy of config/ that the app reads, so a test can edit it."""
    for f in CONFIG_DIR.iterdir():
        if f.is_file():
            (tmp_path / f.name).write_bytes(f.read_bytes())
    monkeypatch.setattr(ui.state, "CONFIG_DIR", tmp_path)

    def edit(name, old, new):
        text = (tmp_path / name).read_text()
        assert old in text
        (tmp_path / name).write_text(text.replace(old, new, 1))

    return edit


def test_roster_file_edit_reaches_an_open_session(live_config, fresh_app):
    at = fresh_app
    open_page(at, STAFFING)
    before = at.session_state["roster"]["headcount"].sum()
    live_config("crew_roster.csv", "B,B-AM,04:30,13:00,14", "B,B-AM,04:30,13:00,64")
    at.run()
    assert at.session_state["roster"]["headcount"].sum() == before + 50


def test_other_config_edits_keep_roster_changes(live_config, fresh_app):
    at = fresh_app
    open_page(at, STAFFING)
    edited = at.session_state["roster"].assign(headcount=3)
    at.session_state["roster_draft"] = at.session_state["roster"] = edited
    open_page(at, KPIS)
    live_config("services.yaml", "reload_min: 20", "reload_min: 30")
    at.run()
    assert set(at.session_state["roster"]["headcount"]) == {3}


def test_fleet_size_edit_reaches_an_open_session(live_config, fresh_app):
    at = fresh_app
    open_page(at, WHAT_IF)
    live_config("services.yaml", "fleet_size: 12", "fleet_size: 45")  # above the usual 40
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.number_input(key="fleet_fueling").value == 45
    assert at.slider(key="wi_fuel").value == 45
    assert at.number_input(key="fleet_catering").value == 12


def test_config_mistake_shows_a_message_and_recovers(live_config, fresh_app):
    at = fresh_app
    open_page(at, WHAT_IF)
    at.slider(key="wi_crew").set_value(60)
    at.number_input(key="fleet_catering").set_value(9).run()
    live_config("services.yaml", "depot: FUEL_FARM", "depot: FUEL_FRAM")
    at.run()
    assert not at.exception
    assert "FUEL_FRAM" in at.error[0].value
    live_config("services.yaml", "depot: FUEL_FRAM", "depot: FUEL_FARM")
    at.button(key="config_retry").click().run()
    assert not at.exception and not at.error
    assert at.slider(key="wi_crew").value == 60
    assert at.number_input(key="fleet_catering").value == 9
    assert at.slider(key="n_turns").value == 60


def test_unusual_but_valid_settings_still_open(live_config, fresh_app):
    at = fresh_app
    live_config("services.yaml", "time_limit_s: 8", "time_limit_s: 1")
    live_config("services.yaml", 'default_start: "16:00"', 'default_start: "16:10"')
    live_config("services.yaml", "default_duration_min: 45", "default_duration_min: 240")
    open_page(at, "app_pages/3_dispatch.py")
    open_page(at, WHAT_IF)
    assert at.session_state["wi_lstart"] == 16 * 60 + 15
    assert at.session_state["wi_ldur"] == 180


def test_suggested_roster_reports_its_gaps():
    at = AppTest.from_file(APP, default_timeout=180).run()  # the default 300-turn day
    open_page(at, STAFFING)

    def suggest(hours):
        next(n for n in at.number_input if n.label == "Shift length (h)").set_value(hours)
        next(b for b in at.button if b.label == "Suggest roster").click().run()
        assert not at.exception

    suggest(6.0)
    assert "doesn't cover all scheduled demand" in at.warning[0].value
    assert not at.success
    suggest(8.5)
    assert not at.warning
    assert "covers all scheduled demand" in at.success[0].value


def test_generated_day_settings_survive_trying_an_upload(fresh_app):
    at = fresh_app
    at.slider(key="n_turns").set_value(120)
    at.number_input(key="seed").set_value(42).run()
    at.radio(key="source").set_value("Upload CSV").run()
    at.radio(key="source").set_value("Generated day").run()
    assert not at.exception
    assert at.slider(key="n_turns").value == 120
    assert at.number_input(key="seed").value == 42
    assert at.metric[0].value == "120"


def test_flight_board_finds_a_flight(fresh_app, cfg):
    at = fresh_app
    open_page(at, "app_pages/1_flight_board.py")
    turns = generate_schedule(cfg, 60, 7)  # the day fresh_app shows
    flight = turns["dep_flight"].iloc[0]
    fields = turns[["arr_flight", "dep_flight", "origin", "destination", "gate"]]
    expected = int(fields.apply(lambda col: col.str.contains(flight)).any(axis=1).sum())

    at.text_input(key="fb_search").set_value(f" {flight.lower()} ").run()
    assert not at.exception
    assert at.metric[0].value == str(expected)
    assert flight in at.dataframe[0].value["flight"].tolist()

    at.text_input(key="fb_search").set_value("ZZ999").run()
    assert "No flights match" in at.info[0].value
