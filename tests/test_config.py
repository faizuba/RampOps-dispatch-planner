import json

import pytest

from core.config import CONFIG_DIR, load_config
from core.timeutil import fmt_hhmm, parse_flight_time, parse_hhmm


def test_loads_ord(cfg):
    assert cfg.code == "ORD"
    assert len(cfg.gates) == sum(len(c["gates"]) for c in cfg.concourses)
    assert cfg.gates["gate"].is_unique


def test_every_aircraft_type_in_fleets_exists(cfg):
    for c in cfg.concourses:
        for op in c["operators"]:
            for t in op["fleet"]:
                assert t in cfg.aircraft.index


def test_drive_times_are_symmetric_and_positive(cfg):
    af = cfg.airfield
    depots = [cfg.services["fueling"]["depot"], cfg.services["catering"]["depot"]]
    gates = cfg.gates["gate"].tolist()[::7]
    for a in depots + gates:
        for b in depots + gates:
            if a == b:
                assert af.drive_min(a, b) == 0
            else:
                d = af.drive_min(a, b)
                assert 0 < d < 30, (a, b, d)
                assert d == pytest.approx(af.drive_min(b, a))


def test_route_polyline_ends_at_both_locations(cfg):
    af = cfg.airfield
    pts = af.polyline("FUEL_FARM", "C17")
    assert pts[0] == af.latlon("FUEL_FARM")
    assert pts[-1] == af.latlon("C17")


def test_disconnected_road_graph_is_rejected(cfg, tmp_path):
    for name in ["aircraft.csv", "services.yaml", "crew_roster.csv"]:
        (tmp_path / name).write_bytes((CONFIG_DIR / name).read_bytes())
    airport = json.loads((CONFIG_DIR / "airport.json").read_text())
    airport["road_nodes"]["ISLAND"] = {"name": "Island", "lat": 41.99, "lon": -87.95}
    (tmp_path / "airport.json").write_text(json.dumps(airport))
    with pytest.raises(ValueError, match="not connected"):
        load_config(tmp_path)


@pytest.mark.parametrize("text,minutes", [("05:30", 330), ("00:00", 0), ("24:30", 1470), ("2026-11-24T13:05", 785)])
def test_parse_hhmm(text, minutes):
    assert parse_hhmm(text) == minutes


def test_fmt_hhmm_rolls_past_midnight():
    assert fmt_hhmm(330) == "05:30"
    assert fmt_hhmm(1470) == "00:30+1"


@pytest.mark.parametrize("text", ["8:6o", "ab:30", "8:65", "-1:00", "08", "", "8:05 PM"])
def test_parse_hhmm_explains_bad_times(text):
    # Always our message, never Python's "invalid literal for int()". 12-hour times stay
    # rejected here: config and the roster editor use 24:30 for half past midnight.
    with pytest.raises(ValueError, match=r"can't read time .*; use HH:MM"):
        parse_hhmm(text)


@pytest.mark.parametrize("text,minutes", [
    ("8:05 PM", 20 * 60 + 5), ("8:05 AM", 8 * 60 + 5), ("8:05:00 pm", 20 * 60 + 5), ("8:05PM", 20 * 60 + 5),
    ("12:30 AM", 30), ("12:15 PM", 12 * 60 + 15), ("11:59 p.m.", 23 * 60 + 59), ("8 PM", 20 * 60),
    ("11/24/2026 1:05 PM", 13 * 60 + 5),
    ("8:05\u202fPM", 20 * 60 + 5),  # narrow no-break space, which newer macOS and Excel versions write
    ("20:05", 20 * 60 + 5), ("24:30", 1470),  # 24-hour times still work
])
def test_parse_flight_time_reads_12_hour_clocks(text, minutes):
    assert parse_flight_time(text) == minutes


@pytest.mark.parametrize("text,message", [
    ("13:00 PM", "hour must be 1 to 12"), ("0:30 AM", "hour must be 1 to 12"),
    ("PM", "use HH:MM"), ("8:6o PM", "use HH:MM"), ("8:6o", "use HH:MM"),
])
def test_parse_flight_time_explains_bad_times(text, message):
    with pytest.raises(ValueError, match=message) as err:
        parse_flight_time(text)
    assert repr(text) in str(err.value)  # names the value the user typed


@pytest.fixture
def config_copy(tmp_path):
    for f in CONFIG_DIR.iterdir():
        if f.is_file():
            (tmp_path / f.name).write_bytes(f.read_bytes())
    return tmp_path


def replace_in(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


@pytest.mark.parametrize("name,old,new,message", [
    ("services.yaml", "reload_min: 20", "reload_mn: 20", r"services\.yaml: fueling\.reload_min is missing"),
    ("services.yaml", "fleet_size: 12", "fleet_size: twelve", r"fueling\.fleet_size must be a number"),
    ("services.yaml", "fleet_size: 12", "fleet_size: 0", r"fueling\.fleet_size must be at least 1"),
    ("services.yaml", "overtime_callin_min: 120", "", r"ramp_crew\.overtime_callin_min is missing"),
    ("services.yaml", "overtime_callin_min: 120", "overtime_callin_min: -5", r"overtime_callin_min must be at least 0"),
    ("services.yaml", "time_limit_s: 8", "time_limit_s: 0", r"optimizer\.time_limit_s must be at least 1"),
    ("services.yaml", 'chart_start: "05:00"', 'chart_start: "5am"', r"day\.chart_start .*HH:MM"),
    ("services.yaml", 'shift: ["04:30", "24:30"]', 'shift: ["04:30"]', r"fueling\.shift must be \[start, end\]"),
    ("services.yaml", "default_delay_level: typical", "default_delay_level: usual", r"usual isn't one of"),
    ("services.yaml", "depot: FUEL_FARM", "depot: FUEL_FRAM", r"FUEL_FRAM isn't a road node"),
    ("services.yaml", "optimizer:", "optimizer: [", r"services\.yaml: "),
    ("airport.json", "{", "{,", r"airport\.json: "),
    ("airport.json", '"road_nodes"', '"road_nods"', r"airport\.json: missing .*road_nodes"),
    ("aircraft.csv", "fuel_uplift_gal", "fuel_gal", r"aircraft\.csv is missing columns"),
    ("crew_roster.csv", "B,B-AM,04:30", "Q,B-AM,04:30", r"crew_roster\.csv line 2: .*Q isn't in airport\.json"),
    ("crew_roster.csv", "B,B-AM,04:30", "B,B-AM,early", r"crew_roster\.csv line 2: .*HH:MM"),
    ("crew_roster.csv", "B,B-AM,04:30,13:00,14", "B,B-AM,04:30,13:00,", r"crew_roster\.csv line 2: headcount"),
])
def test_config_mistakes_name_the_file_and_setting(config_copy, name, old, new, message):
    replace_in(config_copy / name, old, new)
    with pytest.raises(ValueError, match=message):
        load_config(config_copy)


def test_missing_config_file_is_named(config_copy):
    (config_copy / "aircraft.csv").unlink()
    with pytest.raises(ValueError, match="aircraft.csv is missing"):
        load_config(config_copy)
