import json
import re

import pytest

from core.config import CONFIG_DIR, load_config, shift_problem
from core.schedule import generate_schedule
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
    ("services.yaml", 'shift: ["04:30", "24:30"]', 'shift: ["04:30", "00:30"]',
     r"fueling\.shift ends at 00:30, which isn't after it starts \(04:30\)\. .*00:30 the next morning is 24:30"),
    ("services.yaml", 'shift: ["04:30", "24:30"]', 'shift: ["04:30", "04:30"]', r"fueling\.shift ends at 04:30"),
    ("services.yaml", 'chart_end: "24:30"', 'chart_end: "00:30"',
     r"chart range \(day\.chart_start to day\.chart_end\) ends at 00:30, which isn't after it starts \(05:00\)"),
    ("services.yaml", "default_delay_level: typical", "default_delay_level: usual", r"usual isn't one of"),
    ("services.yaml", "p_late: 0.25", "p_late: 25",
     r"delay_levels\.typical\.p_late is the share of flights .* from 0 to 1 .*got 25"),
    ("services.yaml", "p_late: 0.25", "p_late: -0.1", r"delay_levels\.typical\.p_late must be at least 0"),
    ("services.yaml", "early_min: -10, late_jitter_min: 5", "early_min: 10, late_jitter_min: 5",
     r"delay_levels\.typical: early_min \(10\) can't be later than late_jitter_min \(5\)"),
    ("services.yaml", "depot: FUEL_FARM", "depot: FUEL_FRAM", r"FUEL_FRAM isn't a road node"),
    ("services.yaml", "optimizer:", "optimizer: [", r"services\.yaml: "),
    ("airport.json", "{", "{,", r"airport\.json: "),
    ("airport.json", '"road_nodes"', '"road_nods"', r"airport\.json: missing .*road_nodes"),
    ("aircraft.csv", "fuel_uplift_gal", "fuel_gal", r"aircraft\.csv is missing columns"),
    ("crew_roster.csv", "B,B-AM,04:30", "Q,B-AM,04:30", r"crew_roster\.csv line 2: .*Q isn't in airport\.json"),
    ("crew_roster.csv", "B,B-AM,04:30", "B,B-AM,early", r"crew_roster\.csv line 2: .*HH:MM"),
    ("crew_roster.csv", "B,B-AM,04:30,13:00,14", "B,B-AM,04:30,13:00,", r"crew_roster\.csv line 2: headcount"),
    ("crew_roster.csv", "B,B-AM,04:30,13:00", "B,B-AM,04:30,04:30",
     r"crew_roster\.csv line 2: shift 04:30-04:30 starts and ends at the same time; .*at most 16 hours"),
    ("crew_roster.csv", "B,B-AM,04:30,13:00", "B,B-AM,04:30,04:00",
     r"crew_roster\.csv line 2: shift 04:30-04:00 is 23h30 long; .*at most 16 hours"),
])
def test_config_mistakes_name_the_file_and_setting(config_copy, name, old, new, message):
    replace_in(config_copy / name, old, new)
    with pytest.raises(ValueError, match=message):
        load_config(config_copy)


def test_delay_level_limits_are_allowed(config_copy):
    # Every flight late, and an on-time spread of a single minute, are odd but valid.
    replace_in(config_copy / "services.yaml", "p_late: 0.45", "p_late: 1")
    replace_in(config_copy / "services.yaml", "early_min: -10, late_jitter_min: 5", "early_min: 5, late_jitter_min: 5")
    levels = load_config(config_copy).services["simulation"]["delay_levels"]
    assert levels["bad"]["p_late"] == 1
    assert levels["typical"]["early_min"] == levels["typical"]["late_jitter_min"]


def test_missing_config_file_is_named(config_copy):
    (config_copy / "aircraft.csv").unlink()
    with pytest.raises(ValueError, match="aircraft.csv is missing"):
        load_config(config_copy)


A220 = "A220,Airbus A220-300,narrowbody,130,2400,truck,3,4,40,15,12,12,20"
A320 = "A320,Airbus A320,narrowbody,150,3200,truck,4,4,45,18,15,15,22"
B789 = "B789,Boeing 787-9,widebody,257,15000,hydrant,14,7,90,35,35,30,45"


@pytest.mark.parametrize("name,old,new,message", [
    # Blank and text numbers used to load fine and crash a page later.
    ("aircraft.csv", A220, A220.replace("truck,3,4,", "truck,3,,"),
     r"aircraft\.csv line 5 \(A220\): ramp_crew must be a whole number, got ''"),
    ("aircraft.csv", A220, A220.replace(",40,", ",40 min,"),
     r"aircraft\.csv line 5 \(A220\): min_turn_min must be a whole number, got '40 min'"),
    ("aircraft.csv", A320, A320.replace("truck,4,4,", "truck,4,4.5,"),
     r"line 7 \(A320\): ramp_crew must be a whole number, got '4\.5'"),
    ("aircraft.csv", A320, A320.replace("truck,4,4,", "truck,4,0,"), r"line 7 \(A320\): ramp_crew must be at least 1"),
    ("aircraft.csv", A320, A320.replace(",45,18,", ",45,-3,"), r"line 7 \(A320\): fuel_min must be at least 0, got -3"),
    ("aircraft.csv", A320, A320.replace(",3200,", ",lots,"),
     r"line 7 \(A320\): fuel_uplift_gal must be a number, got 'lots'"),
    # A category typo used to be silent: the 787 was parked at narrowbody gates.
    ("aircraft.csv", B789, B789.replace("widebody", "wide body"),
     r"line 15 \(B789\): category must be one of regional, narrowbody, widebody, got 'wide body'"),
    ("aircraft.csv", B789, B789.replace("widebody", ""), r"line 15 \(B789\): category must be one of .*got ''"),
    # One truck visit per job, so no aircraft may need more than one truck load.
    ("aircraft.csv", "B752,Boeing 757-200,narrowbody,176,4500,", "B752,Boeing 757-200,narrowbody,176,12000,",
     r"aircraft\.csv: B752 fuel_uplift_gal is 12000, more than one fuel truck holds "
     r"\(services\.yaml fueling\.capacity: 10000\)"),
    ("aircraft.csv", "350,22000,hydrant,18,", "350,22000,hydrant,20,",
     r"aircraft\.csv: B77W catering_units is 20, more than one catering truck holds "
     r"\(services\.yaml catering\.capacity: 18\)"),
    ("services.yaml", "capacity: 10000", "capacity: 4000",
     r"B752 fuel_uplift_gal is 4500, more than one fuel truck holds"),
])
def test_aircraft_mistakes_name_the_line_type_and_column(config_copy, name, old, new, message):
    replace_in(config_copy / name, old, new)
    with pytest.raises(ValueError, match=message):
        load_config(config_copy)


def test_aircraft_category_ignores_case_and_spaces(config_copy):
    replace_in(config_copy / "aircraft.csv", B789, B789.replace("widebody", " Widebody "))
    cfg = load_config(config_copy)
    assert cfg.aircraft.loc["B789", "category"] == "widebody"
    turns = generate_schedule(cfg, n_turns=300, seed=7)
    gates = turns[turns["aircraft_type"] == "B789"].merge(cfg.gates, on="gate")
    assert len(gates) and gates["widebody"].all()  # before the fix: none of them


def test_shipped_aircraft_numbers_are_numbers(cfg):
    # Hydrant types don't use a truck, so their uplift can exceed a truck load.
    assert cfg.aircraft.loc["B77W", "fuel_uplift_gal"] > cfg.services["fueling"]["capacity"]
    assert cfg.aircraft["ramp_crew"].dtype.kind == "i"


def test_fuel_and_catering_amounts_may_have_decimals(config_copy):
    replace_in(config_copy / "aircraft.csv", A320, A320.replace(",3200,", ",3200.5,"))
    assert load_config(config_copy).aircraft.loc["A320", "fuel_uplift_gal"] == 3200.5


def edit_airport(config_dir, change):
    """Load airport.json, let `change` edit the dict, and save it again."""
    path = config_dir / "airport.json"
    airport = json.loads(path.read_text())
    change(airport)
    path.write_text(json.dumps(airport))


def _copy_concourse_c(airport):
    # Someone copies the C block to add a concourse, renames the gates, forgets the id.
    c = next(c for c in airport["concourses"] if c["id"] == "C")
    copy = json.loads(json.dumps(c))
    copy["gates"] = [g + "X" for g in c["gates"]]
    copy["widebody_gates"] = [g + "X" for g in c.get("widebody_gates", [])]
    airport["concourses"].append(copy)


def _pin(gate, coords):
    """A change that adds a gate_coords pin to concourse B."""
    def change(airport):
        next(c for c in airport["concourses"] if c["id"] == "B")["gate_coords"] = {gate: coords}
    return change


@pytest.mark.parametrize("change,message", [
    # Both used to load silently: C was counted twice in crew coverage, and the pin was ignored.
    (_copy_concourse_c, r"airport\.json: concourse id C appears twice"),
    (_pin("B99", [41.98, -87.905]), r"concourse B: gate_coords has gate B99, which isn't in its gate list"),
    (_pin("C17", [41.98, -87.905]), r"concourse B: gate_coords has gate C17"),  # a real gate, wrong concourse
    (_pin("B3", "41.98, -87.905"), r"gate_coords for B3 should be \[lat, lon\] .*got '41\.98, -87\.905'"),
    (_pin("B3", [41.98]), r"gate_coords for B3 should be \[lat, lon\]"),
    (_pin("B3", [41.98, None]), r"gate_coords for B3 should be \[lat, lon\]"),
])
def test_airport_mistakes_name_the_concourse_and_gate(config_copy, change, message):
    edit_airport(config_copy, change)
    with pytest.raises(ValueError, match=message):
        load_config(config_copy)


def _set(key, value):
    return lambda airport: airport.__setitem__(key, value)


def _concourse_b(key, value):
    return lambda airport: airport["concourses"][0].__setitem__(key, value)


def _road_node(key, value):
    def change(airport):
        if value is None:
            airport["road_nodes"]["RAMP_BC"].pop(key)
        else:
            airport["road_nodes"]["RAMP_BC"][key] = value
    return change


SPEED = r"ramp_speed_mph should be a number of mph from 1 to 60"


@pytest.mark.parametrize("change,message", [
    # 0 used to load and then divide by zero on the first drive time; -15 gave negative drives.
    (_set("ramp_speed_mph", 0), SPEED + ", got 0"),
    (_set("ramp_speed_mph", -15), SPEED),
    (_set("ramp_speed_mph", 150), SPEED),
    (_set("ramp_speed_mph", True), SPEED + ", got True"),
    (_set("ramp_speed_mph", "fast"), SPEED + ", got 'fast'"),
    (_set("center", None), r"center should be \[lat, lon\]"),
    # A swapped [lon, lat] used to load: B1 to C1 became a 37,894-minute drive.
    (_concourse_b("start", [-87.9045, 41.98]), r"concourse B: start \[-87\.9045, 41\.98\] is 14,822 km "
                                                r"from the airport's center .*not \[lon, lat\]"),
    (_concourse_b("end", [41.98]), r"concourse B: end should be \[lat, lon\] .*got \[41\.98\]"),
    (_concourse_b("start", "41.98, -87.9045"), r"concourse B: start should be \[lat, lon\]"),
    (_concourse_b("start", [141.98, -87.9045]), r"concourse B: start .* isn't a place on Earth"),
    (_road_node("lat", None), r'road node RAMP_BC needs "lat" and "lon" numbers.*got lat None'),
    (_road_node("lat", "41.97"), r"road node RAMP_BC needs \"lat\" and \"lon\" numbers.*got lat '41\.97'"),
    (_road_node("lon", 87.9085), r"road node RAMP_BC \[41\.\d+, 87\.9085\] is [\d,]+ km from the airport's center"),
    (lambda airport: airport["road_edges"].append(["RAMP_BC"]), r"road edge \['RAMP_BC'\] should name two road nodes"),
    (lambda airport: airport["road_edges"].append(["RAMP_BC", "RAMP_ZZ"]), r"unknown road node 'RAMP_ZZ'"),
    (_pin("B3", [41.98, 87.905]), r"gate_coords for B3 \[41\.98, 87\.905\] is [\d,]+ km from the airport's center"),
])
def test_airfield_mistakes_name_the_setting(config_copy, change, message):
    edit_airport(config_copy, change)
    with pytest.raises(ValueError, match=message):
        load_config(config_copy)


def test_shipped_airfield_is_well_inside_the_limits(cfg):
    # The checks above must never trip on the real ORD file: its farthest point is ~1.6 km out.
    from core.config import MAX_KM_FROM_CENTER
    from core.geo import haversine_m
    center = cfg.airport["center"]
    points = [(n["lat"], n["lon"]) for n in cfg.airport["road_nodes"].values()]
    points += [tuple(c[end]) for c in cfg.airport["concourses"] for end in ("start", "end")]
    farthest = max(haversine_m(*center, *p) for p in points) / 1000
    assert farthest < MAX_KM_FROM_CENTER / 5
    assert cfg.airfield.drive_min("B1", "C1") > 0


def test_ramp_speed_may_be_a_decimal_or_left_out(config_copy):
    edit_airport(config_copy, _set("ramp_speed_mph", 12.5))
    slow = load_config(config_copy).airfield.drive_min("B1", "E1")
    edit_airport(config_copy, lambda airport: airport.pop("ramp_speed_mph"))   # default: 15 mph
    assert load_config(config_copy).airfield.drive_min("B1", "E1") == pytest.approx(slow * 12.5 / 15)


def test_a_correct_gate_pin_still_moves_the_gate(config_copy):
    edit_airport(config_copy, _pin("B3", [41.9811, -87.9077]))
    gate = load_config(config_copy).gates.set_index("gate").loc["B3"]
    assert (gate["lat"], gate["lon"]) == (41.9811, -87.9077)


@pytest.mark.parametrize("start,end", [
    ("04:30", "13:00"), ("16:00", "24:30"), ("22:00", "06:00"),  # day, evening into the night, overnight
    ("05:00", "21:00"), ("20:00", "12:00"),  # exactly 16 hours, written both ways
])
def test_real_shifts_pass(start, end):
    assert shift_problem(start, end) is None


@pytest.mark.parametrize("start,end,message", [
    ("04:30", "04:30", r"04:30-04:30 starts and ends at the same time"),
    ("00:00", "24:00", r"00:00-24:00 starts and ends at the same time"),
    ("04:30", "04:00", r"04:30-04:00 is 23h30 long"),
    ("05:00", "21:01", r"05:00-21:01 is 16h01 long"),
    ("04:30", "early", r"HH:MM, got 'early'"),
    (None, "13:00", r"HH:MM, got None"),
])
def test_shift_problem_explains_impossible_shifts(start, end, message):
    assert re.search(message, shift_problem(start, end))
