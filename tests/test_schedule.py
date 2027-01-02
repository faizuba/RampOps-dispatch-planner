import pandas as pd
import pytest

from core.schedule import (
    TURN_COLUMNS,
    concourses_for_airline,
    flight_board,
    generate_schedule,
    load_schedule_csv,
    movements_per_hour,
    template_csv,
)


def test_generates_requested_turns(cfg, turns):
    assert len(turns) == 160
    assert list(turns.columns) == TURN_COLUMNS
    assert turns["turn_id"].is_unique
    assert (turns["std"] > turns["sta"]).all()


def test_is_deterministic(cfg):
    a = generate_schedule(cfg, 80, seed=3)
    b = generate_schedule(cfg, 80, seed=3)
    pd.testing.assert_frame_equal(a, b)
    c = generate_schedule(cfg, 80, seed=4)
    assert not a.equals(c)


def test_gates_never_double_booked(cfg, turns):
    buf = cfg.services["turnaround"]["gate_buffer_min"]
    for gate, grp in turns.sort_values("sta").groupby("gate"):
        prev_std = None
        for r in grp.itertuples():
            if prev_std is not None:
                assert r.sta >= prev_std + buf, gate
            prev_std = r.std


def test_widebodies_use_widebody_gates(cfg, turns):
    wide_gates = set(cfg.gates.loc[cfg.gates["widebody"], "gate"])
    wb = turns[turns["category"] == "widebody"]
    assert len(wb) > 0
    assert set(wb["gate"]) <= wide_gates


def test_flights_stay_in_their_concourse(cfg, turns):
    gate_conc = cfg.gates.set_index("gate")["concourse"]
    assert (turns["gate"].map(gate_conc) == turns["concourse"]).all()


def test_extra_flights_fit_around_existing(cfg, turns):
    extra = generate_schedule(cfg, 20, seed=99, existing=turns, id_prefix="X")
    both = pd.concat([turns, extra])
    buf = cfg.services["turnaround"]["gate_buffer_min"]
    for _, grp in both.sort_values("sta").groupby("gate"):
        starts, ends = grp["sta"].to_numpy(), grp["std"].to_numpy()
        assert (starts[1:] >= ends[:-1] + buf).all()


def test_template_round_trips(cfg):
    res = load_schedule_csv(template_csv(cfg, n=10), cfg)
    assert len(res.turns) == 10
    assert res.warnings == []


def test_upload_assigns_missing_gates_and_flags_bad_rows(cfg):
    csv = (
        "airline,aircraft_type,sta,std,gate\n"
        "UA,B738,08:00,08:50,\n"          # no gate: assign one on a UA concourse
        "AA,A321,09:00,09:55,H3\n"        # gate given
        "UA,ZZZZ,10:00,11:00,\n"          # unknown type
        "AA,B738,23:30,00:20,\n"          # departs after midnight
    )
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 3
    assert any("ZZZZ" in w for w in res.warnings)
    ua = res.turns[res.turns["airline"] == "UA"].iloc[0]
    assert ua["concourse"] in {"B", "C", "E", "F"}
    late = res.turns[res.turns["sta"] == 23 * 60 + 30].iloc[0]
    assert late["std"] == 24 * 60 + 20


def test_upload_moves_widebodies_off_narrowbody_gates(cfg):
    wide_gates = set(cfg.gates.loc[cfg.gates["widebody"], "gate"])
    assert {"B1", "C1", "H3"}.isdisjoint(wide_gates) and {"C16", "K2"} <= wide_gates   # the premise
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,gate\n"
        "UA,B789,10:00,12:30,UA900,C1\n"     # narrowbody gate: moves to C's widebody gates
        "UA,B77W,10:00,12:30,UA901,B1\n"     # B has no widebody gates: moves to another UA concourse
        "AA,B772,10:00,12:30,AA902,H3\n"     # AA's widebody gates are on K
        "UA,B789,14:00,16:00,UA903,C16\n"    # already a widebody gate: kept
        "UA,B738,10:00,11:00,UA904,C17\n"    # narrowbody at a widebody gate: kept, as before
    )
    res = load_schedule_csv(csv, cfg)
    t = res.turns.set_index("arr_flight")
    assert len(t) == 5
    assert set(t.loc[["UA900", "UA901", "AA902", "UA903"], "gate"]) <= wide_gates
    assert t.loc["UA900", "concourse"] == "C"
    assert t.loc["UA901", "concourse"] in {"B", "C", "E", "F"}
    assert t.loc["AA902", "concourse"] in {"G", "H", "K", "L"}
    assert (t.loc["UA903", "gate"], t.loc["UA904", "gate"]) == ("C16", "C17")
    for line, gate, ac in [(2, "C1", "B789"), (3, "B1", "B77W"), (4, "H3", "B772")]:
        expected = f"line {line}: gate {gate} is not a widebody gate, so it can't take a {ac}; assigning one"
        assert expected in res.warnings
    assert not any("C16" in w or "C17" in w for w in res.warnings)
    # never two flights on one gate at once
    for gate, g in res.turns.groupby("gate"):
        g = g.sort_values("sta")
        assert (g["sta"].iloc[1:].to_numpy() >= g["std"].iloc[:-1].to_numpy()).all(), gate


def test_upload_skips_a_widebody_when_no_widebody_gate_is_free(cfg):
    # C has three widebody gates and B none, so a fourth UA widebody at the same time has nowhere to go.
    rows = "".join(f"UA,B789,10:00,12:30,UA{900 + i},{gate}\n"
                   for i, gate in enumerate(["C16", "C17", "C18", "B1"]))
    res = load_schedule_csv("airline,aircraft_type,sta,std,arr_flight,gate\n" + rows, cfg)
    assert sorted(res.turns["arr_flight"]) == ["UA900", "UA901", "UA902"]
    assert "line 5: no free widebody gate on C, skipped" in res.warnings


def test_upload_moves_widebodies_off_concourses_without_widebody_gates(cfg):
    wide_gates = set(cfg.gates.loc[cfg.gates["widebody"], "gate"])
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,concourse\n"
        "UA,B789,08:00,10:30,UA1,B\n"     # B has no widebody gates: UA's are on C
        "AA,B772,08:00,10:30,AA2,h\n"     # H has none either (lower case as typed): AA's are on K
        "LH,A359,08:00,10:30,LH3,M\n"     # M has widebody gates: kept
    )
    res = load_schedule_csv(csv, cfg)
    t = res.turns.set_index("arr_flight")
    assert len(t) == 3
    assert set(t["gate"]) <= wide_gates
    assert list(t.loc[["UA1", "AA2", "LH3"], "concourse"]) == ["C", "K", "M"]
    assert res.warnings == [
        "line 2: concourse B has no widebody gates, so it can't take a B789; assigning one",
        "line 3: concourse H has no widebody gates, so it can't take a B772; assigning one",
    ]


def test_upload_warns_about_unknown_concourses(cfg):
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,concourse\n"
        "UA,B738,09:00,10:00,UA2,Z\n"     # no concourse Z: assigned on a UA concourse
        "AA,A321,09:00,10:00,AA3,T3\n"
        "UA,B738,09:00,10:00,UA4,c\n"     # known, just lower case: kept, no warning
    )
    res = load_schedule_csv(csv, cfg)
    t = res.turns.set_index("arr_flight")
    assert t.loc["UA2", "concourse"] in {"B", "C", "E", "F"}
    assert t.loc["AA3", "concourse"] in {"G", "H", "K", "L"}
    assert t.loc["UA4", "concourse"] == "C"
    assert res.warnings == [
        "line 2: concourse Z not in airport.json, assigning one",
        "line 3: concourse T3 not in airport.json, assigning one",
    ]


def test_upload_keeps_a_given_concourse_even_when_it_is_full(cfg):
    # G has six gates. A seventh flight at the same time is skipped, not moved to H.
    n_gates = int((cfg.gates["concourse"] == "G").sum())
    rows = "".join(f"AA,A321,09:00,10:00,AA{i},G\n" for i in range(n_gates + 1))
    res = load_schedule_csv("airline,aircraft_type,sta,std,arr_flight,concourse\n" + rows, cfg)
    assert len(res.turns) == n_gates
    assert set(res.turns["concourse"]) == {"G"}
    assert res.warnings == [f"line {n_gates + 2}: no free gate on G, skipped"]


def test_upload_says_when_an_airline_has_no_widebody_gates_at_all(cfg):
    # Air Canada only uses E, which has no widebody gates, so "no free gate" would mislead.
    assert concourses_for_airline(cfg, "AC") == ["E"]   # the premise
    csv = (
        "airline,aircraft_type,sta,std,arr_flight\n"
        "AC,E175,08:00,09:00,AC1\n"
        "AC,B789,08:00,10:30,AC2\n"
    )
    res = load_schedule_csv(csv, cfg)
    assert list(res.turns["arr_flight"]) == ["AC1"]
    assert res.warnings == ["line 3: no widebody gates on E, skipped"]


UNLISTED = ("isn't an operator on any concourse in airport.json, so its gate can be on any concourse; "
            "add it to a concourse's operators to keep it where it parks")


def test_upload_warns_about_airlines_no_concourse_lists(cfg):
    csv = (
        "airline,aircraft_type,sta,std,arr_flight\n"
        "UAL,B738,09:00,10:00,X1\n"      # typo for UA: still gets a gate, with a warning
        "AS,B738,09:00,10:00,X2\n"       # a carrier airport.json doesn't list
        "UA,B738,09:00,10:00,X3\n"       # listed: no warning
        "ual,B738,11:00,12:00,X4\n"      # read as UAL, so warned about on its own line too
    )
    res = load_schedule_csv(csv, cfg)
    assert set(res.turns["arr_flight"]) == {"X1", "X2", "X3", "X4"}
    assert res.turns.set_index("arr_flight").loc["X3", "concourse"] in {"B", "C", "E", "F"}
    assert res.warnings == [f"line 2: airline UAL {UNLISTED}", f"line 3: airline AS {UNLISTED}",
                            f"line 5: airline UAL {UNLISTED}"]


def test_upload_keeps_a_given_gate_for_an_unlisted_airline_without_a_warning(cfg):
    # The airline only matters when a gate has to be picked for it.
    res = load_schedule_csv("airline,aircraft_type,sta,std,gate\nAS,B738,09:00,10:00,G3\n", cfg)
    assert res.turns.loc[0, "gate"] == "G3"
    assert res.warnings == []


def test_upload_warns_about_an_unlisted_airline_when_its_gate_or_concourse_cant_be_used(cfg):
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,gate,concourse\n"
        "AS,B738,09:00,10:00,X1,Z9,\n"       # unknown gate
        "AS,B738,09:00,10:00,X2,,Q\n"        # unknown concourse
        "AS,B789,09:00,11:00,X3,,B\n"        # widebody on a concourse with no widebody gates
        "AS,B789,09:00,11:00,X4,B5,\n"       # widebody on a narrowbody gate
    )
    res = load_schedule_csv(csv, cfg)
    assert res.warnings == [
        "line 2: gate Z9 not in airport.json, assigning one", f"line 2: airline AS {UNLISTED}",
        "line 3: concourse Q not in airport.json, assigning one", f"line 3: airline AS {UNLISTED}",
        "line 4: concourse B has no widebody gates, so it can't take a B789; assigning one",
        f"line 4: airline AS {UNLISTED}",
        "line 5: gate B5 is not a widebody gate, so it can't take a B789; assigning one",
        f"line 5: airline AS {UNLISTED}",
    ]
    wide = set(cfg.gates.loc[cfg.gates["widebody"], "gate"])
    t = res.turns.set_index("arr_flight")
    assert t.loc["X3", "gate"] in wide and t.loc["X4", "gate"] in wide


def test_upload_requires_core_columns(cfg):
    with pytest.raises(ValueError, match="missing required columns"):
        load_schedule_csv("airline,sta\nUA,08:00\n", cfg)


def test_flight_board_has_two_rows_per_turn(turns):
    board = flight_board(turns)
    assert len(board) == 2 * len(turns)
    assert board["time"].is_monotonic_increasing


def test_upload_trims_text_and_explains_blank_cells(cfg):
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,dep_flight,origin\n"
        " ua , b738 ,08:00,08:50, UA100 , ua101 , den \n"
        "UA,,09:00,09:50,UA200,UA201,DEN\n"           # no aircraft type
        "UA,B738,,09:50,UA300,UA301,DEN\n"            # no arrival time
        ",B738,10:00,10:50,UA400,UA401,DEN\n"         # no airline
    )
    res = load_schedule_csv(csv, cfg)
    row = res.turns.iloc[0]
    assert (row["airline"], row["aircraft_type"]) == ("UA", "B738")
    assert (row["arr_flight"], row["dep_flight"], row["origin"]) == ("UA100", "UA101", "DEN")
    assert len(res.turns) == 1
    assert "line 3: no aircraft type, skipped" in res.warnings
    assert any(w.startswith("line 4:") and "missing time" in w for w in res.warnings)
    assert "line 5: no airline, skipped" in res.warnings
    assert not any("NAN" in w for w in res.warnings)


def test_upload_warns_about_repeated_flight_numbers(cfg):
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,dep_flight\n"
        "UA,B738,08:00,08:50,UA100,UA101\n"
        "UA,B738,12:00,12:50,UA100 ,UA401\n"
    )
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 2  # kept: a flight number can repeat in real schedules
    assert any("line 3" in w and "UA100" in w and "line 2" in w for w in res.warnings)


def test_upload_gate_clash_names_the_flight_already_there(cfg):
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,dep_flight,gate\n"
        "UA,B738,08:00,08:50,UA100,UA101,C5\n"
        "UA,B738,08:30,09:20,UA200,UA201,C5\n"
    )
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 2  # both kept where the file puts them
    assert ("line 3: gate C5 overlaps line 2 (UA100/UA101), on the gate 08:00-08:50; kept as given"
            in res.warnings)


def test_upload_gate_clash_inside_the_buffer_says_how_close(cfg):
    buffer = int(cfg.services["turnaround"]["gate_buffer_min"])
    assert buffer > 5
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,gate\n"
        "UA,B738,08:00,08:50,UA100,C5\n"
        "UA,B738,08:55,09:45,,C5\n"      # 5 min after the first leaves: no overlap, but inside the buffer
        "UA,B738,10:30,11:20,UA300,C5\n"  # well clear of both: no warning
    )
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 3
    clashes = [w for w in res.warnings if "gate C5" in w]
    assert clashes == [
        "line 3: gate C5 leaves only 5 min between this flight and line 2 (UA100), on the gate "
        f"08:00-08:50 (services.yaml turnaround.gate_buffer_min is {buffer}); kept as given"
    ]


def test_upload_gate_clash_before_the_flight_already_there(cfg):
    # The later line arrives first and leaves 3 minutes before the earlier line's flight arrives.
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,gate\n"
        "UA,B738,10:00,10:50,UA100,C5\n"
        "UA,B738,09:00,09:57,UA200,C5\n"
    )
    res = load_schedule_csv(csv, cfg)
    assert any(w.startswith("line 3: gate C5 leaves only 3 min between this flight and line 2 (UA100), "
                            "on the gate 10:00-10:50") for w in res.warnings)


def test_upload_gate_clash_after_midnight_shows_the_next_day(cfg):
    csv = (
        "airline,aircraft_type,sta,std,arr_flight,gate\n"
        "UA,B738,23:30,00:20,UA100,C5\n"
        "UA,B738,23:50,00:40,UA200,C5\n"
    )
    res = load_schedule_csv(csv, cfg)
    assert any("overlaps line 2 (UA100), on the gate 23:30-00:20+1" in w for w in res.warnings)


def test_upload_reads_12_hour_times(cfg):
    # Times as Excel often saves them.
    csv = (
        "airline,aircraft_type,sta,std,arr_flight\n"
        "UA,B738,8:00 AM,8:50 AM,UA100\n"
        "UA,B738,12:10 PM,1:05 PM,UA200\n"
        "UA,B738,11:30 PM,12:20 AM,UA300\n"   # departs after midnight
        "UA,B738,9:15,10:05,UA400\n"          # 24-hour rows can sit in the same file
    )
    res = load_schedule_csv(csv, cfg)
    times = res.turns.set_index("arr_flight")[["sta", "std"]].apply(tuple, axis=1).to_dict()
    assert times == {
        "UA100": (8 * 60, 8 * 60 + 50),
        "UA200": (12 * 60 + 10, 13 * 60 + 5),
        "UA300": (23 * 60 + 30, 24 * 60 + 20),
        "UA400": (9 * 60 + 15, 10 * 60 + 5),
    }
    assert res.warnings == []


def test_upload_warns_when_ground_time_is_shorter_than_the_minimum_turn(cfg):
    turn = cfg.aircraft["min_turn_min"]
    assert (turn["B738"], turn["B77W"]) == (45, 110)   # the premise (config/aircraft.csv)
    csv = (
        "airline,aircraft_type,sta,std,arr_flight\n"
        "UA,B738,08:00,08:45,UA1\n"       # exactly the minimum: fine
        "UA,B738,09:00,09:30,UA2\n"       # 30 min, needs 45
        "UA,B77W,23:30,00:20,UA3\n"       # past midnight: 50 min, needs 110
    )
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 3                         # kept: the schedule may really be this tight
    assert res.warnings == [
        "line 3: 30 min on the ground is less than the 45 min a B738 needs to turn; "
        "kept, but even arriving on time it pushes back at least 15 min late",
        "line 4: 50 min on the ground is less than the 110 min a B77W needs to turn; "
        "kept, but even arriving on time it pushes back at least 60 min late",
    ]


def test_upload_explains_unreadable_times(cfg):
    csv = (
        "airline,aircraft_type,sta,std\n"
        "UA,B738,08:00,08:50\n"
        "UA,B738,8:6o,09:50\n"
        "UA,B738,13:00 PM,14:00\n"
    )
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 1
    assert "line 3: can't read time '8:6o'; use HH:MM, skipped" in res.warnings
    assert any(w.startswith("line 4:") and "hour must be 1 to 12" in w for w in res.warnings)
    assert not any("invalid literal" in w for w in res.warnings)


def test_upload_warnings_count_blank_lines(cfg):
    # read_csv drops blank lines; the line numbers in warnings must still match the file.
    csv = (
        "\n"                              # line 1: blank, before the header
        "airline,aircraft_type,sta,std\n"  # line 2: header
        "UA,B738,08:00,08:50\n"            # line 3
        "\n"                              # line 4: blank
        "   \n"                           # line 5: spaces only
        "UA,ZZZZ,09:00,09:50\n"            # line 6
        "UA,B738,8:6o,10:50\n"             # line 7
    )
    for text in (csv, csv.replace("\n", "\r\n")):
        res = load_schedule_csv(text, cfg)
        assert len(res.turns) == 1
        assert any(w.startswith("line 6:") and "ZZZZ" in w for w in res.warnings), res.warnings
        assert any(w.startswith("line 7:") and "8:6o" in w for w in res.warnings), res.warnings


@pytest.mark.parametrize("sta,std", [("25:00", "00:30"), ("99:00", "10:00")])
def test_upload_skips_flights_that_depart_before_they_arrive(cfg, sta, std):
    # Adding a day to the STD isn't enough when the STA is itself after midnight (or a typo).
    csv = f"airline,aircraft_type,sta,std\nUA,B738,08:00,08:50\nUA,B738,{sta},{std}\n"
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 1
    assert (res.turns["std"] > res.turns["sta"]).all()
    assert f"line 3: departs ({std}) before it arrives ({sta}), skipped" in res.warnings


def test_movements_per_hour_counts_every_flight(cfg, turns):
    hourly = movements_per_hour(turns)
    assert hourly["arrivals"].sum() == len(turns)
    assert hourly["departures"].sum() == len(turns)
    assert hourly["hour"].tolist() == list(range(hourly["hour"].min(), hourly["hour"].max() + 1))


def test_movements_per_hour_keeps_night_flights(cfg):
    csv = (
        "airline,aircraft_type,sta,std\n"
        "UA,B738,01:10,02:30\n"      # before the usual 04:00 start
        "UA,B738,23:30,01:15\n"      # departs after midnight (hour 25)
    )
    hourly = movements_per_hour(load_schedule_csv(csv, cfg).turns).set_index("hour")
    assert hourly.loc[1, "arrivals"] == 1
    assert hourly.loc[2, "departures"] == 1
    assert hourly.loc[25, "departures"] == 1
    assert hourly.loc[12].tolist() == [0, 0]  # quiet hours in between are still shown
