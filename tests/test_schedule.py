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


@pytest.mark.parametrize("sta,std", [("25:00", "00:30"), ("99:00", "10:00")])
def test_upload_skips_flights_that_depart_before_they_arrive(cfg, sta, std):
    # Adding a day to the STD isn't enough when the STA is itself after midnight (or a typo).
    csv = f"airline,aircraft_type,sta,std\nUA,B738,08:00,08:50\nUA,B738,{sta},{std}\n"
    res = load_schedule_csv(csv, cfg)
    assert len(res.turns) == 1
    assert (res.turns["std"] > res.turns["sta"]).all()
    assert f"line 3: departs ({std}) before it arrives ({sta}), skipped" in res.warnings


def test_upload_moves_widebodies_off_narrowbody_gates(cfg):
    # Generated days only park widebodies at widebody gates; an uploaded file must too.
    csv = (
        "airline,aircraft_type,sta,std,gate,arr_flight\n"
        "UA,B77W,08:00,10:30,C3,UA1\n"    # narrowbody gate; concourse C has widebody gates
        "AA,B789,09:00,11:30,H3,AA1\n"    # narrowbody gate; H has none, so another AA concourse
        "UA,B789,12:00,14:00,C17,UA2\n"   # widebody at a widebody gate: kept
        "UA,B738,12:00,13:00,C16,UA3\n"   # narrowbody at a widebody gate: allowed, kept
    )
    res = load_schedule_csv(csv, cfg)
    gates = res.turns.set_index("arr_flight")[["gate", "concourse"]].apply(tuple, axis=1).to_dict()
    wide_gates = set(cfg.gates.loc[cfg.gates["widebody"], "gate"])
    assert gates["UA1"][1] == "C" and gates["UA1"][0] in wide_gates
    assert gates["AA1"][0] in wide_gates and gates["AA1"][1] in concourses_for_airline(cfg, "AA")
    assert gates["UA2"] == ("C17", "C")
    assert gates["UA3"] == ("C16", "C")
    assert res.warnings == [
        "line 2: gate C3 can't take a widebody (B77W), assigning a widebody gate",
        "line 3: gate H3 can't take a widebody (B789), assigning a widebody gate",
    ]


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
