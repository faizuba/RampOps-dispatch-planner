import numpy as np
import pandas as pd
import pytest

from core.schedule import generate_schedule
from core.staffing import (
    _covers,
    coverage,
    coverage_gaps,
    crew_tasks,
    minute_demand,
    minute_supply,
    roster_hours,
    short_staffed,
    suggest_roster,
)


def test_two_tasks_per_turn(cfg, turns):
    tasks = crew_tasks(turns, cfg)
    assert len(tasks) == 2 * len(turns)
    assert (tasks["end"] > tasks["start"]).all()


def test_minute_demand_matches_brute_force(cfg, turns):
    tasks = crew_tasks(turns, cfg)
    demand = minute_demand(tasks)
    conc = turns["concourse"].iloc[0]
    sub = tasks[tasks["concourse"] == conc]
    for minute in (420, 600, 900, 1100):
        expected = sub.loc[(sub["start"] <= minute) & (sub["end"] > minute), "crew"].sum()
        assert demand[conc][minute] == expected


def test_supply_counts_overnight_shift(cfg):
    roster = pd.DataFrame([{"concourse": "B", "shift": "x", "start": "22:00", "end": "06:00", "headcount": 5}])
    sup = minute_supply(roster, ["B"])
    assert sup["B"][23 * 60] == 5
    assert sup["B"][24 * 60 + 60] == 5
    assert sup["B"][12 * 60] == 0
    assert roster_hours(roster) == 40


def test_night_shift_also_covers_the_start_of_the_day(cfg):
    # The roster repeats daily: last night's 22:00-06:00 crew is still on duty this morning.
    roster = pd.DataFrame([{"concourse": "B", "shift": "N", "start": "22:00", "end": "06:00", "headcount": 5}])
    sup = minute_supply(roster, ["B"])["B"]
    assert sup[0] == sup[60] == sup[359] == 5        # 00:00, 01:00, 05:59 this morning
    assert sup[360] == 0 and sup[21 * 60 + 59] == 0  # off from 06:00 until 22:00
    assert sup[22 * 60] == sup[1799] == 5            # tonight's run, to the end of the arrays
    assert sup.max() == 5                            # never counted twice
    assert roster_hours(roster) == 40                # still one 8-hour shift a day


def test_default_late_shift_adds_only_its_half_hour_past_midnight(cfg):
    roster = pd.DataFrame([{"concourse": "B", "shift": "PM", "start": "16:00", "end": "24:30", "headcount": 13}])
    sup = minute_supply(roster, ["B"])["B"]
    assert sup[0] == sup[29] == 13 and sup[30] == 0  # yesterday's run, until 00:30
    assert sup[16 * 60] == sup[1469] == 13 and sup[1470] == 0


def test_early_shift_starts_again_before_the_arrays_end(cfg):
    roster = pd.DataFrame([{"concourse": "B", "shift": "AM", "start": "04:30", "end": "13:00", "headcount": 8}])
    sup = minute_supply(roster, ["B"])["B"]
    assert sup[269] == 0 and sup[270] == sup[779] == 8 and sup[780] == 0
    assert sup[1440 + 269] == 0 and sup[1440 + 270] == sup[1799] == 8  # tomorrow's run from 04:30+1


def test_shift_starting_after_midnight_is_on_this_morning_too(cfg):
    # '24:30' starts half past midnight tomorrow; the same shift ran at 00:30 this morning.
    roster = pd.DataFrame([{"concourse": "B", "shift": "X", "start": "24:30", "end": "08:00", "headcount": 3}])
    sup = minute_supply(roster, ["B"])["B"]
    assert sup[29] == 0 and sup[30] == sup[479] == 3 and sup[480] == 0
    assert sup[1469] == 0 and sup[1470] == sup[1799] == 3


def test_supply_follows_the_crew_percentage_on_every_run(cfg):
    roster = pd.DataFrame([{"concourse": "B", "shift": "N", "start": "22:00", "end": "06:00", "headcount": 10}])
    sup = minute_supply(roster, ["B"], pct=50)["B"]
    assert sup[60] == sup[23 * 60] == 5


def test_generated_day_coverage_is_unchanged_by_overnight_runs(cfg, turns):
    # Generated days start after 05:00 and end before 06:00+1, so the default roster's extra
    # 00:00-00:30 and 04:30+1 cover never meets demand: no gap changes.
    gaps = coverage_gaps(turns, cfg.roster, cfg)
    demand = minute_demand(crew_tasks(turns, cfg))
    assert all(d[:30].sum() == 0 and d[1710:].sum() == 0 for d in demand.values())
    assert (gaps["start"] >= 30).all()


def test_covers_matches_minute_supply():
    # The roster suggestion and the supply arrays must agree on when a shift is on duty.
    assert _covers(990, 510, 0, 15) and _covers(990, 510, 45, 15)           # 16:30 + 8.5 h: until 01:00
    assert not _covers(990, 510, 60, 15) and not _covers(990, 510, 50, 15)  # 01:00, and a slot past the end
    assert _covers(990, 510, 990, 15) and _covers(990, 510, 1485, 15)       # today's run
    assert not _covers(240, 510, 225, 15)                                  # before a 04:00 start
    assert _covers(240, 510, 1440 + 240, 15)                               # tomorrow's 04:00 run
    for start, length in [(240, 510), (990, 510), (1320, 480)]:
        roster = pd.DataFrame([{"concourse": "B", "shift": "s", "start": _hhmm(start),
                                "end": _hhmm((start + length) % 1440), "headcount": 1}])
        on = minute_supply(roster, ["B"])["B"]
        for slot in range(0, 1800 - 15, 15):
            assert _covers(start, length, slot, 15) == bool(on[slot:slot + 15].min()), (start, slot)


def _hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def test_suggested_roster_uses_a_late_shift_for_an_early_arrival(cfg):
    # A 00:40 arrival needs crew from 00:20 this morning. Shifts may start up to 16:30, and
    # 16:30 + 8.5 h runs to 01:00, so yesterday's run covers it: before this, that slot
    # counted as uncoverable and coverage_gaps reported it short.
    turns = pd.DataFrame([{"turn_id": "T1", "concourse": "B", "gate": "B1", "aircraft_type": "B738",
                           "sta": 40, "std": 720}])
    sug = suggest_roster(turns, cfg, time_limit_s=5)
    assert coverage_gaps(turns, sug, cfg).empty
    assert "16:30" in set(sug["start"])


def test_suggested_roster_covers_every_minute(cfg, turns):
    sug = suggest_roster(turns, cfg, time_limit_s=5)
    assert len(sug) > 0
    demand = minute_demand(crew_tasks(turns, cfg))
    supply = minute_supply(sug, cfg.concourse_ids)
    for conc, d in demand.items():
        busy = d > 0
        assert (supply[conc][busy] >= d[busy]).all(), conc


def test_coverage_gap_is_scheduled_minus_demand(cfg, turns):
    cov = coverage(turns, cfg.roster, cfg)
    assert set(cov["group"]) <= set(cfg.concourse_ids)
    assert np.array_equal(cov["gap"], cov["scheduled"] - cov["demand"])


def test_short_staffed_lists_only_short_bins_worst_first():
    cov = pd.DataFrame({"group": ["B", "B", "C", "C", "C"], "bin_start": [600, 630, 600, 630, 1470],
                        "demand": [10, 8, 12, 9, 6], "scheduled": [10, 5, 7, 6, 3]})
    cov["gap"] = cov["scheduled"] - cov["demand"]
    short = short_staffed(cov)
    # Fully staffed bins are left out; ties on shortfall go earliest first.
    assert short[["group", "bin_start", "short_by"]].values.tolist() == [
        ["C", 600, 5], ["B", 630, 3], ["C", 630, 3], ["C", 1470, 3]]
    assert short["time"].tolist() == ["10:00", "10:30", "10:30", "00:30+1"]
    assert "short_by" not in cov.columns  # the input is left alone


def test_short_staffed_on_a_fully_staffed_day_is_empty(cfg, turns):
    cov = coverage(turns, cfg.roster, cfg).assign(gap=0)
    assert short_staffed(cov).empty


def test_coverage_gaps_finds_exact_times_and_worst_shortfall(cfg):
    turns = pd.DataFrame([{"turn_id": "T1", "concourse": "B", "gate": "B1", "aircraft_type": "B738",
                           "sta": 600, "std": 720}])
    tasks = crew_tasks(turns, cfg).set_index("kind")
    crew = int(tasks.loc["arrival", "crew"])
    start, end = int(tasks.loc["departure", "start"]), int(tasks.loc["departure", "end"])

    def roster(headcount, shift_end):
        return pd.DataFrame([{"concourse": "B", "shift": "x", "start": "08:00",
                              "end": f"{shift_end // 60:02d}:{shift_end % 60:02d}", "headcount": headcount}])

    assert coverage_gaps(turns, roster(crew, end), cfg).empty
    # The shift ends partway through loading the departure.
    gaps = coverage_gaps(turns, roster(crew, start + 7), cfg)
    assert gaps.to_dict("records") == [{"concourse": "B", "start": start + 7, "end": end, "short_by": crew}]
    # One agent short for both tasks.
    gaps = coverage_gaps(turns, roster(crew - 1, end), cfg)
    assert gaps["short_by"].tolist() == [1, 1]
    # No shifts at all.
    gaps = coverage_gaps(turns, roster(0, end), cfg)
    assert gaps["short_by"].tolist() == [crew, crew]


@pytest.mark.parametrize("hours,has_gaps", [(6, True), (8.5, False)])
def test_coverage_gaps_for_suggested_rosters(cfg, hours, has_gaps):
    # Six-hour shifts can't reach the last flights: the latest start is 16:30.
    day = generate_schedule(cfg, 300, seed=7)
    sug = suggest_roster(day, cfg, shift_len_min=int(hours * 60), time_limit_s=5)
    gaps = coverage_gaps(day, sug, cfg)
    assert (not gaps.empty) == has_gaps
    if has_gaps:
        assert gaps["start"].min() >= 22 * 60 + 30
