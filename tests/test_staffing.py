import numpy as np
import pandas as pd
import pytest

from core.schedule import generate_schedule
from core.staffing import (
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
