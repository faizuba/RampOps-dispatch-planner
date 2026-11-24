import numpy as np

from core.staffing import coverage, crew_tasks, minute_demand, minute_supply, roster_hours, suggest_roster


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
    import pandas as pd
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
