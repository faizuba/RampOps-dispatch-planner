import pandas as pd
import pytest

from core.kpis import compare, export_tables, summarize, zip_tables
from core.schedule import load_schedule_csv
from core.simulation import CAUSE_LIGHTNING, Scenario, simulate
from core.staffing import suggest_roster


@pytest.fixture(scope="module")
def roster(cfg, turns):
    return suggest_roster(turns, cfg, time_limit_s=5)


def run(cfg, turns, roster, **kw):
    kw.setdefault("fuel_trucks", 10)
    kw.setdefault("catering_trucks", 10)
    return simulate(turns, cfg, roster, Scenario(**kw))


def test_calm_day_is_nearly_all_on_time(cfg, turns, roster):
    k = summarize(run(cfg, turns, roster, delay_level="none", crew_pct=150, fuel_trucks=20, catering_trucks=20))
    assert k["on_time_pct"] >= 97


def test_pushback_never_before_std_and_gates_respected(cfg, turns, roster):
    sim = run(cfg, turns, roster, delay_level="bad")
    f = sim.flights
    assert len(f) == len(turns)
    assert (f["pushback"] >= f["std"]).all()
    assert (f["block_in"] >= f["act_arr"]).all()
    buf = cfg.services["turnaround"]["gate_buffer_min"]
    for _, grp in f.sort_values("block_in").groupby("gate"):
        assert (grp["block_in"].iloc[1:].to_numpy() >= grp["pushback"].iloc[:-1].to_numpy() + buf - 1e-6).all()


def test_same_seed_same_result(cfg, turns, roster):
    a = run(cfg, turns, roster, seed=5).flights
    b = run(cfg, turns, roster, seed=5).flights
    pd.testing.assert_frame_equal(a, b)


def test_more_trucks_help(cfg, turns, roster):
    few = summarize(run(cfg, turns, roster, fuel_trucks=2, catering_trucks=2, delay_level="none"))
    many = summarize(run(cfg, turns, roster, fuel_trucks=20, catering_trucks=20, delay_level="none"))
    assert many["on_time_pct"] > few["on_time_pct"]


def test_crew_callouts_hurt(cfg, turns, roster):
    full = summarize(run(cfg, turns, roster, crew_pct=100))
    half = summarize(run(cfg, turns, roster, crew_pct=50))
    assert half["on_time_pct"] < full["on_time_pct"]


def test_lightning_delays_flights_and_is_blamed(cfg, turns, roster):
    base = run(cfg, turns, roster)
    storm = run(cfg, turns, roster, lightning=True, lightning_start=15 * 60, lightning_duration=60)
    assert summarize(storm)["total_delay_min"] > summarize(base)["total_delay_min"]
    assert (storm.flights["cause"] == CAUSE_LIGHTNING).any()
    a, b = storm.closures[0]
    inside = storm.flights[(storm.flights["pushback"] > a) & (storm.flights["pushback"] < b)]
    assert inside.empty
    jobs = pd.concat([storm.fuel.stops, storm.catering.stops])
    jobs = jobs[jobs["kind"] == "job"]
    assert not ((jobs["start"] < b) & (jobs["end"] > a)).any()


def test_extra_flights_are_added(cfg, turns, roster):
    sim = run(cfg, turns, roster, extra_flights=15)
    assert len(sim.flights) == len(turns) + 15
    assert sim.flights["turn_id"].str.startswith("X").sum() == 15


def test_exports(cfg, turns, roster):
    sim = run(cfg, turns, roster)
    tables = export_tables(sim)
    assert {"flights", "truck_jobs", "truck_stops", "crew_summary", "kpi_summary"} <= set(tables)
    assert "pushback_hhmm" in tables["flights"].columns
    assert zip_tables(tables)[:2] == b"PK"
    k = summarize(sim)
    assert len(compare(k, k)) > 10


def test_day_with_only_hydrant_aircraft(cfg):
    # No flight needs a fuel truck, so the fuel job list is empty.
    csv = "airline,aircraft_type,sta,std\nUA,B789,10:00,13:00\nUA,B789,12:00,15:00\n"
    turns = load_schedule_csv(csv, cfg).turns
    assert (cfg.aircraft.loc[turns["aircraft_type"], "fuel_source"] == "hydrant").all()
    sim = simulate(turns, cfg, cfg.roster, Scenario())
    assert len(sim.flights) == 2
    assert sim.fuel.summary["jobs"] == 0
    assert sim.catering.summary["jobs"] == 2
    # The KPI page builds these from the same result.
    assert summarize(sim)["fuel_late_jobs"] == 0
    tables = export_tables(sim)
    assert set(tables["truck_jobs"]["service"]) == {"catering"}
