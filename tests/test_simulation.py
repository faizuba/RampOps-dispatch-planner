import numpy as np
import pandas as pd
import pytest

from core.config import CONFIG_DIR, load_config
from core.kpis import compare, export_tables, summarize, zip_tables
from core.schedule import generate_schedule, load_schedule_csv
from core.simulation import CAUSE_CREW, CAUSE_LIGHTNING, CrewPool, Scenario, simulate
from core.staffing import HORIZON_MIN, suggest_roster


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


def test_turn_shorter_than_the_minimum_is_as_late_as_the_upload_warned(cfg):
    # 30 min on the ground for a B738, which needs 45: load_schedule_csv warns
    # "at least 15 min late", and the simulator has to agree even on a calm day.
    csv = "airline,aircraft_type,sta,std,arr_flight\nUA,B738,09:00,09:30,UA2\n"
    res = load_schedule_csv(csv, cfg)
    assert any("at least 15 min late" in w for w in res.warnings)
    sim = simulate(res.turns, cfg, cfg.roster, Scenario(delay_level="none", fuel_trucks=10, catering_trucks=10))
    flight = sim.flights.iloc[0]
    assert flight["pushback"] - flight["std"] >= 15


def test_delay_levels_can_have_any_names(tmp_path):
    # simulate() used to look up a level called "none" on every run, so renaming
    # it in services.yaml (here to "calm") raised KeyError: 'none'.
    for f in CONFIG_DIR.iterdir():
        if f.is_file():
            (tmp_path / f.name).write_bytes(f.read_bytes())
    services = tmp_path / "services.yaml"
    services.write_text(services.read_text().replace("    none:    {", "    calm:    {", 1))
    cfg = load_config(tmp_path)
    assert "none" not in cfg.services["simulation"]["delay_levels"]
    turns = generate_schedule(cfg, n_turns=60, seed=5)

    def flights(level):
        return run(cfg, turns, cfg.roster, delay_level=level, seed=4).flights

    assert (flights("calm")["act_arr"] == flights("calm")["sta"]).all()  # "On schedule": nobody late
    # A level that isn't in services.yaml gets default_delay_level ("typical").
    pd.testing.assert_frame_equal(flights("stormy"), flights("typical"))


# ---- Overtime crews ----------------------------------------------------------
# These use cfg.roster rather than the suggested one, so they don't need OR-Tools.
def without_crew(roster, concourse):
    return roster.assign(headcount=roster["headcount"].where(roster["concourse"] != concourse, 0))


def test_fewer_crew_never_means_more_on_time(cfg, turns):
    on_time = [summarize(run(cfg, turns, cfg.roster, crew_pct=pct))["on_time_pct"] for pct in (100, 50, 0)]
    assert on_time[0] > on_time[1] > on_time[2]


def test_concourse_with_no_crew_waits_for_overtime(cfg, turns):
    conc = turns["concourse"].mode()[0]
    staffed = run(cfg, turns, cfg.roster).flights.query("concourse == @conc")
    sim = run(cfg, turns, without_crew(cfg.roster, conc))
    empty = sim.flights.query("concourse == @conc")
    assert empty["crew_overtime"].all()
    assert empty["on_time"].mean() < staffed["on_time"].mean()
    assert (empty["cause"] == CAUSE_CREW).any()
    # Every arrival waits the full call-in time for someone to meet it.
    wait = empty["crew_arrival_start"] + cfg.services["ramp_crew"]["arrival_lead_min"] - empty["act_arr"]
    assert (wait >= cfg.services["ramp_crew"]["overtime_callin_min"]).all()


def test_overtime_hours_count_all_the_work(cfg, turns):
    conc = turns["concourse"].mode()[0]
    crew = run(cfg, turns, without_crew(cfg.roster, conc)).crew.set_index("concourse").loc[conc]
    ac = cfg.aircraft.loc[turns.loc[turns["concourse"] == conc, "aircraft_type"]]
    rc = cfg.services["ramp_crew"]
    minutes = ac["bag_unload_min"] + rc["arrival_lead_min"] + ac["bag_load_min"] + rc["pushback_min"]
    assert crew["overtime_h"] == pytest.approx((minutes * ac["ramp_crew"]).sum() / 60)
    assert crew["working_h"] == crew["scheduled_h"] == 0


def pool(on_duty, closures=(), callin_min=120):
    return CrewPool({"A": np.full(HORIZON_MIN, on_duty)}, closures, callin_min)


def test_rostered_crew_is_used_if_free_before_overtime_arrives():
    p = pool(on_duty=4)
    assert p.book("A", 600, 60, 4) == (600, True)
    assert p.book("A", 600, 60, 4) == (660, True)    # waits for the first task to finish
    assert p.book("A", 600, 60, 4) == (720, True)    # free just as overtime would arrive
    assert p.book("A", 600, 60, 4) == (720, False)   # nobody until 780, so overtime does it


def test_overtime_leaves_the_rostered_crew_free():
    p = pool(on_duty=4)
    assert p.book("A", 600, 60, 6) == (720, False)   # needs 6 and only 4 are rostered
    assert p.book("A", 720, 60, 4) == (720, True)
    assert (p.used["A"] <= p.supply["A"]).all()
    assert p.overtime_min["A"] == 6 * 60


def test_overtime_waits_out_a_lightning_closure():
    p = pool(on_duty=0, closures=[(700, 760)])
    assert p.book("A", 600, 30, 3) == (760, False)   # would arrive at 720, mid-closure


def test_overtime_past_the_simulated_window_is_still_counted():
    p = pool(on_duty=0)
    assert p.book("A", HORIZON_MIN - 10, 30, 3) == (HORIZON_MIN + 110, False)
    assert p.overtime_min["A"] == 90
