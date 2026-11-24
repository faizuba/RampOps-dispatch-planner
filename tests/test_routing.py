import pytest

from core.routing import avoid_closures, build_jobs, fleet_from_config, greedy_dispatch, solve_ortools


@pytest.fixture(scope="module", params=["fueling", "catering"])
def case(request, cfg, turns):
    service = request.param
    jobs = build_jobs(turns, cfg, service)
    fleet = fleet_from_config(cfg, service, 8)
    return service, jobs, fleet, greedy_dispatch(jobs, cfg, fleet), solve_ortools(jobs, cfg, fleet, 4)


def test_hydrant_aircraft_skip_fuel_trucks(cfg, turns):
    jobs = build_jobs(turns, cfg, "fueling")
    hydrant = set(cfg.aircraft.index[cfg.aircraft["fuel_source"] == "hydrant"])
    assert not set(jobs["aircraft_type"]) & hydrant
    assert len(build_jobs(turns, cfg, "catering")) == len(turns)


@pytest.mark.parametrize("which", ["greedy", "ortools"])
def test_every_job_served_exactly_once(case, which):
    _, jobs, _, g, o = case
    res = g if which == "greedy" else o
    served = res.stops.loc[res.stops["kind"] == "job", "job_id"]
    assert served.is_unique
    assert set(served) == set(jobs["job_id"])


@pytest.mark.parametrize("which", ["greedy", "ortools"])
def test_routes_are_feasible(case, which):
    _, jobs, fleet, g, o = case
    res = g if which == "greedy" else o
    earliest = jobs.set_index("job_id")["earliest"]
    for _, st in res.stops.groupby("truck"):
        st = st.sort_values("seq")
        # chronological, no overlapping work
        assert (st["depart"].iloc[1:].to_numpy() >= st["end"].iloc[:-1].to_numpy() - 1e-6).all()
        # never over capacity
        assert (st["load_after"] >= -1e-6).all()
        assert (st["load_after"] <= fleet.capacity + 1e-6).all()
    j = res.stops[res.stops["kind"] == "job"]
    assert (j["start"] >= j["job_id"].map(earliest) - 1e-6).all()


def test_ortools_beats_greedy(case):
    # Each block starts from the greedy plan, so a block is never worse than
    # greedy on its own; trucks can end a block in different places, so allow
    # a little slack on lateness across the whole day.
    _, _, _, g, o = case
    assert o.summary["drive_min"] < g.summary["drive_min"]
    assert o.summary["total_late_min"] <= g.summary["total_late_min"] + 30


def test_trucks_reload_when_empty(case):
    service, jobs, fleet, g, _ = case
    total = jobs["demand"].sum()
    assert g.summary["reloads"] >= total / fleet.capacity - fleet.size


def test_avoid_closures():
    assert avoid_closures(100, 10, [(105, 130)]) == 130
    assert avoid_closures(80, 10, [(105, 130)]) == 80
    assert avoid_closures(100, 10, [(105, 130), (130, 150)]) == 150
